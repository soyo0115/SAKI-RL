"""Compare HF attention backends and inspect a truncated vLLM distribution."""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from saki_rl.audit import tokenizer_counts, tv_summary
from saki_rl.coupling import cdf53_counts

DEFAULT_PROMPTS = [
    "Compute 17 * 24 - 19 step by step.",
    "A train travels 180 km in 2.5 hours. What is its average speed in km/h?",
    "Solve 3x + 7 = 28 for x.",
    "If a rectangle has perimeter 36 and length 11, what is its area?",
]


@torch.inference_mode()
def hf_last_token_counts(model_id: str, histories: List[List[int]], sup: np.ndarray, attn: str) -> np.ndarray:
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation=attn
    ).to("cuda").eval()
    rows = []
    for h in histories:
        logits = model(torch.tensor([h], dtype=torch.long, device="cuda"), use_cache=False).logits[0, -1]
        rows.append(tokenizer_counts(logits.float().cpu().numpy(), sup))
        del logits
    del model
    torch.cuda.empty_cache()
    return np.stack(rows)


def vllm_last_token_counts(
    model_id: str,
    histories: List[List[int]],
    sup: np.ndarray,
    quant: str | None,
    batch_invariant: bool,
) -> np.ndarray:
    if batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        quantization=None if quant in (None, "bf16") else quant,
        enforce_eager=True,
        max_model_len=2048,
        gpu_memory_utilization=0.75,
        enable_chunked_prefill=False,
        seed=2026,
    )
    params = SamplingParams(temperature=1.0, max_tokens=1, logprobs=20)
    # vLLM may also return the sampled token outside the requested top 20.
    outs = llm.generate([{"prompt_token_ids": h} for h in histories], params, use_tqdm=False)
    del llm
    torch.cuda.empty_cache()
    rows = []
    for out in outs:
        lp_dict = out.outputs[0].logprobs[0]
        row = np.full(sup.shape[0], -np.inf, dtype=np.float64)
        for tid, entry in lp_dict.items():
            if tid < row.size:
                row[tid] = float(entry.logprob)
        rows.append(cdf53_counts(row, support_mask=sup))
    return np.stack(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Audit train-vs-rollout TV on a single GPU.")
    p.add_argument("--model", required=True)
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    p.add_argument("--draft-quant", default="bf16", help="bf16, fp8, compressed-tensors, etc.")
    p.add_argument("--batch-invariant", action="store_true")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    vocab = len(tok)
    sup = np.zeros(max(vocab, max(tok.get_vocab().values()) + 1), dtype=bool)
    sup[list(tok.get_vocab().values())] = True
    histories = [tok.encode(t, add_special_tokens=True) for t in DEFAULT_PROMPTS]

    ref = hf_last_token_counts(args.model, histories, sup, attn=args.attn)
    alt = hf_last_token_counts(args.model, histories, sup, attn="eager" if args.attn == "sdpa" else "sdpa")
    res = {
        "device": torch.cuda.get_device_name(),
        "model": args.model,
        "attn_ref": args.attn,
        "hf_alt_vs_ref": tv_summary(alt, ref),
    }
    if args.draft_quant:
        q_counts = vllm_last_token_counts(args.model, histories, sup, args.draft_quant, args.batch_invariant)
        res["vllm_top20_vs_ref"] = {
            "scope": "Renormalized returned entries (top 20 plus sampled token) vs full HF",
            "full_vocab_tv": False,
            **tv_summary(q_counts, ref),
        }
    text = json.dumps(res, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
