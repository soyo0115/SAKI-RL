"""BF16 SDPA wide-chunk timing and optional cross-GPU anchor comparison (e.g., A800 vs. H800/H100)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from saki_rl.audit import tokenizer_counts, tv_summary


@torch.inference_mode()
def bench_sdpa_chunks(model_id: str, cs=(32, 128), widths=(8, 16, 32), plen: int = 512, rlen: int = 256) -> dict:
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    dev = model.device
    _ = model(torch.randint(100, 20000, (2, 64), device=dev), use_cache=False, logits_to_keep=16).logits
    torch.cuda.synchronize()
    out = {}
    for c in cs:
        tot = c * rlen
        mb = min(c, 16)
        ids = torch.randint(100, 20000, (mb, plen + rlen), device=dev)
        acts = torch.randint(100, 20000, (mb, rlen, 1), device=dev)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for _ in range(c // mb):
            lg = model(ids, use_cache=False, logits_to_keep=rlen).logits
            _ = lg.float().log_softmax(-1).gather(-1, acts)
            del lg
        torch.cuda.synchronize()
        p_ms = 1000.0 * (time.monotonic() - t0) / tot
        del ids, acts
        chunks = {}
        for b in widths:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            p_ids = torch.randint(100, 20000, (c, plen), device=dev)
            c_ids = torch.randint(100, 20000, (c, b), device=dev)
            c_acts = torch.randint(100, 20000, (c, b, 1), device=dev)
            torch.cuda.synchronize()
            t1 = time.monotonic()
            r0 = model(p_ids, use_cache=True, logits_to_keep=1)
            kv = r0.past_key_values
            _ = r0.logits.float().log_softmax(-1).gather(-1, c_acts[:, :1])
            del r0
            for _ in range(rlen // b):
                rr = model(c_ids, past_key_values=kv, use_cache=True)
                kv = rr.past_key_values
                _ = rr.logits.float().log_softmax(-1).gather(-1, c_acts)
                del rr
            torch.cuda.synchronize()
            c_ms = 1000.0 * (time.monotonic() - t1) / tot
            chunks[str(b)] = {
                "ms_per_tok": c_ms,
                "over_prefill": c_ms / p_ms,
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            del p_ids, c_ids, c_acts, kv
        out[str(c)] = {"prefill_ms_tok": p_ms, "chunks": chunks}
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    cli = argparse.ArgumentParser(description="BF16 SDPA wide-chunk timing and optional cross-GPU anchor probe.")
    cli.add_argument("--model", required=True)
    cli.add_argument("--anchor-npz", type=Path, default=None, help="Optional A800 anchor .npz to compare against.")
    cli.add_argument("--prompts-json", type=Path, default=None)
    cli.add_argument("--output", type=Path, default=None)
    a = cli.parse_args()

    res = {
        "device": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "sdpa_chunks": bench_sdpa_chunks(a.model),
    }
    if a.anchor_npz and a.prompts_json:
        meta = json.loads(a.prompts_json.read_text())
        tok = AutoTokenizer.from_pretrained(a.model)
        anchor = np.load(a.anchor_npz)
        sup = np.zeros(anchor["c_sdpa"].shape[1], dtype=bool)
        sup[list(tok.get_vocab().values())] = True
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        rows = []
        with torch.inference_mode():
            for c in meta["cases"]:
                seq = c["prompt"] + c["trajectory"][:-1]
                pos = [len(c["prompt"]) - 1 + j for j in range(len(c["trajectory"]))]
                lg = model(torch.tensor([seq], device="cuda"), use_cache=False).logits[0, pos]
                for i in range(lg.shape[0]):
                    rows.append(tokenizer_counts(lg[i].float().cpu().numpy(), sup))
        res["sdpa_vs_anchor"] = tv_summary(np.stack(rows), anchor["c_sdpa"])
    text = json.dumps(res, indent=2)
    print(text)
    if a.output:
        a.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
