"""Single-GPU fixed-batch HF SDPA verifier benchmark with Q_S wire codec."""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from saki_rl.slab import StaticKVSlab, check_rollback_integrity
from saki_rl.wire import pack_grid_packets, torch_cdf53_counts, torch_sparse_residual, unpack_grid_packets


def _sync_time() -> float:
    torch.cuda.synchronize()
    return time.monotonic()


@torch.inference_mode()
def run_bench(
    target_id: str,
    draft_id: str,
    concurrency: int,
    block_width: int,
    max_new_tokens: int,
    grid_k: int,
    attn: str,
) -> dict:
    if min(concurrency, block_width, max_new_tokens) < 1:
        raise ValueError("concurrency, block width and generation length must be positive")
    tok = AutoTokenizer.from_pretrained(target_id)
    if draft_id != target_id and tok.get_vocab() != AutoTokenizer.from_pretrained(draft_id).get_vocab():
        raise ValueError("target and draft must share the same token-to-ID mapping")
    target = AutoModelForCausalLM.from_pretrained(
        target_id, torch_dtype=torch.bfloat16, attn_implementation=attn
    ).to("cuda").eval()
    draft = (
        target
        if draft_id == target_id
        else AutoModelForCausalLM.from_pretrained(
            draft_id, torch_dtype=torch.bfloat16, attn_implementation=attn
        ).to("cuda").eval()
    )
    allowed = torch.tensor(sorted(set(tok.get_vocab().values())), dtype=torch.long, device="cuda")
    eos = target.generation_config.eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    eos_ids = set(eos) if isinstance(eos, (tuple, list)) else {eos}
    base_prompts = [
        tok.encode(f"Solve problem #{i}: what is {13 + i} * {7 + (i % 9)}?", add_special_tokens=True)
        for i in range(concurrency)
    ]
    max_len = max(len(p) for p in base_prompts) + max_new_tokens + block_width + 8
    rollback_audit = check_rollback_integrity(target, base_prompts[: min(4, concurrency)], block_width, max_len)

    slab_p = StaticKVSlab(target, concurrency=concurrency, max_len=max_len)
    slab_q = StaticKVSlab(draft, concurrency=concurrency, max_len=max_len)
    slots = list(range(concurrency))
    slab_p.prefill(slots, base_prompts)
    slab_q.prefill(slots, base_prompts)

    ys = [[] for _ in range(concurrency)]
    active = list(slots)
    rng_u, rng_acc, rng_res = random.Random(1), random.Random(2), random.Random(3)
    committed = rejected = proposed = wire_1rtt = 0
    t_draft = t_codec = t_verify = t_res = 0.0
    t_start = _sync_time()

    while active:
        base_p = [slab_p.pos[s] for s in active]
        base_q = [slab_q.pos[s] for s in active]
        t0 = _sync_time()
        q_rows, u_rows, cand_blocks = [], [], []
        cur = [base_prompts[s][-1] if not ys[s] else ys[s][-1] for s in active]
        for _ in range(block_width):
            lg_q = slab_q.step(active, [[c] for c in cur])[:, 0, :]
            qc = torch_cdf53_counts(lg_q.float(), allowed)
            us = torch.tensor([rng_u.randrange(1 << 53) for _ in active], device="cuda", dtype=torch.long)
            xs = torch.searchsorted(qc.cumsum(1), us[:, None].contiguous(), right=True).flatten()
            q_rows.append(qc)
            u_rows.append(us)
            cur = xs.tolist()
            cand_blocks.append(cur)
        q_mat = torch.stack(q_rows, dim=1).reshape(-1, qc.size(-1))
        u_vec = torch.stack(u_rows, dim=1).reshape(-1)
        blocks = [[cand_blocks[b][j] for b in range(block_width)] for j in range(len(active))]
        x_vec = torch.tensor(blocks, device="cuda", dtype=torch.long).reshape(-1)
        t1 = _sync_time()
        buf = pack_grid_packets(q_mat, u_vec, x_vec, k=grid_k)
        xx, sizes, masses, enc = unpack_grid_packets(buf, x_vec.numel())
        wire_1rtt += buf.numel()
        proposed += x_vec.numel()
        t2 = _sync_time()
        in_blocks = [[(base_prompts[s][-1] if not ys[s] else ys[s][-1])] + blocks[j][:-1] for j, s in enumerate(active)]
        lg_p = slab_p.step(active, in_blocks)
        p_mat = torch_cdf53_counts(lg_p.reshape(-1, lg_p.size(-1)).float(), allowed)
        sel_p = p_mat.gather(1, xx[:, None]).flatten().tolist()
        hdr = torch.stack((xx, sizes, masses), dim=1).tolist()
        t3 = _sync_time()
        rej_idx, rej_slots = [], []
        for j, s in enumerate(active):
            for l in range(block_width):
                row = j * block_width + l
                tok_id, _, mass_q = hdr[row]
                if rng_acc.randrange(mass_q) >= sel_p[row]:
                    rej_idx.append(row)
                    rej_slots.append(s)
                    rejected += 1
                    break
                ys[s].append(tok_id)
                committed += 1
                if tok_id in eos_ids or len(ys[s]) >= max_new_tokens:
                    break
            slab_p.rollback(s, base_p[j], l + 1)
            slab_q.rollback(s, base_q[j], l + 1)
        if rej_idx:
            _, _, _, new_ids = torch_sparse_residual(p_mat, enc, rej_idx, rng_res, k=grid_k)
            for s, nid in zip(rej_slots, new_ids):
                ys[s].append(nid)
                committed += 1
        active = [s for s in active if ys[s][-1] not in eos_ids and len(ys[s]) < max_new_tokens]
        t4 = _sync_time()
        t_draft += t1 - t0
        t_codec += t2 - t1
        t_verify += t3 - t2
        t_res += t4 - t3

    wall = _sync_time() - t_start
    return {
        "device": torch.cuda.get_device_name(),
        "rollback_audit": rollback_audit,
        "committed": committed,
        "proposed": proposed,
        "rejected": rejected,
        "obs_delta": rejected / max(1, committed),
        "wire_1rtt_bytes_per_commit": wire_1rtt / max(1, committed),
        "ms_per_commit": {
            "total": 1000.0 * wall / max(1, committed),
            "draft": 1000.0 * t_draft / max(1, committed),
            "q_s_codec": 1000.0 * t_codec / max(1, committed),
            "verify": 1000.0 * t_verify / max(1, committed),
            "residual_rollback": 1000.0 * t_res / max(1, committed),
        },
    }


def main() -> None:
    cli = argparse.ArgumentParser(description="Fixed-batch SDPA verifier benchmark with Q_S.")
    cli.add_argument("--target", required=True)
    cli.add_argument("--draft", required=True)
    cli.add_argument("--concurrency", type=int, default=16)
    cli.add_argument("--block-width", type=int, default=8)
    cli.add_argument("--max-new-tokens", type=int, default=64)
    cli.add_argument("--grid-k", type=int, default=4096)
    cli.add_argument("--attn", default="sdpa")
    a = cli.parse_args()
    print(json.dumps(run_bench(a.target, a.draft, a.concurrency, a.block_width, a.max_new_tokens, a.grid_k, a.attn), indent=2))


if __name__ == "__main__":
    main()
