"""Static pre-allocated RoPE-indexed KV slab with 4D causal masks and O(1) rollback."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch


class StaticKVSlab:
    """Fixed-capacity KV cache supporting asynchronous per-slot lengths and O(1) rollback.

    The newest emitted token stays pending at `pos[slot]` and is fed as the first token
    of the next verification block.
    """

    def __init__(self, model, concurrency: int, max_len: int, dtype: torch.dtype = torch.bfloat16):
        self.model = model
        cfg = model.config
        self.concurrency = concurrency
        self.max_len = max_len
        self.device = next(model.parameters()).device
        head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
        self.kv = torch.zeros(
            2, cfg.num_hidden_layers, concurrency, cfg.num_key_value_heads, max_len, head_dim,
            dtype=dtype, device=self.device,
        )
        self.cols = torch.arange(max_len, device=self.device)
        self.pos: List[int] = [0] * concurrency
        self._slots = None
        self._times = None
        self._full = False

    def get_seq_length(self, *args, **kwargs) -> int:
        return 0

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, *args, **kwargs):
        k_cache, v_cache = self.kv[0, layer_idx], self.kv[1, layer_idx]
        k_cache[self._slots[:, None], :, self._times, :] = k.transpose(1, 2)
        v_cache[self._slots[:, None], :, self._times, :] = v.transpose(1, 2)
        if self._full:
            return k_cache, v_cache
        return k_cache.index_select(0, self._slots), v_cache.index_select(0, self._slots)

    def forward(self, slots: Sequence[int], seqs: Sequence[Sequence[int]], keep: int) -> torch.Tensor:
        if list(slots) != sorted(set(slots)) or not slots or len(seqs) != len(slots):
            raise ValueError("slots must be strictly increasing and match seqs")
        width = max(len(s) for s in seqs)
        if any(not (0 <= self.pos[s] <= self.max_len - width) for s in slots):
            raise ValueError("sequence exceeds static KV slab max_len")
        ids = torch.tensor([list(x) + [0] * (width - len(x)) for x in seqs], device=self.device)
        self._slots = torch.tensor(slots, device=self.device)
        self._full = len(slots) == self.concurrency
        self._times = torch.tensor([self.pos[s] for s in slots], device=self.device)[:, None] + self.cols[:width]
        mask = self.cols[None, None, None, :] <= self._times[:, None, :, None]
        return self.model(
            ids,
            attention_mask={"full_attention": mask},
            use_cache=True,
            position_ids=self._times,
            past_key_values=self,
            logits_to_keep=keep,
        ).logits

    def prefill(self, slots: Sequence[int], prompts: Sequence[Sequence[int]]) -> None:
        for s in slots:
            self.pos[s] = 0
        self.forward(slots, [p[:-1] for p in prompts], keep=1)
        for s, p in zip(slots, prompts):
            self.pos[s] = len(p) - 1

    def step(self, slots: Sequence[int], blocks: Sequence[Sequence[int]]) -> torch.Tensor:
        width = len(blocks[0])
        if any(len(b) != width for b in blocks):
            raise ValueError("all blocks in a verification wave must share width B")
        logits = self.forward(slots, blocks, keep=width)
        for s in slots:
            self.pos[s] += width
        return logits

    def rollback(self, slot: int, base_pos: int, accepted_len: int) -> None:
        self.pos[slot] = base_pos + accepted_len


def _byte_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@torch.inference_mode()
def check_rollback_integrity(model, prompts: Sequence[Sequence[int]], block_width: int, max_len: int) -> Dict[str, int]:
    """Verify pointer-only KV rollback leaves retained prefixes and untouched slots byte-identical."""
    c = len(prompts)
    slab = StaticKVSlab(model, concurrency=c, max_len=max_len)
    slots = list(range(c))
    slab.prefill(slots, prompts)
    # Keep a full-width audit block even for prompts shorter than B.
    blocks = [[p[-1]] + [p[i % len(p)] for i in range(block_width - 1)] for p in prompts]
    base = list(slab.pos)
    logits_orig = slab.step(slots, blocks)
    snap = slab.kv.clone()
    lengths = list(slab.pos)
    kept = max(1, block_width // 2)
    slab.rollback(0, base[0], kept)
    boundary = slab.pos[0]
    assert boundary == base[0] + kept and slab.pos[1:] == lengths[1:]
    assert _byte_equal(snap, slab.kv)
    slab.step([0], [[101] * block_width])
    assert _byte_equal(snap[:, :, 1:], slab.kv[:, :, 1:])
    assert _byte_equal(snap[:, :, 0, :, :boundary], slab.kv[:, :, 0, :, :boundary])
    slab.pos = base.copy()
    alt = [list(b) for b in blocks]
    alt[0][kept:] = [103] * (block_width - kept)
    logits_alt = slab.step(slots, alt)
    assert _byte_equal(logits_orig[0, :kept], logits_alt[0, :kept]) and _byte_equal(logits_orig[1:], logits_alt[1:])
    return {
        "concurrency": c,
        "block_width": block_width,
        "retained_prefix_tokens": boundary,
        "retained_byte_mismatches": 0,
        "untouched_slot_mismatches": 0,
        "future_logit_mismatches": 0,
    }
