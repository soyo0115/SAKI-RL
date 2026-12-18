"""One-round binary wire codec and torch sparse residual sampling."""

from __future__ import annotations

import struct
from typing import List, Tuple

import numpy as np

from .coupling import CDF53_TOTAL

HEADER = struct.Struct("<IIQ")  # candidate (u32), nnz (u32), effective Q_S(x) mass (u64)


def _wire_step(k: int, total: int) -> int:
    if total <= 0 or not 1 <= k <= 65535 or total % k:
        raise ValueError("k must divide total and fit in a uint16 grid weight")
    return total // k


def encode_1rtt_bytes(
    candidate: int,
    ids: np.ndarray,
    weights: np.ndarray,
    k: int = 4096,
    total: int = CDF53_TOTAL,
) -> bytes:
    """Serialize one Q_S proposal into 16 B header + 6 B/entry (int32 IDs + uint16 weights)."""
    step = _wire_step(k, total)
    ids_i32 = np.asarray(ids, dtype="<i4")
    raw = np.asarray(weights)
    if (raw.shape != ids_i32.shape or raw.ndim != 1 or raw.dtype.kind not in "iu"
            or np.any(raw <= 0) or np.any(raw > k) or raw.sum() != k):
        raise ValueError("grid weights must be positive integers summing to k")
    w_u16 = raw.astype("<u2")
    pos = np.flatnonzero(ids_i32 == candidate)
    if pos.size != 1:
        raise ValueError("candidate must appear exactly once in ids")
    cand_mass = int(w_u16[pos[0]]) * step
    return HEADER.pack(int(candidate), int(ids_i32.size), cand_mass) + ids_i32.tobytes() + w_u16.tobytes()


def decode_1rtt_bytes(buf: bytes, k: int = 4096, total: int = CDF53_TOTAL) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """Decode one 1-RTT Q_S packet into `(candidate, cand_mass, ids, scaled_counts)`."""
    step = _wire_step(k, total)
    cand, nnz, cand_mass = HEADER.unpack_from(buf, 0)
    body = memoryview(buf)[HEADER.size:]
    if len(body) != 6 * nnz:
        raise ValueError("malformed Q_S body length")
    ids = np.frombuffer(body[: 4 * nnz], dtype="<i4").copy()
    weights = np.frombuffer(body[4 * nnz:], dtype="<u2").astype(np.int64) * step
    return int(cand), int(cand_mass), ids, weights


def torch_cdf53_counts(logits, allowed_ids, total: int = CDF53_TOTAL):
    """Vectorized torch FP64 support-monotone CDF53 counts `[B, V]`."""
    import torch

    x = logits.index_select(-1, allowed_ids).double()
    ep = torch.round(torch.cumsum(torch.softmax(x, dim=-1), dim=-1).clamp(0.0, 1.0) * total).long()
    ep = torch.cummax(ep, dim=-1).values
    ep[:, -1] = total
    diff = torch.empty_like(ep)
    diff[:, 0] = ep[:, 0]
    diff[:, 1:] = ep[:, 1:] - ep[:, :-1]
    return torch.zeros_like(logits, dtype=torch.long).index_copy_(1, allowed_ids, diff)


def torch_grid_encode(q_counts, tickets, k: int = 4096, total: int = CDF53_TOTAL):
    """Vectorized GPU/CPU Q_S grid encoder for `[N, V]` integer counts and tickets."""
    import torch

    step = _wire_step(k, total)
    shift = step.bit_length() - 1
    if (1 << shift) != step:
        raise ValueError("total // k must be a power of two")
    coarse = torch.bitwise_right_shift(q_counts.cumsum(1) + (step - 1 - (tickets % step))[:, None], shift)
    weights = torch.empty_like(coarse)
    weights[:, 0] = coarse[:, 0]
    weights[:, 1:] = coarse[:, 1:] - coarse[:, :-1]
    row_idx, col_idx = torch.nonzero(weights, as_tuple=True)
    return row_idx, col_idx.to(torch.int32), weights[row_idx, col_idx].to(torch.int32)


def pack_grid_packets(q_counts, tickets, candidates, k: int = 4096, total: int = CDF53_TOTAL):
    """Pack batch of N proposals into contiguous byte tensor `[16*N header | i32 IDs | u16 weights]`."""
    import torch

    dev = q_counts.device
    n = q_counts.size(0)
    step = _wire_step(k, total)
    r, ids, w = torch_grid_encode(q_counts, tickets, k=k, total=total)
    sizes = torch.zeros(n, device=dev, dtype=torch.long)
    sizes.scatter_add_(0, r, torch.ones_like(r))
    masses = torch.zeros(n, device=dev, dtype=torch.long)
    masses.scatter_add_(0, r, w.long() * (ids == candidates[r]))
    masses *= step
    hdr_lo = torch.stack((candidates.int(), sizes.int()), dim=1).contiguous().view(torch.long).flatten()
    pair = torch.stack((hdr_lo, masses), dim=1).contiguous()
    return torch.cat((pair.view(torch.uint8).flatten(), ids.view(torch.uint8), w.to(torch.uint16).view(torch.uint8)))


def unpack_grid_packets(buf, n: int):
    """Unpack byte tensor from `pack_grid_packets` back into `(candidates, sizes, masses, (r, ids, w))`."""
    import torch

    dev = buf.device
    hdr = buf[: 16 * n].view(torch.long).view(n, 2)
    candidates = hdr[:, 0] & 0xFFFFFFFF
    sizes = hdr[:, 0] >> 32
    masses = hdr[:, 1]
    nnz_tot = (buf.numel() - 16 * n) // 6
    ids = buf[16 * n : 16 * n + 4 * nnz_tot].view(torch.int32)
    # Widen before arithmetic and indexing, including a one-token row at k=32768.
    w = buf[16 * n + 4 * nnz_tot :].view(torch.uint16).to(torch.int32)
    r = torch.repeat_interleave(torch.arange(n, device=dev), sizes, output_size=nnz_tot)
    return candidates, sizes, masses, (r, ids, w)


def torch_sparse_residual(p_counts, enc, rejected_indices: List[int], rng, k: int = 4096, total: int = CDF53_TOTAL):
    """Sample exact residual replacements on GPU/CPU only for rejected positions."""
    import torch

    step = _wire_step(k, total)
    dev = p_counts.device
    r, ids, w = enc
    picks = torch.tensor(rejected_indices, device=dev, dtype=torch.long)
    remap = torch.full((p_counts.size(0),), -1, device=dev, dtype=torch.long)
    remap[picks] = torch.arange(len(rejected_indices), device=dev)
    remapped_r = remap[r]
    keep = remapped_r >= 0
    rem = p_counts.index_select(0, picks).clone()
    rem[remapped_r[keep], ids[keep].long()] = (
        rem[remapped_r[keep], ids[keep].long()] - w[keep].long() * step
    ).clamp_min(0)
    cdf = rem.cumsum(dim=1)
    masses = cdf[:, -1].tolist()
    tickets = [rng.randrange(m) for m in masses]
    t_tensor = torch.tensor(tickets, device=dev, dtype=torch.long)[:, None].contiguous()
    emitted = torch.searchsorted(cdf, t_tensor, right=True).flatten().tolist()
    return picks, masses, tickets, emitted
