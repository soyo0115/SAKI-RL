"""Deferred target P scoring for zero-advantage GRPO groups."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np


def active_group_mask(
    rewards: np.ndarray,
    group_ids: np.ndarray,
    atol: float = 0.0,
) -> np.ndarray:
    """Return boolean mask over responses belonging to mixed-reward groups.

    In group-centered RL (GRPO / RLOO), any group whose rewards are identical produces
    zero advantages; as long as the original normalization denominator is preserved,
    target log-prob scoring can be skipped on those responses.
    """
    r = np.asarray(rewards, dtype=np.float64)
    g = np.asarray(group_ids)
    if r.shape != g.shape or r.ndim != 1:
        raise ValueError("rewards and group_ids must be 1D arrays of equal length")
    mask = np.zeros(r.shape[0], dtype=bool)
    for gid in np.unique(g):
        idx = np.flatnonzero(g == gid)
        span = float(r[idx].max() - r[idx].min())
        if span > atol:
            mask[idx] = True
    return mask


def select_active_rows(
    rewards: np.ndarray,
    group_ids: np.ndarray,
    response_lengths: Iterable[int],
    atol: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Select responses requiring target P scoring and report elided token fraction."""
    mask = active_group_mask(rewards, group_ids, atol=atol)
    lens = np.asarray(list(response_lengths), dtype=np.int64)
    if lens.shape != mask.shape:
        raise ValueError("response_lengths must match rewards length")
    total_tokens = int(lens.sum())
    active_tokens = int(lens[mask].sum())
    elided = total_tokens - active_tokens
    stats = {
        "total_responses": int(mask.size),
        "active_responses": int(mask.sum()),
        "total_tokens": total_tokens,
        "elided_tokens": elided,
        "elided_fraction": (elided / total_tokens) if total_tokens > 0 else 0.0,
    }
    return mask, stats
