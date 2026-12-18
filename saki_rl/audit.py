"""Total variation and top-1 flip audit utilities for integer CDF53 laws."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .coupling import CDF53_TOTAL, cdf53_counts


def tokenizer_counts(logits: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Project an HF output head onto the tokenizer's ID space before counting."""
    row = np.asarray(logits)
    if row.ndim != 1 or support.ndim != 1 or row.size < support.size:
        raise ValueError("model logits must cover the tokenizer's ID space")
    # Qwen output heads may include extra padding beyond the highest token ID.
    return cdf53_counts(row[:support.size], support_mask=support)


def tv_summary(counts_a: np.ndarray, counts_b: np.ndarray, total: int = CDF53_TOTAL) -> Dict[str, float]:
    """Compute mean/median/p95/max TV and top-1 flip count between `[N, V]` integer count arrays."""
    a = np.asarray(counts_a, dtype=np.int64)
    b = np.asarray(counts_b, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("counts_a and counts_b must be 2D arrays of matching shape")
    tvs = np.abs(a - b).sum(axis=1) / (2.0 * total)
    flips = int((a.argmax(axis=1) != b.argmax(axis=1)).sum())
    return {
        "rows": int(tvs.size),
        "mean_tv": float(tvs.mean()),
        "median_tv": float(np.median(tvs)),
        "p95_tv": float(np.percentile(tvs, 95)),
        "max_tv": float(tvs.max()),
        "top1_flips": flips,
    }
