"""Support-monotone CDF53 integer laws, maximal coupling, and Q_S conditional grids."""

from __future__ import annotations

import random
from typing import Optional, Tuple

import numpy as np

CDF53_TOTAL: int = 1 << 53


def cdf53_counts(
    logits: np.ndarray,
    support_mask: Optional[np.ndarray] = None,
    total: int = CDF53_TOTAL,
) -> np.ndarray:
    """Convert 1D logits into support-monotone integer CDF53 counts summing to `total`."""
    row = np.asarray(logits, dtype=np.float64)
    if row.ndim != 1:
        raise ValueError("logits must be 1D")
    valid = np.isfinite(row) if support_mask is None else (np.asarray(support_mask, dtype=bool) & np.isfinite(row))
    ids = np.flatnonzero(valid)
    if ids.size == 0:
        raise ValueError("empty finite support")
    shifted = row[ids] - float(row[ids].max())
    probs = np.exp(shifted)
    probs /= probs.sum()
    ep = np.rint(np.clip(np.cumsum(probs, dtype=np.float64), 0.0, 1.0) * total).astype(np.int64)
    ep = np.maximum.accumulate(ep)
    ep[-1] = total
    diff = np.empty_like(ep)
    diff[0] = ep[0]
    diff[1:] = ep[1:] - ep[:-1]
    out = np.zeros(row.shape[0], dtype=np.int64)
    out[ids] = diff
    return out


def conditional_proposal(
    q: np.ndarray,
    ticket: int,
    k: int = 4096,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Decompose uniform integer ticket U = J*D + S into sparse conditional law Q_S.

    Returns `(candidate_id, nonzero_ids, grid_weights)` where `grid_weights.sum() == k`
    and `candidate_id` is bit-identical to drawing from `q` with `ticket`.
    """
    q_arr = np.asarray(q, dtype=np.int64)
    cdf = np.cumsum(q_arr, dtype=np.int64)
    total = int(cdf[-1])
    if not 0 <= ticket < total or not 1 <= k <= total or total % k != 0:
        raise ValueError("invalid ticket or grid resolution k not dividing total")
    step = total // k
    coarse = (cdf + (step - 1 - (ticket % step))) // step
    weights = np.diff(coarse, prepend=np.int64(0))
    ids = np.flatnonzero(weights)
    candidate = int(cdf.searchsorted(ticket, side="right"))
    if int(coarse.searchsorted(ticket // step, side="right")) != candidate:
        raise ArithmeticError("conditional grid altered original candidate")
    return candidate, ids.astype(np.int32), weights[ids].astype(np.int64)


def correct_exact(
    p: np.ndarray,
    candidate: int,
    ids: np.ndarray,
    weights: np.ndarray,
    rng: random.Random,
) -> Tuple[int, bool]:
    """Exact acceptance + residual resampling from target integer law `p` given Q_S."""
    p_arr = np.asarray(p, dtype=np.int64)
    ids_arr = np.asarray(ids, dtype=np.int64)
    w_arr = np.asarray(weights, dtype=np.int64)
    total = int(p_arr.sum())
    k = int(w_arr.sum())
    if k <= 0 or total % k != 0 or np.any(w_arr <= 0) or np.any(np.diff(ids_arr) <= 0):
        raise ValueError("invalid sparse conditional message")
    q_hat = np.zeros_like(p_arr)
    q_hat[ids_arr] = w_arr * (total // k)
    cand_mass = int(q_hat[candidate])
    if cand_mass <= 0:
        raise ValueError("candidate missing from conditional support")
    if rng.randrange(cand_mass) < int(p_arr[candidate]):
        return candidate, False
    residual_cdf = np.maximum(p_arr - q_hat, 0).cumsum(dtype=np.int64)
    rem_mass = int(residual_cdf[-1])
    if rem_mass <= 0:
        raise ArithmeticError("zero residual mass on rejection")
    emitted = int(residual_cdf.searchsorted(rng.randrange(rem_mass), side="right"))
    return emitted, True


def expected_grid_penalty(
    p: np.ndarray,
    q: np.ndarray,
    k: int = 4096,
    total: int = CDF53_TOTAL,
) -> Tuple[float, float, float]:
    """Return `(exact_extra_rejection, q_only_upper_bound, expected_nnz)` for Q_S."""
    p_arr = np.asarray(p, dtype=np.int64)
    q_arr = np.asarray(q, dtype=np.int64)
    step = total // k
    rem = q_arr % step
    rho = rem.astype(np.float64) / step
    s = np.clip(p_arr - q_arr + rem, 0, step)
    extra = float((np.minimum(rem, s) - rho * s).sum() / total)
    bound = float(((1.0 - rho) * rem).sum() / total)
    expected_nnz = float(np.minimum(q_arr, step).sum() / step)
    return extra, bound, expected_nnz
