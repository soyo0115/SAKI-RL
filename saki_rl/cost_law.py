"""Predictive block-width cost law and variance floor."""

from __future__ import annotations

from typing import Mapping, Tuple


def block_waste(delta: float, block_width: int) -> float:
    """Expected extra proposals per committed token w(delta, B) = B / sum_{j=0}^{B-1}(1-delta)^j - 1."""
    if not (0.0 <= delta < 1.0) or block_width < 1:
        raise ValueError("require 0 <= delta < 1 and block_width >= 1")
    expected_commits = sum((1.0 - delta) ** j for j in range(block_width))
    return (block_width / expected_commits) - 1.0


def saki_ms_per_token(delta: float, block_width: int, g_q: float, v_chunk: float, protocol_ms: float = 0.0) -> float:
    """Zero-free-parameter per-committed-token cost prediction in ms/tok (Eq. 7).

    ``g_q`` and ``v_chunk`` are per-proposed-position proposal and verification
    latencies (so ``v_chunk = v_B / B`` for a width-``B`` block).
    """
    w = block_waste(delta, block_width)
    return (1.0 + w) * (g_q + v_chunk) + protocol_ms


def optimal_width(
    delta: float,
    g_q: float,
    verify_ms: Mapping[int, float],
    protocol_ms: float = 0.0,
) -> Tuple[int, float]:
    """Return `(best_B, waste_at_best_B)` minimizing predicted ms/committed-token."""
    if not verify_ms:
        raise ValueError("verify_ms mapping cannot be empty")
    best_b = min(
        verify_ms.keys(),
        key=lambda b: saki_ms_per_token(delta, b, g_q, verify_ms[b], protocol_ms=protocol_ms),
    )
    return best_b, block_waste(delta, best_b)


def equal_gpu_delta(
    delta: float,
    block_width: int,
    g_q: float,
    v_chunk: float,
    g_bf16: float,
    v_prefill: float,
    protocol_ms: float = 0.0,
) -> float:
    """Relative equal-GPU rollout+verify delta vs standard `vLLM BF16 + standalone old_logprob`."""
    base = g_bf16 + v_prefill
    if base <= 0.0:
        raise ValueError("baseline cost must be positive")
    saki = saki_ms_per_token(delta, block_width, g_q, v_chunk, protocol_ms=protocol_ms)
    return (saki / base) - 1.0


def variance_floor_ratio(active_prob: float, relative_bias: float = 0.0) -> float:
    """Theorem 1 variance lower bound coefficient `(1/a_Q - 1) * (1 - beta)^2`."""
    if not (0.0 < active_prob <= 1.0):
        raise ValueError("active_prob must lie in (0, 1]")
    if relative_bias < 0.0:
        raise ValueError("relative_bias must be nonnegative")
    margin = 1.0 - relative_bias
    return ((1.0 / active_prob) - 1.0) * (margin * margin)
