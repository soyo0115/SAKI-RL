"""SAKI-RL: Sampling-time alignment and sparse conditional verification (Q_S)."""

from .coupling import (
    CDF53_TOTAL,
    cdf53_counts,
    conditional_proposal,
    correct_exact,
    expected_grid_penalty,
)
from .cost_law import (
    block_waste,
    equal_gpu_delta,
    optimal_width,
    variance_floor_ratio,
)
from .deferred import active_group_mask, select_active_rows

__all__ = [
    "CDF53_TOTAL",
    "cdf53_counts",
    "conditional_proposal",
    "correct_exact",
    "expected_grid_penalty",
    "block_waste",
    "optimal_width",
    "equal_gpu_delta",
    "variance_floor_ratio",
    "active_group_mask",
    "select_active_rows",
]
