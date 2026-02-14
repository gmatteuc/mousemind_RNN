"""
evaluation subpackage
---------------------
Evaluation metrics and analysis functions.
"""

from .metrics import (
    compute_gated_nll,
    compute_brier_score,
    compute_calibration,
    compute_curve_metrics,
)
from .predictability import evaluate_prefix_predictability

__all__ = [
    "compute_gated_nll",
    "compute_brier_score",
    "compute_calibration",
    "compute_curve_metrics",
    "evaluate_prefix_predictability",
]
