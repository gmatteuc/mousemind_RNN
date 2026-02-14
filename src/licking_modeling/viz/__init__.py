"""
viz subpackage
--------------
Visualization utilities using the Q-model style.
"""

from .style import apply_style, COLORS, get_figure_size
from .plots import (
    plot_session_curves,
    plot_calibration,
    plot_training_curves,
    plot_weight_dynamics,
    plot_split_map,
    plot_predictability_analysis,
)

__all__ = [
    "apply_style",
    "COLORS",
    "get_figure_size",
    "plot_session_curves",
    "plot_calibration",
    "plot_training_curves",
    "plot_weight_dynamics",
    "plot_split_map",
    "plot_predictability_analysis",
]
