"""
style.py
--------
Visualization style configuration matching the Q-model visualizations.

This module provides the exact color palette and matplotlib rcParams
used in visualize_sampled_data_q_model.py for consistency across all plots.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
from typing import Dict, Tuple, Optional


# color palette extracted from q_model_utils.py
COLORS = {
    # primary behavior colors
    "go": "green",
    "hit": "green",
    "nogo": "red",
    "fa": "red",
    "spont": "black",
    "early": "black",

    # outcome colors
    "reward": "blue",
    "punishment": "black",
    "miss": "green",  # lighter/alpha
    "cr": "red",  # lighter/alpha

    # chunk state colors
    "chunk_disengaged": "black",
    "chunk_intermediate": "orange",
    "chunk_discrimination": "green",

    # weight colors
    "weight_observed": "black",
    "weight_fitted": "darkblue",
    "weight_trend": "black",
    "weight_detrended": "gray",

    # metric colors
    "performance": "gray",
    "performance_line": "blue",
    "avg_perf": "blue",
    "avg_disc_perf": "darkgreen",
    "frac_disc": "green",

    # session boundary
    "session_boundary": "gray",

    # q-value colors
    "q_go": "green",
    "q_nogo": "red",
    "q_spont": "gray",

    # thirst
    "thirst": "black",

    # prediction colors
    "predicted": "blue",
    "empirical": "black",

    # calibration
    "calibration_ideal": "gray",
    "calibration_actual": "blue",

    # training curves
    "train_loss": "blue",
    "val_loss": "orange",
}

# alpha values for different elements
ALPHAS = {
    "chunk_fill": 0.1,
    "ground_truth": 0.4,
    "session_boundary": 0.5,
    "miss_cr": 0.5,
    "performance": 0.5,
    "trend_line": 0.6,
    "grid": 0.3,
}

# line widths
LINEWIDTHS = {
    "primary": 2.0,
    "secondary": 1.5,
    "thin": 1.0,
    "boundary": 1.0,
}

# marker sizes
MARKER_SIZES = {
    "lick": 20,
    "no_lick": 10,
    "weight": 40,
    "weight_fitted": 50,
}

# figure sizes
FIGURE_SIZES = {
    "session_overview": (16, 20),
    "single_session": (12, 8),
    "training_curves": (10, 6),
    "calibration": (8, 8),
    "weight_dynamics": (12, 4),
    "split_map": (12, 6),
    "qc_multi": (16, 12),
}


def get_figure_size(plot_type: str) -> Tuple[int, int]:
    """
    Get figure size for a specific plot type.

    Args:
        plot_type: Type of plot

    Returns:
        Tuple of (width, height) in inches
    """
    return FIGURE_SIZES.get(plot_type, (10, 6))


def apply_style(
    style_name: str = "default",
    font_size: int = 10,
    dpi: int = 100,
) -> None:
    """
    Apply consistent matplotlib style.

    Args:
        style_name: Name of style preset
        font_size: Base font size
        dpi: Figure DPI
    """
    # reset to defaults first
    plt.rcdefaults()

    # apply our custom style
    plt.rcParams.update({
        # figure
        "figure.dpi": dpi,
        "figure.facecolor": "white",
        "figure.edgecolor": "white",

        # axes
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "axes.titlesize": font_size + 2,
        "axes.labelsize": font_size,

        # grid
        "grid.alpha": ALPHAS["grid"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,

        # lines
        "lines.linewidth": LINEWIDTHS["primary"],

        # legend
        "legend.fontsize": font_size - 1,
        "legend.framealpha": 0.8,

        # ticks
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,

        # font
        "font.size": font_size,
        "font.family": "sans-serif",

        # savefig
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    })


def get_outcome_color(outcome: str, alpha: float = 1.0) -> Tuple[str, float]:
    """
    Get color and alpha for an outcome type.

    Args:
        outcome: Outcome type (hit, miss, fa, cr, spont)
        alpha: Optional alpha override

    Returns:
        Tuple of (color, alpha)
    """
    color = COLORS.get(outcome, "gray")
    if outcome in ["miss", "cr"]:
        alpha = ALPHAS["miss_cr"]
    return color, alpha


def get_chunk_color(chunk_state: int) -> Tuple[str, float]:
    """
    Get color and alpha for a chunk state.

    Args:
        chunk_state: Chunk state (0=disengaged, 1=intermediate, 2=intermediate, 3=discrimination)

    Returns:
        Tuple of (color, alpha)
    """
    if chunk_state == 0:
        return "white", 0.0  # no fill for disengaged
    elif chunk_state == 1:
        return COLORS["chunk_disengaged"], ALPHAS["chunk_fill"]
    elif chunk_state == 2:
        return COLORS["chunk_intermediate"], ALPHAS["chunk_fill"]
    elif chunk_state == 3:
        return COLORS["chunk_discrimination"], ALPHAS["chunk_fill"]
    else:
        return "white", 0.0


def create_colorbar_norm(vmin: float = 0.0, vmax: float = 1.0):
    """
    Create a normalization object for colorbars.

    Args:
        vmin: Minimum value
        vmax: Maximum value

    Returns:
        Normalize object
    """
    return mpl.colors.Normalize(vmin=vmin, vmax=vmax)


def format_axis_for_trials(ax: plt.Axes, max_trials: int) -> None:
    """
    Format an axis for trial-based plots.

    Args:
        ax: Matplotlib axes object
        max_trials: Maximum number of trials
    """
    ax.set_xlim(0, max_trials)
    ax.grid(True, alpha=ALPHAS["grid"])


def format_axis_for_probability(ax: plt.Axes, ylabel: str = "Probability") -> None:
    """
    Format an axis for probability plots.

    Args:
        ax: Matplotlib axes object
        ylabel: Y-axis label
    """
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=ALPHAS["grid"])


def add_session_boundaries(
    ax: plt.Axes,
    boundaries: list,
    color: Optional[str] = None,
    linestyle: str = ":",
) -> None:
    """
    Add vertical lines at session boundaries.

    Args:
        ax: Matplotlib axes object
        boundaries: List of boundary positions
        color: Line color (default: session_boundary color)
        linestyle: Line style
    """
    color = color or COLORS["session_boundary"]
    for b in boundaries[:-1]:  # skip last boundary (end of data)
        ax.axvline(b, color=color, linestyle=linestyle, alpha=ALPHAS["session_boundary"])
