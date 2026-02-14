"""
plots.py
--------
Visualization functions for licking behavior analysis.

All plots use the Q-model style defined in style.py.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from .style import (
    COLORS, ALPHAS, LINEWIDTHS, MARKER_SIZES,
    apply_style, get_figure_size,
    format_axis_for_trials, format_axis_for_probability,
    add_session_boundaries,
)


def plot_session_curves(
    sessions_data: List[Dict],
    mouse_name: str = "Unknown",
    save_path: Optional[Path] = None,
    show_plot: bool = True,
    ground_truth_rates: Optional[List[Dict]] = None,
    predicted_rates: Optional[List[Dict]] = None,
    title_suffix: str = "",
) -> plt.Figure:
    """
    Plot smoothed behavioral curves across sessions.

    Args:
        sessions_data: List of session dictionaries with trial data
        mouse_name: Mouse identifier for title
        save_path: Path to save the figure
        show_plot: Whether to display the plot
        ground_truth_rates: Optional empirical rates for comparison
        predicted_rates: Optional model predictions for comparison
        title_suffix: Additional text for title

    Returns:
        Matplotlib figure object
    """
    apply_style()

    fig, axes = plt.subplots(3, 1, figsize=get_figure_size("session_overview")[:2] + (12,),
                             sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
    plt.subplots_adjust(hspace=0.3)

    # collect data across sessions
    all_steps = []
    session_boundaries = []
    current_step = 0

    for sess_idx, session in enumerate(sessions_data):
        n_trials = len(session.get("p_spont", session.get("spont", [])))
        steps = np.arange(current_step, current_step + n_trials)
        all_steps.extend(steps)
        current_step += n_trials
        session_boundaries.append(current_step)

    total_trials = current_step

    # subplot 1: probability curves
    ax = axes[0]
    current_step = 0

    for sess_idx, session in enumerate(sessions_data):
        p_go = session.get("p_go", np.zeros(0))
        p_nogo = session.get("p_nogo", np.zeros(0))
        p_spont = session.get("p_spont", np.zeros(0))

        if len(p_go) == 0:
            continue

        n_trials = len(p_go)
        steps = np.arange(current_step, current_step + n_trials)

        # plot model curves
        ax.plot(steps, p_go, color=COLORS["go"], linewidth=LINEWIDTHS["primary"],
                label="P(Go)" if sess_idx == 0 else "")
        ax.plot(steps, p_nogo, color=COLORS["nogo"], linewidth=LINEWIDTHS["primary"],
                label="P(NoGo)" if sess_idx == 0 else "")
        ax.plot(steps, p_spont, color=COLORS["spont"], linewidth=LINEWIDTHS["primary"],
                label="P(Spont)" if sess_idx == 0 else "")

        # plot ground truth if available
        if ground_truth_rates and sess_idx < len(ground_truth_rates):
            gt = ground_truth_rates[sess_idx]
            gt_go = gt.get("p_go", np.zeros(0))
            gt_nogo = gt.get("p_nogo", np.zeros(0))
            gt_spont = gt.get("p_spont", np.zeros(0))

            if len(gt_go) == len(p_go):
                ax.plot(steps, gt_go, color=COLORS["go"], linewidth=LINEWIDTHS["secondary"],
                        linestyle="--", alpha=ALPHAS["ground_truth"])
                ax.plot(steps, gt_nogo, color=COLORS["nogo"], linewidth=LINEWIDTHS["secondary"],
                        linestyle="--", alpha=ALPHAS["ground_truth"])
                ax.plot(steps, gt_spont, color=COLORS["spont"], linewidth=LINEWIDTHS["secondary"],
                        linestyle="--", alpha=ALPHAS["ground_truth"])

        current_step += n_trials

    format_axis_for_probability(ax, "Probability")
    format_axis_for_trials(ax, total_trials)
    add_session_boundaries(ax, session_boundaries)
    ax.set_title(f"{mouse_name} - Behavioral Rates {title_suffix}")
    ax.legend(loc="upper right")

    # subplot 2: trial outcomes
    ax = axes[1]
    current_step = 0

    for sess_idx, session in enumerate(sessions_data):
        outcomes = session.get("outcomes", {})
        hit_trials = outcomes.get("hit_trials", [])
        fa_trials = outcomes.get("fa_trials", [])
        spont_trials = outcomes.get("spont_trials", [])
        miss_trials = outcomes.get("miss_trials", [])
        cr_trials = outcomes.get("cr_trials", [])

        n_trials = session.get("num_trials", 0)
        if n_trials == 0:
            continue

        # convert to global indices
        hit_global = [t + current_step for t in hit_trials]
        fa_global = [t + current_step for t in fa_trials]
        spont_global = [t + current_step for t in spont_trials]
        miss_global = [t + current_step for t in miss_trials]
        cr_global = [t + current_step for t in cr_trials]

        # plot licks (top band)
        if hit_global:
            ax.scatter(hit_global, np.full(len(hit_global), 1.1),
                       color=COLORS["hit"], s=MARKER_SIZES["lick"], marker="|")
        if fa_global:
            ax.scatter(fa_global, np.full(len(fa_global), 0.9),
                       color=COLORS["fa"], s=MARKER_SIZES["lick"], marker="|")
        if spont_global:
            ax.scatter(spont_global, np.full(len(spont_global), 1.0),
                       color=COLORS["spont"], s=MARKER_SIZES["lick"], marker="x")

        # plot no-licks (bottom band)
        if miss_global:
            ax.scatter(miss_global, np.full(len(miss_global), 0.1),
                       color=COLORS["miss"], s=MARKER_SIZES["no_lick"], marker=".",
                       alpha=ALPHAS["miss_cr"])
        if cr_global:
            ax.scatter(cr_global, np.full(len(cr_global), -0.1),
                       color=COLORS["cr"], s=MARKER_SIZES["no_lick"], marker=".",
                       alpha=ALPHAS["miss_cr"])

        current_step += n_trials

    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No Lick", "Lick"])
    ax.set_ylabel("Response")
    ax.set_title("Trial Outcomes")
    add_session_boundaries(ax, session_boundaries)
    format_axis_for_trials(ax, total_trials)

    # subplot 3: weights
    ax = axes[2]
    weights = []
    weight_positions = []
    current_step = 0

    for sess_idx, session in enumerate(sessions_data):
        weight = session.get("initial_weight")
        if weight is not None and not np.isnan(weight):
            weights.append(weight)
            weight_positions.append(current_step)

        n_trials = session.get("num_trials", 0)
        current_step += n_trials

    if weights:
        ax.plot(weight_positions, weights, color=COLORS["weight_observed"],
                linestyle="--", linewidth=LINEWIDTHS["secondary"])
        ax.scatter(weight_positions, weights, color=COLORS["weight_observed"],
                   s=MARKER_SIZES["weight"], marker="o")

    ax.set_ylabel("Weight (g)")
    ax.set_xlabel("Trial")
    ax.set_title("Session Initial Weights")
    add_session_boundaries(ax, session_boundaries)
    format_axis_for_trials(ax, total_trials)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig


def plot_calibration(
    predicted: np.ndarray,
    observed: np.ndarray,
    n_bins: int = 10,
    save_path: Optional[Path] = None,
    show_plot: bool = True,
    title: str = "Calibration Plot",
) -> plt.Figure:
    """
    Plot calibration curve (predicted vs observed probabilities).

    Args:
        predicted: Array of predicted probabilities
        observed: Array of observed outcomes (0 or 1)
        n_bins: Number of bins for calibration
        save_path: Path to save the figure
        show_plot: Whether to display the plot
        title: Plot title

    Returns:
        Matplotlib figure object
    """
    apply_style()

    fig, ax = plt.subplots(figsize=get_figure_size("calibration"))

    # compute calibration curve
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_counts = np.zeros(n_bins)
    bin_sums = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (predicted >= bin_edges[i]) & (predicted < bin_edges[i + 1])
        bin_counts[i] = np.sum(mask)
        if bin_counts[i] > 0:
            bin_sums[i] = np.sum(observed[mask])

    # compute mean observed rate per bin
    with np.errstate(divide="ignore", invalid="ignore"):
        bin_rates = np.where(bin_counts > 0, bin_sums / bin_counts, np.nan)

    # plot ideal calibration line
    ax.plot([0, 1], [0, 1], color=COLORS["calibration_ideal"],
            linestyle="--", linewidth=LINEWIDTHS["secondary"],
            label="Perfect calibration")

    # plot actual calibration
    valid = ~np.isnan(bin_rates)
    ax.plot(bin_centers[valid], bin_rates[valid],
            color=COLORS["calibration_actual"], linewidth=LINEWIDTHS["primary"],
            marker="o", label="Model calibration")

    # add confidence intervals based on bin counts
    for i in range(n_bins):
        if bin_counts[i] > 0:
            # wilson score interval
            p = bin_rates[i]
            n = bin_counts[i]
            z = 1.96  # 95% CI
            denom = 1 + z**2 / n
            center = (p + z**2 / (2*n)) / denom
            spread = z * np.sqrt((p * (1-p) + z**2 / (4*n)) / n) / denom
            ci_low = max(0, center - spread)
            ci_high = min(1, center + spread)

            ax.fill_between([bin_centers[i] - 0.02, bin_centers[i] + 0.02],
                            [ci_low, ci_low], [ci_high, ci_high],
                            alpha=0.2, color=COLORS["calibration_actual"])

    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=ALPHAS["grid"])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[Path] = None,
    show_plot: bool = True,
    title: str = "Training Curves",
) -> plt.Figure:
    """
    Plot training and validation loss curves.

    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        save_path: Path to save the figure
        show_plot: Whether to display the plot
        title: Plot title

    Returns:
        Matplotlib figure object
    """
    apply_style()

    fig, ax = plt.subplots(figsize=get_figure_size("training_curves"))

    epochs = np.arange(1, len(train_losses) + 1)

    ax.plot(epochs, train_losses, color=COLORS["train_loss"],
            linewidth=LINEWIDTHS["primary"], label="Train Loss")
    ax.plot(epochs, val_losses, color=COLORS["val_loss"],
            linewidth=LINEWIDTHS["primary"], label="Val Loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (NLL)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=ALPHAS["grid"])

    # add min val loss marker
    min_val_idx = np.argmin(val_losses)
    ax.scatter([epochs[min_val_idx]], [val_losses[min_val_idx]],
               color=COLORS["val_loss"], s=100, marker="*", zorder=10)
    ax.annotate(f"Min: {val_losses[min_val_idx]:.4f}",
                xy=(epochs[min_val_idx], val_losses[min_val_idx]),
                xytext=(5, 5), textcoords="offset points")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig


def plot_weight_dynamics(
    sessions_data: List[Dict],
    save_path: Optional[Path] = None,
    show_plot: bool = True,
    title: str = "Weight Dynamics",
) -> plt.Figure:
    """
    Plot weight dynamics across sessions.

    Args:
        sessions_data: List of session dictionaries with weight data
        save_path: Path to save the figure
        show_plot: Whether to display the plot
        title: Plot title

    Returns:
        Matplotlib figure object
    """
    apply_style()

    fig, axes = plt.subplots(2, 1, figsize=get_figure_size("weight_dynamics"),
                             sharex=True)
    plt.subplots_adjust(hspace=0.3)

    # collect weight data
    session_starts = []
    initial_weights = []
    cumulative_water_traces = []
    effective_weight_traces = []
    session_boundaries = []

    current_step = 0
    for sess_idx, session in enumerate(sessions_data):
        session_starts.append(current_step)
        initial_weights.append(session.get("initial_weight", np.nan))

        cum_water = session.get("cumulative_water", [])
        eff_weight = session.get("effective_weight", [])

        if len(cum_water) > 0:
            cumulative_water_traces.append((current_step, cum_water))
        if len(eff_weight) > 0:
            effective_weight_traces.append((current_step, eff_weight))

        n_trials = session.get("num_trials", len(cum_water))
        current_step += n_trials
        session_boundaries.append(current_step)

    total_trials = current_step

    # subplot 1: initial weights
    ax = axes[0]
    valid_weights = [(s, w) for s, w in zip(session_starts, initial_weights) if not np.isnan(w)]
    if valid_weights:
        starts, weights = zip(*valid_weights)
        ax.plot(starts, weights, color=COLORS["weight_observed"],
                linestyle="--", linewidth=LINEWIDTHS["secondary"])
        ax.scatter(starts, weights, color=COLORS["weight_observed"],
                   s=MARKER_SIZES["weight"], marker="o", label="Initial Weight")

    ax.set_ylabel("Weight (g)")
    ax.set_title("Initial Weights")
    add_session_boundaries(ax, session_boundaries)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=ALPHAS["grid"])

    # subplot 2: cumulative water and effective weight
    ax = axes[1]

    for start, trace in cumulative_water_traces:
        steps = np.arange(start, start + len(trace))
        ax.plot(steps, trace, color=COLORS["reward"],
                linewidth=LINEWIDTHS["secondary"], alpha=0.7)

    ax.set_ylabel("Cumulative Water (mL)")
    ax.set_xlabel("Trial")
    ax.set_title("Cumulative Water Consumption")
    add_session_boundaries(ax, session_boundaries)
    ax.grid(True, alpha=ALPHAS["grid"])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig


def plot_split_map(
    split_matrix: np.ndarray,
    mouse_ids: List[str],
    save_path: Optional[Path] = None,
    show_plot: bool = True,
    title: str = "Train/Val/Test Split Map",
) -> plt.Figure:
    """
    Plot a heatmap of train/val/test split assignments.

    Args:
        split_matrix: Matrix where rows are mice, columns are sessions
                     values: 0=train, 1=val, 2=test, -1=not in split
        mouse_ids: List of mouse identifiers
        save_path: Path to save the figure
        show_plot: Whether to display the plot
        title: Plot title

    Returns:
        Matplotlib figure object
    """
    apply_style()

    fig, ax = plt.subplots(figsize=get_figure_size("split_map"))

    # create colormap
    cmap = plt.cm.colors.ListedColormap(["white", "blue", "orange", "red"])
    bounds = [-1.5, -0.5, 0.5, 1.5, 2.5]
    norm = plt.cm.colors.BoundaryNorm(bounds, cmap.N)

    # plot heatmap
    im = ax.imshow(split_matrix, cmap=cmap, norm=norm, aspect="auto")

    # add colorbar
    cbar = plt.colorbar(im, ax=ax, ticks=[-1, 0, 1, 2])
    cbar.ax.set_yticklabels(["N/A", "Train", "Val", "Test"])

    # labels
    ax.set_yticks(range(len(mouse_ids)))
    ax.set_yticklabels(mouse_ids)
    ax.set_xlabel("Session Index")
    ax.set_ylabel("Mouse")
    ax.set_title(title)

    # add grid
    ax.set_xticks(np.arange(-0.5, split_matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, split_matrix.shape[0], 1), minor=True)
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig


def plot_predictability_analysis(
    prefix_lengths: List[int],
    metrics_by_prefix: Dict[int, Dict[str, float]],
    regime: str = "C",
    save_path: Optional[Path] = None,
    show_plot: bool = True,
    title: str = "Predictability vs Revealed Trials",
) -> plt.Figure:
    """
    Plot predictability metrics as a function of prefix length.

    Args:
        prefix_lengths: List of prefix lengths tested
        metrics_by_prefix: Dictionary mapping prefix length to metrics dict
        regime: Feature regime name
        save_path: Path to save the figure
        show_plot: Whether to display the plot
        title: Plot title

    Returns:
        Matplotlib figure object
    """
    apply_style()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    metric_names = ["nll", "brier_score", "rmse"]
    metric_labels = ["Negative Log-Likelihood", "Brier Score", "RMSE"]

    for ax, metric_name, metric_label in zip(axes, metric_names, metric_labels):
        values = [metrics_by_prefix[p].get(metric_name, np.nan) for p in prefix_lengths]

        ax.plot(prefix_lengths, values, color=COLORS["predicted"],
                linewidth=LINEWIDTHS["primary"], marker="o")
        ax.set_xlabel("Prefix Length (revealed trials)")
        ax.set_ylabel(metric_label)
        ax.set_title(f"{metric_label} - Regime {regime}")
        ax.grid(True, alpha=ALPHAS["grid"])

    plt.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig


def plot_generative_rollout(
    rollout_results: Dict[str, np.ndarray],
    session: Dict,
    n_show: int = 5,
    save_path: Optional[Path] = None,
    show_plot: bool = True,
    title: str = "Generative Rollout",
) -> plt.Figure:
    """
    Plot generative rollout results showing sampled trajectories.

    Args:
        rollout_results: Output from generative_rollout containing:
            - p_spont, p_go, p_nogo: (n_rollouts, T) predicted probabilities
            - sampled_spont, sampled_response: (n_rollouts, T) sampled outcomes
        session: Original session dict with empirical data
        n_show: Number of individual rollout trajectories to display
        save_path: Path to save the figure
        show_plot: Whether to display the plot
        title: Plot title

    Returns:
        Matplotlib figure object
    """
    apply_style()

    n_rollouts, T = rollout_results["p_spont"].shape
    trials = np.arange(T)

    # Fixed aspect ratio: 10x9 for better proportions
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    plt.subplots_adjust(hspace=0.25)

    # Helper function to smooth binary outcomes
    def smooth(x, window=20):
        kernel = np.ones(window) / window
        return np.convolve(x, kernel, mode="same")

    # Colors for individual rollouts (lighter versions)
    rollout_alpha = 0.3
    mean_linewidth = 2.5
    rollout_linewidth = 1.0

    # === Subplot 1: P(spont) ===
    ax = axes[0]

    # Plot individual rollout predictions (they may vary for regime B/C)
    for i in range(min(n_show, n_rollouts)):
        ax.plot(trials, rollout_results["p_spont"][i], color=COLORS["spont"],
                alpha=rollout_alpha, linewidth=rollout_linewidth)

    # Plot mean prediction
    mean_p_spont = np.mean(rollout_results["p_spont"], axis=0)
    ax.plot(trials, mean_p_spont, color=COLORS["spont"], linewidth=mean_linewidth,
            label="Mean P(spont)")

    # Plot smoothed sampled outcomes for a few rollouts
    for i in range(min(3, n_rollouts)):
        smoothed = smooth(rollout_results["sampled_spont"][i].astype(float))
        ax.plot(trials, smoothed, color="gray", alpha=0.4, linewidth=1,
                linestyle=":")

    # Plot empirical from real data if available
    if "empirical_p_spont" in session:
        ax.plot(trials, session["empirical_p_spont"], color=COLORS["spont"],
                linestyle="--", linewidth=1.5, alpha=0.7, label="Empirical (real)")

    ax.set_ylabel("P(spontaneous)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right")
    ax.set_title(f"{title} - Spontaneous Lick Probability")
    ax.grid(True, alpha=ALPHAS["grid"])

    # === Subplot 2: P(go) ===
    ax = axes[1]

    for i in range(min(n_show, n_rollouts)):
        ax.plot(trials, rollout_results["p_go"][i], color=COLORS["go"],
                alpha=rollout_alpha, linewidth=rollout_linewidth)

    mean_p_go = np.mean(rollout_results["p_go"], axis=0)
    ax.plot(trials, mean_p_go, color=COLORS["go"], linewidth=mean_linewidth,
            label="Mean P(go|stim)")

    if "empirical_p_go" in session:
        ax.plot(trials, session["empirical_p_go"], color=COLORS["go"],
                linestyle="--", linewidth=1.5, alpha=0.7, label="Empirical (real)")

    ax.set_ylabel("P(response | go)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right")
    ax.set_title("Go Response Probability")
    ax.grid(True, alpha=ALPHAS["grid"])

    # === Subplot 3: P(nogo) ===
    ax = axes[2]

    for i in range(min(n_show, n_rollouts)):
        ax.plot(trials, rollout_results["p_nogo"][i], color=COLORS["nogo"],
                alpha=rollout_alpha, linewidth=rollout_linewidth)

    mean_p_nogo = np.mean(rollout_results["p_nogo"], axis=0)
    ax.plot(trials, mean_p_nogo, color=COLORS["nogo"], linewidth=mean_linewidth,
            label="Mean P(fa|nogo)")

    if "empirical_p_nogo" in session:
        ax.plot(trials, session["empirical_p_nogo"], color=COLORS["nogo"],
                linestyle="--", linewidth=1.5, alpha=0.7, label="Empirical (real)")

    ax.set_ylabel("P(response | nogo)")
    ax.set_xlabel("Trial")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right")
    ax.set_title("NoGo (False Alarm) Response Probability")
    ax.grid(True, alpha=ALPHAS["grid"])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig


def plot_generative_rollout_summary(
    rollout_results: Dict[str, np.ndarray],
    session: Dict,
    save_path: Optional[Path] = None,
    show_plot: bool = True,
    title: str = "Generative Rollout Summary",
) -> plt.Figure:
    """
    Plot summary of generative rollout with confidence bands.

    Shows mean predictions with shaded regions for variability across rollouts.

    Args:
        rollout_results: Output from generative_rollout
        session: Original session dict with empirical data
        save_path: Path to save the figure
        show_plot: Whether to display the plot
        title: Plot title

    Returns:
        Matplotlib figure object
    """
    apply_style()

    n_rollouts, T = rollout_results["p_spont"].shape
    trials = np.arange(T)

    # Fixed aspect ratio: 10x6 for better proportions
    fig, ax = plt.subplots(figsize=(10, 6))

    # Compute statistics
    mean_p_spont = np.mean(rollout_results["p_spont"], axis=0)
    std_p_spont = np.std(rollout_results["p_spont"], axis=0)
    mean_p_go = np.mean(rollout_results["p_go"], axis=0)
    std_p_go = np.std(rollout_results["p_go"], axis=0)
    mean_p_nogo = np.mean(rollout_results["p_nogo"], axis=0)
    std_p_nogo = np.std(rollout_results["p_nogo"], axis=0)

    # Plot confidence bands (2 std)
    ax.fill_between(trials, mean_p_spont - 2*std_p_spont, mean_p_spont + 2*std_p_spont,
                    color=COLORS["spont"], alpha=0.2)
    ax.fill_between(trials, mean_p_go - 2*std_p_go, mean_p_go + 2*std_p_go,
                    color=COLORS["go"], alpha=0.2)
    ax.fill_between(trials, mean_p_nogo - 2*std_p_nogo, mean_p_nogo + 2*std_p_nogo,
                    color=COLORS["nogo"], alpha=0.2)

    # Plot mean predictions
    ax.plot(trials, mean_p_spont, color=COLORS["spont"], linewidth=2,
            label="P(spont) - generative")
    ax.plot(trials, mean_p_go, color=COLORS["go"], linewidth=2,
            label="P(go) - generative")
    ax.plot(trials, mean_p_nogo, color=COLORS["nogo"], linewidth=2,
            label="P(nogo) - generative")

    # Plot empirical from real data
    if "empirical_p_spont" in session:
        ax.plot(trials, session["empirical_p_spont"], color=COLORS["spont"],
                linestyle="--", linewidth=1.5, alpha=0.6, label="P(spont) - empirical")
    if "empirical_p_go" in session:
        ax.plot(trials, session["empirical_p_go"], color=COLORS["go"],
                linestyle="--", linewidth=1.5, alpha=0.6, label="P(go) - empirical")
    if "empirical_p_nogo" in session:
        ax.plot(trials, session["empirical_p_nogo"], color=COLORS["nogo"],
                linestyle="--", linewidth=1.5, alpha=0.6, label="P(nogo) - empirical")

    ax.set_xlabel("Trial")
    ax.set_ylabel("Probability")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, T)
    ax.legend(loc="upper right", ncol=2)
    ax.set_title(f"{title} (n={n_rollouts} rollouts, shading=2 std)")
    ax.grid(True, alpha=ALPHAS["grid"])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig


def plot_qc_summary(
    mice_data: List[Any],
    save_path: Optional[Path] = None,
    show_plot: bool = True,
) -> plt.Figure:
    """
    Plot QC summary across all mice.

    Args:
        mice_data: List of MouseData objects
        save_path: Path to save the figure
        show_plot: Whether to display the plot

    Returns:
        Matplotlib figure object
    """
    apply_style()

    fig, axes = plt.subplots(2, 2, figsize=get_figure_size("qc_multi"))

    # subplot 1: sessions per mouse
    ax = axes[0, 0]
    mouse_ids = [m.mouse_id for m in mice_data]
    n_sessions = [m.num_sessions for m in mice_data]
    ax.bar(range(len(mouse_ids)), n_sessions, color=COLORS["predicted"])
    ax.set_xticks(range(len(mouse_ids)))
    ax.set_xticklabels(mouse_ids, rotation=45, ha="right")
    ax.set_ylabel("Number of Sessions")
    ax.set_title("Sessions per Mouse")

    # subplot 2: trials per mouse
    ax = axes[0, 1]
    n_trials = [m.total_trials for m in mice_data]
    ax.bar(range(len(mouse_ids)), n_trials, color=COLORS["predicted"])
    ax.set_xticks(range(len(mouse_ids)))
    ax.set_xticklabels(mouse_ids, rotation=45, ha="right")
    ax.set_ylabel("Number of Trials")
    ax.set_title("Trials per Mouse")

    # subplot 3: weight distribution
    ax = axes[1, 0]
    all_weights = []
    for m in mice_data:
        for s in m.sessions:
            if not np.isnan(s.initial_weight):
                all_weights.append(s.initial_weight)
    if all_weights:
        ax.hist(all_weights, bins=20, color=COLORS["predicted"], alpha=0.7)
    ax.set_xlabel("Initial Weight (g)")
    ax.set_ylabel("Count")
    ax.set_title("Weight Distribution")

    # subplot 4: outcome rates
    ax = axes[1, 1]
    hit_rates = []
    fa_rates = []
    spont_rates = []

    for m in mice_data:
        for s in m.sessions:
            n_go = s.num_go_trials
            n_nogo = s.num_nogo_trials
            n_trials = s.num_trials

            n_hit = sum(1 for t in s.trials if t.is_hit)
            n_fa = sum(1 for t in s.trials if t.is_fa)
            n_spont = s.num_spont_trials

            if n_go > 0:
                hit_rates.append(n_hit / n_go)
            if n_nogo > 0:
                fa_rates.append(n_fa / n_nogo)
            if n_trials > 0:
                spont_rates.append(n_spont / n_trials)

    positions = [1, 2, 3]
    bp = ax.boxplot([hit_rates, fa_rates, spont_rates], positions=positions,
                    patch_artist=True)

    colors = [COLORS["hit"], COLORS["fa"], COLORS["spont"]]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    ax.set_xticks(positions)
    ax.set_xticklabels(["Hit Rate", "FA Rate", "Spont Rate"])
    ax.set_ylabel("Rate")
    ax.set_title("Outcome Rate Distributions")
    ax.set_ylim(0, 1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return fig
