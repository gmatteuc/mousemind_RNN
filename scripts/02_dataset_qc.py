"""
02_dataset_qc.py
----------------
Quality control plots for the processed dataset.

Usage:
    python scripts/02_dataset_qc.py [--data-dir DATA_DIR] [--output-dir OUTPUT_DIR]
"""

import argparse
import pickle
from pathlib import Path
from datetime import datetime
import sys
import numpy as np

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import load_all_mice
from licking_modeling.data.labels import compute_empirical_rates, compute_outcome_counts
from licking_modeling.data.splits import (
    create_combined_forward_chain_split,
    get_split_statistics,
    visualize_split_assignment,
)
from licking_modeling.viz.style import apply_style, COLORS
from licking_modeling.viz.plots import plot_qc_summary, plot_split_map, plot_weight_dynamics

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Generate QC plots for dataset")
    parser.add_argument("--data-dir", type=str, default="q_model_data",
                        help="Directory containing pkl files")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory to save plots (default: runs/YYYYMMDD_HHMMSS_qc)")
    parser.add_argument("--show", action="store_true", help="Show plots interactively")
    args = parser.parse_args()

    # setup output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("runs") / f"{timestamp}_qc"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # load data
    data_dir = Path(args.data_dir)
    mice_data = load_all_mice(data_dir, exclude_synthetic=True)
    print(f"Loaded {len(mice_data)} mice")

    apply_style()

    # 1. QC summary plot
    print("\nGenerating QC summary plot...")
    plot_qc_summary(
        mice_data,
        save_path=output_dir / "01_qc_summary.png",
        show_plot=args.show,
    )

    # 2. Weight dynamics per mouse
    print("Generating weight dynamics plots...")
    for mouse in mice_data:
        sessions_data = []
        for session in mouse.sessions:
            sess_dict = {
                "initial_weight": session.initial_weight,
                "num_trials": session.num_trials,
                "cumulative_water": [],
                "effective_weight": [],
            }

            # compute cumulative water
            water = 0.0
            cum_water = []
            eff_weight = []
            for trial in session.trials:
                cum_water.append(water)
                eff_weight.append(session.initial_weight - water)
                if trial.is_hit:
                    water += 5.0  # default reward size

            sess_dict["cumulative_water"] = cum_water
            sess_dict["effective_weight"] = eff_weight
            sessions_data.append(sess_dict)

        plot_weight_dynamics(
            sessions_data,
            save_path=output_dir / f"02_weight_{mouse.mouse_id}.png",
            show_plot=args.show,
            title=f"Weight Dynamics - {mouse.mouse_id}",
        )

    # 3. Split visualization
    print("Generating split visualization...")
    split = create_combined_forward_chain_split(mice_data, val_fraction=0.15, test_fraction=0.15)
    stats = get_split_statistics(split, mice_data)
    print(f"  Train: {stats['n_train_sessions']} sessions, {stats['n_train_trials']} trials")
    print(f"  Val: {stats['n_val_sessions']} sessions, {stats['n_val_trials']} trials")
    print(f"  Test: {stats['n_test_sessions']} sessions, {stats['n_test_trials']} trials")

    split_matrix = visualize_split_assignment(split, mice_data)
    mouse_ids = [m.mouse_id for m in mice_data]
    plot_split_map(
        split_matrix,
        mouse_ids,
        save_path=output_dir / "03_split_map.png",
        show_plot=args.show,
    )

    # 4. Empirical rates per mouse
    print("Generating empirical rate plots...")
    fig, axes = plt.subplots(len(mice_data), 1, figsize=(16, 4 * len(mice_data)), squeeze=False)

    for idx, mouse in enumerate(mice_data):
        ax = axes[idx, 0]

        # concatenate all sessions
        current_step = 0
        session_boundaries = []

        for session in mouse.sessions:
            rates = compute_empirical_rates(session, smoothing_window=60)
            T = session.num_trials
            steps = np.arange(current_step, current_step + T)

            ax.plot(steps, rates["p_go"], color=COLORS["go"], linewidth=1.5,
                    label="P(Go)" if current_step == 0 else "")
            ax.plot(steps, rates["p_nogo"], color=COLORS["nogo"], linewidth=1.5,
                    label="P(NoGo)" if current_step == 0 else "")
            ax.plot(steps, rates["p_spont"], color=COLORS["spont"], linewidth=1.5,
                    label="P(Spont)" if current_step == 0 else "")

            current_step += T
            session_boundaries.append(current_step)

        # add session boundaries
        for b in session_boundaries[:-1]:
            ax.axvline(b, color="gray", linestyle=":", alpha=0.5)

        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0, current_step)
        ax.set_ylabel("Rate")
        ax.set_title(f"{mouse.mouse_id} - Empirical Rates")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Trial")
    plt.tight_layout()
    plt.savefig(output_dir / "04_empirical_rates.png", dpi=150)
    if args.show:
        plt.show()
    else:
        plt.close()

    # 5. Outcome distributions
    print("Generating outcome distribution plots...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # collect outcome counts
    all_counts = []
    for mouse in mice_data:
        for session in mouse.sessions:
            counts = compute_outcome_counts(session)
            counts["mouse_id"] = mouse.mouse_id
            counts["session_idx"] = session.session_idx
            all_counts.append(counts)

    # plot hit rate vs session index
    ax = axes[0, 0]
    for mouse in mice_data:
        mouse_counts = [c for c in all_counts if c["mouse_id"] == mouse.mouse_id]
        sessions = [c["session_idx"] for c in mouse_counts]
        hit_rates = [c["hit"] / max(c["go"], 1) for c in mouse_counts]
        ax.plot(sessions, hit_rates, marker="o", label=mouse.mouse_id, alpha=0.7)
    ax.set_xlabel("Session Index")
    ax.set_ylabel("Hit Rate")
    ax.set_title("Hit Rate by Session")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # plot FA rate vs session index
    ax = axes[0, 1]
    for mouse in mice_data:
        mouse_counts = [c for c in all_counts if c["mouse_id"] == mouse.mouse_id]
        sessions = [c["session_idx"] for c in mouse_counts]
        fa_rates = [c["fa"] / max(c["nogo"], 1) for c in mouse_counts]
        ax.plot(sessions, fa_rates, marker="o", label=mouse.mouse_id, alpha=0.7)
    ax.set_xlabel("Session Index")
    ax.set_ylabel("FA Rate")
    ax.set_title("False Alarm Rate by Session")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # plot spont rate vs session index
    ax = axes[1, 0]
    for mouse in mice_data:
        mouse_counts = [c for c in all_counts if c["mouse_id"] == mouse.mouse_id]
        sessions = [c["session_idx"] for c in mouse_counts]
        spont_rates = [c["spont"] / max(c["total"], 1) for c in mouse_counts]
        ax.plot(sessions, spont_rates, marker="o", label=mouse.mouse_id, alpha=0.7)
    ax.set_xlabel("Session Index")
    ax.set_ylabel("Spont Rate")
    ax.set_title("Spontaneous Lick Rate by Session")
    ax.set_ylim(0, 0.5)
    ax.grid(True, alpha=0.3)

    # plot performance (d-prime proxy)
    ax = axes[1, 1]
    for mouse in mice_data:
        mouse_counts = [c for c in all_counts if c["mouse_id"] == mouse.mouse_id]
        sessions = [c["session_idx"] for c in mouse_counts]
        perf = [(c["hit"] / max(c["go"], 1) + (1 - c["fa"] / max(c["nogo"], 1))) / 2
                for c in mouse_counts]
        ax.plot(sessions, perf, marker="o", label=mouse.mouse_id, alpha=0.7)
    ax.set_xlabel("Session Index")
    ax.set_ylabel("Performance")
    ax.set_title("Performance by Session")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "05_outcome_distributions.png", dpi=150)
    if args.show:
        plt.show()
    else:
        plt.close()

    print(f"\nQC plots saved to {output_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
