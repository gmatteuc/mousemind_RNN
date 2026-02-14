"""
04_evaluate_and_plot.py
-----------------------
Comprehensive evaluation and visualization of trained models.

Usage:
    python scripts/04_evaluate_and_plot.py --model-dir MODEL_DIR
"""

import argparse
import pickle
import json
from pathlib import Path
from datetime import datetime
import sys
import numpy as np
import torch

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import load_all_mice
from licking_modeling.data.features import (
    create_feature_matrix,
    FeatureRegime,
    compute_session_summary,
    aggregate_session_summaries,
)
from licking_modeling.data.labels import create_label_arrays, compute_empirical_rates
from licking_modeling.data.splits import create_combined_forward_chain_split
from licking_modeling.models.gru_model import LickingGRU
from licking_modeling.models.training import predict_sessions
from licking_modeling.evaluation.metrics import (
    compute_session_metrics,
    aggregate_metrics,
    compute_calibration,
    compute_curve_metrics,
)
from licking_modeling.evaluation.predictability import (
    analyze_predictability_by_regime,
    verify_regime_independence,
)
from licking_modeling.viz.style import apply_style, COLORS
from licking_modeling.viz.plots import (
    plot_session_curves,
    plot_calibration,
    plot_predictability_analysis,
    plot_generative_rollout,
    plot_generative_rollout_summary,
)
from licking_modeling.models.generative_rollout import generative_rollout, RolloutConfig
from licking_modeling.config import Config

import matplotlib.pyplot as plt


def prepare_sessions(mice_data, regime, alpha=1.0, reward_size=5.0):
    """Prepare session dictionaries with features and labels."""
    sessions = []

    for mouse in mice_data:
        summaries = []
        for session in mouse.sessions:
            labels = create_label_arrays(session)
            prev_summary = aggregate_session_summaries(summaries) if summaries else None
            features, feature_names = create_feature_matrix(
                session, regime, alpha, reward_size, prev_summary
            )

            # also compute empirical rates
            empirical_rates = compute_empirical_rates(session, smoothing_window=60)

            sess_dict = {
                "mouse_id": mouse.mouse_id,
                "session_idx": session.session_idx,
                "initial_weight": session.initial_weight,
                "num_trials": session.num_trials,
                "features": features,
                "feature_names": feature_names,
                "spont": labels["spont"],
                "response": labels["response"],
                "stimulus": labels["stimulus"],
                "empirical_p_spont": empirical_rates["p_spont"],
                "empirical_p_go": empirical_rates["p_go"],
                "empirical_p_nogo": empirical_rates["p_nogo"],
            }
            sessions.append(sess_dict)

            summary = compute_session_summary(session)
            summaries.append(summary)

    return sessions


def main():
    parser = argparse.ArgumentParser(description="Evaluate and visualize trained models")
    parser.add_argument("--model-dir", type=str, required=True,
                        help="Directory containing trained model")
    parser.add_argument("--data-dir", type=str, default="q_model_data",
                        help="Directory containing pkl files")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory to save plots")
    parser.add_argument("--show", action="store_true", help="Show plots interactively")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    device = torch.device(args.device)

    # output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = model_dir / f"eval_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # load config
    config_path = model_dir / "config.json"
    if config_path.exists():
        config = Config.from_json(config_path)
        regime = config.feature_regime
        print(f"Loaded config: regime={regime.name}")
    else:
        print("Warning: No config found, using default regime A")
        config = Config()
        regime = FeatureRegime.A

    # load model
    model_path = model_dir / "best_model.pt"
    if not model_path.exists():
        model_path = model_dir / "final_model.pt"

    print(f"Loading model from {model_path}")

    # load data to get input size
    mice_data = load_all_mice(Path(args.data_dir), exclude_synthetic=True)
    sessions = prepare_sessions(mice_data, regime)

    input_size = sessions[0]["features"].shape[1]

    model = LickingGRU(
        input_size=input_size,
        hidden_size=config.model.hidden_size,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded successfully")

    # create split and get test sessions
    split = create_combined_forward_chain_split(mice_data, val_fraction=0.15, test_fraction=0.15)
    test_keys = set(split.test_sessions)
    test_sessions = [s for s in sessions if (s["mouse_id"], s["session_idx"]) in test_keys]
    print(f"\nEvaluating on {len(test_sessions)} test sessions")

    # get predictions
    print("\nGenerating predictions...")
    predictions = predict_sessions(model, test_sessions, device)

    # compute metrics
    print("\nComputing metrics...")
    all_metrics = []
    all_p_spont_pred = []
    all_p_spont_true = []
    all_p_go_pred = []
    all_p_go_true = []
    all_p_nogo_pred = []
    all_p_nogo_true = []

    for i, session in enumerate(test_sessions):
        labels = {
            "spont": session["spont"],
            "response": session["response"],
            "stimulus": session["stimulus"],
        }
        empirical = {
            "p_spont": session["empirical_p_spont"],
            "p_go": session["empirical_p_go"],
            "p_nogo": session["empirical_p_nogo"],
        }
        metrics = compute_session_metrics(predictions[i], labels, empirical)
        all_metrics.append(metrics)

        # collect for calibration
        all_p_spont_pred.extend(predictions[i]["p_spont"])
        all_p_spont_true.extend(session["spont"])

        go_mask = (session["spont"] == 0) & (session["stimulus"] == 0)
        all_p_go_pred.extend(predictions[i]["p_go"][go_mask])
        all_p_go_true.extend(session["response"][go_mask])

        nogo_mask = (session["spont"] == 0) & (session["stimulus"] == 1)
        all_p_nogo_pred.extend(predictions[i]["p_nogo"][nogo_mask])
        all_p_nogo_true.extend(session["response"][nogo_mask])

    agg_metrics = aggregate_metrics(all_metrics)

    print("\nTest Set Metrics:")
    print(f"  NLL (total):  {agg_metrics['nll_total']:.4f}")
    print(f"  NLL (spont):  {agg_metrics['nll_spont']:.4f}")
    print(f"  NLL (resp):   {agg_metrics['nll_response']:.4f}")
    print(f"  Brier (avg):  {agg_metrics['brier_avg']:.4f}")
    print(f"  Brier (spont): {agg_metrics['brier_spont']:.4f}")
    print(f"  Brier (go):   {agg_metrics['brier_go']:.4f}")
    print(f"  Brier (nogo): {agg_metrics['brier_nogo']:.4f}")

    if "rmse_spont" in agg_metrics:
        print(f"  RMSE (spont): {agg_metrics['rmse_spont']:.4f}")
        print(f"  RMSE (go):    {agg_metrics['rmse_go']:.4f}")
        print(f"  RMSE (nogo):  {agg_metrics['rmse_nogo']:.4f}")

    # save metrics
    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(agg_metrics, f, indent=2)

    apply_style()

    # 1. Calibration plots
    print("\nGenerating calibration plots...")

    # spont calibration
    all_p_spont_pred = np.array(all_p_spont_pred)
    all_p_spont_true = np.array(all_p_spont_true)
    plot_calibration(
        all_p_spont_pred, all_p_spont_true,
        save_path=output_dir / "calibration_spont.png",
        show_plot=args.show,
        title="Calibration - Spontaneous Lick",
    )

    # go calibration
    all_p_go_pred = np.array(all_p_go_pred)
    all_p_go_true = np.array(all_p_go_true)
    plot_calibration(
        all_p_go_pred, all_p_go_true,
        save_path=output_dir / "calibration_go.png",
        show_plot=args.show,
        title="Calibration - Go Response",
    )

    # nogo calibration
    all_p_nogo_pred = np.array(all_p_nogo_pred)
    all_p_nogo_true = np.array(all_p_nogo_true)
    plot_calibration(
        all_p_nogo_pred, all_p_nogo_true,
        save_path=output_dir / "calibration_nogo.png",
        show_plot=args.show,
        title="Calibration - NoGo Response",
    )

    # 2. Session curve overlays (predicted vs empirical)
    print("\nGenerating curve overlay plots...")

    # group test sessions by mouse
    mice_in_test = {}
    for i, session in enumerate(test_sessions):
        mid = session["mouse_id"]
        if mid not in mice_in_test:
            mice_in_test[mid] = []
        mice_in_test[mid].append((session, predictions[i]))

    for mouse_id, data in mice_in_test.items():
        # Fixed aspect ratio: 10 wide, 4 per session for better proportions
        fig, axes = plt.subplots(len(data), 1, figsize=(10, 4 * len(data)), squeeze=False)

        for idx, (session, preds) in enumerate(data):
            ax = axes[idx, 0]
            T = session["num_trials"]
            trials = np.arange(T)

            # empirical
            ax.plot(trials, session["empirical_p_go"], color=COLORS["go"],
                    linestyle="--", alpha=0.5, label="Emp P(Go)")
            ax.plot(trials, session["empirical_p_nogo"], color=COLORS["nogo"],
                    linestyle="--", alpha=0.5, label="Emp P(NoGo)")
            ax.plot(trials, session["empirical_p_spont"], color=COLORS["spont"],
                    linestyle="--", alpha=0.5, label="Emp P(Spont)")

            # predicted
            ax.plot(trials, preds["p_go"], color=COLORS["go"],
                    linewidth=2, label="Pred P(Go)")
            ax.plot(trials, preds["p_nogo"], color=COLORS["nogo"],
                    linewidth=2, label="Pred P(NoGo)")
            ax.plot(trials, preds["p_spont"], color=COLORS["spont"],
                    linewidth=2, label="Pred P(Spont)")

            ax.set_ylim(-0.05, 1.05)
            ax.set_xlim(0, T)
            ax.set_ylabel("Probability")
            ax.set_title(f"Session {session['session_idx']}")
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(True, alpha=0.3)

        axes[-1, 0].set_xlabel("Trial")
        plt.suptitle(f"{mouse_id} - Predicted vs Empirical", fontsize=12)
        plt.tight_layout()
        plt.savefig(output_dir / f"curves_{mouse_id}.png", dpi=150)
        if args.show:
            plt.show()
        else:
            plt.close()

    # 3. Generative rollout visualization
    print("\nGenerating rollout plots...")
    rollout_config = RolloutConfig(
        reward_size=5.0,
        alpha=config.weight.alpha,
    )

    # Run generative rollout on a few test sessions
    n_rollout_sessions = min(3, len(test_sessions))
    for i in range(n_rollout_sessions):
        session = test_sessions[i]
        mouse_id = session["mouse_id"]
        sess_idx = session["session_idx"]

        print(f"  Running generative rollout for {mouse_id} session {sess_idx}...")

        rollout_results = generative_rollout(
            model=model,
            session=session,
            regime=regime,
            device=device,
            n_rollouts=20,
            config=rollout_config,
            seed=42 + i,
        )

        # Plot detailed rollout (showing individual trajectories)
        plot_generative_rollout(
            rollout_results=rollout_results,
            session=session,
            n_show=5,
            save_path=output_dir / f"generative_rollout_{mouse_id}_s{sess_idx}.png",
            show_plot=args.show,
            title=f"Generative Rollout - {mouse_id} Session {sess_idx} (Regime {regime.name})",
        )

        # Plot summary with confidence bands
        plot_generative_rollout_summary(
            rollout_results=rollout_results,
            session=session,
            save_path=output_dir / f"generative_rollout_summary_{mouse_id}_s{sess_idx}.png",
            show_plot=args.show,
            title=f"Generative Rollout Summary - {mouse_id} Session {sess_idx} (Regime {regime.name})",
        )

    # 4. Predictability analysis (for regime C)
    if regime == FeatureRegime.C:
        print("\nRunning predictability analysis...")
        prefix_fractions = [0.0, 0.1, 0.25, 0.5, 0.75]
        predictability = analyze_predictability_by_regime(
            model, test_sessions, regime, prefix_fractions, device
        )

        # convert to format for plotting
        prefix_lengths = [int(frac * 100) for frac in prefix_fractions]
        metrics_by_prefix = {}
        for frac, metrics in predictability.items():
            idx = int(frac * 100)
            metrics_by_prefix[idx] = {
                "nll": metrics["nll"],
                "brier_score": metrics["brier_score"],
                "rmse": 0.0,  # placeholder
            }

        plot_predictability_analysis(
            prefix_lengths,
            metrics_by_prefix,
            regime=regime.name,
            save_path=output_dir / "predictability_analysis.png",
            show_plot=args.show,
        )

        # save predictability results
        with open(output_dir / "predictability.json", "w") as f:
            json.dump({str(k): v for k, v in predictability.items()}, f, indent=2)

    # 5. Sanity check for regime A/B
    if regime in [FeatureRegime.A, FeatureRegime.B]:
        print("\nVerifying regime independence from prefix...")
        is_independent = verify_regime_independence(model, test_sessions[:5], regime, device)
        print(f"  Regime independence verified: {is_independent}")

    # save all predictions
    print("\nSaving predictions...")
    all_predictions = []
    for i, session in enumerate(test_sessions):
        pred_dict = {
            "mouse_id": session["mouse_id"],
            "session_idx": session["session_idx"],
            "p_spont": predictions[i]["p_spont"].tolist(),
            "p_go": predictions[i]["p_go"].tolist(),
            "p_nogo": predictions[i]["p_nogo"].tolist(),
        }
        all_predictions.append(pred_dict)

    with open(output_dir / "predictions.json", "w") as f:
        json.dump(all_predictions, f)

    print(f"\nEvaluation complete. Results saved to {output_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
