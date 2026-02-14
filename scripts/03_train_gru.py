"""
03_train_gru.py
---------------
Train the GRU model on the licking behavior dataset.

Usage:
    python scripts/03_train_gru.py [--regime A|B|C] [--config CONFIG_FILE]
"""

import argparse
import pickle
import json
from pathlib import Path
from datetime import datetime
import sys
import numpy as np
import torch
import random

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
from licking_modeling.data.labels import create_label_arrays
from licking_modeling.data.splits import create_combined_forward_chain_split, get_split_statistics
from licking_modeling.models.gru_model import LickingGRU
from licking_modeling.models.training import train_model, predict_sessions
from licking_modeling.models.baselines import MeanCurveBaseline, LogisticRegressionBaseline
from licking_modeling.evaluation.metrics import compute_session_metrics, aggregate_metrics
from licking_modeling.viz.plots import plot_training_curves
from licking_modeling.viz.style import apply_style
from licking_modeling.config import Config, get_default_config


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # make pytorch deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_sessions(
    mice_data,
    regime: FeatureRegime,
    alpha: float = 1.0,
    reward_size: float = 5.0,
):
    """Prepare session dictionaries with features and labels."""
    sessions = []

    for mouse in mice_data:
        # compute session summaries for previous session context
        summaries = []
        for session in mouse.sessions:
            # create labels
            labels = create_label_arrays(session)

            # aggregate previous session summaries
            prev_summary = aggregate_session_summaries(summaries) if summaries else None

            # create features
            features, feature_names = create_feature_matrix(
                session, regime, alpha, reward_size, prev_summary
            )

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
            }
            sessions.append(sess_dict)

            # update summaries for next session
            summary = compute_session_summary(session)
            summaries.append(summary)

    return sessions


def main():
    parser = argparse.ArgumentParser(description="Train GRU model")
    parser.add_argument("--regime", type=str, default="A", choices=["A", "B", "C"],
                        help="Feature regime")
    parser.add_argument("--data-dir", type=str, default="q_model_data",
                        help="Directory containing pkl files")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory to save results")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config file")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Training batch size")
    parser.add_argument("--hidden-size", type=int, default=64,
                        help="GRU hidden size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to train on")
    args = parser.parse_args()

    # setup
    set_seed(args.seed)
    regime = FeatureRegime[args.regime]

    # output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("runs") / f"{timestamp}_train_regime{args.regime}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # device
    device = torch.device(args.device)
    print(f"Device: {device}")

    # load config
    if args.config:
        config = Config.from_yaml(Path(args.config))
    else:
        config = get_default_config()

    # override config with command line args
    config.training.max_epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.model.hidden_size = args.hidden_size
    config.training.learning_rate = args.lr
    config.training.seed = args.seed
    config.feature_regime = regime

    # save config
    config.save_json(output_dir / "config.json")

    # load data
    print(f"\nLoading data from {args.data_dir}...")
    mice_data = load_all_mice(Path(args.data_dir), exclude_synthetic=True)
    print(f"Loaded {len(mice_data)} mice")

    # prepare sessions
    print(f"\nPreparing sessions with regime {args.regime}...")
    sessions = prepare_sessions(
        mice_data, regime,
        alpha=config.weight.alpha,
        reward_size=5.0,
    )
    print(f"Prepared {len(sessions)} sessions")

    # create split
    print("\nCreating train/val/test split...")
    split = create_combined_forward_chain_split(mice_data, val_fraction=0.15, test_fraction=0.15)
    stats = get_split_statistics(split, mice_data)
    print(f"  Train: {stats['n_train_sessions']} sessions")
    print(f"  Val: {stats['n_val_sessions']} sessions")
    print(f"  Test: {stats['n_test_sessions']} sessions")

    # split sessions
    train_keys = set(split.train_sessions)
    val_keys = set(split.val_sessions)
    test_keys = set(split.test_sessions)

    train_sessions = [s for s in sessions if (s["mouse_id"], s["session_idx"]) in train_keys]
    val_sessions = [s for s in sessions if (s["mouse_id"], s["session_idx"]) in val_keys]
    test_sessions = [s for s in sessions if (s["mouse_id"], s["session_idx"]) in test_keys]

    print(f"\n  Train sessions: {len(train_sessions)}")
    print(f"  Val sessions: {len(val_sessions)}")
    print(f"  Test sessions: {len(test_sessions)}")

    # get input size from first session
    input_size = train_sessions[0]["features"].shape[1]
    print(f"\nInput size: {input_size}")

    # train baselines
    print("\n" + "=" * 60)
    print("Training baselines...")

    # mean curve baseline
    mean_baseline = MeanCurveBaseline()
    mean_baseline.fit(train_sessions)
    print(f"  Mean baseline: p_spont={mean_baseline.mean_p_spont:.3f}, "
          f"p_go={mean_baseline.mean_p_go:.3f}, p_nogo={mean_baseline.mean_p_nogo:.3f}")

    # logistic regression baseline
    lr_baseline = LogisticRegressionBaseline(C=1.0)
    lr_baseline.fit(train_sessions)
    print("  Logistic regression baseline fitted")

    # evaluate baselines on test set
    print("\nEvaluating baselines on test set...")
    mean_preds = mean_baseline.predict_batch(test_sessions)
    lr_preds = lr_baseline.predict_batch(test_sessions)

    mean_metrics = []
    lr_metrics = []
    for i, session in enumerate(test_sessions):
        labels = {
            "spont": session["spont"],
            "response": session["response"],
            "stimulus": session["stimulus"],
        }

        # mean baseline
        preds = {
            "p_spont": mean_preds[i].p_spont,
            "p_go": mean_preds[i].p_go,
            "p_nogo": mean_preds[i].p_nogo,
        }
        mean_metrics.append(compute_session_metrics(preds, labels))

        # lr baseline
        preds = {
            "p_spont": lr_preds[i].p_spont,
            "p_go": lr_preds[i].p_go,
            "p_nogo": lr_preds[i].p_nogo,
        }
        lr_metrics.append(compute_session_metrics(preds, labels))

    mean_agg = aggregate_metrics(mean_metrics)
    lr_agg = aggregate_metrics(lr_metrics)

    print(f"  Mean baseline - NLL: {mean_agg['nll_total']:.4f}, Brier: {mean_agg['brier_avg']:.4f}")
    print(f"  LR baseline   - NLL: {lr_agg['nll_total']:.4f}, Brier: {lr_agg['brier_avg']:.4f}")

    # train GRU model
    print("\n" + "=" * 60)
    print("Training GRU model...")

    model = LickingGRU(
        input_size=input_size,
        hidden_size=config.model.hidden_size,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
    ).to(device)

    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    training_config = {
        "batch_size": config.training.batch_size,
        "learning_rate": config.training.learning_rate,
        "weight_decay": config.training.weight_decay,
        "max_epochs": config.training.max_epochs,
        "early_stopping_patience": config.training.early_stopping_patience,
        "gradient_clip_norm": config.training.gradient_clip_norm,
    }

    history = train_model(
        model, train_sessions, val_sessions,
        training_config, device,
        checkpoint_dir=output_dir,
        verbose=True,
    )

    print(f"\nTraining completed in {history['total_time']:.1f}s")
    print(f"  Best epoch: {history['best_epoch'] + 1}")
    print(f"  Best val loss: {history['best_val_loss']:.4f}")

    # save training history
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # plot training curves
    apply_style()
    plot_training_curves(
        history["train_loss"],
        history["val_loss"],
        save_path=output_dir / "training_curves.png",
        show_plot=False,
        title=f"Training Curves - Regime {args.regime}",
    )

    # evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluating GRU on test set...")

    gru_preds = predict_sessions(model, test_sessions, device)

    gru_metrics = []
    for i, session in enumerate(test_sessions):
        labels = {
            "spont": session["spont"],
            "response": session["response"],
            "stimulus": session["stimulus"],
        }
        gru_metrics.append(compute_session_metrics(gru_preds[i], labels))

    gru_agg = aggregate_metrics(gru_metrics)

    print(f"  GRU model - NLL: {gru_agg['nll_total']:.4f}, Brier: {gru_agg['brier_avg']:.4f}")

    # save results
    results = {
        "regime": args.regime,
        "config": config.to_dict(),
        "split_stats": stats,
        "baselines": {
            "mean": mean_agg,
            "logistic_regression": lr_agg,
        },
        "gru": gru_agg,
        "improvement_over_mean": {
            "nll": (mean_agg["nll_total"] - gru_agg["nll_total"]) / mean_agg["nll_total"] * 100,
            "brier": (mean_agg["brier_avg"] - gru_agg["brier_avg"]) / mean_agg["brier_avg"] * 100,
        },
    }

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # save model
    torch.save(model.state_dict(), output_dir / "final_model.pt")

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Regime: {args.regime}")
    print(f"  Mean baseline NLL: {mean_agg['nll_total']:.4f}")
    print(f"  LR baseline NLL:   {lr_agg['nll_total']:.4f}")
    print(f"  GRU model NLL:     {gru_agg['nll_total']:.4f}")
    print(f"  Improvement over mean: {results['improvement_over_mean']['nll']:.1f}%")
    print(f"\nResults saved to {output_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
