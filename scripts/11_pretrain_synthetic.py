"""
11_pretrain_synthetic.py
------------------------
Phase 1: Pretrain a single GRU model on ALL synthetic Q-learner data.

Pools synthetic sessions across all mice, trains one model with standard
train/val split. The resulting checkpoint is used as initialization for
Phase 2 (LOMO fine-tuning on real data via 07_train_lomo.py --pretrained-model).

Usage:
    python scripts/11_pretrain_synthetic.py --data-dir synthetic_q_data --output-dir runs/pretrain_synthetic
    python scripts/11_pretrain_synthetic.py --data-dir synthetic_q_data --engagement-head --engagement-weight 0.1 --max-epochs 100
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import load_all_mice
from licking_modeling.data.features import (
    FeatureRegime,
    compute_feature_stats,
    SESSION_LEVEL_FEATURES,
)
from licking_modeling.data.labels import compute_engagement_labels
from licking_modeling.models.gru_model import LickingGRU
from licking_modeling.models.training import train_model, predict_session
from licking_modeling.models.generative_rollout import generative_rollout, RolloutConfig

# Reuse prepare_sessions_for_mouse from 07_train_lomo
# Import it by adding scripts dir to path as well, or just inline it.
# We'll import from the shared location to avoid duplication.
sys.path.insert(0, str(project_root / "scripts"))
from importlib import import_module


def _import_prepare_sessions():
    """Import prepare_sessions_for_mouse from 07_train_lomo."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "train_lomo", project_root / "scripts" / "07_train_lomo.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.prepare_sessions_for_mouse


prepare_sessions_for_mouse = _import_prepare_sessions()


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Pretrain GRU on synthetic Q-learner data"
    )
    parser.add_argument(
        "--data-dir", type=str, default="synthetic_q_data",
        help="Directory containing synthetic pkl files"
    )
    parser.add_argument(
        "--output-dir", type=str, default="runs/pretrain_synthetic",
        help="Output directory for pretrained model"
    )
    parser.add_argument(
        "--regime", type=str, default="C", choices=["A", "B", "C"],
        help="Feature regime"
    )
    parser.add_argument(
        "--max-epochs", type=int, default=100,
        help="Maximum training epochs"
    )
    parser.add_argument(
        "--hidden-size", type=int, default=64,
        help="GRU hidden size"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3,
        help="Learning rate"
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Batch size"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device to use (cuda/cpu)"
    )
    parser.add_argument(
        "--engagement-head", action="store_true", default=False,
        help="Add P(engaged) head that gates all behavioral outputs"
    )
    parser.add_argument(
        "--engagement-weight", type=float, default=1.0,
        help="Weight for engagement BCE loss"
    )
    parser.add_argument(
        "--val-fraction", type=float, default=0.1,
        help="Fraction of sessions for validation"
    )
    parser.add_argument(
        "--n-rollouts", type=int, default=5,
        help="Number of rollouts for sanity check evaluation (0 to skip)"
    )
    args = parser.parse_args()

    regime = FeatureRegime[args.regime]
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print(f"=== Phase 1: Pretrain on Synthetic Q-Learner Data ===")
    print(f"Data dir:    {args.data_dir}")
    print(f"Output dir:  {output_dir}")
    print(f"Regime:      {regime.name}")
    print(f"Max epochs:  {args.max_epochs}")
    print(f"Hidden size: {args.hidden_size}")
    print(f"LR:          {args.learning_rate}")
    print(f"Device:      {args.device}")
    print(f"Engagement:  head={args.engagement_head}, weight={args.engagement_weight}")

    # Load all synthetic data (exclude_synthetic=False to include synthetic pkls)
    print("\nLoading synthetic data...")
    mice_data = load_all_mice(Path(args.data_dir), exclude_synthetic=False)
    print(f"Loaded {len(mice_data)} mice")

    if not mice_data:
        print("ERROR: No data found. Check --data-dir path.")
        return

    # Prepare features for all mice
    print("\nPreparing features...")
    all_sessions = []
    for mouse in mice_data:
        sessions = prepare_sessions_for_mouse(mouse, regime)
        all_sessions.extend(sessions)
        total_trials = sum(s["num_trials"] for s in sessions)
        print(f"  {mouse.mouse_id}: {len(sessions)} sessions, {total_trials} trials")

    print(f"\nTotal: {len(all_sessions)} sessions")

    # Get input size
    input_size = all_sessions[0]["features"].shape[1]
    print(f"Input feature size: {input_size}")

    # Split into train/val
    rng = np.random.RandomState(args.seed)
    n_total = len(all_sessions)
    n_val = max(1, int(n_total * args.val_fraction))
    indices = rng.permutation(n_total)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    train_sessions = [all_sessions[i] for i in train_indices]
    val_sessions = [all_sessions[i] for i in val_indices]
    print(f"Train: {len(train_sessions)} sessions, Val: {len(val_sessions)} sessions")

    # Create model
    model = LickingGRU(
        input_size=input_size,
        hidden_size=args.hidden_size,
        num_layers=2,
        h0_input_size=len(SESSION_LEVEL_FEATURES),
        engagement_head=args.engagement_head,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Training config
    train_config = {
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": 1e-5,
        "max_epochs": args.max_epochs,
        "early_stopping_patience": 15,
        "gradient_clip_norm": 1.0,
        "engagement_weight": args.engagement_weight,
    }

    # Train
    print(f"\nTraining (max {args.max_epochs} epochs)...")
    history = train_model(
        model=model,
        train_sessions=train_sessions,
        val_sessions=val_sessions,
        config=train_config,
        device=device,
        checkpoint_dir=output_dir,
        verbose=True,
    )

    feature_stats = history["feature_stats"]

    print(f"\nTraining complete:")
    print(f"  Best epoch:    {history['best_epoch']}")
    print(f"  Best val loss: {history['best_val_loss']:.4f}")
    print(f"  Total epochs:  {history['total_epochs']}")
    print(f"  Total time:    {history['total_time']:.1f}s")

    # Save feature stats
    feature_stats_save = {
        "mean": feature_stats["mean"].tolist(),
        "std": feature_stats["std"].tolist(),
    }
    with open(output_dir / "feature_stats.json", "w") as f:
        json.dump(feature_stats_save, f, indent=2)

    # Save training history
    history_save = {k: v for k, v in history.items() if k != "feature_stats"}
    with open(output_dir / "history.json", "w") as f:
        json.dump(history_save, f, indent=2)

    # Save metadata
    meta = {
        "phase": "pretrain_synthetic",
        "regime": regime.name,
        "data_dir": str(args.data_dir),
        "n_mice": len(mice_data),
        "mouse_ids": [m.mouse_id for m in mice_data],
        "n_train_sessions": len(train_sessions),
        "n_val_sessions": len(val_sessions),
        "input_size": input_size,
        "hidden_size": args.hidden_size,
        "num_layers": 2,
        "engagement_head": args.engagement_head,
        "engagement_weight": args.engagement_weight,
        "learning_rate": args.learning_rate,
        "max_epochs": args.max_epochs,
        "best_epoch": history["best_epoch"],
        "best_val_loss": history["best_val_loss"],
        "total_epochs": history["total_epochs"],
        "seed": args.seed,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Sanity check: evaluate on val set
    if args.n_rollouts > 0:
        print(f"\nRunning sanity check evaluation on {len(val_sessions)} val sessions...")
        rollout_config = RolloutConfig(reward_size=5.0)

        tf_errors = []
        rollout_errors = []

        for sess in val_sessions[:20]:  # cap at 20 for speed
            # Teacher-forced predictions
            preds = predict_session(model, sess, device, feature_stats=feature_stats)

            # Compute TF RMSE on spont
            spont_true = sess["spont"].astype(np.float32)
            tf_rmse = np.sqrt(np.mean((preds["p_spont"] - spont_true) ** 2))
            tf_errors.append(tf_rmse)

            # Rollout
            try:
                rollout_results = generative_rollout(
                    model=model,
                    session=sess,
                    regime=regime,
                    device=device,
                    n_rollouts=args.n_rollouts,
                    config=rollout_config,
                    seed=42,
                    feature_stats=feature_stats,
                )
                rollout_p_spont = np.mean(rollout_results["p_spont"], axis=0)
                ro_rmse = np.sqrt(np.mean((rollout_p_spont - spont_true) ** 2))
                rollout_errors.append(ro_rmse)
            except Exception as e:
                print(f"  Rollout failed for session {sess['session_idx']}: {e}")

        print(f"\n  TF RMSE (spont):      {np.mean(tf_errors):.4f} +/- {np.std(tf_errors):.4f}")
        if rollout_errors:
            print(f"  Rollout RMSE (spont): {np.mean(rollout_errors):.4f} +/- {np.std(rollout_errors):.4f}")

    print(f"\nPretrained model saved to: {output_dir / 'best_model.pt'}")
    print(f"\nNext step:")
    print(f"  python scripts/07_train_lomo.py \\")
    print(f"    --pretrained-model {output_dir / 'best_model.pt'} \\")
    print(f"    --engagement-head --engagement-weight 0.1 \\")
    print(f"    --output-dir runs/lomo_v5_pretrained --max-epochs 100 --n-jobs 8")


if __name__ == "__main__":
    main()
