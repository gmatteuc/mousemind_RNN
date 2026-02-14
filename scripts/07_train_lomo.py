"""
07_train_lomo.py
----------------
Leave-One-Mouse-Out (LOMO) cross-validation training.

For each of the N mice, trains ONE model on all other mice's data,
then predicts every session of the held-out mouse.

This gives honest out-of-sample predictions for every session with
only N training runs (instead of N_mice * N_sessions for LOSO).

Usage:
    python scripts/07_train_lomo.py --regime C --device cpu --n-jobs -1
    python scripts/07_train_lomo.py --regime C --device cpu --n-jobs 8 --max-epochs 50
    python scripts/07_train_lomo.py --regime C --device cuda --mice MG235 MG236
"""

import argparse
import json
import pickle
from pathlib import Path
from datetime import datetime
import sys
import numpy as np
import torch
from joblib import Parallel, delayed

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import load_all_mice
from licking_modeling.data.features import (
    create_feature_matrix,
    FeatureRegime,
    compute_session_summary,
    aggregate_session_summaries,
    add_zero_padding,
    compute_feature_stats,
    compute_stable_weight,
    get_h0_feature_indices,
    SESSION_LEVEL_FEATURES,
)
from licking_modeling.data.labels import create_label_arrays, compute_engagement_labels
from licking_modeling.models.gru_model import LickingGRU
from licking_modeling.models.training import train_model, predict_session
from licking_modeling.models.generative_rollout import generative_rollout, RolloutConfig
from licking_modeling.config import Config


def prepare_sessions_for_mouse(mouse, regime, reward_size=5.0):
    """Prepare all sessions for a single mouse with correct feature ordering."""
    sessions = []
    summaries = []

    # Compute per-mouse stable weight for thirst_fraction
    stable_weight = compute_stable_weight(mouse)

    for session in mouse.sessions:
        labels = create_label_arrays(session)

        # Previous session summary = last session only (not aggregate)
        prev_session_summary = summaries[-1] if summaries else None
        # Aggregate of ALL previous sessions
        prev_all_summary = aggregate_session_summaries(summaries) if summaries else None

        features, feature_names = create_feature_matrix(
            session, regime,
            stable_weight=stable_weight,
            reward_size=reward_size,
            prev_session_summary=prev_session_summary,
            prev_all_summary=prev_all_summary,
        )

        # Extract h0 feature indices and values (session-level features from trial 0)
        h0_indices = get_h0_feature_indices(feature_names)
        h0_features = features[0, h0_indices].copy()

        # Compute engagement labels (1 = engaged, 0 = disengaged after last lick)
        engaged = compute_engagement_labels(labels["spont"], labels["response"])

        sess_dict = {
            "mouse_id": mouse.mouse_id,
            "session_idx": session.session_idx,
            "initial_weight": session.initial_weight,
            "stable_weight": stable_weight,
            "num_trials": session.num_trials,
            "features": features,
            "feature_names": feature_names,
            "h0_features": h0_features,
            "spont": labels["spont"],
            "response": labels["response"],
            "stimulus": labels["stimulus"],
            "engaged": engaged,
        }
        sessions.append(sess_dict)

        summary = compute_session_summary(session)
        summaries.append(summary)

    return sessions


def train_single_mouse_lomo(
    held_out_mouse_id: str,
    all_prepared_sessions: dict,
    config: Config,
    device_str: str,
    output_dir: Path,
    input_size: int,
    regime: FeatureRegime,
    n_rollouts: int = 10,
    n_padding: int = 0,
    engagement_head: bool = False,
    engagement_weight: float = 1.0,
    pretrained_state_dict: dict = None,
    finetune_lr: float = None,
    scheduled_sampling: bool = False,
    ss_p_max: float = 0.5,
    ss_warmup_epochs: int = 20,
):
    """
    Worker function: train one model with one mouse held out.

    Trains on all sessions from all mice EXCEPT held_out_mouse_id,
    then predicts every session of the held-out mouse.
    """
    # Prevent thread oversubscription in parallel workers
    torch.set_num_threads(1)

    device = torch.device(device_str)

    mouse_dir = output_dir / f"mouse_{held_out_mouse_id}"
    mouse_dir.mkdir(parents=True, exist_ok=True)

    # Check if already completed
    results_file = mouse_dir / "all_predictions.json"
    if results_file.exists():
        try:
            with open(results_file, "r") as f:
                existing = json.load(f)
            print(f"  [{held_out_mouse_id}] Skipping (already done)")
            return existing
        except Exception:
            pass  # recompute if read fails

    history = None  # will be set if training happens (not on resume)

    # Build training set: all sessions from all OTHER mice
    train_sessions = []
    for m_id, sessions in all_prepared_sessions.items():
        if m_id == held_out_mouse_id:
            continue
        train_sessions.extend(sessions)

    # Apply zero-padding to training sessions (teaches model to drive preds to 0)
    if n_padding > 0:
        train_sessions = [add_zero_padding(s, n_padding=n_padding) for s in train_sessions]

    # Check if we can resume from a saved checkpoint (training done, but predictions not saved)
    model_file = mouse_dir / "best_model.pt"
    resumed = False
    if model_file.exists() and not results_file.exists():
        try:
            print(f"  [{held_out_mouse_id}] Resuming from saved checkpoint (recomputing feature stats)...")

            # Recompute feature stats from training sessions (fast)
            feature_stats = compute_feature_stats(train_sessions)

            # Load the trained model
            model = LickingGRU(
                input_size=input_size,
                hidden_size=config.model.hidden_size,
                num_layers=config.model.num_layers,
                dropout=config.model.dropout,
                h0_input_size=len(SESSION_LEVEL_FEATURES),
                engagement_head=engagement_head,
            ).to(device)
            model.load_state_dict(torch.load(model_file, map_location=device, weights_only=False))

            # Save feature stats that were missing
            feature_stats_save = {
                "mean": feature_stats["mean"].tolist(),
                "std": feature_stats["std"].tolist(),
            }
            with open(mouse_dir / "feature_stats.json", "w") as f:
                json.dump(feature_stats_save, f, indent=2)

            print(f"  [{held_out_mouse_id}] Model loaded, skipping to predictions...")
            resumed = True
        except Exception as e:
            print(f"  [{held_out_mouse_id}] Failed to load checkpoint ({e}), retraining...")

    if not resumed:
        print(f"  [{held_out_mouse_id}] Building train/val sets...")

        # Split off 10% for validation (val also gets padding so loss is comparable)
        n_train = len(train_sessions)
        n_val = max(1, int(n_train * 0.1))

        rng = np.random.RandomState(config.training.seed)
        indices = rng.permutation(n_train)
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]

        train_subset = [train_sessions[i] for i in train_indices]
        val_subset = [train_sessions[i] for i in val_indices]

        print(f"  [{held_out_mouse_id}] Train: {len(train_subset)} sessions, Val: {len(val_subset)} sessions")

        # Create and train model
        model = LickingGRU(
            input_size=input_size,
            hidden_size=config.model.hidden_size,
            num_layers=config.model.num_layers,
            dropout=config.model.dropout,
            h0_input_size=len(SESSION_LEVEL_FEATURES),
            engagement_head=engagement_head,
        ).to(device)

        # Load pretrained weights if provided (Phase 2: fine-tuning)
        if pretrained_state_dict is not None:
            model.load_state_dict(pretrained_state_dict, strict=False)
            print(f"  [{held_out_mouse_id}] Loaded pretrained weights")

        train_config = {
            "batch_size": config.training.batch_size,
            "learning_rate": config.training.learning_rate,
            "weight_decay": config.training.weight_decay,
            "max_epochs": config.training.max_epochs,
            "early_stopping_patience": config.training.early_stopping_patience,
            "gradient_clip_norm": config.training.gradient_clip_norm,
            "engagement_weight": engagement_weight,
        }

        # Override learning rate for fine-tuning
        if finetune_lr is not None:
            train_config["learning_rate"] = finetune_lr

        print(f"  [{held_out_mouse_id}] Training (max {config.training.max_epochs} epochs, "
              f"lr={train_config['learning_rate']:.1e})...")

        history = train_model(
            model=model,
            train_sessions=train_subset,
            val_sessions=val_subset,
            config=train_config,
            device=device,
            checkpoint_dir=mouse_dir,
            verbose=False,
            scheduled_sampling=scheduled_sampling,
            ss_p_max=ss_p_max,
            ss_warmup_epochs=ss_warmup_epochs,
        )

        # Extract feature stats for normalization at inference time
        feature_stats = history["feature_stats"]

        # Save feature stats alongside model checkpoint
        feature_stats_save = {
            "mean": feature_stats["mean"].tolist(),
            "std": feature_stats["std"].tolist(),
        }
        with open(mouse_dir / "feature_stats.json", "w") as f:
            json.dump(feature_stats_save, f, indent=2)

        print(
            f"  [{held_out_mouse_id}] Done training: "
            f"best_epoch={history['best_epoch']}, "
            f"best_val_loss={history['best_val_loss']:.4f}, "
            f"total_epochs={history['total_epochs']}, "
            f"time={history['total_time']:.1f}s"
        )

    # Predict all sessions for the held-out mouse
    held_out_sessions = all_prepared_sessions[held_out_mouse_id]
    all_predictions = []

    rollout_config = RolloutConfig(reward_size=5.0, alpha=config.weight.alpha)

    for sess in held_out_sessions:
        predictions = predict_session(model, sess, device, feature_stats=feature_stats)

        # Generative rollout
        if n_rollouts > 0:
            rollout_results = generative_rollout(
                model=model,
                session=sess,
                regime=regime,
                device=device,
                n_rollouts=n_rollouts,
                config=rollout_config,
                seed=42,
                feature_stats=feature_stats,
            )
            rollout_p_spont = np.mean(rollout_results["p_spont"], axis=0).tolist()
            rollout_p_go = np.mean(rollout_results["p_go"], axis=0).tolist()
            rollout_p_nogo = np.mean(rollout_results["p_nogo"], axis=0).tolist()
            rollout_p_engaged = (
                np.mean(rollout_results["p_engaged"], axis=0).tolist()
                if "p_engaged" in rollout_results else []
            )
        else:
            rollout_p_spont = []
            rollout_p_go = []
            rollout_p_nogo = []
            rollout_p_engaged = []

        pred_dict = {
            "mouse_id": held_out_mouse_id,
            "session_idx": sess["session_idx"],
            "num_trials": sess["num_trials"],
            "p_spont": predictions["p_spont"].tolist(),
            "p_go": predictions["p_go"].tolist(),
            "p_nogo": predictions["p_nogo"].tolist(),
            "spont_true": sess["spont"].tolist(),
            "response_true": sess["response"].tolist(),
            "stimulus": sess["stimulus"].tolist(),
            "best_val_loss": history["best_val_loss"] if history else -1,
            "best_epoch": history["best_epoch"] if history else -1,
            "rollout_p_spont": rollout_p_spont,
            "rollout_p_go": rollout_p_go,
            "rollout_p_nogo": rollout_p_nogo,
            "rollout_p_engaged": rollout_p_engaged,
        }
        if "p_engaged" in predictions:
            pred_dict["p_engaged"] = predictions["p_engaged"].tolist()
        all_predictions.append(pred_dict)

    # Save per-mouse results
    with open(results_file, "w") as f:
        json.dump(all_predictions, f, indent=2)

    # Save training history (exclude feature_stats which has numpy arrays)
    if history is not None:
        history_save = {k: v for k, v in history.items() if k != "feature_stats"}
        with open(mouse_dir / "history.json", "w") as f:
            json.dump(history_save, f, indent=2)

    print(f"  [{held_out_mouse_id}] Saved {len(all_predictions)} session predictions")
    return all_predictions


def main():
    parser = argparse.ArgumentParser(description="LOMO cross-validation training")
    parser.add_argument("--regime", type=str, default="C", choices=["A", "B", "C"],
                        help="Feature regime")
    parser.add_argument("--data-dir", type=str, default="q_model_data",
                        help="Directory containing pkl files")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--mice", nargs="+", help="Limit to specific mice")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device to use (cuda/cpu). Use 'cpu' for parallel runs.")
    parser.add_argument("--max-epochs", type=int, default=50, help="Maximum training epochs")
    parser.add_argument("--hidden-size", type=int, default=64, help="GRU hidden size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="Number of parallel jobs (-1 for all cores, 1 for sequential)")
    parser.add_argument("--n-rollouts", type=int, default=10,
                        help="Number of generative rollouts per session (0 to skip)")
    parser.add_argument("--n-padding", type=int, default=0,
                        help="Zero-padding trials appended after each training session (0 to disable)")
    parser.add_argument("--engagement-head", action="store_true", default=False,
                        help="Add P(engaged) head that gates all behavioral outputs")
    parser.add_argument("--engagement-weight", type=float, default=1.0,
                        help="Weight for engagement BCE loss (default 1.0)")
    parser.add_argument("--pretrained-model", type=str, default=None,
                        help="Path to pretrained model checkpoint (best_model.pt) for fine-tuning")
    parser.add_argument("--finetune-lr", type=float, default=None,
                        help="Fine-tuning learning rate (default: base_lr/10 when pretrained)")
    parser.add_argument("--scheduled-sampling", action="store_true", default=False,
                        help="Enable scheduled sampling (on-policy training)")
    parser.add_argument("--ss-p-max", type=float, default=0.5,
                        help="Max sampling probability for scheduled sampling (default 0.5)")
    parser.add_argument("--ss-warmup-epochs", type=int, default=20,
                        help="Epochs to linearly ramp p_sample from 0 to ss-p-max (default 20)")
    args = parser.parse_args()

    regime = FeatureRegime[args.regime]
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("runs") / f"lomo_{timestamp}_regime{args.regime}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Leave-One-Mouse-Out (LOMO) Cross-Validation ===")
    print(f"Output: {output_dir}")
    print(f"Device: {args.device}")
    print(f"Regime: {regime.name}")
    print(f"Max epochs: {args.max_epochs}")
    print(f"Parallel jobs: {args.n_jobs}")
    print(f"Rollouts per session: {args.n_rollouts}")
    print(f"Zero-padding trials: {args.n_padding}")
    if args.pretrained_model:
        print(f"Pretrained model: {args.pretrained_model}")
    if args.scheduled_sampling:
        print(f"Scheduled sampling: p_max={args.ss_p_max}, warmup={args.ss_warmup_epochs} epochs")

    # Load data
    print("\nLoading data...")
    mice_data = load_all_mice(Path(args.data_dir), exclude_synthetic=True)
    print(f"Loaded {len(mice_data)} mice")

    # Filter mice if specified
    if args.mice:
        mice_data = [m for m in mice_data if m.mouse_id in args.mice]
        print(f"Filtered to {len(mice_data)} mice: {[m.mouse_id for m in mice_data]}")

    # Show data summary
    total_sessions = sum(m.num_sessions for m in mice_data)
    print(f"\nData summary:")
    for m in mice_data:
        total_trials = sum(s.num_trials for s in m.sessions)
        print(f"  {m.mouse_id}: {m.num_sessions} sessions, {total_trials} trials")
    print(f"  Total: {len(mice_data)} mice, {total_sessions} sessions")
    print(f"  Training runs needed: {len(mice_data)} (one per held-out mouse)")

    # Create config
    config = Config()
    config.feature_regime = regime
    config.model.hidden_size = args.hidden_size
    config.training.max_epochs = args.max_epochs
    config.training.seed = args.seed
    config.save_json(output_dir / "config.json")

    # Pre-compute features for ALL mice once (shared across workers)
    print("\nPreparing features for all mice...")
    all_prepared_sessions = {}
    for mouse in mice_data:
        all_prepared_sessions[mouse.mouse_id] = prepare_sessions_for_mouse(mouse, regime)
    print("Features ready.")

    # Get input size
    first_mouse_id = list(all_prepared_sessions.keys())[0]
    input_size = all_prepared_sessions[first_mouse_id][0]["features"].shape[1]
    print(f"Input feature size: {input_size}")

    # Load pretrained model if specified (for fine-tuning)
    pretrained_state_dict = None
    finetune_lr = args.finetune_lr
    if args.pretrained_model:
        pretrained_path = Path(args.pretrained_model)
        print(f"\nLoading pretrained model from {pretrained_path}...")
        pretrained_state_dict = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        print(f"Pretrained model loaded ({len(pretrained_state_dict)} parameter tensors)")
        # Default fine-tuning LR: base_lr / 10
        if finetune_lr is None:
            finetune_lr = config.training.learning_rate / 10.0
        print(f"Fine-tuning LR: {finetune_lr:.1e}")

    # Save metadata
    meta = {
        "method": "LOMO",
        "regime": regime.name,
        "n_mice": len(mice_data),
        "mouse_ids": [m.mouse_id for m in mice_data],
        "total_sessions": total_sessions,
        "n_training_runs": len(mice_data),
        "device": args.device,
        "max_epochs": args.max_epochs,
        "n_rollouts": args.n_rollouts,
        "hidden_size": args.hidden_size,
        "n_padding": args.n_padding,
        "engagement_head": args.engagement_head,
        "engagement_weight": args.engagement_weight,
        "pretrained_model": str(args.pretrained_model) if args.pretrained_model else None,
        "finetune_lr": finetune_lr,
        "is_finetuned": args.pretrained_model is not None,
        "scheduled_sampling": args.scheduled_sampling,
        "ss_p_max": args.ss_p_max if args.scheduled_sampling else None,
        "ss_warmup_epochs": args.ss_warmup_epochs if args.scheduled_sampling else None,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Run LOMO for each mouse (parallelized)
    mouse_ids = [m.mouse_id for m in mice_data]

    print(f"\nStarting {len(mouse_ids)} LOMO training runs...")
    print(f"{'='*60}")

    all_results_list = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(train_single_mouse_lomo)(
            held_out_mouse_id=mid,
            all_prepared_sessions=all_prepared_sessions,
            config=config,
            device_str=args.device,
            output_dir=output_dir,
            input_size=input_size,
            regime=regime,
            n_rollouts=args.n_rollouts,
            n_padding=args.n_padding,
            engagement_head=args.engagement_head,
            engagement_weight=args.engagement_weight,
            pretrained_state_dict=pretrained_state_dict,
            finetune_lr=finetune_lr,
            scheduled_sampling=args.scheduled_sampling,
            ss_p_max=args.ss_p_max,
            ss_warmup_epochs=args.ss_warmup_epochs,
        )
        for mid in mouse_ids
    )

    # Assemble combined results (same format as LOSO for compatibility)
    all_results = {}
    for mid, preds in zip(mouse_ids, all_results_list):
        all_results[mid] = preds

    with open(output_dir / "all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"LOMO training complete!")
    print(f"Results saved to {output_dir}")
    print(f"{'='*60}")

    # Print per-mouse summary
    print(f"\nPer-mouse summary:")
    for mid in mouse_ids:
        preds = all_results[mid]
        n_sess = len(preds)
        val_loss = preds[0]["best_val_loss"] if preds else float("nan")
        best_ep = preds[0]["best_epoch"] if preds else -1
        print(f"  {mid}: {n_sess} sessions predicted, val_loss={val_loss:.4f}, best_epoch={best_ep}")

    print(f"\nNext step: python scripts/08_evaluate_lomo.py --lomo-dir {output_dir}")


if __name__ == "__main__":
    main()
