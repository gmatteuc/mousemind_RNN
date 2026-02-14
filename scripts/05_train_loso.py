"""
05_train_loso.py
----------------
Leave-One-Session-Out (LOSO) cross-validation training.

For each mouse, trains N models where N = number of sessions for that mouse.
Each model excludes exactly one session, which becomes the test set.

This gives honest out-of-sample predictions for every session.

Usage:
    python scripts/05_train_loso.py --regime B --device cuda
    python scripts/05_train_loso.py --regime C --device cuda --mice MG235 MG236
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
)
from licking_modeling.data.labels import create_label_arrays
from licking_modeling.models.gru_model import LickingGRU
from licking_modeling.models.training import train_model, predict_session
from licking_modeling.models.generative_rollout import generative_rollout, RolloutConfig
from licking_modeling.config import Config


def prepare_sessions_for_mouse(mouse, regime, alpha=1.0, reward_size=5.0):
    """Prepare all sessions for a single mouse with correct feature ordering."""
    sessions = []
    summaries = []

    for session in mouse.sessions:
        labels = create_label_arrays(session)
        prev_summary = aggregate_session_summaries(summaries) if summaries else None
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

        summary = compute_session_summary(session)
        summaries.append(summary)

    return sessions


def prepare_all_sessions(mice_data, regime, alpha=1.0, reward_size=5.0):
    """Prepare sessions for all mice."""
    all_sessions = []
    for mouse in mice_data:
        mouse_sessions = prepare_sessions_for_mouse(mouse, regime, alpha, reward_size)
        all_sessions.extend(mouse_sessions)
    return all_sessions


def train_single_session_loso(
    held_out_idx: int,
    mouse_id: str,
    target_sessions: list,
    all_prepared_sessions: dict,
    train_mode: str,
    config: Config,
    device: str,
    mouse_dir: Path,
    input_size: int,
    regime: FeatureRegime,
):
    """Worker function for parallel training."""
    # Re-initialize device inside worker (sometimes needed for CUDA, definitely for CPU parallel)
    
    # CRITICAL: Prevent thread oversubscription. 
    # If starting 8 workers and each tries to use 8 threads, we get 64 threads on 8 cores -> Thrashing.
    torch.set_num_threads(1)
    
    device = torch.device(device)
    
    session_dir = mouse_dir / f"session_{held_out_idx}_heldout"
    session_dir.mkdir(parents=True, exist_ok=True)

    # Check if exists
    if (session_dir / "predictions.json").exists():
        # Load and return existing
        try:
            with open(session_dir / "predictions.json", "r") as f:
                return json.load(f)
        except:
            pass # recompute if read fails

    # Create training set
    train_sessions = []
    for m_id, sessions in all_prepared_sessions.items():
        # If mouse_specific, skip other mice
        if train_mode == "mouse_specific" and m_id != mouse_id:
            continue

        for sess_idx, sess in enumerate(sessions):
            # Skip the held-out session from target mouse
            if m_id == mouse_id and sess_idx == held_out_idx:
                continue
            train_sessions.append(sess)

    # Create validation set (10% of training data)
    n_train = len(train_sessions)
    n_val = max(1, int(n_train * 0.1))

    # Shuffle and split
    # Local seed for reproducibility of this fold
    rng = np.random.RandomState(config.training.seed + held_out_idx)
    indices = rng.permutation(n_train)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    train_subset = [train_sessions[i] for i in train_indices]
    val_subset = [train_sessions[i] for i in val_indices]

    # Create and train model
    model = LickingGRU(
        input_size=input_size,
        hidden_size=config.model.hidden_size,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
    ).to(device)

    train_config = {
        "batch_size": config.training.batch_size,
        "learning_rate": config.training.learning_rate,
        "weight_decay": config.training.weight_decay,
        "max_epochs": config.training.max_epochs,
        "early_stopping_patience": config.training.early_stopping_patience,
        "gradient_clip_norm": config.training.gradient_clip_norm,
    }

    history = train_model(
        model=model,
        train_sessions=train_subset,
        val_sessions=val_subset,
        config=train_config,
        device=device,
        checkpoint_dir=session_dir,
        verbose=False,
    )

    # Get predictions for held-out session
    held_out_session = target_sessions[held_out_idx]
    predictions = predict_session(model, held_out_session, device)

    # Also run generative rollout
    rollout_config = RolloutConfig(reward_size=5.0, alpha=config.weight.alpha)
    rollout_results = generative_rollout(
        model=model,
        session=held_out_session,
        regime=regime,
        device=device,
        n_rollouts=20,
        config=rollout_config,
        seed=42,
    )

    # Store predictions
    pred_dict = {
        "mouse_id": mouse_id,
        "session_idx": held_out_idx,
        "num_trials": held_out_session["num_trials"],
        "p_spont": predictions["p_spont"].tolist(),
        "p_go": predictions["p_go"].tolist(),
        "p_nogo": predictions["p_nogo"].tolist(),
        "spont_true": held_out_session["spont"].tolist(),
        "response_true": held_out_session["response"].tolist(),
        "stimulus": held_out_session["stimulus"].tolist(),
        "best_val_loss": history["best_val_loss"],
        "best_epoch": history["best_epoch"],
        # Generative rollout (mean across rollouts)
        "rollout_p_spont": np.mean(rollout_results["p_spont"], axis=0).tolist(),
        "rollout_p_go": np.mean(rollout_results["p_go"], axis=0).tolist(),
        "rollout_p_nogo": np.mean(rollout_results["p_nogo"], axis=0).tolist(),
    }

    # Save session-specific results
    with open(session_dir / "predictions.json", "w") as f:
        json.dump(pred_dict, f, indent=2)

    # Save model
    # torch.save(model.state_dict(), session_dir / "model.pt") # Optional: save space if not needed

    return pred_dict


def train_loso_for_mouse(
    mouse_id: str,
    all_mice_data: list,
    regime: FeatureRegime,
    config: Config,
    device: torch.device,
    output_dir: Path,
    verbose: bool = True,
    train_mode: str = "global",
    n_jobs: int = 1,
):
    """
    Train LOSO models for a single mouse.
    """
    # Find the target mouse
    target_mouse = None
    for mouse in all_mice_data:
        if mouse.mouse_id == mouse_id:
            target_mouse = mouse
            break

    if target_mouse is None:
        raise ValueError(f"Mouse {mouse_id} not found")

    n_sessions = target_mouse.num_sessions
    mouse_dir = output_dir / f"mouse_{mouse_id}"
    mouse_dir.mkdir(parents=True, exist_ok=True)

    # Pre-calculate features for ALL mice once (to pass to workers)
    # Note: Ideally this is done once in main(), but doing it here is safer for the refactor 
    # without changing main() too much. However, for efficiency, we really should cache it.
    # For now, let's prepare the dict here.
    
    all_prepared_sessions = {}
    for mouse in all_mice_data:
        all_prepared_sessions[mouse.mouse_id] = prepare_sessions_for_mouse(mouse, regime)
    
    target_sessions = all_prepared_sessions[mouse_id]

    # Get input size from first session
    input_size = target_sessions[0]["features"].shape[1]

    if verbose:
        print(f"  Training {n_sessions} LOSO folds (Parallel n_jobs={n_jobs})...")

    # Parallel Execution
    device_str = str(device)
    
    all_predictions = Parallel(n_jobs=n_jobs)(
        delayed(train_single_session_loso)(
            held_out_idx=i,
            mouse_id=mouse_id,
            target_sessions=target_sessions,
            all_prepared_sessions=all_prepared_sessions,
            train_mode=train_mode,
            config=config,
            device=device_str,
            mouse_dir=mouse_dir,
            input_size=input_size,
            regime=regime
        ) for i in range(n_sessions)
    )

    # Save combined predictions for this mouse
    with open(mouse_dir / "all_predictions.json", "w") as f:
        json.dump(all_predictions, f, indent=2)

    return all_predictions


def main():
    parser = argparse.ArgumentParser(description="LOSO cross-validation training")
    parser.add_argument("--regime", type=str, default="B", choices=["A", "B", "C"],
                        help="Feature regime")
    parser.add_argument("--data-dir", type=str, default="q_model_data",
                        help="Directory containing pkl files")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--mice", nargs="+", help="Limit to specific mice")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already computed sessions")
    parser.add_argument("--train-mode", type=str, default="global", choices=["global", "mouse_specific"],
                        help="Training scope: 'global' (all mice) or 'mouse_specific' (only target mouse)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use (cuda/cpu)")
    parser.add_argument("--max-epochs", type=int, default=100, help="Maximum training epochs")
    parser.add_argument("--hidden-size", type=int, default=64, help="GRU hidden size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of parallel jobs (-1 for all cores)")
    args = parser.parse_args()

    regime = FeatureRegime[args.regime]
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device(args.device)
    regime = FeatureRegime[args.regime]

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("runs") / f"loso_{timestamp}_{args.train_mode}_regime{args.regime}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Device: {device}")
    print(f"Regime: {regime.name}")
    print(f"Train Mode: {args.train_mode}")

    # Load data
    print("\nLoading data...")
    mice_data = load_all_mice(Path(args.data_dir), exclude_synthetic=True)
    print(f"Loaded {len(mice_data)} mice")

    # Filter mice if specified
    if args.mice:
        mice_data = [m for m in mice_data if m.mouse_id in args.mice]
        print(f"Filtered to {len(mice_data)} mice: {[m.mouse_id for m in mice_data]}")

    # Create config
    config = Config()
    config.feature_regime = regime
    config.model.hidden_size = args.hidden_size
    config.training.max_epochs = args.max_epochs
    config.training.seed = args.seed
    config.save_json(output_dir / "config.json")

    # Train LOSO for each mouse
    all_results = {}
    total_sessions = sum(m.num_sessions for m in mice_data)
    completed = 0

    for mouse in mice_data:
        print(f"\n{'='*60}")
        print(f"Processing {mouse.mouse_id} ({mouse.num_sessions} sessions)")
        print(f"{'='*60}")

        predictions = train_loso_for_mouse(
            mouse_id=mouse.mouse_id,
            all_mice_data=mice_data,
            regime=regime,
            config=config,
            device=device,
            output_dir=output_dir,
            verbose=True,
            train_mode=args.train_mode,
            n_jobs=args.n_jobs
        )

        all_results[mouse.mouse_id] = predictions
        completed += mouse.num_sessions
        print(f"\nProgress: {completed}/{total_sessions} sessions completed")

    # Save combined results
    with open(output_dir / "all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"LOSO training complete!")
    print(f"Results saved to {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
