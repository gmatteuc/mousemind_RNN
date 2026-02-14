"""
12_evaluate_pretrain.py
-----------------------
Evaluate pretrained model on synthetic data.

Generates teacher-forced + rollout predictions for each synthetic mouse,
saves them in the same format as LOMO results, then calls 08_evaluate_lomo.py
for visualization.

Usage:
    python scripts/12_evaluate_pretrain.py --pretrain-dir runs/pretrain_synthetic --data-dir synthetic_q_data
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "scripts"))

from licking_modeling.data.loader import load_all_mice
from licking_modeling.data.features import FeatureRegime, SESSION_LEVEL_FEATURES
from licking_modeling.models.gru_model import LickingGRU
from licking_modeling.models.training import predict_session
from licking_modeling.models.generative_rollout import generative_rollout, RolloutConfig

# Reuse prepare_sessions_for_mouse from 07
import importlib.util
spec = importlib.util.spec_from_file_location(
    "train_lomo", project_root / "scripts" / "07_train_lomo.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
prepare_sessions_for_mouse = mod.prepare_sessions_for_mouse


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained model on synthetic data"
    )
    parser.add_argument(
        "--pretrain-dir", type=str, default="runs/pretrain_synthetic",
        help="Directory containing pretrained model"
    )
    parser.add_argument(
        "--data-dir", type=str, default="synthetic_q_data",
        help="Directory containing synthetic pkl files"
    )
    parser.add_argument(
        "--regime", type=str, default="C", choices=["A", "B", "C"],
    )
    parser.add_argument(
        "--n-rollouts", type=int, default=5,
        help="Number of rollouts per session"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
    )
    parser.add_argument(
        "--max-sessions-per-mouse", type=int, default=20,
        help="Cap sessions per mouse for speed (0 = all)"
    )
    args = parser.parse_args()

    pretrain_dir = Path(args.pretrain_dir)
    data_dir = Path(args.data_dir)
    regime = FeatureRegime[args.regime]
    device = torch.device(args.device)

    # Load metadata
    meta_path = pretrain_dir / "metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)

    print(f"=== Evaluate Pretrained Model on Synthetic Data ===")
    print(f"Pretrain dir: {pretrain_dir}")
    print(f"Data dir:     {data_dir}")
    print(f"N rollouts:   {args.n_rollouts}")

    # Load feature stats
    with open(pretrain_dir / "feature_stats.json") as f:
        fs = json.load(f)
    feature_stats = {
        "mean": np.array(fs["mean"], dtype=np.float32),
        "std": np.array(fs["std"], dtype=np.float32),
    }

    # Load model
    model = LickingGRU(
        input_size=meta["input_size"],
        hidden_size=meta["hidden_size"],
        num_layers=meta["num_layers"],
        h0_input_size=len(SESSION_LEVEL_FEATURES),
        engagement_head=meta.get("engagement_head", False),
    ).to(device)

    ckpt = torch.load(pretrain_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    # Load synthetic data
    mice_data = load_all_mice(data_dir, exclude_synthetic=False)
    print(f"Loaded {len(mice_data)} mice")

    rollout_config = RolloutConfig(reward_size=5.0)

    # Generate predictions per mouse
    all_results = {}

    for mi, mouse in enumerate(mice_data):
        mid = mouse.mouse_id
        sessions = prepare_sessions_for_mouse(mouse, regime)

        cap = args.max_sessions_per_mouse
        if cap > 0 and len(sessions) > cap:
            sessions = sessions[:cap]

        print(f"\n[{mi+1}/{len(mice_data)}] {mid}: {len(sessions)} sessions")

        mouse_preds = []
        for si, sess in enumerate(sessions):
            # Teacher-forced
            predictions = predict_session(model, sess, device, feature_stats=feature_stats)

            # Rollout
            rollout_p_go = []
            rollout_p_nogo = []
            rollout_p_spont = []
            rollout_p_engaged = []

            if args.n_rollouts > 0:
                try:
                    rollout_results = generative_rollout(
                        model=model,
                        session=sess,
                        regime=regime,
                        device=device,
                        n_rollouts=args.n_rollouts,
                        config=rollout_config,
                        seed=42 + si,
                        feature_stats=feature_stats,
                    )
                    rollout_p_go = np.mean(rollout_results["p_go"], axis=0).tolist()
                    rollout_p_nogo = np.mean(rollout_results["p_nogo"], axis=0).tolist()
                    rollout_p_spont = np.mean(rollout_results["p_spont"], axis=0).tolist()
                    if "p_engaged" in rollout_results:
                        rollout_p_engaged = np.mean(rollout_results["p_engaged"], axis=0).tolist()
                except Exception as e:
                    print(f"  WARNING: Rollout failed for S{sess['session_idx']}: {e}")

            pred_dict = {
                "mouse_id": mid,
                "session_idx": sess["session_idx"],
                "num_trials": sess["num_trials"],
                "p_spont": predictions["p_spont"].tolist(),
                "p_go": predictions["p_go"].tolist(),
                "p_nogo": predictions["p_nogo"].tolist(),
                "spont_true": sess["spont"].tolist(),
                "response_true": sess["response"].tolist(),
                "stimulus": sess["stimulus"].tolist(),
                "best_val_loss": meta.get("best_val_loss", -1),
                "best_epoch": meta.get("best_epoch", -1),
                "rollout_p_spont": rollout_p_spont,
                "rollout_p_go": rollout_p_go,
                "rollout_p_nogo": rollout_p_nogo,
                "rollout_p_engaged": rollout_p_engaged,
            }
            if "p_engaged" in predictions:
                pred_dict["p_engaged"] = predictions["p_engaged"].tolist()

            mouse_preds.append(pred_dict)

            if (si + 1) % 10 == 0:
                print(f"  {si+1}/{len(sessions)} sessions done")

        all_results[mid] = mouse_preds
        print(f"  Done: {len(mouse_preds)} sessions")

    # Save in LOMO format
    results_path = pretrain_dir / "all_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f)
    print(f"\nPredictions saved to {results_path}")

    # Run 08_evaluate_lomo.py
    print(f"\n{'='*60}")
    print("Running evaluation & visualization...")
    print(f"{'='*60}")
    import subprocess
    subprocess.run([
        sys.executable,
        str(project_root / "scripts" / "08_evaluate_lomo.py"),
        "--lomo-dir", str(pretrain_dir),
        "--data-dir", str(data_dir),
        "--method-label", "Pretrain",
    ])


if __name__ == "__main__":
    main()
