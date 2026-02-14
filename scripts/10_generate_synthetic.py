"""
10_generate_synthetic.py
------------------------
Generate synthetic behavioral data from fitted Q-learner parameters.

For each mouse with fitted Q-learner params, generates N synthetic sessions
and saves them as pickle files loadable by the standard data pipeline.
Also produces 4-panel visualization PNGs for each mouse.

Usage:
    python scripts/10_generate_synthetic.py --n-sessions 50
    python scripts/10_generate_synthetic.py --fit-dir <fit_results_dir> --mice MG235 MG236
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import load_mouse_data
from licking_modeling.data.synthetic import (
    generate_mouse_synthetic_data,
    reconstruct_agent_params,
    save_as_pkl,
)
from licking_modeling.q_learner.visualization import visualize_all_sampled_sessions


DEFAULT_FIT_DIR = "mousemind-q_codebase/q_model_output/automated_fit/bk_20260211"


def find_fit_result(fit_dir: Path, mouse_id: str) -> Path:
    """Find the latest fit result pickle for a mouse."""
    patterns = [
        f"{mouse_id}_automated_fit_rmse_*.pkl",
        f"*{mouse_id}*fit_result*.pkl",
        f"{mouse_id}*.pkl",
        f"*{mouse_id}*.pkl",
    ]
    for pattern in patterns:
        matches = sorted(fit_dir.glob(pattern))
        if matches:
            return matches[-1]  # latest by name

    raise FileNotFoundError(
        f"No fit result found for {mouse_id} in {fit_dir}. "
        f"Tried patterns: {patterns}"
    )


def unwrap_fit_result(pkl_data):
    """
    Unwrap the nested pkl format from bk_20260211.

    The pkls have structure: {mouse, fit_result: {...}, sessions_data, ...}.
    We need just the fit_result dict inside.
    If the pkl is already a flat fit_result (has 'fitted_values' directly), return as-is.
    """
    if "fit_result" in pkl_data and isinstance(pkl_data["fit_result"], dict):
        return pkl_data["fit_result"]
    # Already a flat fit_result dict
    if "fitted_values" in pkl_data and "fixed_params" in pkl_data:
        return pkl_data
    raise ValueError(
        f"Unrecognized pkl format. Keys: {list(pkl_data.keys())}. "
        "Expected either nested {fit_result: {...}} or flat {fitted_values, fixed_params}."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic data from fitted Q-learner parameters"
    )
    parser.add_argument(
        "--fit-dir", type=str, default=DEFAULT_FIT_DIR,
        help=f"Directory containing fitted Q-learner parameter pickles (default: {DEFAULT_FIT_DIR})"
    )
    parser.add_argument(
        "--data-dir", type=str, default="q_model_data",
        help="Directory containing real mouse data pkls (for task_settings, trial counts, weight ranges)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="synthetic_q_data",
        help="Output directory for synthetic pkl files"
    )
    parser.add_argument(
        "--n-sessions", type=int, default=50,
        help="Number of synthetic sessions per mouse"
    )
    parser.add_argument(
        "--mice", nargs="+", default=None,
        help="Limit to specific mouse IDs (default: all mice with fitted params)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--no-viz", action="store_true",
        help="Skip visualization generation"
    )
    args = parser.parse_args()

    fit_dir = Path(args.fit_dir)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    print(f"=== Synthetic Data Generation from Q-Learner ===")
    print(f"Fit dir:    {fit_dir}")
    print(f"Data dir:   {data_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Sessions:   {args.n_sessions}")
    print(f"Seed:       {args.seed}")

    # Discover mice from real data
    real_pkls = sorted(data_dir.glob("*.pkl"))
    real_pkls = [p for p in real_pkls if not p.stem.startswith("synthetic_data")]
    mouse_ids = [p.stem.replace("_q_model_data", "") for p in real_pkls]

    if args.mice:
        mouse_ids = [m for m in mouse_ids if m in args.mice]

    print(f"\nMice to process: {len(mouse_ids)}")
    print(f"  {mouse_ids}")

    # Process each mouse
    total_sessions = 0
    total_trials = 0
    successful = []
    failed = []

    for i, mouse_id in enumerate(mouse_ids):
        print(f"\n--- [{i+1}/{len(mouse_ids)}] {mouse_id} ---")

        # 1. Load real data for reference
        real_pkl_path = data_dir / f"{mouse_id}_q_model_data.pkl"
        try:
            real_data = load_mouse_data(real_pkl_path)
        except Exception as e:
            print(f"  ERROR loading real data: {e}")
            failed.append((mouse_id, str(e)))
            continue

        # Extract reference info from real data
        task_settings = real_data.task_settings
        real_trial_counts = [s.num_trials for s in real_data.sessions]
        real_weights = [s.initial_weight for s in real_data.sessions]
        weight_range = (min(real_weights), max(real_weights))

        print(f"  Real data: {len(real_data.sessions)} sessions, "
              f"trials/sess: {min(real_trial_counts)}-{max(real_trial_counts)}, "
              f"weights: {weight_range[0]:.1f}-{weight_range[1]:.1f}g")

        # 2. Load fitted Q-learner params
        try:
            fit_pkl_path = find_fit_result(fit_dir, mouse_id)
            print(f"  Fit result: {fit_pkl_path.name}")
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
            failed.append((mouse_id, str(e)))
            continue

        with open(fit_pkl_path, "rb") as f:
            pkl_data = pickle.load(f)

        # Unwrap nested pkl format
        try:
            fit_result = unwrap_fit_result(pkl_data)
        except ValueError as e:
            print(f"  ERROR: {e}")
            failed.append((mouse_id, str(e)))
            continue

        # Show key fitted params
        params = reconstruct_agent_params(fit_result, task_settings)
        print(f"  Fitted params: stable_weight={params.get('stable_weight', '?'):.1f}, "
              f"thirst_scale={params.get('thirst_scale', '?'):.2f}, "
              f"effort_scale={params.get('effort_scale', '?'):.3f}")

        # 3. Sample trial counts from real distribution
        rng = np.random.RandomState(args.seed + i)
        trial_counts = rng.choice(real_trial_counts, size=args.n_sessions, replace=True).tolist()

        # 4. Generate synthetic sessions
        try:
            sessions_data = generate_mouse_synthetic_data(
                fit_result=fit_result,
                task_settings=task_settings,
                num_sessions=args.n_sessions,
                trial_counts=trial_counts,
                weight_range=weight_range,
                seed=args.seed + i,
            )
        except Exception as e:
            print(f"  ERROR generating synthetic data: {e}")
            import traceback
            traceback.print_exc()
            failed.append((mouse_id, str(e)))
            continue

        # 5. Save as pkl
        weight_params = {
            "stable_weight": params.get("stable_weight", 25.0),
            "thirst_scale": params.get("thirst_scale", 1.0),
            "noise_std": 0.0,
        }
        filepath = save_as_pkl(
            sessions_data=sessions_data,
            task_settings=task_settings,
            true_params=params,
            mouse_id=mouse_id,
            output_path=output_dir,
            weight_params=weight_params,
        )

        n_trials = sum(len(s["trials"]) for s in sessions_data)
        print(f"  Generated: {len(sessions_data)} sessions, {n_trials} trials")
        print(f"  Saved: {filepath}")

        # 6. Visualization
        if not args.no_viz:
            viz_path = output_dir / f"{mouse_id}_synthetic_sessions.png"
            try:
                visualize_all_sampled_sessions(
                    sessions_data=sessions_data,
                    mouse_name=f"{mouse_id} (Synthetic, N={len(sessions_data)})",
                    save_path=str(viz_path),
                    show_plot=False,
                )
                print(f"  Visualization: {viz_path}")
            except Exception as e:
                print(f"  WARNING: Visualization failed: {e}")

        total_sessions += len(sessions_data)
        total_trials += n_trials
        successful.append(mouse_id)

    # Summary
    print(f"\n{'='*60}")
    print(f"Synthetic Data Generation Complete")
    print(f"{'='*60}")
    print(f"Successful: {len(successful)}/{len(mouse_ids)} mice")
    print(f"Total: {total_sessions} sessions, {total_trials} trials")
    print(f"Output: {output_dir}")

    if failed:
        print(f"\nFailed ({len(failed)}):")
        for mid, err in failed:
            print(f"  {mid}: {err}")

    # Save generation metadata
    meta = {
        "n_sessions_per_mouse": args.n_sessions,
        "seed": args.seed,
        "fit_dir": str(fit_dir),
        "data_dir": str(data_dir),
        "successful_mice": successful,
        "failed_mice": [m for m, _ in failed],
        "total_sessions": total_sessions,
        "total_trials": total_trials,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "generation_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nNext step: python scripts/11_pretrain_synthetic.py --data-dir {output_dir}")


if __name__ == "__main__":
    main()
