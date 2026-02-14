"""
01_inspect_and_build_dataset.py
-------------------------------
Load raw .pkl files, inspect structure, and create canonical dataset.

Usage:
    python scripts/01_inspect_and_build_dataset.py [--data-dir DATA_DIR] [--output-dir OUTPUT_DIR]
"""

import argparse
import pickle
from pathlib import Path
import sys

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import (
    load_mouse_data,
    load_all_mice,
    create_canonical_dataset,
    validate_mouse_data,
)
from licking_modeling.data.labels import create_label_arrays, validate_labels
from licking_modeling.data.features import (
    create_feature_matrix,
    compute_weight_dynamics,
    FeatureRegime,
)
from licking_modeling.config import Config, get_default_config


def main():
    parser = argparse.ArgumentParser(description="Build canonical dataset from pkl files")
    parser.add_argument("--data-dir", type=str, default="q_model_data",
                        help="Directory containing pkl files")
    parser.add_argument("--output-dir", type=str, default="processed_data",
                        help="Directory to save processed data")
    parser.add_argument("--verbose", action="store_true", help="Print detailed info")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {data_dir}")
    print("=" * 60)

    # load all mice
    mice_data = load_all_mice(data_dir, exclude_synthetic=True)
    print(f"Loaded {len(mice_data)} mice")

    # validate and summarize
    total_sessions = 0
    total_trials = 0
    all_sessions = []

    for mouse in mice_data:
        print(f"\n{mouse.mouse_id}:")
        print(f"  Sessions: {mouse.num_sessions}")
        print(f"  Total trials: {mouse.total_trials}")

        # validate
        errors = validate_mouse_data(mouse)
        if errors:
            print(f"  Validation errors: {len(errors)}")
            if args.verbose:
                for e in errors[:5]:
                    print(f"    - {e}")
        else:
            print(f"  Validation: OK")

        # process sessions
        for session in mouse.sessions:
            # create labels
            labels = create_label_arrays(session)
            label_errors = validate_labels(labels)
            if label_errors and args.verbose:
                print(f"    Session {session.session_idx} label errors: {label_errors}")

            # create features for all regimes
            for regime in FeatureRegime:
                features, feature_names = create_feature_matrix(
                    session, regime, alpha=1.0, reward_size=5.0
                )
                if args.verbose and session.session_idx == 0 and regime == FeatureRegime.A:
                    print(f"    Features ({regime.name}): {len(feature_names)} dims")
                    print(f"      Names: {feature_names[:5]}...")

            # compute weight dynamics
            weight_dyn = compute_weight_dynamics(session, alpha=1.0, reward_size=5.0)

            # store processed session
            features_a, names_a = create_feature_matrix(session, FeatureRegime.A)
            features_b, names_b = create_feature_matrix(session, FeatureRegime.B)
            features_c, names_c = create_feature_matrix(session, FeatureRegime.C)

            session_dict = {
                "mouse_id": mouse.mouse_id,
                "session_idx": session.session_idx,
                "initial_weight": session.initial_weight,
                "num_trials": session.num_trials,
                "spont": labels["spont"].tolist(),
                "response": labels["response"].tolist(),
                "stimulus": labels["stimulus"].tolist(),
                "features_A": features_a.tolist(),
                "features_B": features_b.tolist(),
                "features_C": features_c.tolist(),
                "feature_names_A": names_a,
                "feature_names_B": names_b,
                "feature_names_C": names_c,
                "cumulative_water": weight_dyn["cumulative_water"].tolist(),
                "effective_weight": weight_dyn["effective_weight"].tolist(),
            }
            all_sessions.append(session_dict)

        total_sessions += mouse.num_sessions
        total_trials += mouse.total_trials

    print("\n" + "=" * 60)
    print(f"Total: {len(mice_data)} mice, {total_sessions} sessions, {total_trials} trials")

    # save canonical dataset
    canonical_path = output_dir / "canonical_dataset.pkl"
    print(f"\nSaving canonical dataset to {canonical_path}")

    dataset = {
        "sessions": all_sessions,
        "metadata": {
            "num_mice": len(mice_data),
            "num_sessions": total_sessions,
            "num_trials": total_trials,
            "mouse_ids": [m.mouse_id for m in mice_data],
        }
    }

    with open(canonical_path, "wb") as f:
        pickle.dump(dataset, f)

    # also save per-mouse data
    for mouse in mice_data:
        mouse_sessions = [s for s in all_sessions if s["mouse_id"] == mouse.mouse_id]
        mouse_path = output_dir / f"{mouse.mouse_id}_processed.pkl"
        with open(mouse_path, "wb") as f:
            pickle.dump({"sessions": mouse_sessions, "mouse_id": mouse.mouse_id}, f)

    print(f"Saved {len(mice_data)} per-mouse files")
    print("\nDone!")


if __name__ == "__main__":
    main()
