"""
synthetic.py
------------
Translation layer between fitted Q-learner parameters and the RNN training pipeline.

Converts fitted Q-model results into synthetic behavioral data that can be loaded
by the standard load_mouse_data() / load_all_mice() pipeline.
"""

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from licking_modeling.q_learner.simulation import generate_synthetic_data
from licking_modeling.q_learner.agent import QAgent, DiscreteEnvironment, QModel


def reconstruct_agent_params(fit_result: Dict[str, Any], task_settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reconstruct full agent parameter dict from a fit_result pickle.

    Merges fitted_values over fixed_params and reconstructs vector parameters
    (initial_q_0/1/2 -> initial_q: [v0, v1, v2]) and derived parameters
    (effort_scale + effort_ratio -> effort_cost).

    Args:
        fit_result: Dictionary from Q-learner fitting, containing
                    'fitted_values' and 'fixed_params'.
        task_settings: Task configuration dict (used for reference only).

    Returns:
        Dict of agent parameters suitable for generate_synthetic_data().
    """
    # Start from fixed params, override with fitted values
    params = dict(fit_result["fixed_params"])
    params.update(fit_result["fitted_values"])

    # Reconstruct vector parameters (initial_q, fitted_initial_weight)
    for vec_name in ["initial_q", "fitted_initial_weight"]:
        if vec_name not in params:
            vec = []
            i = 0
            while True:
                key = f"{vec_name}_{i}"
                if key in params:
                    vec.append(params.pop(key))
                    i += 1
                else:
                    break
            if vec:
                params[vec_name] = vec

    # Compute derived effort_cost from virtual params
    effort_scale = params.get("effort_scale", 0.2)
    effort_ratio = params.get("effort_ratio", 0.25)
    params["effort_cost"] = [
        effort_scale * effort_ratio,  # go effort
        effort_scale * effort_ratio,  # nogo effort
        effort_scale,                 # spont effort
    ]

    return params


def _run_warmup(params: Dict[str, Any], task_settings: Dict[str, Any],
                median_thirst: float, n_warmup: int = 5,
                trials_per_warmup: int = 500) -> Dict[str, Any]:
    """
    Run a short warmup to let Q-values converge from initial_q to learned values.

    Simulates n_warmup sessions at median_thirst with moving_q=True, then returns
    the final Q-values and avg_reward_rate as a dict to be injected into params
    for the real generation run.
    """
    warmup_data = generate_synthetic_data(
        true_agent_params=params,
        task_settings=task_settings,
        num_sessions=n_warmup,
        trials_per_session=trials_per_warmup,
        moving_thirst=False,
        moving_q=True,
        forced_thirst_schedule=[median_thirst] * n_warmup,
        weight_params=None,
        verbose=False,
    )
    # Extract final Q-values from the last trial of the last warmup session
    last_traj = warmup_data[-1]['full_trajectory']
    final_q = last_traj[-1]['q_values'].tolist()
    final_avg_r = last_traj[-1]['avg_reward_rate']
    return {"initial_q": final_q, "avg_reward_learning_rate_warmup": final_avg_r}


def _is_degenerate(session_data: Dict, low_threshold: float = 0.05,
                   high_threshold: float = 0.85) -> bool:
    """
    Check if a synthetic session is degenerate (nearly all licking or all silent).

    Returns True if the session should be rejected.
    """
    trials = session_data.get("trials", [])
    if not trials:
        return True
    actions = [t["action"] for t in trials]
    lick_rate = sum(actions) / len(actions)
    return lick_rate < low_threshold or lick_rate > high_threshold


def generate_mouse_synthetic_data(
    fit_result: Dict[str, Any],
    task_settings: Dict[str, Any],
    num_sessions: int = 50,
    trial_counts: Optional[List[int]] = None,
    weight_range: Optional[Tuple[float, float]] = None,
    seed: int = 42,
    min_trials: int = 500,
    max_rejections: int = 100,
) -> List[Dict]:
    """
    Generate synthetic behavioral sessions using fitted Q-learner parameters.

    Strategy:
    1. Derive thirst sampling range from the mouse's real weight range (converted
       to thirst), with ±50% extension on the low-thirst side (more sated sessions)
       and ±30% on the high-thirst side. Minimum span floor of 0.03.
    2. Run a 5-session Q-value warmup at median thirst so each synthetic session
       starts with learned (not naive) Q-values.
    3. Generate sessions one at a time with moving_q=False (reset to warmed-up Q).
    4. Rejection sampling: reject sessions where overall lick rate is <5% or >90%,
       resample with a new thirst value (up to max_rejections per slot).
    5. Enforce a minimum trial count per session for full dynamics.

    Args:
        fit_result: Fitted Q-learner result dict.
        task_settings: Task configuration dict.
        num_sessions: Number of synthetic sessions to generate.
        trial_counts: Per-session trial counts (sampled from real data).
        weight_range: (min_weight, max_weight) from real data.
        seed: Random seed.
        min_trials: Minimum trials per session (default 500).
        max_rejections: Max retries per session slot before accepting anyway.
    """
    np.random.seed(seed)

    params = reconstruct_agent_params(fit_result, task_settings)

    stable_weight = params.get("stable_weight", 25.0)
    thirst_scale = params.get("thirst_scale", 1.0)

    weight_params = {
        "stable_weight": stable_weight,
        "thirst_scale": thirst_scale,
        "noise_std": 0.0,
    }

    # Trial counts — enforce minimum
    if trial_counts is None:
        trial_counts_list = [min_trials] * num_sessions
    else:
        trial_counts_list = [max(t, min_trials) for t in trial_counts]
        num_sessions = len(trial_counts_list)

    # --- Thirst range from real weights ---
    if weight_range is not None:
        w_min, w_max = weight_range
    else:
        w_min = stable_weight * 0.80
        w_max = stable_weight * 0.95

    real_thirst_max = thirst_scale * (1.0 - w_min / stable_weight)
    real_thirst_min = thirst_scale * (1.0 - w_max / stable_weight)
    real_thirst_min = max(real_thirst_min, 0.001)

    real_span = real_thirst_max - real_thirst_min

    # Asymmetric extension: more room on the low-thirst (sated) side
    ext_low = max(0.50 * real_span, 0.015)   # 50% extension toward sated
    ext_high = max(0.30 * real_span, 0.015)   # 30% extension toward thirsty
    sample_thirst_min = max(real_thirst_min - ext_low, 0.005)
    sample_thirst_max = real_thirst_max + ext_high

    # Safety cap: don't exceed 1.8x real max thirst
    sample_thirst_max = min(sample_thirst_max, real_thirst_max * 1.8)

    median_thirst = (real_thirst_min + real_thirst_max) / 2.0

    print(f"    Thirst range: real=[{real_thirst_min:.4f}, {real_thirst_max:.4f}], "
          f"sampling=[{sample_thirst_min:.4f}, {sample_thirst_max:.4f}]")

    # --- Q-value warmup ---
    warmup_result = _run_warmup(params, task_settings, median_thirst)
    warmed_up_q = warmup_result["initial_q"]
    print(f"    Warmup Q: {[round(q, 3) for q in warmed_up_q]}")

    params_with_warmup = dict(params)
    params_with_warmup["initial_q"] = warmed_up_q

    # --- Generate sessions one at a time with rejection sampling ---
    sessions_data = []
    total_rejected = 0

    for i in range(num_sessions):
        n_trials = trial_counts_list[i]
        accepted = False

        for attempt in range(max_rejections + 1):
            thirst_val = np.random.uniform(sample_thirst_min, sample_thirst_max)
            weight_val = stable_weight * (1.0 - thirst_val / thirst_scale)

            result = generate_synthetic_data(
                true_agent_params=params_with_warmup,
                task_settings=task_settings,
                num_sessions=1,
                trials_per_session=n_trials,
                moving_thirst=False,
                moving_q=False,
                forced_thirst_schedule=[thirst_val],
                weight_params=weight_params,
                verbose=False,
            )
            sess = result[0]
            sess['initial_weight'] = float(weight_val)
            sess['sampled_weight'] = float(weight_val)

            if not _is_degenerate(sess):
                accepted = True
                sessions_data.append(sess)
                break
            else:
                total_rejected += 1

        if not accepted:
            # Accept last attempt after exhausting retries
            sessions_data.append(sess)

    if total_rejected > 0:
        print(f"    Rejection sampling: {total_rejected} sessions rejected "
              f"({total_rejected / (num_sessions + total_rejected) * 100:.0f}% rejection rate)")

    return sessions_data


def save_as_pkl(
    sessions_data: List[Dict],
    task_settings: Dict[str, Any],
    true_params: Dict[str, Any],
    mouse_id: str,
    output_path: Path,
    weight_params: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Save synthetic session data as a pickle file loadable by load_mouse_data().

    Args:
        sessions_data: List of session dicts from generate_synthetic_data().
        task_settings: Task configuration dict.
        true_params: The agent parameters used for generation.
        mouse_id: Mouse identifier string.
        output_path: Directory to save the pickle file.
        weight_params: Optional weight parameters dict.

    Returns:
        Path to the saved pickle file.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    pkl_data = {
        "sessions": sessions_data,
        "task_settings": task_settings,
        "true_params": true_params,
        "weight_params": weight_params,
    }

    filename = f"{mouse_id}_q_model_data.pkl"
    filepath = output_path / filename

    with open(filepath, "wb") as f:
        pickle.dump(pkl_data, f)

    return filepath
