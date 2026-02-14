"""
features.py
-----------
Feature engineering for licking behavior prediction.

23-feature set (v3):
  Trial-level (11): trial_idx, scheduled_stimulus, cumulative_rewards,
    time_in_session, reward_rate, timeout_rate, prev_spont, prev_response,
    prev_stimulus, trials_since_last_reward, satiation_interaction
  Session-level (12): thirst_fraction, session_idx, prev_session_{hr,fa,sp,perf,n_eng},
    prev_all_{hr,fa,sp,perf,n_eng}

All features at trial t use data from trials 0..t-1 only (no leakage).
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from .loader import Session, MouseData


class FeatureRegime(Enum):
    """Feature regime for predictability analysis."""
    A = "pre_session_only"
    B = "online_exogenous"
    C = "full_autoregressive"


# --------------------------------------------------------------------------- #
#  Session-level feature indices (for h0 MLP extraction)
# --------------------------------------------------------------------------- #

# These are the names of session-level features in the 22-feature vector.
# The h0 MLP uses these to compute the initial hidden state.
SESSION_LEVEL_FEATURES = [
    "thirst_fraction",
    "session_idx",
    "prev_session_hit_rate",
    "prev_session_fa_rate",
    "prev_session_spont_rate",
    "prev_session_performance",
    "prev_session_n_engaged",
    "prev_all_mean_hit_rate",
    "prev_all_mean_fa_rate",
    "prev_all_mean_spont_rate",
    "prev_all_mean_performance",
    "prev_all_mean_n_engaged",
]


def compute_engaged_trials(session: Session) -> int:
    """
    Count engaged trials = trials up to and including the last lick.

    Args:
        session: Session object

    Returns:
        Number of engaged trials (0 if no licks at all)
    """
    last_lick = -1
    for t, trial in enumerate(session.trials):
        if trial.response_lick or trial.is_spont:
            last_lick = t
    return last_lick + 1  # 0 if no licks


def compute_session_summary(session: Session) -> Dict[str, float]:
    """
    Compute summary statistics for a session.

    Returns dict with: hit_rate, fa_rate, spont_rate, performance, n_engaged, num_sessions=1.
    """
    n_go = 0
    n_hit = 0
    n_nogo = 0
    n_fa = 0
    n_spont = 0

    for trial in session.trials:
        if trial.is_spont:
            n_spont += 1
        elif trial.is_go:
            n_go += 1
            if trial.is_hit:
                n_hit += 1
        elif trial.is_nogo:
            n_nogo += 1
            if trial.is_fa:
                n_fa += 1

    hit_rate = n_hit / max(n_go, 1)
    fa_rate = n_fa / max(n_nogo, 1)
    spont_rate = n_spont / max(session.num_trials, 1)
    performance = (hit_rate + (1.0 - fa_rate)) / 2.0
    n_engaged = compute_engaged_trials(session)

    return {
        "hit_rate": hit_rate,
        "fa_rate": fa_rate,
        "spont_rate": spont_rate,
        "performance": performance,
        "n_engaged": n_engaged,
        "num_sessions": 1,
    }


def aggregate_session_summaries(summaries: List[Dict[str, float]]) -> Dict[str, float]:
    """
    Aggregate summaries from multiple sessions into running means.

    Returns dict with keys: mean_hit_rate, mean_fa_rate, mean_spont_rate,
    mean_performance, mean_n_engaged, num_sessions.
    """
    if not summaries:
        return {
            "mean_hit_rate": 0.5,
            "mean_fa_rate": 0.5,
            "mean_spont_rate": 0.1,
            "mean_performance": 0.5,
            "mean_n_engaged": 0.0,
            "num_sessions": 0,
        }

    return {
        "mean_hit_rate": np.mean([s["hit_rate"] for s in summaries]),
        "mean_fa_rate": np.mean([s["fa_rate"] for s in summaries]),
        "mean_spont_rate": np.mean([s["spont_rate"] for s in summaries]),
        "mean_performance": np.mean([s["performance"] for s in summaries]),
        "mean_n_engaged": np.mean([s["n_engaged"] for s in summaries]),
        "num_sessions": len(summaries),
    }


def compute_stable_weight(mouse: MouseData) -> float:
    """
    Estimate stable (ad-libitum) weight as median session weight + 1g.

    Args:
        mouse: MouseData object with sessions

    Returns:
        Estimated stable weight in grams
    """
    weights = [s.initial_weight for s in mouse.sessions]
    return float(np.median(weights)) + 1.0


def create_trial_features(
    session: Session,
    regime: FeatureRegime,
    stable_weight: float = 25.0,
    reward_size: float = 5.0,
    prev_session_summary: Optional[Dict] = None,
    prev_all_summary: Optional[Dict] = None,
) -> List[Dict[str, float]]:
    """
    Create feature dictionaries for all trials in a session (22 features for Regime C).

    All trial-level features at trial t use data from trials 0..t-1 only.

    Args:
        session: Session object
        regime: Feature regime (A, B, or C)
        stable_weight: Estimated ad-libitum weight for thirst_fraction
        reward_size: Water amount per reward
        prev_session_summary: Summary from the immediately previous session (or None)
        prev_all_summary: Aggregated summary from ALL previous sessions (or None)

    Returns:
        List of feature dictionaries, one per trial
    """
    features = []
    T = session.num_trials

    # Compute thirst fraction for this session
    thirst_fraction = (stable_weight - session.initial_weight) / stable_weight

    # Defaults for previous session (session 0)
    if prev_session_summary is None:
        prev_session_summary = {
            "hit_rate": 0.5, "fa_rate": 0.5, "spont_rate": 0.1,
            "performance": 0.5, "n_engaged": 0.0,
        }
    if prev_all_summary is None:
        prev_all_summary = {
            "mean_hit_rate": 0.5, "mean_fa_rate": 0.5, "mean_spont_rate": 0.1,
            "mean_performance": 0.5, "mean_n_engaged": 0.0,
        }

    # Running totals for regime B/C
    cumulative_rewards = 0
    cumulative_timeouts = 0
    time_in_session = 0.0
    trials_since_last_reward = 0

    # History for regime C
    prev_spont = 0
    prev_response = 0
    prev_stimulus = 0  # default: go

    for t, trial in enumerate(session.trials):
        feat = {}

        # --- Trial-level features ---
        feat["trial_idx"] = t
        feat["scheduled_stimulus"] = 0.0 if trial.stimulus == 0 else 1.0

        # --- Session-level features (constant within session) ---
        feat["thirst_fraction"] = thirst_fraction
        feat["session_idx"] = session.session_idx

        # Previous session stats
        feat["prev_session_hit_rate"] = prev_session_summary["hit_rate"]
        feat["prev_session_fa_rate"] = prev_session_summary["fa_rate"]
        feat["prev_session_spont_rate"] = prev_session_summary["spont_rate"]
        feat["prev_session_performance"] = prev_session_summary["performance"]
        feat["prev_session_n_engaged"] = prev_session_summary["n_engaged"]

        # All previous sessions stats
        feat["prev_all_mean_hit_rate"] = prev_all_summary["mean_hit_rate"]
        feat["prev_all_mean_fa_rate"] = prev_all_summary["mean_fa_rate"]
        feat["prev_all_mean_spont_rate"] = prev_all_summary["mean_spont_rate"]
        feat["prev_all_mean_performance"] = prev_all_summary["mean_performance"]
        feat["prev_all_mean_n_engaged"] = prev_all_summary["mean_n_engaged"]

        # --- Regime B features (exogenous online) ---
        if regime in [FeatureRegime.B, FeatureRegime.C]:
            feat["cumulative_rewards"] = cumulative_rewards
            feat["time_in_session"] = time_in_session

            if t > 0:
                feat["reward_rate"] = cumulative_rewards / t
                feat["timeout_rate"] = cumulative_timeouts / t
            else:
                feat["reward_rate"] = 0.0
                feat["timeout_rate"] = 0.0

            # Interaction feature: thirst × cumulative consumption.
            # The GRU struggles to learn this cross-product from separate
            # z-scored features because thirst_fraction is constant within
            # a session and gets gated out. Pre-computing the product gives
            # a trial-varying signal that is *modulated* by session thirst.
            feat["satiation_interaction"] = thirst_fraction * cumulative_rewards

        # --- Regime C features (autoregressive) ---
        if regime == FeatureRegime.C:
            feat["prev_spont"] = prev_spont if t > 0 else 0
            feat["prev_response"] = prev_response if t > 0 else 0
            feat["prev_stimulus"] = prev_stimulus if t > 0 else 0
            feat["trials_since_last_reward"] = trials_since_last_reward

        features.append(feat)

        # --- Update running totals AFTER building features (no leakage) ---
        time_in_session += trial.duration

        if trial.is_hit:
            cumulative_rewards += 1
            trials_since_last_reward = 0
        else:
            trials_since_last_reward += 1

        if trial.has_timeout:
            cumulative_timeouts += 1

        # Update previous-trial history
        prev_spont = 1 if trial.is_spont else 0
        if trial.is_spont:
            prev_response = 0
        else:
            prev_response = 1 if trial.response_lick else 0
        prev_stimulus = 0.0 if trial.stimulus == 0 else 1.0

    return features


def create_feature_matrix(
    session: Session,
    regime: FeatureRegime,
    stable_weight: float = 25.0,
    reward_size: float = 5.0,
    prev_session_summary: Optional[Dict] = None,
    prev_all_summary: Optional[Dict] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Create feature matrix for a session.

    Returns:
        Tuple of (feature_matrix (T, F), feature_names list of F names)
    """
    feature_dicts = create_trial_features(
        session, regime, stable_weight, reward_size,
        prev_session_summary, prev_all_summary,
    )

    feature_names = list(feature_dicts[0].keys())

    T = len(feature_dicts)
    F = len(feature_names)
    matrix = np.zeros((T, F), dtype=np.float32)

    for t, feat_dict in enumerate(feature_dicts):
        for f, name in enumerate(feature_names):
            matrix[t, f] = feat_dict.get(name, 0.0)

    return matrix, feature_names


def get_h0_feature_indices(feature_names: List[str]) -> List[int]:
    """
    Get indices of session-level features for h0 MLP input.

    Args:
        feature_names: List of all feature names

    Returns:
        List of integer indices into the feature vector
    """
    indices = []
    for name in SESSION_LEVEL_FEATURES:
        if name in feature_names:
            indices.append(feature_names.index(name))
    return indices


def add_zero_padding(
    sess_dict: Dict,
    n_padding: int = 200,
    go_prob: float = 0.375,
    trial_duration: float = 11.0,
    seed: int = 42,
) -> Dict:
    """
    Append zero-padding trials to a prepared session dict.

    After the real trials, adds n_padding synthetic trials where the mouse
    does nothing (spont=0, response=0). Features continue naturally from
    the last real trial.
    """
    features = sess_dict["features"]  # (T, F)
    feature_names = sess_dict["feature_names"]
    T, F = features.shape

    fidx = {name: i for i, name in enumerate(feature_names)}

    # Deterministic padding stimulus schedule
    rng = np.random.RandomState(seed)
    pad_stimuli = (rng.rand(n_padding) > go_prob).astype(np.float32)

    pad_features = np.zeros((n_padding, F), dtype=np.float32)
    last = features[T - 1]

    # Extract final cumulative state
    cum_rewards = last[fidx["cumulative_rewards"]] if "cumulative_rewards" in fidx else 0.0
    cum_timeouts_approx = (last[fidx["timeout_rate"]] * (T - 1)) if "timeout_rate" in fidx else 0.0
    last_time = last[fidx["time_in_session"]] if "time_in_session" in fidx else 0.0
    last_trials_since = last[fidx["trials_since_last_reward"]] if "trials_since_last_reward" in fidx else 0.0

    for p in range(n_padding):
        t_global = T + p

        # Trial-level
        if "trial_idx" in fidx:
            pad_features[p, fidx["trial_idx"]] = t_global
        if "scheduled_stimulus" in fidx:
            pad_features[p, fidx["scheduled_stimulus"]] = pad_stimuli[p]

        # Session-level (copy from last real trial — they're constant)
        for name in SESSION_LEVEL_FEATURES:
            if name in fidx:
                pad_features[p, fidx[name]] = last[fidx[name]]

        # Regime B: cumulative stay flat, rates decay
        if "cumulative_rewards" in fidx:
            pad_features[p, fidx["cumulative_rewards"]] = cum_rewards
        if "time_in_session" in fidx:
            pad_features[p, fidx["time_in_session"]] = last_time + (p + 1) * trial_duration
        if "reward_rate" in fidx:
            pad_features[p, fidx["reward_rate"]] = cum_rewards / t_global if t_global > 0 else 0.0
        if "timeout_rate" in fidx:
            pad_features[p, fidx["timeout_rate"]] = cum_timeouts_approx / t_global if t_global > 0 else 0.0
        if "satiation_interaction" in fidx:
            # thirst_fraction is constant (copied from session-level above)
            tf = pad_features[p, fidx["thirst_fraction"]] if "thirst_fraction" in fidx else 0.0
            pad_features[p, fidx["satiation_interaction"]] = tf * cum_rewards

        # Regime C: previous trial = no licking, stimulus from padding schedule
        if "prev_spont" in fidx:
            pad_features[p, fidx["prev_spont"]] = 0
        if "prev_response" in fidx:
            pad_features[p, fidx["prev_response"]] = 0
        if "prev_stimulus" in fidx:
            # previous trial's stimulus
            if p == 0:
                # last real trial's stimulus
                pad_features[p, fidx["prev_stimulus"]] = last[fidx["scheduled_stimulus"]] if "scheduled_stimulus" in fidx else 0
            else:
                pad_features[p, fidx["prev_stimulus"]] = pad_stimuli[p - 1]
        if "trials_since_last_reward" in fidx:
            # keeps incrementing (no rewards in padding)
            pad_features[p, fidx["trials_since_last_reward"]] = last_trials_since + p + 1

    # Concatenate
    new_features = np.concatenate([features, pad_features], axis=0)

    pad_spont = np.zeros(n_padding, dtype=np.int32)
    pad_response = np.zeros(n_padding, dtype=np.int32)
    pad_stimulus = pad_stimuli.astype(np.int32)

    new_spont = np.concatenate([sess_dict["spont"], pad_spont])
    new_response = np.concatenate([sess_dict["response"], pad_response])
    new_stimulus = np.concatenate([sess_dict["stimulus"], pad_stimulus])

    return {
        **sess_dict,
        "features": new_features,
        "spont": new_spont,
        "response": new_response,
        "stimulus": new_stimulus,
        "num_trials": T + n_padding,
    }


def compute_feature_stats(
    sessions: List[Dict],
) -> Dict[str, np.ndarray]:
    """
    Compute per-feature mean and std for z-score normalization.
    """
    all_features = np.concatenate([s["features"] for s in sessions], axis=0)
    mean = np.mean(all_features, axis=0).astype(np.float32)
    std = np.std(all_features, axis=0).astype(np.float32)
    std = np.maximum(std, 1e-8)
    return {"mean": mean, "std": std}


def normalize_features(
    features: np.ndarray,
    stats: Dict[str, np.ndarray],
) -> np.ndarray:
    """
    Z-score normalize a feature matrix using precomputed stats.
    """
    return ((features - stats["mean"]) / stats["std"]).astype(np.float32)
