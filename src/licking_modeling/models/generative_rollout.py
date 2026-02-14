"""
generative_rollout.py
---------------------
Generative (autoregressive) rollout for the licking model.

Instead of teacher forcing (using real observed features), this module
samples from the model's predictions and feeds them back as features
for the next timestep.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .gru_model import LickingGRU
from ..data.features import FeatureRegime, normalize_features, get_h0_feature_indices


@dataclass
class RolloutConfig:
    """Configuration for generative rollout."""
    reward_size: float = 5.0  # water per reward
    alpha: float = 1.0  # weight scaling for cumulative water


def generative_rollout(
    model: LickingGRU,
    session: Dict,
    regime: FeatureRegime,
    device: torch.device,
    n_rollouts: int = 10,
    config: Optional[RolloutConfig] = None,
    seed: Optional[int] = None,
    feature_stats: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """
    Run generative rollout: sample from model predictions and feed back.

    Args:
        model: Trained GRU model
        session: Session dictionary with initial features and stimulus schedule
        regime: Feature regime (A, B, or C)
        device: Device to run on
        n_rollouts: Number of independent rollouts to generate
        config: Rollout configuration
        seed: Random seed for reproducibility

    Returns:
        Dictionary with:
            - sampled_spont: (n_rollouts, T) sampled spontaneous outcomes
            - sampled_response: (n_rollouts, T) sampled response outcomes
            - p_spont: (n_rollouts, T) predicted P(spont) at each step
            - p_go: (n_rollouts, T) predicted P(go) at each step
            - p_nogo: (n_rollouts, T) predicted P(nogo) at each step
    """
    if config is None:
        config = RolloutConfig()

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    model.eval()
    T = session["features"].shape[0]
    feature_names = session.get("feature_names", [])

    # Get feature indices for regime B/C features that need updating
    feature_idx = {name: i for i, name in enumerate(feature_names)}

    # Fixed features from the session (these don't change during rollout)
    base_features = session["features"].copy()
    stimulus = session["stimulus"]
    initial_weight = session.get("initial_weight", 25.0)

    # Storage for all rollouts
    all_sampled_spont = np.zeros((n_rollouts, T), dtype=np.int32)
    all_sampled_response = np.zeros((n_rollouts, T), dtype=np.int32)
    all_p_spont = np.zeros((n_rollouts, T), dtype=np.float32)
    all_p_go = np.zeros((n_rollouts, T), dtype=np.float32)
    all_p_nogo = np.zeros((n_rollouts, T), dtype=np.float32)
    has_engagement = getattr(model, 'use_engagement_head', False)
    all_p_engaged = np.zeros((n_rollouts, T), dtype=np.float32) if has_engagement else None

    # Compute h0 from session-level features (instead of zeros)
    h0_features_raw = session.get("h0_features")
    h0_tensor = None
    if h0_features_raw is not None and model.h0_input_size > 0:
        h0_norm = h0_features_raw.copy()
        if feature_stats is not None:
            h0_indices = get_h0_feature_indices(feature_names)
            h0_mean = feature_stats["mean"][h0_indices]
            h0_std = feature_stats["std"][h0_indices]
            h0_norm = (h0_norm - h0_mean) / h0_std
        h0_tensor = torch.tensor(
            h0_norm, dtype=torch.float32, device=device
        ).unsqueeze(0)  # (1, h0_input_size)

    # Get thirst_fraction for satiation_interaction computation (constant across rollouts)
    thirst_fraction = base_features[0, feature_idx["thirst_fraction"]] if "thirst_fraction" in feature_idx else 0.0

    for rollout_idx in range(n_rollouts):
        # Initialize features for this rollout
        features = base_features.copy()

        # Running totals for regime B/C
        cumulative_rewards = 0
        cumulative_timeouts = 0

        # Previous trial outcomes for regime C
        prev_spont = 0
        prev_response = 0
        prev_stimulus_val = 0  # previous trial's stimulus
        trials_since_last_reward = 0

        # Compute initial hidden state from h0 MLP
        if h0_tensor is not None:
            with torch.no_grad():
                hidden = model.compute_h0(h0_tensor)
        else:
            hidden = model.init_hidden(1, device)

        for t in range(T):
            # Update features based on running state (for regime B/C)
            if regime in [FeatureRegime.B, FeatureRegime.C]:
                if "cumulative_rewards" in feature_idx:
                    features[t, feature_idx["cumulative_rewards"]] = cumulative_rewards
                if "reward_rate" in feature_idx and t > 0:
                    features[t, feature_idx["reward_rate"]] = cumulative_rewards / t
                if "timeout_rate" in feature_idx and t > 0:
                    features[t, feature_idx["timeout_rate"]] = cumulative_timeouts / t
                if "satiation_interaction" in feature_idx:
                    features[t, feature_idx["satiation_interaction"]] = thirst_fraction * cumulative_rewards

            if regime == FeatureRegime.C:
                if "prev_spont" in feature_idx:
                    features[t, feature_idx["prev_spont"]] = prev_spont if t > 0 else 0
                if "prev_response" in feature_idx:
                    features[t, feature_idx["prev_response"]] = prev_response if t > 0 else 0
                if "prev_stimulus" in feature_idx:
                    features[t, feature_idx["prev_stimulus"]] = prev_stimulus_val if t > 0 else 0
                if "trials_since_last_reward" in feature_idx:
                    features[t, feature_idx["trials_since_last_reward"]] = trials_since_last_reward

            # Normalize features before model call
            if feature_stats is not None:
                x_raw = normalize_features(features[t:t+1, :], feature_stats)
            else:
                x_raw = features[t:t+1, :]

            # Run model for single timestep
            x_t = torch.tensor(
                x_raw, dtype=torch.float32, device=device
            ).unsqueeze(0)  # (1, 1, F)

            with torch.no_grad():
                probs, hidden = model(x_t, hidden=hidden, h0_features=h0_tensor)

            probs = probs.squeeze().cpu().numpy()  # (3,) or (4,)
            p_spont = probs[0]
            p_go = probs[1]
            p_nogo = probs[2]

            # Store predictions
            all_p_spont[rollout_idx, t] = p_spont
            all_p_go[rollout_idx, t] = p_go
            all_p_nogo[rollout_idx, t] = p_nogo
            if has_engagement:
                all_p_engaged[rollout_idx, t] = probs[3]

            # Sample spontaneous
            sampled_spont = int(np.random.rand() < p_spont)
            all_sampled_spont[rollout_idx, t] = sampled_spont

            # Sample response (if not spontaneous)
            if sampled_spont == 1:
                sampled_response = -1
                is_hit = False
                has_timeout = True
            else:
                stim = stimulus[t]
                if stim == 0:  # go trial
                    sampled_response = int(np.random.rand() < p_go)
                    is_hit = (sampled_response == 1)
                    has_timeout = False
                elif stim == 1:  # nogo trial
                    sampled_response = int(np.random.rand() < p_nogo)
                    is_hit = False
                    has_timeout = (sampled_response == 1)
                else:
                    sampled_response = -1
                    is_hit = False
                    has_timeout = False

            all_sampled_response[rollout_idx, t] = sampled_response

            # Update running totals for next trial
            if is_hit:
                cumulative_rewards += 1
                trials_since_last_reward = 0
            else:
                trials_since_last_reward += 1
            if has_timeout:
                cumulative_timeouts += 1

            # Update previous trial info for regime C
            prev_spont = sampled_spont
            if sampled_spont == 1:
                prev_response = 0
            else:
                prev_response = sampled_response if sampled_response >= 0 else 0
            prev_stimulus_val = float(stimulus[t]) if stimulus[t] >= 0 else 0.0

    result = {
        "sampled_spont": all_sampled_spont,
        "sampled_response": all_sampled_response,
        "p_spont": all_p_spont,
        "p_go": all_p_go,
        "p_nogo": all_p_nogo,
    }
    if has_engagement:
        result["p_engaged"] = all_p_engaged
    return result


def compute_rollout_statistics(
    rollout_results: Dict[str, np.ndarray],
    window_size: int = 20,
) -> Dict[str, np.ndarray]:
    """
    Compute statistics across rollouts.

    Args:
        rollout_results: Output from generative_rollout
        window_size: Window size for smoothing empirical rates

    Returns:
        Dictionary with:
            - mean_p_spont: (T,) mean predicted P(spont)
            - std_p_spont: (T,) std of predicted P(spont)
            - empirical_spont_rate: (n_rollouts, T) smoothed empirical spont rate per rollout
            - mean_empirical_spont: (T,) mean empirical spont rate across rollouts
            - etc. for go and nogo
    """
    n_rollouts, T = rollout_results["sampled_spont"].shape

    def smooth(x, window):
        """Apply rolling mean."""
        kernel = np.ones(window) / window
        return np.convolve(x, kernel, mode="same")

    # Prediction statistics (these may vary slightly across rollouts for regime B/C)
    mean_p_spont = np.mean(rollout_results["p_spont"], axis=0)
    std_p_spont = np.std(rollout_results["p_spont"], axis=0)
    mean_p_go = np.mean(rollout_results["p_go"], axis=0)
    std_p_go = np.std(rollout_results["p_go"], axis=0)
    mean_p_nogo = np.mean(rollout_results["p_nogo"], axis=0)
    std_p_nogo = np.std(rollout_results["p_nogo"], axis=0)

    # Empirical rates from sampled outcomes
    empirical_spont = np.zeros((n_rollouts, T))
    empirical_go = np.zeros((n_rollouts, T))
    empirical_nogo = np.zeros((n_rollouts, T))

    for i in range(n_rollouts):
        empirical_spont[i] = smooth(rollout_results["sampled_spont"][i].astype(float), window_size)

        # For go/nogo, need to handle -1 response values
        response = rollout_results["sampled_response"][i]
        valid_response = np.where(response >= 0, response, 0)
        empirical_go[i] = smooth(valid_response.astype(float), window_size)
        empirical_nogo[i] = smooth(valid_response.astype(float), window_size)

    return {
        "mean_p_spont": mean_p_spont,
        "std_p_spont": std_p_spont,
        "mean_p_go": mean_p_go,
        "std_p_go": std_p_go,
        "mean_p_nogo": mean_p_nogo,
        "std_p_nogo": std_p_nogo,
        "empirical_spont": empirical_spont,
        "mean_empirical_spont": np.mean(empirical_spont, axis=0),
        "std_empirical_spont": np.std(empirical_spont, axis=0),
    }
