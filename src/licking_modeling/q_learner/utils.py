"""
Q-learner utility functions.

Copied from mousemind-q_codebase/src/q_model_utils.py — only the functions needed
for synthetic data generation and visualization.
"""

import numpy as np


def beta_softplus(thirst, scale, threshold, beta=1000.0):
    """
    Softplus function with (high) beta to approximate ReLU.
    Formula: (scale / beta) * log(1 + exp(beta * (thirst - threshold)))
    """
    return (scale / beta) * np.logaddexp(0.0, beta * (thirst - threshold))


def sigmoid_fixed_max(thirst, slope, threshold, max_prob=0.5):
    """
    Sigmoid function where 'slope' controls steepness and 'max_prob' is the ceiling.
    Bounded: [0, max_prob].
    Formula: max_prob / (1 + exp(-slope * (thirst - threshold)))
    """
    arg = -slope * (thirst - threshold)
    arg = np.clip(arg, -500, 500)
    return max_prob / (1.0 + np.exp(arg))


def smooth_vector_nan_aware(data, window_size=60, valid_mask=None):
    """
    Smooths data using a moving average window, treating NaNs as gaps to be ignored.
    Normalizes by the count of valid samples in the window.
    """
    from scipy.ndimage import uniform_filter1d

    if valid_mask is None:
        valid_mask = ~np.isnan(data)

    data_filled = np.nan_to_num(data, nan=0.0)
    data_filled[~valid_mask] = 0.0

    smoothed_data = uniform_filter1d(data_filled, size=window_size, mode='constant', cval=0.0)
    smoothed_mask = uniform_filter1d(valid_mask.astype(float), size=window_size, mode='constant', cval=0.0)

    with np.errstate(divide='ignore', invalid='ignore'):
        result = smoothed_data / smoothed_mask

    result[smoothed_mask == 0.0] = np.nan
    return result


def smooth_moving_average(x, window_size=60, mode='nearest', cval=0.0):
    """
    Applies a moving average smoothing to the input array x.
    Wraps smooth_vector_nan_aware for consistent gap-aware smoothing.
    """
    if len(x) == 0:
        return np.array([])
    return smooth_vector_nan_aware(x, window_size=window_size)


def calculate_smoothed_estimates(trajectory, smoothing_window=60):
    """
    Calculates smoothed probability estimates from a trajectory.
    If 'probabilities' key exists in trajectory items, uses that.
    Otherwise, calculates from binary actions.
    """
    if not trajectory:
        return None

    has_probs = isinstance(trajectory[0], dict) and 'probabilities' in trajectory[0]

    explicit_p_go = []
    explicit_p_nogo = []
    explicit_p_spont = []

    actions_list = []
    traj_types_list = []
    raw_stims = []

    for t in trajectory:
        if has_probs and isinstance(t, dict):
            p_vec = t.get('probabilities', [0, 0, 0])
            explicit_p_go.append(p_vec[0])
            explicit_p_nogo.append(p_vec[1])
            if len(p_vec) > 2:
                explicit_p_spont.append(p_vec[2])
            else:
                explicit_p_spont.append(0.0)

        if isinstance(t, dict):
            actions_list.append(t.get('action', 0))
            traj_types_list.append(t.get('type', 'stimulus'))
            if 'stimulus' in t:
                raw_stims.append(t['stimulus'])
            elif 'context' in t:
                raw_stims.append(t['context'])
            else:
                raw_stims.append(None)
        elif isinstance(t, (tuple, list)):
            traj_types_list.append('stimulus')
            raw_stims.append(t[0])
            actions_list.append(t[1])
        else:
            actions_list.append(0)
            traj_types_list.append('stimulus')
            raw_stims.append(None)

    # BLOCK A: Return Explicit Probabilities (Smoothed)
    if has_probs:
        p_go = smooth_moving_average(np.array(explicit_p_go), smoothing_window, mode='constant', cval=0.0)
        p_nogo = smooth_moving_average(np.array(explicit_p_nogo), smoothing_window, mode='constant', cval=0.0)
        p_spont = smooth_moving_average(np.array(explicit_p_spont), smoothing_window, mode='constant', cval=0.0)
        return np.column_stack((p_go, p_nogo, p_spont))

    # BLOCK B: Estimate from Binary Actions
    actions = np.array(actions_list)
    traj_types = np.array(traj_types_list)

    valid_trial_types = ['stimulus', 'trial']

    is_go = np.array([
        (t in valid_trial_types and s == 0) for t, s in zip(traj_types, raw_stims)
    ])
    is_nogo = np.array([
        (t in valid_trial_types and s == 1) for t, s in zip(traj_types, raw_stims)
    ])
    is_early_lick_event = np.array([(t == 'early_lick' or s == 2) for t, s in zip(traj_types, raw_stims)])
    is_spont_opportunity = np.ones(len(trajectory), dtype=bool)
    is_lick = (actions == 1)

    smooth_mode_density = 'constant'

    go_density = smooth_moving_average(is_go.astype(float), smoothing_window, mode=smooth_mode_density)
    hit_density = smooth_moving_average((is_go & is_lick).astype(float), smoothing_window, mode=smooth_mode_density)

    nogo_density = smooth_moving_average(is_nogo.astype(float), smoothing_window, mode=smooth_mode_density)
    fa_density = smooth_moving_average((is_nogo & is_lick).astype(float), smoothing_window, mode=smooth_mode_density)

    spont_density = smooth_moving_average(is_spont_opportunity.astype(float), smoothing_window, mode=smooth_mode_density)
    early_density = smooth_moving_average((is_early_lick_event & is_lick).astype(float), smoothing_window, mode=smooth_mode_density)

    epsilon = 1e-6
    est_p_go = np.clip(hit_density / (go_density + epsilon), 0.0, 1.0)
    est_p_nogo = np.clip(fa_density / (nogo_density + epsilon), 0.0, 1.0)
    est_p_spont = np.clip(early_density / (spont_density + epsilon), 0.0, 1.0)

    return np.column_stack((est_p_go, est_p_nogo, est_p_spont))


def calculate_chunk_states(probs, detection_threshold=0.3, early_lick_threshold=0.3,
                           probability_gap=0.2, sequential_limit_ratio=0.75, padding_size=0):
    """
    Classifies trial phases based on probability dynamics.
    Returns array of states (0=Disengaged, 1=Hyper, 2=Detect, 3=Discrim).
    """
    if probs.ndim == 2 and probs.shape[1] >= 3:
        p_go = probs[:, 0]
        p_nogo = probs[:, 1]
        p_spont = probs[:, 2]
    else:
        return np.zeros(len(probs), dtype=int)

    chunk_states = np.zeros(len(probs), dtype=int)

    is_hyper = p_spont >= early_lick_threshold
    max_g_ng = np.maximum(p_go, p_nogo)
    is_detect_candidate = (max_g_ng >= detection_threshold) & ((max_g_ng - p_spont) >= probability_gap)
    is_discrim = is_detect_candidate & ((p_go - p_nogo) >= probability_gap)
    is_detect = is_detect_candidate & ~is_discrim

    chunk_states[is_discrim] = 3
    chunk_states[is_detect] = 2
    chunk_states[is_hyper] = 1

    # Enforce sequential progression
    filtered = chunk_states.copy()
    T = len(probs)
    effective_T = T - padding_size
    limit_index = int(effective_T * sequential_limit_ratio)

    idx_hyper = np.where(filtered == 1)[0]
    idx_hyper_limited = idx_hyper[idx_hyper < limit_index]
    last_hyper = idx_hyper_limited[-1] if len(idx_hyper_limited) > 0 else -1

    idx_detect = np.where(filtered == 2)[0]
    idx_detect_limited = idx_detect[idx_detect < limit_index]
    last_detect = idx_detect_limited[-1] if len(idx_detect_limited) > 0 else -1

    idx_discrim = np.where(filtered == 3)[0]
    last_discrim = idx_discrim[-1] if len(idx_discrim) > 0 else -1

    if last_hyper >= 0:
        filtered[:last_hyper + 1] = 1
    if last_detect > last_hyper:
        filtered[last_hyper + 1: last_detect + 1] = 2

    start_discrim = max(last_hyper, last_detect)
    if last_discrim > start_discrim:
        filtered[start_discrim + 1: last_discrim + 1] = 3

    start_disengaged = max(last_hyper, last_detect, last_discrim)
    if start_disengaged < len(filtered) - 1:
        filtered[start_disengaged + 1:] = 0

    return filtered


def calculate_active_period_end_index(probs, detection_threshold=0.3, early_lick_threshold=0.3,
                                      probability_gap=0.2, sequential_limit_ratio=0.75,
                                      padding_size=0, use_robust_drop=True):
    """
    Calculates the end index of the engaged period.
    Modes: Robust First Drop (default) or Legacy Chunking fallback.
    """
    if use_robust_drop:
        drop_threshold = 0.4
        recovery_threshold = 0.6
        persistence_window = 60
        nogo_veto_threshold = 0.5

        if probs.ndim == 2 and probs.shape[1] >= 2:
            go_rate = probs[:, 0]
            nogo_rate = probs[:, 1]

            if np.max(go_rate) < 0.6:
                return len(go_rate)

            peak_idx = np.argmax(go_rate)

            for i in range(peak_idx, len(go_rate)):
                val = go_rate[i]
                if val < drop_threshold:
                    if nogo_rate[i] > nogo_veto_threshold:
                        continue
                    end_window = min(len(go_rate), i + persistence_window)
                    future_window = go_rate[i:end_window]
                    if len(future_window) == 0:
                        return i
                    if np.max(future_window) < recovery_threshold:
                        return i

            return len(go_rate)

    # Fallback to legacy chunking
    if probs.ndim == 2 and probs.shape[1] >= 3:
        p_go = probs[:, 0]
        p_nogo = probs[:, 1]
        p_spont = probs[:, 2]
    else:
        return 0

    is_hyper = p_spont >= early_lick_threshold
    max_g_ng = np.maximum(p_go, p_nogo)
    is_detect_candidate = (max_g_ng >= detection_threshold) & ((max_g_ng - p_spont) >= probability_gap)
    is_discrim = is_detect_candidate & ((p_go - p_nogo) >= probability_gap)
    is_detect = is_detect_candidate & ~is_discrim

    T = len(probs)
    effective_T = T - padding_size
    limit_index = int(effective_T * sequential_limit_ratio)

    chunk_states = np.zeros(T, dtype=np.int8)
    chunk_states[is_discrim] = 3
    chunk_states[is_detect] = 2
    chunk_states[is_hyper] = 1

    def get_last_idx(mask, limit):
        indices = np.where(mask)[0]
        valid = indices[indices < limit]
        return valid[-1] if len(valid) > 0 else -1

    last_h = get_last_idx(chunk_states == 1, limit_index)
    last_det = get_last_idx(chunk_states == 2, limit_index)

    idx_discrim = np.where(chunk_states == 3)[0]
    last_dis = idx_discrim[-1] if len(idx_discrim) > 0 else -1

    start_disengaged = max(last_h, last_det, last_dis)

    if start_disengaged == -1:
        return 0
    else:
        return start_disengaged + 1
