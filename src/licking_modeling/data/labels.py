"""
labels.py
---------
Label creation and validation for licking behavior prediction.

Creates the three target labels:
- spont: spontaneous lick in quiet window (binary)
- response_go: response lick on go trials (binary, undefined for spont)
- response_nogo: response lick on nogo trials (binary, undefined for spont)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .loader import Session, MouseData


@dataclass
class TrialLabels:
    """Labels for a single trial."""
    spont: int  # 1 if spontaneous lick, 0 otherwise
    response: Optional[int]  # 1 if response lick, 0 if no lick, None if spont
    stimulus: int  # 0=go, 1=nogo, -1=spont (no stimulus)

    # derived
    is_go_trial: bool = False
    is_nogo_trial: bool = False
    is_spont_trial: bool = False

    def __post_init__(self):
        self.is_spont_trial = self.spont == 1
        self.is_go_trial = self.stimulus == 0 and not self.is_spont_trial
        self.is_nogo_trial = self.stimulus == 1 and not self.is_spont_trial


def create_trial_labels(session: Session) -> List[TrialLabels]:
    """
    Create trial labels from a session.

    Args:
        session: Session object

    Returns:
        List of TrialLabels objects
    """
    labels = []
    for trial in session.trials:
        label = TrialLabels(
            spont=1 if trial.is_spont else 0,
            response=None if trial.is_spont else (1 if trial.response_lick else 0),
            stimulus=trial.stimulus,
        )
        labels.append(label)
    return labels


def create_label_arrays(session: Session) -> Dict[str, np.ndarray]:
    """
    Create numpy arrays of labels for a session.

    Args:
        session: Session object

    Returns:
        Dictionary with:
            - spont: (T,) binary array of spontaneous licks
            - response: (T,) array with 0/1 for response, -1 for spont
            - stimulus: (T,) array with 0=go, 1=nogo, -1=spont
            - go_mask: (T,) boolean mask for go trials (non-spont)
            - nogo_mask: (T,) boolean mask for nogo trials (non-spont)
            - spont_mask: (T,) boolean mask for spontaneous trials
    """
    T = session.num_trials

    spont = np.zeros(T, dtype=np.int32)
    response = np.full(T, -1, dtype=np.int32)
    stimulus = np.full(T, -1, dtype=np.int32)

    for i, trial in enumerate(session.trials):
        if trial.is_spont:
            spont[i] = 1
        else:
            spont[i] = 0
            response[i] = 1 if trial.response_lick else 0
            stimulus[i] = trial.stimulus

    go_mask = (stimulus == 0) & (spont == 0)
    nogo_mask = (stimulus == 1) & (spont == 0)
    spont_mask = spont == 1

    return {
        "spont": spont,
        "response": response,
        "stimulus": stimulus,
        "go_mask": go_mask,
        "nogo_mask": nogo_mask,
        "spont_mask": spont_mask,
    }


def validate_labels(labels: Dict[str, np.ndarray]) -> List[str]:
    """
    Validate label arrays for consistency.

    Args:
        labels: Dictionary of label arrays from create_label_arrays

    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []

    spont = labels["spont"]
    response = labels["response"]
    stimulus = labels["stimulus"]
    go_mask = labels["go_mask"]
    nogo_mask = labels["nogo_mask"]
    spont_mask = labels["spont_mask"]

    # check array lengths match
    T = len(spont)
    for name, arr in labels.items():
        if len(arr) != T:
            errors.append(f"Array {name} has length {len(arr)}, expected {T}")

    # check spont is binary
    if not np.all((spont == 0) | (spont == 1)):
        errors.append("spont array contains non-binary values")

    # check response is -1, 0, or 1
    if not np.all((response == -1) | (response == 0) | (response == 1)):
        errors.append("response array contains invalid values (not -1, 0, or 1)")

    # check stimulus is -1, 0, or 1
    if not np.all((stimulus == -1) | (stimulus == 0) | (stimulus == 1)):
        errors.append("stimulus array contains invalid values (not -1, 0, or 1)")

    # check response is -1 when spont=1
    if not np.all(response[spont == 1] == -1):
        errors.append("response should be -1 when spont=1")

    # check response is 0 or 1 when spont=0
    if not np.all((response[spont == 0] == 0) | (response[spont == 0] == 1)):
        errors.append("response should be 0 or 1 when spont=0")

    # check stimulus is -1 when spont=1
    if not np.all(stimulus[spont == 1] == -1):
        errors.append("stimulus should be -1 when spont=1")

    # check masks are mutually exclusive and cover all trials
    mask_sum = go_mask.astype(int) + nogo_mask.astype(int) + spont_mask.astype(int)
    if not np.all(mask_sum == 1):
        errors.append("masks are not mutually exclusive or do not cover all trials")

    return errors


def compute_empirical_rates(
    session: Session,
    smoothing_window: int = 60
) -> Dict[str, np.ndarray]:
    """
    Compute smoothed empirical rates for a session.

    Uses running mean smoothing similar to the Q-model visualization.

    Args:
        session: Session object
        smoothing_window: Window size for smoothing

    Returns:
        Dictionary with:
            - p_spont: (T,) smoothed spontaneous lick rate
            - p_go: (T,) smoothed hit rate (go trials only)
            - p_nogo: (T,) smoothed false alarm rate (nogo trials only)
    """
    labels = create_label_arrays(session)
    T = session.num_trials

    # compute raw rates per trial type
    spont = labels["spont"].astype(np.float64)
    response = labels["response"]
    go_mask = labels["go_mask"]
    nogo_mask = labels["nogo_mask"]

    # for smoothing, we use a causal exponential moving average
    # or triangular kernel for consistency with Q-model plots
    def smooth_rate(binary_outcome: np.ndarray, trial_mask: np.ndarray) -> np.ndarray:
        """Compute smoothed rate using triangular kernel."""
        T = len(binary_outcome)
        smoothed = np.zeros(T)

        for t in range(T):
            # define window
            start = max(0, t - smoothing_window + 1)
            window = np.arange(start, t + 1)

            # triangular weights (more recent = higher weight)
            weights = np.arange(1, len(window) + 1, dtype=np.float64)

            # filter to only include relevant trial types in window
            mask_in_window = trial_mask[window]
            if np.sum(mask_in_window) == 0:
                # no trials of this type in window, use overall rate up to this point
                if np.sum(trial_mask[:t+1]) > 0:
                    smoothed[t] = np.mean(binary_outcome[:t+1][trial_mask[:t+1]])
                else:
                    smoothed[t] = 0.5  # prior
            else:
                # weighted mean over trials of this type
                outcomes_in_window = binary_outcome[window][mask_in_window]
                weights_in_window = weights[mask_in_window]
                smoothed[t] = np.average(outcomes_in_window, weights=weights_in_window)

        return smoothed

    # compute smoothed rates
    # for p_spont, all trials contribute
    p_spont = smooth_rate(spont, np.ones(T, dtype=bool))

    # for p_go, only go trials contribute
    go_response = np.zeros(T)
    go_response[go_mask] = response[go_mask]
    p_go = smooth_rate(go_response, go_mask)

    # for p_nogo, only nogo trials contribute
    nogo_response = np.zeros(T)
    nogo_response[nogo_mask] = response[nogo_mask]
    p_nogo = smooth_rate(nogo_response, nogo_mask)

    return {
        "p_spont": p_spont,
        "p_go": p_go,
        "p_nogo": p_nogo,
    }


def compute_engagement_labels(
    spont: np.ndarray, response: np.ndarray
) -> np.ndarray:
    """
    Compute binary engagement labels from trial outcomes.

    A mouse is considered engaged up to and including the last trial where it
    licked (either spontaneous or response). After that, it's disengaged.

    Args:
        spont: (T,) spontaneous lick labels (0 or 1)
        response: (T,) response lick labels (0, 1, or -1)

    Returns:
        (T,) float32 array: 1.0 for engaged trials, 0.0 for disengaged
    """
    any_lick = (spont == 1) | (response == 1)
    engaged = np.zeros(len(spont), dtype=np.float32)
    if any_lick.any():
        last_lick = np.where(any_lick)[0][-1]
        engaged[: last_lick + 1] = 1.0
    return engaged


def compute_outcome_counts(session: Session) -> Dict[str, int]:
    """
    Compute outcome counts for a session.

    Args:
        session: Session object

    Returns:
        Dictionary with counts of each outcome type
    """
    counts = {
        "total": session.num_trials,
        "go": 0,
        "nogo": 0,
        "spont": 0,
        "hit": 0,
        "miss": 0,
        "fa": 0,
        "cr": 0,
    }

    for trial in session.trials:
        if trial.is_spont:
            counts["spont"] += 1
        elif trial.is_go:
            counts["go"] += 1
            if trial.is_hit:
                counts["hit"] += 1
            else:
                counts["miss"] += 1
        elif trial.is_nogo:
            counts["nogo"] += 1
            if trial.is_fa:
                counts["fa"] += 1
            else:
                counts["cr"] += 1

    return counts
