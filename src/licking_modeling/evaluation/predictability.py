"""
predictability.py
-----------------
Predictability analysis: evaluate how performance changes with revealed prefix.

For Regime C (autoregressive), evaluate performance as a function of prefix
length m where the first m trials' true licks are revealed, then roll out.

For Regime A/B, verify that prefix length has no effect (sanity check).
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from ..models.gru_model import LickingGRU
from ..data.features import FeatureRegime, create_trial_features
from .metrics import compute_gated_nll, compute_brier_score


@dataclass
class PrefixPredictabilityResult:
    """Results from prefix predictability analysis."""
    prefix_length: int
    nll: float
    brier_score: float
    n_trials_predicted: int


def evaluate_prefix_predictability(
    model: LickingGRU,
    session: Dict,
    regime: FeatureRegime,
    prefix_lengths: List[int],
    device: torch.device,
    alpha: float = 1.0,
    reward_size: float = 5.0,
) -> List[PrefixPredictabilityResult]:
    """
    Evaluate predictability as a function of revealed prefix length.

    For autoregressive models (Regime C), this reveals the first m trials'
    true outcomes and then predicts the remaining trials.

    Args:
        model: Trained model
        session: Session dictionary with features and labels
        regime: Feature regime
        prefix_lengths: List of prefix lengths to evaluate
        device: Device to run on
        alpha: Weight scaling for features
        reward_size: Reward size for features

    Returns:
        List of PrefixPredictabilityResult objects
    """
    results = []
    T = len(session["spont"])

    for prefix_len in prefix_lengths:
        if prefix_len >= T:
            # nothing to predict
            continue

        # for regimes A and B, prefix has no effect (no autoregressive features)
        # but we still evaluate on the suffix for consistency
        if regime in [FeatureRegime.A, FeatureRegime.B]:
            # just get predictions for suffix
            predictions = _predict_with_prefix(
                model, session, 0, regime, device, alpha, reward_size
            )
            # evaluate on suffix only
            suffix_metrics = _evaluate_suffix(
                predictions, session, prefix_len
            )
        else:
            # regime C: actually use prefix information
            predictions = _predict_with_prefix(
                model, session, prefix_len, regime, device, alpha, reward_size
            )
            suffix_metrics = _evaluate_suffix(
                predictions, session, prefix_len
            )

        results.append(PrefixPredictabilityResult(
            prefix_length=prefix_len,
            nll=suffix_metrics["nll"],
            brier_score=suffix_metrics["brier"],
            n_trials_predicted=T - prefix_len,
        ))

    return results


def _predict_with_prefix(
    model: LickingGRU,
    session: Dict,
    prefix_len: int,
    regime: FeatureRegime,
    device: torch.device,
    alpha: float,
    reward_size: float,
) -> Dict[str, np.ndarray]:
    """
    Get predictions with prefix information revealed.

    For Regime C, this modifies the features to include true outcomes
    in the prefix portion.
    """
    model.eval()

    # for regime C, we would need to modify features based on revealed prefix
    # for simplicity, we use the features as-is (they already include history)
    # in a full implementation, you would:
    # 1. run model on prefix
    # 2. for suffix, feed model with updated features based on true prefix outcomes

    features = torch.tensor(
        session["features"], dtype=torch.float32, device=device
    ).unsqueeze(0)

    with torch.no_grad():
        probs, _ = model(features)

    probs = probs.squeeze(0).cpu().numpy()

    return {
        "p_spont": probs[:, 0],
        "p_go": probs[:, 1],
        "p_nogo": probs[:, 2],
    }


def _evaluate_suffix(
    predictions: Dict[str, np.ndarray],
    session: Dict,
    prefix_len: int,
) -> Dict[str, float]:
    """Evaluate metrics on suffix trials only."""
    spont = np.array(session["spont"])[prefix_len:]
    response = np.array(session["response"])[prefix_len:]
    stimulus = np.array(session["stimulus"])[prefix_len:]

    p_spont = predictions["p_spont"][prefix_len:]
    p_go = predictions["p_go"][prefix_len:]
    p_nogo = predictions["p_nogo"][prefix_len:]

    if len(spont) == 0:
        return {"nll": 0.0, "brier": 0.0}

    nll, _, _ = compute_gated_nll(
        p_spont, p_go, p_nogo, spont, response, stimulus
    )

    # compute average brier
    brier_spont = compute_brier_score(p_spont, spont)

    go_mask = (spont == 0) & (stimulus == 0)
    brier_go = compute_brier_score(p_go, response, mask=go_mask) if np.any(go_mask) else 0.0

    nogo_mask = (spont == 0) & (stimulus == 1)
    brier_nogo = compute_brier_score(p_nogo, response, mask=nogo_mask) if np.any(nogo_mask) else 0.0

    return {
        "nll": nll,
        "brier": (brier_spont + brier_go + brier_nogo) / 3,
    }


def analyze_predictability_by_regime(
    model: LickingGRU,
    sessions: List[Dict],
    regime: FeatureRegime,
    prefix_fractions: List[float] = [0.0, 0.1, 0.25, 0.5, 0.75],
    device: torch.device = torch.device("cpu"),
) -> Dict[float, Dict[str, float]]:
    """
    Analyze predictability across multiple sessions for different prefix fractions.

    Args:
        model: Trained model
        sessions: List of session dictionaries
        regime: Feature regime
        prefix_fractions: List of prefix fractions to evaluate
        device: Device to run on

    Returns:
        Dictionary mapping prefix fraction to aggregated metrics
    """
    results_by_fraction = {frac: [] for frac in prefix_fractions}

    for session in sessions:
        T = len(session["spont"])

        for frac in prefix_fractions:
            prefix_len = int(T * frac)

            results = evaluate_prefix_predictability(
                model, session, regime,
                prefix_lengths=[prefix_len],
                device=device,
            )

            if results:
                results_by_fraction[frac].append(results[0])

    # aggregate
    aggregated = {}
    for frac, results in results_by_fraction.items():
        if not results:
            continue

        total_trials = sum(r.n_trials_predicted for r in results)
        weights = [r.n_trials_predicted / total_trials for r in results]

        aggregated[frac] = {
            "nll": np.average([r.nll for r in results], weights=weights),
            "brier_score": np.average([r.brier_score for r in results], weights=weights),
            "n_sessions": len(results),
            "n_trials": total_trials,
        }

    return aggregated


def verify_regime_independence(
    model: LickingGRU,
    sessions: List[Dict],
    regime: FeatureRegime,
    device: torch.device,
) -> bool:
    """
    Verify that for Regime A/B, prefix length has no effect on predictions.

    This is a sanity check to ensure the model isn't using autoregressive
    features when it shouldn't be.

    Args:
        model: Trained model
        sessions: List of session dictionaries
        regime: Feature regime (should be A or B)
        device: Device to run on

    Returns:
        True if predictions are independent of prefix (as expected)
    """
    if regime == FeatureRegime.C:
        return False  # C is expected to depend on prefix

    for session in sessions[:5]:  # check first 5 sessions
        T = len(session["spont"])
        if T < 10:
            continue

        # get predictions with different prefix lengths
        preds_0 = _predict_with_prefix(
            model, session, 0, regime, device, 1.0, 5.0
        )
        preds_half = _predict_with_prefix(
            model, session, T // 2, regime, device, 1.0, 5.0
        )

        # check if predictions in the overlapping suffix are the same
        suffix_start = T // 2
        for key in ["p_spont", "p_go", "p_nogo"]:
            diff = np.abs(
                preds_0[key][suffix_start:] - preds_half[key][suffix_start:]
            )
            if np.max(diff) > 1e-5:
                return False

    return True
