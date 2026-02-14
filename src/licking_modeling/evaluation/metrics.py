"""
metrics.py
----------
Evaluation metrics for licking behavior prediction.

Implements:
- Gated NLL (matches loss function)
- Brier score
- Calibration curves
- Curve-level metrics (RMSE between predicted and empirical curves)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class TrialMetrics:
    """Metrics computed at the trial level."""
    nll: float
    brier_score: float
    n_trials: int

    # per-component metrics
    nll_spont: float
    nll_response: float
    brier_spont: float
    brier_go: float
    brier_nogo: float


@dataclass
class CurveMetrics:
    """Metrics computed at the curve level."""
    rmse_spont: float
    rmse_go: float
    rmse_nogo: float
    correlation_spont: float
    correlation_go: float
    correlation_nogo: float


def compute_gated_nll(
    p_spont: np.ndarray,
    p_go: np.ndarray,
    p_nogo: np.ndarray,
    spont: np.ndarray,
    response: np.ndarray,
    stimulus: np.ndarray,
    eps: float = 1e-7,
) -> Tuple[float, float, float]:
    """
    Compute gated negative log-likelihood.

    This matches the loss function: when spont=1, only the spont term applies.
    When spont=0, both spont and response terms apply.

    Args:
        p_spont: Predicted spontaneous probabilities (T,)
        p_go: Predicted go response probabilities (T,)
        p_nogo: Predicted nogo response probabilities (T,)
        spont: Spontaneous labels (T,), 0 or 1
        response: Response labels (T,), 0, 1, or -1
        stimulus: Stimulus type (T,), 0=go, 1=nogo, -1=spont
        eps: Small constant for numerical stability

    Returns:
        Tuple of (total_nll, nll_spont, nll_response) per trial
    """
    T = len(spont)

    # clip probabilities
    p_spont = np.clip(p_spont, eps, 1 - eps)
    p_go = np.clip(p_go, eps, 1 - eps)
    p_nogo = np.clip(p_nogo, eps, 1 - eps)

    # spontaneous NLL (all trials)
    nll_spont = -(
        spont * np.log(p_spont) +
        (1 - spont) * np.log(1 - p_spont)
    )

    # response NLL (only non-spont trials)
    is_go = (stimulus == 0)
    is_nogo = (stimulus == 1)
    not_spont = (spont == 0)

    # select appropriate probability
    p_response = np.where(is_go, p_go, p_nogo)

    # response safe (treat -1 as 0 for computation, will be masked)
    response_safe = np.maximum(response, 0)

    nll_response = -(
        response_safe * np.log(np.clip(p_response, eps, 1 - eps)) +
        (1 - response_safe) * np.log(np.clip(1 - p_response, eps, 1 - eps))
    )

    # mask for spont trials
    nll_response = nll_response * not_spont

    total_nll = nll_spont + nll_response

    return (
        np.mean(total_nll),
        np.mean(nll_spont),
        np.mean(nll_response[not_spont]) if np.any(not_spont) else 0.0,
    )


def compute_brier_score(
    predicted: np.ndarray,
    observed: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Compute Brier score (mean squared error for probabilities).

    Args:
        predicted: Predicted probabilities
        observed: Observed outcomes (0 or 1)
        mask: Optional mask for valid trials

    Returns:
        Brier score
    """
    if mask is not None:
        predicted = predicted[mask]
        observed = observed[mask]

    if len(predicted) == 0:
        return 0.0

    return np.mean((predicted - observed) ** 2)


def compute_calibration(
    predicted: np.ndarray,
    observed: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, np.ndarray]:
    """
    Compute calibration statistics.

    Args:
        predicted: Predicted probabilities
        observed: Observed outcomes (0 or 1)
        n_bins: Number of bins

    Returns:
        Dictionary with:
            - bin_centers: Center of each bin
            - bin_counts: Number of samples in each bin
            - bin_observed: Mean observed rate in each bin
            - bin_predicted: Mean predicted rate in each bin
            - ece: Expected Calibration Error
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    bin_counts = np.zeros(n_bins)
    bin_observed = np.zeros(n_bins)
    bin_predicted = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (predicted >= bin_edges[i]) & (predicted < bin_edges[i + 1])
        bin_counts[i] = np.sum(mask)
        if bin_counts[i] > 0:
            bin_observed[i] = np.mean(observed[mask])
            bin_predicted[i] = np.mean(predicted[mask])

    # expected calibration error
    valid = bin_counts > 0
    if np.sum(valid) > 0:
        ece = np.sum(bin_counts[valid] * np.abs(bin_observed[valid] - bin_predicted[valid]))
        ece /= np.sum(bin_counts[valid])
    else:
        ece = 0.0

    return {
        "bin_centers": bin_centers,
        "bin_counts": bin_counts,
        "bin_observed": bin_observed,
        "bin_predicted": bin_predicted,
        "ece": ece,
    }


def compute_curve_metrics(
    predicted_curves: Dict[str, np.ndarray],
    empirical_curves: Dict[str, np.ndarray],
) -> CurveMetrics:
    """
    Compute metrics comparing predicted and empirical curves.

    Args:
        predicted_curves: Dictionary with p_spont, p_go, p_nogo arrays
        empirical_curves: Dictionary with p_spont, p_go, p_nogo arrays

    Returns:
        CurveMetrics object
    """
    def rmse(pred, emp):
        if len(pred) != len(emp):
            # interpolate if needed
            from scipy.interpolate import interp1d
            x_pred = np.linspace(0, 1, len(pred))
            x_emp = np.linspace(0, 1, len(emp))
            f = interp1d(x_pred, pred, fill_value="extrapolate")
            pred = f(x_emp)
        return np.sqrt(np.mean((pred - emp) ** 2))

    def correlation(pred, emp):
        if len(pred) != len(emp):
            from scipy.interpolate import interp1d
            x_pred = np.linspace(0, 1, len(pred))
            x_emp = np.linspace(0, 1, len(emp))
            f = interp1d(x_pred, pred, fill_value="extrapolate")
            pred = f(x_emp)
        if np.std(pred) < 1e-6 or np.std(emp) < 1e-6:
            return 0.0
        return np.corrcoef(pred, emp)[0, 1]

    return CurveMetrics(
        rmse_spont=rmse(predicted_curves["p_spont"], empirical_curves["p_spont"]),
        rmse_go=rmse(predicted_curves["p_go"], empirical_curves["p_go"]),
        rmse_nogo=rmse(predicted_curves["p_nogo"], empirical_curves["p_nogo"]),
        correlation_spont=correlation(predicted_curves["p_spont"], empirical_curves["p_spont"]),
        correlation_go=correlation(predicted_curves["p_go"], empirical_curves["p_go"]),
        correlation_nogo=correlation(predicted_curves["p_nogo"], empirical_curves["p_nogo"]),
    )


def compute_session_metrics(
    predictions: Dict[str, np.ndarray],
    labels: Dict[str, np.ndarray],
    empirical_rates: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    """
    Compute comprehensive metrics for a session.

    Args:
        predictions: Dictionary with p_spont, p_go, p_nogo
        labels: Dictionary with spont, response, stimulus
        empirical_rates: Optional empirical rates for curve comparison

    Returns:
        Dictionary of metrics
    """
    spont = labels["spont"]
    response = labels["response"]
    stimulus = labels["stimulus"]

    p_spont = predictions["p_spont"]
    p_go = predictions["p_go"]
    p_nogo = predictions["p_nogo"]

    # gated NLL
    total_nll, nll_spont, nll_response = compute_gated_nll(
        p_spont, p_go, p_nogo, spont, response, stimulus
    )

    # brier scores
    brier_spont = compute_brier_score(p_spont, spont)

    go_mask = (spont == 0) & (stimulus == 0)
    brier_go = compute_brier_score(p_go, response, mask=go_mask)

    nogo_mask = (spont == 0) & (stimulus == 1)
    brier_nogo = compute_brier_score(p_nogo, response, mask=nogo_mask)

    metrics = {
        "nll_total": total_nll,
        "nll_spont": nll_spont,
        "nll_response": nll_response,
        "brier_spont": brier_spont,
        "brier_go": brier_go,
        "brier_nogo": brier_nogo,
        "brier_avg": (brier_spont + brier_go + brier_nogo) / 3,
        "n_trials": len(spont),
    }

    # curve metrics if empirical rates provided
    if empirical_rates is not None:
        curve_metrics = compute_curve_metrics(predictions, empirical_rates)
        metrics["rmse_spont"] = curve_metrics.rmse_spont
        metrics["rmse_go"] = curve_metrics.rmse_go
        metrics["rmse_nogo"] = curve_metrics.rmse_nogo
        metrics["corr_spont"] = curve_metrics.correlation_spont
        metrics["corr_go"] = curve_metrics.correlation_go
        metrics["corr_nogo"] = curve_metrics.correlation_nogo

    return metrics


def aggregate_metrics(
    session_metrics: List[Dict],
    weights: Optional[List[float]] = None,
) -> Dict:
    """
    Aggregate metrics across sessions.

    Args:
        session_metrics: List of per-session metric dictionaries
        weights: Optional weights (e.g., number of trials)

    Returns:
        Aggregated metrics dictionary
    """
    if not session_metrics:
        return {}

    # use number of trials as weights if not provided
    if weights is None:
        weights = [m.get("n_trials", 1) for m in session_metrics]

    weights = np.array(weights)
    weights = weights / np.sum(weights)

    # aggregate each metric
    aggregated = {}
    for key in session_metrics[0].keys():
        if key == "n_trials":
            aggregated[key] = sum(m[key] for m in session_metrics)
        else:
            values = [m[key] for m in session_metrics]
            aggregated[key] = np.average(values, weights=weights)

    return aggregated
