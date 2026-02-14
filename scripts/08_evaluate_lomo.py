"""
08_evaluate_lomo.py
-------------------
Evaluate and visualize LOMO (or LOSO) cross-validation results.

Produces per-mouse concatenated session plots and summary metrics.
Compatible with output from both 07_train_lomo.py and 05_train_loso.py.

Usage:
    python scripts/08_evaluate_lomo.py --lomo-dir runs/lomo_XXXX_regimeC
    python scripts/08_evaluate_lomo.py --lomo-dir runs/lomo_XXXX_regimeC --data-dir q_model_data
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import load_all_mice
from licking_modeling.viz.style import apply_style, COLORS, ALPHAS


def smooth_curve(values, window=40):
    """Apply rolling mean smoothing."""
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def compute_nll(p_pred, y_true):
    """Compute mean negative log-likelihood."""
    eps = 1e-7
    p = np.clip(p_pred, eps, 1 - eps)
    nll = -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))
    return nll


def compute_brier(p_pred, y_true):
    """Compute Brier score."""
    return np.mean((p_pred - y_true) ** 2)


def plot_mouse_all_sessions(
    mouse_id: str,
    predictions_list: list,
    mouse_data: object,
    save_path: Path = None,
    method_label: str = "LOMO",
):
    """Plot concatenated session predictions for a mouse."""
    apply_style()

    sessions = sorted(mouse_data.sessions, key=lambda s: s.session_idx)

    # Build a map from session_idx -> predictions
    preds_map = {}
    for p in predictions_list:
        preds_map[p["session_idx"]] = p

    # Collect data for concatenation
    all_p_go, all_p_nogo, all_p_spont = [], [], []
    all_emp_go, all_emp_nogo, all_emp_spont = [], [], []
    # For rollout
    all_roll_go, all_roll_nogo, all_roll_spont = [], [], []
    has_rollout = False

    session_boundaries = []
    current_trial = 0
    session_labels = []

    for sess in sessions:
        s_idx = sess.session_idx
        if s_idx not in preds_map:
            continue

        preds = preds_map[s_idx]

        p_go = np.array(preds["p_go"])
        p_nogo = np.array(preds["p_nogo"])
        p_spont = np.array(preds["p_spont"])

        # Empirical spont rate
        spont_arr = np.array([1.0 if t.is_spont else 0.0 for t in sess.trials])
        emp_spont = smooth_curve(spont_arr, window=60)

        # Empirical go rate (hit rate among go trials)
        is_go = np.array([1.0 if t.is_go else 0.0 for t in sess.trials])
        is_hit = np.array([1.0 if t.is_hit else 0.0 for t in sess.trials])
        kernel = np.ones(40)
        smooth_is_hit = np.convolve(is_hit, kernel, mode="same")
        smooth_is_go = np.convolve(is_go, kernel, mode="same")
        with np.errstate(divide="ignore", invalid="ignore"):
            emp_go = smooth_is_hit / smooth_is_go
            emp_go[smooth_is_go < 0.1] = np.nan

        # Empirical nogo rate (FA rate among nogo trials)
        is_nogo = np.array([1.0 if t.is_nogo else 0.0 for t in sess.trials])
        is_fa = np.array([1.0 if t.is_fa else 0.0 for t in sess.trials])
        smooth_is_fa = np.convolve(is_fa, kernel, mode="same")
        smooth_is_nogo = np.convolve(is_nogo, kernel, mode="same")
        with np.errstate(divide="ignore", invalid="ignore"):
            emp_nogo = smooth_is_fa / smooth_is_nogo
            emp_nogo[smooth_is_nogo < 0.1] = np.nan

        all_p_go.append(p_go)
        all_p_nogo.append(p_nogo)
        all_p_spont.append(p_spont)
        all_emp_go.append(emp_go)
        all_emp_nogo.append(emp_nogo)
        all_emp_spont.append(emp_spont)

        # Rollout predictions (if present)
        if preds.get("rollout_p_go") and len(preds["rollout_p_go"]) > 0:
            has_rollout = True
            all_roll_go.append(np.array(preds["rollout_p_go"]))
            all_roll_nogo.append(np.array(preds["rollout_p_nogo"]))
            all_roll_spont.append(np.array(preds["rollout_p_spont"]))

        n = len(p_go)
        session_boundaries.append(current_trial + n)
        session_labels.append((current_trial + n / 2, f"S{s_idx}"))
        current_trial += n

    if not all_p_go:
        return

    full_p_go = np.concatenate(all_p_go)
    full_p_nogo = np.concatenate(all_p_nogo)
    full_p_spont = np.concatenate(all_p_spont)
    full_emp_go = np.concatenate(all_emp_go)
    full_emp_nogo = np.concatenate(all_emp_nogo)
    full_emp_spont = np.concatenate(all_emp_spont)

    if has_rollout:
        full_roll_go = np.concatenate(all_roll_go)
        full_roll_nogo = np.concatenate(all_roll_nogo)
        full_roll_spont = np.concatenate(all_roll_spont)

    # Plotting
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    plt.subplots_adjust(hspace=0.15)

    trials = np.arange(len(full_p_go))

    def plot_panel(ax, pred, emp, color, label, rollout=None):
        ax.plot(trials, emp, color="black", alpha=0.3, linewidth=1, label="Empirical")
        ax.plot(trials, pred, color=color, linewidth=1.5, label=f"Model ({method_label})")
        if rollout is not None:
            ax.plot(trials, rollout, color=color, linewidth=1, linestyle="--",
                    alpha=0.6, label="Generative rollout")
        for b in session_boundaries:
            ax.axvline(b, color="gray", linestyle=":", alpha=0.5)
        ax.set_ylabel(label)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right", fontsize=8)

    roll_spont = full_roll_spont if has_rollout else None
    roll_go = full_roll_go if has_rollout else None
    roll_nogo = full_roll_nogo if has_rollout else None

    plot_panel(axes[0], full_p_spont, full_emp_spont, COLORS["spont"], "P(Spont)", roll_spont)
    plot_panel(axes[1], full_p_go, full_emp_go, COLORS["go"], "P(Go|Hit)", roll_go)
    plot_panel(axes[2], full_p_nogo, full_emp_nogo, COLORS["nogo"], "P(NoGo|FA)", roll_nogo)

    val_loss = predictions_list[0].get("best_val_loss", None)
    title = f"Mouse {mouse_id} - {method_label} Cross-Validation"
    if val_loss is not None:
        title += f"  (val_loss={val_loss:.4f})"
    axes[0].set_title(title)

    # Session ticks
    axes[2].set_xticks([x[0] for x in session_labels])
    axes[2].set_xticklabels([x[1] for x in session_labels], rotation=90, fontsize=8)
    axes[2].set_xlabel("Session")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved {save_path}")

    plt.close()


def calculate_chunk_states(
    p_go, p_nogo, p_spont,
    detection_threshold=0.3, early_lick_threshold=0.3,
    probability_gap=0.2, sequential_limit_ratio=0.75,
    padding_size=0,
):
    """
    Classify trial phases based on smoothed probability dynamics.

    Matches the logic in q_model_utils.calculate_chunk_states().

    States: 0=Disengaged, 1=Hypermotivated, 2=Detecting, 3=Discriminating.
    """
    T = len(p_go)
    chunk_states = np.zeros(T, dtype=int)

    for i in range(T):
        g, ng, el = p_go[i], p_nogo[i], p_spont[i]
        if el >= early_lick_threshold:
            chunk_states[i] = 1  # Hypermotivated
        elif max(g, ng) >= detection_threshold and (max(g, ng) - el >= probability_gap):
            if (g - ng) >= probability_gap:
                chunk_states[i] = 3  # Discriminating
            else:
                chunk_states[i] = 2  # Detecting
        else:
            chunk_states[i] = 0  # Disengaged

    # Enforce sequential progression
    filtered = chunk_states.copy()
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
        filtered[last_hyper + 1:last_detect + 1] = 2

    start_discrim = max(last_hyper, last_detect)
    if last_discrim > start_discrim:
        filtered[start_discrim + 1:last_discrim + 1] = 3

    start_disengaged = max(last_hyper, last_detect, last_discrim)
    if start_disengaged < len(filtered) - 1:
        filtered[start_disengaged + 1:] = 0

    return filtered


def plot_mouse_rollout_comparison(
    mouse_id: str,
    predictions_list: list,
    mouse_data: object,
    save_path: Path = None,
    smooth_window: int = 60,
    method_label: str = "LOMO",
    n_padding: int = 200,
    teacher_forced: bool = False,
):
    """
    Plot model predictions vs real data in the q_model visualization style.

    When teacher_forced=False (default): uses rollout_p_* (on-policy generative rollout).
    When teacher_forced=True: uses p_* (off-policy teacher-forced predictions).

    Panel 1: Smoothed behavioral rates - model (solid bold) vs data (dashed light)
             with chunk state shading and RMSE annotations.
    Panel 2: Trial outcome raster from real data.
    Panel 3: Session initial weights with polynomial trend.
    Panel 4: Session performance metrics (from chunk analysis).
    """
    apply_style()

    sessions = sorted(mouse_data.sessions, key=lambda s: s.session_idx)
    preds_map = {p["session_idx"]: p for p in predictions_list}

    # Per-session data collection
    all_roll_go, all_roll_nogo, all_roll_spont = [], [], []
    all_emp_go, all_emp_nogo, all_emp_spont = [], [], []
    all_chunk_states = []
    all_perf_rates = []

    all_hit_bool, all_miss_bool = [], []
    all_fa_bool, all_cr_bool = [], []
    all_early_bool = []

    session_boundaries = []
    session_start_indices = []
    session_weights = []
    current_trial = 0
    session_labels = []

    session_metrics = {
        "avg_performance": [],
        "avg_discrimination_perf": [],
        "fraction_discrimination": [],
    }

    # Disengagement boundary tracking
    all_obs_disengage = []    # observed: last lick trial (real data)
    all_pred_disengage = []   # predicted: last engaged trial (rollout chunk states)

    kernel = np.ones(smooth_window) / smooth_window

    for sess in sessions:
        s_idx = sess.session_idx
        if s_idx not in preds_map:
            continue
        preds = preds_map[s_idx]

        n = len(sess.trials)
        if n == 0:
            continue

        # Select prediction keys based on mode
        if teacher_forced:
            go_key, nogo_key, spont_key = "p_go", "p_nogo", "p_spont"
        else:
            go_key, nogo_key, spont_key = "rollout_p_go", "rollout_p_nogo", "rollout_p_spont"

        # Check prediction data exists
        if not preds.get(go_key) or len(preds[go_key]) == 0:
            continue

        # --- Model predictions ---
        roll_go_raw = np.array(preds[go_key])
        roll_nogo_raw = np.array(preds[nogo_key])
        roll_spont_raw = np.array(preds[spont_key])

        # --- Empirical rates from real data ---
        is_go = np.array([1.0 if t.is_go else 0.0 for t in sess.trials])
        is_hit = np.array([1.0 if t.is_hit else 0.0 for t in sess.trials])
        is_nogo = np.array([1.0 if t.is_nogo else 0.0 for t in sess.trials])
        is_fa = np.array([1.0 if t.is_fa else 0.0 for t in sess.trials])
        is_spont = np.array([1.0 if t.is_spont else 0.0 for t in sess.trials])

        # Append zero-padding for visual separation
        if n_padding > 0:
            pad = np.zeros(n_padding)
            roll_go_raw = np.concatenate([roll_go_raw, pad])
            roll_nogo_raw = np.concatenate([roll_nogo_raw, pad])
            roll_spont_raw = np.concatenate([roll_spont_raw, pad])
            is_go = np.concatenate([is_go, pad])
            is_hit = np.concatenate([is_hit, pad])
            is_nogo = np.concatenate([is_nogo, pad])
            is_fa = np.concatenate([is_fa, pad])
            is_spont = np.concatenate([is_spont, pad])

        n_total = n + n_padding

        # Smooth rollout
        roll_go = np.convolve(roll_go_raw, kernel, mode="same")
        roll_nogo = np.convolve(roll_nogo_raw, kernel, mode="same")
        roll_spont = np.convolve(roll_spont_raw, kernel, mode="same")

        # Empirical: density-ratio smoothing
        go_density = np.convolve(is_go, np.ones(smooth_window), mode="same")
        hit_density = np.convolve(is_hit, np.ones(smooth_window), mode="same")
        with np.errstate(divide="ignore", invalid="ignore"):
            emp_go = np.clip(hit_density / (go_density + 1e-6), 0, 1)

        nogo_density = np.convolve(is_nogo, np.ones(smooth_window), mode="same")
        fa_density = np.convolve(is_fa, np.ones(smooth_window), mode="same")
        with np.errstate(divide="ignore", invalid="ignore"):
            emp_nogo = np.clip(fa_density / (nogo_density + 1e-6), 0, 1)

        emp_spont = np.convolve(is_spont, kernel, mode="same")

        # Performance rate from rollout
        perf = (roll_go + (1.0 - roll_nogo)) / 2.0

        # Chunk states (on rollout curves)
        chunk_states = calculate_chunk_states(
            roll_go, roll_nogo, roll_spont, padding_size=n_padding
        )

        # Session metrics from chunk states
        is_discrimination = (chunk_states == 3)
        is_engaged = (chunk_states != 0)

        if np.sum(is_engaged) > 0:
            frac_disc = np.sum(is_discrimination) / np.sum(is_engaged)
            avg_perf = np.mean(perf[is_engaged])
        else:
            frac_disc = 0.0
            avg_perf = 0.0

        if np.sum(is_discrimination) > 0:
            avg_disc_perf = np.mean(perf[is_discrimination])
        else:
            avg_disc_perf = np.nan

        session_metrics["avg_performance"].append(avg_perf)
        session_metrics["avg_discrimination_perf"].append(avg_disc_perf)
        session_metrics["fraction_discrimination"].append(frac_disc)

        # Store smoothed curves
        all_roll_go.append(roll_go)
        all_roll_nogo.append(roll_nogo)
        all_roll_spont.append(roll_spont)
        all_emp_go.append(emp_go)
        all_emp_nogo.append(emp_nogo)
        all_emp_spont.append(emp_spont)
        all_chunk_states.append(chunk_states)
        all_perf_rates.append(perf)

        # Trial outcome booleans (real data only, padding is empty)
        hit_bool = np.zeros(n_total, dtype=bool)
        miss_bool = np.zeros(n_total, dtype=bool)
        fa_bool = np.zeros(n_total, dtype=bool)
        cr_bool = np.zeros(n_total, dtype=bool)
        early_bool = np.zeros(n_total, dtype=bool)

        hit_bool[:n] = np.array([t.is_hit for t in sess.trials])
        miss_bool[:n] = np.array([t.is_miss for t in sess.trials])
        fa_bool[:n] = np.array([t.is_fa for t in sess.trials])
        cr_bool[:n] = np.array([t.is_cr for t in sess.trials])
        early_bool[:n] = np.array([t.is_spont for t in sess.trials])

        all_hit_bool.append(hit_bool)
        all_miss_bool.append(miss_bool)
        all_fa_bool.append(fa_bool)
        all_cr_bool.append(cr_bool)
        all_early_bool.append(early_bool)

        # Disengagement boundaries
        # Observed: last trial with any lick (real data, no padding)
        any_lick = hit_bool[:n] | fa_bool[:n] | early_bool[:n]
        obs_dis = int(np.where(any_lick)[0][-1]) + 1 if any_lick.any() else n
        all_obs_disengage.append(obs_dis)

        # Predicted: last engaged trial from rollout chunk states (no padding)
        chunk_nonpad = chunk_states[:n]
        engaged_mask = (chunk_nonpad != 0)
        pred_dis = int(np.where(engaged_mask)[0][-1]) + 1 if engaged_mask.any() else 0
        all_pred_disengage.append(pred_dis)

        session_start_indices.append(current_trial)
        session_labels.append((current_trial + n / 2, f"S{s_idx}"))
        current_trial += n_total
        session_boundaries.append(current_trial)

        session_weights.append(sess.initial_weight)

    if not all_roll_go:
        return

    # Concatenate for RMSE
    full_roll_go = np.concatenate(all_roll_go)
    full_roll_nogo = np.concatenate(all_roll_nogo)
    full_roll_spont = np.concatenate(all_roll_spont)
    full_emp_go = np.concatenate(all_emp_go)
    full_emp_nogo = np.concatenate(all_emp_nogo)
    full_emp_spont = np.concatenate(all_emp_spont)

    # Compute RMSE per curve
    def rmse(a, b):
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.sum() == 0:
            return float("nan")
        return np.sqrt(np.mean((a[valid] - b[valid]) ** 2))

    rmse_go = rmse(full_roll_go, full_emp_go)
    rmse_nogo = rmse(full_roll_nogo, full_emp_nogo)
    rmse_spont = rmse(full_roll_spont, full_emp_spont)
    all_roll = np.concatenate([full_roll_go, full_roll_nogo, full_roll_spont])
    all_emp = np.concatenate([full_emp_go, full_emp_nogo, full_emp_spont])
    rmse_global = rmse(all_roll, all_emp)

    total_trials = current_trial

    # --- Plotting (4 panels like q_model style) ---
    fig, axes = plt.subplots(
        4, 1, figsize=(16, 20), sharex=False,
        gridspec_kw={"height_ratios": [2, 2, 1, 1]},
    )
    plt.subplots_adjust(hspace=0.4)

    # Panel 1: Smoothed rates with chunk state shading
    ax = axes[0]

    for i in range(len(all_roll_go)):
        start = session_start_indices[i]
        n_s = len(all_roll_go[i])
        steps = np.arange(start, start + n_s)

        # Data (dashed, lighter) - behind
        ax.plot(steps, all_emp_go[i], color="green", linewidth=1.5, alpha=0.4, linestyle="--")
        ax.plot(steps, all_emp_nogo[i], color="red", linewidth=1.5, alpha=0.4, linestyle="--")
        ax.plot(steps, all_emp_spont[i], color="black", linewidth=1.5, alpha=0.4, linestyle="--")

        # Model predictions (solid, bold) - on top
        mode_label = "Teacher-Forced" if teacher_forced else "Rollout"
        ax.plot(steps, all_roll_go[i], color="green", linewidth=2,
                label=f"Hit Rate ({mode_label})" if i == 0 else "")
        ax.plot(steps, all_roll_nogo[i], color="red", linewidth=2,
                label=f"FA Rate ({mode_label})" if i == 0 else "")
        ax.plot(steps, all_roll_spont[i], color="black", linewidth=2,
                label=f"Spont Rate ({mode_label})" if i == 0 else "")

        # Performance: (hit + (1 - fa)) / 2
        ax.plot(steps, all_perf_rates[i], color="gray", linewidth=1.5, linestyle=":", alpha=0.5)

        # Chunk state shading
        cs = all_chunk_states[i]
        ax.fill_between(steps, 0, 1, where=(cs == 1), color="black", alpha=0.1,
                         transform=ax.get_xaxis_transform())
        ax.fill_between(steps, 0, 1, where=(cs == 2), color="orange", alpha=0.1,
                         transform=ax.get_xaxis_transform())
        ax.fill_between(steps, 0, 1, where=(cs == 3), color="green", alpha=0.1,
                         transform=ax.get_xaxis_transform())

    # Disengagement boundary lines
    for i in range(len(all_obs_disengage)):
        start = session_start_indices[i]
        ax.axvline(start + all_obs_disengage[i], color="black", linewidth=1.5,
                   linestyle="-", alpha=0.6,
                   label="Observed disengage" if i == 0 else "")
        ax.axvline(start + all_pred_disengage[i], color="gray", linewidth=1.5,
                   linestyle="--", alpha=0.6,
                   label="Predicted disengage" if i == 0 else "")

    for b in session_boundaries[:-1]:
        ax.axvline(b, color="gray", linestyle=":", alpha=0.5)

    ax.set_ylabel("Probability / Rate")
    mode_title = "Teacher-Forced" if teacher_forced else "Generative Rollout"
    ax.set_title(
        f"{mouse_id} - {mode_title} vs Data (Smooth={smooth_window})    "
        f"RMSE: Hit={rmse_go:.3f}  FA={rmse_nogo:.3f}  "
        f"Spont={rmse_spont:.3f}  Global={rmse_global:.3f}"
    )
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, total_trials)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Trial outcome raster
    ax = axes[1]
    for i in range(len(all_hit_bool)):
        start = session_start_indices[i]
        n_s = len(all_hit_bool[i])
        steps = np.arange(start, start + n_s)

        mask = all_hit_bool[i]
        if mask.any():
            ax.scatter(steps[mask], np.full(mask.sum(), 1.1), color="green", s=15, marker="|")
        mask = all_fa_bool[i]
        if mask.any():
            ax.scatter(steps[mask], np.full(mask.sum(), 0.9), color="red", s=15, marker="|")
        mask = all_early_bool[i]
        if mask.any():
            ax.scatter(steps[mask], np.full(mask.sum(), 1.0), color="black", s=15, marker="x")
        mask = all_miss_bool[i]
        if mask.any():
            ax.scatter(steps[mask], np.full(mask.sum(), 0.1), color="green", s=8, marker=".", alpha=0.5)
        mask = all_cr_bool[i]
        if mask.any():
            ax.scatter(steps[mask], np.full(mask.sum(), -0.1), color="red", s=8, marker=".", alpha=0.5)

    for b in session_boundaries[:-1]:
        ax.axvline(b, color="gray", linestyle=":", alpha=0.5)

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No Lick", "Lick"])
    ax.set_ylabel("Response")
    ax.set_title("Trial Outcomes (Real Data)")
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(0, total_trials)
    ax.grid(True, alpha=0.3, axis="x")

    # Session ticks on panel 2
    ax.set_xticks([x[0] for x in session_labels])
    ax.set_xticklabels([x[1] for x in session_labels], rotation=90, fontsize=8)

    # Panel 3: Session initial weights
    ax = axes[2]
    valid_w = [
        (session_start_indices[i], session_weights[i])
        for i in range(len(session_weights))
        if not np.isnan(session_weights[i])
    ]
    if valid_w:
        starts, weights = zip(*valid_w)
        ax.plot(starts, weights, color="black", linestyle="--", linewidth=1.5,
                label="Observed Weight")
        ax.scatter(starts, weights, color="black", s=40, marker="o", zorder=5)

        # Polynomial trend fit
        if len(starts) >= 3:
            sess_idx = np.arange(len(starts))
            coeffs = np.polyfit(sess_idx, weights, min(3, len(starts) - 1))
            poly = np.poly1d(coeffs)
            x_smooth = np.linspace(0, len(starts) - 1, 200)
            y_smooth = poly(x_smooth)
            x_plot = np.interp(x_smooth, sess_idx, starts)
            ax.plot(x_plot, y_smooth, color="black", linestyle="-", linewidth=2.0,
                    alpha=0.6, label="Trend Fit")

    for b in session_boundaries[:-1]:
        ax.axvline(b, color="gray", linestyle=":", alpha=0.5)

    ax.set_ylabel("Weight (g)")
    ax.set_title("Session Initial Weights")
    ax.set_xlim(0, total_trials)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: Session performance metrics
    ax = axes[3]
    n_sessions = len(session_metrics["avg_performance"])
    sess_nums = np.arange(1, n_sessions + 1)

    ax.plot(sess_nums, session_metrics["avg_performance"], color="blue", marker="o",
            label="Avg Performance", linestyle="-")
    ax.plot(sess_nums, session_metrics["avg_discrimination_perf"], color="darkgreen",
            marker="s", label="Avg Discrim Perf", linestyle="-")
    ax.plot(sess_nums, session_metrics["fraction_discrimination"], color="green",
            marker="^", label="Frac Discrim", linestyle="--")

    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylabel("Metric Value")
    ax.set_xlabel("Session Number")
    ax.set_title(f"Session Performance Metrics (from {mode_title})")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(sess_nums)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved {save_path}")
    plt.close()

    return {
        "rmse_go": rmse_go,
        "rmse_nogo": rmse_nogo,
        "rmse_spont": rmse_spont,
        "rmse_global": rmse_global,
    }


def compute_mouse_metrics(predictions_list: list, mouse_data: object) -> dict:
    """Compute evaluation metrics for one mouse."""
    sessions = sorted(mouse_data.sessions, key=lambda s: s.session_idx)
    preds_map = {p["session_idx"]: p for p in predictions_list}

    all_spont_pred, all_spont_true = [], []
    all_go_pred, all_go_true = [], []
    all_nogo_pred, all_nogo_true = [], []

    for sess in sessions:
        if sess.session_idx not in preds_map:
            continue
        preds = preds_map[sess.session_idx]

        p_spont = np.array(preds["p_spont"])
        p_go = np.array(preds["p_go"])
        p_nogo = np.array(preds["p_nogo"])

        for t_idx, trial in enumerate(sess.trials):
            all_spont_pred.append(p_spont[t_idx])
            all_spont_true.append(1.0 if trial.is_spont else 0.0)

            if not trial.is_spont:
                if trial.is_go:
                    all_go_pred.append(p_go[t_idx])
                    all_go_true.append(1.0 if trial.is_hit else 0.0)
                elif trial.is_nogo:
                    all_nogo_pred.append(p_nogo[t_idx])
                    all_nogo_true.append(1.0 if trial.is_fa else 0.0)

    metrics = {}

    if all_spont_pred:
        metrics["spont_nll"] = compute_nll(np.array(all_spont_pred), np.array(all_spont_true))
        metrics["spont_brier"] = compute_brier(np.array(all_spont_pred), np.array(all_spont_true))
        metrics["spont_n"] = len(all_spont_pred)

    if all_go_pred:
        metrics["go_nll"] = compute_nll(np.array(all_go_pred), np.array(all_go_true))
        metrics["go_brier"] = compute_brier(np.array(all_go_pred), np.array(all_go_true))
        metrics["go_n"] = len(all_go_pred)

    if all_nogo_pred:
        metrics["nogo_nll"] = compute_nll(np.array(all_nogo_pred), np.array(all_nogo_true))
        metrics["nogo_brier"] = compute_brier(np.array(all_nogo_pred), np.array(all_nogo_true))
        metrics["nogo_n"] = len(all_nogo_pred)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate LOMO/LOSO results")
    parser.add_argument("--lomo-dir", type=Path, required=True,
                        help="Directory with LOMO (or LOSO) results")
    parser.add_argument("--data-dir", type=Path, default=Path("q_model_data"),
                        help="Directory containing original pkl files")
    parser.add_argument("--method-label", type=str, default=None,
                        help="Label for plots (auto-detected if not set)")
    args = parser.parse_args()

    # Auto-detect method from directory name
    if args.method_label:
        method_label = args.method_label
    elif "lomo" in str(args.lomo_dir).lower():
        method_label = "LOMO"
    else:
        method_label = "LOSO"

    # Load results
    results_file = args.lomo_dir / "all_results.json"
    if not results_file.exists():
        # Try assembling from per-mouse files
        print("No all_results.json found, assembling from per-mouse files...")
        all_results = {}
        for mouse_dir in args.lomo_dir.glob("mouse_*"):
            pred_file = mouse_dir / "all_predictions.json"
            if pred_file.exists():
                mid = mouse_dir.name.replace("mouse_", "")
                with open(pred_file) as f:
                    all_results[mid] = json.load(f)
        if not all_results:
            print(f"No results found in {args.lomo_dir}")
            return
    else:
        print(f"Loading results from {results_file}")
        with open(results_file) as f:
            all_results = json.load(f)

    print(f"Found predictions for {len(all_results)} mice")

    # Load original data for empirical curves
    print(f"Loading original data from {args.data_dir}...")
    mice = load_all_mice(args.data_dir, exclude_synthetic=True)
    mice_map = {m.mouse_id: m for m in mice}

    # Create output directory
    out_dir = args.lomo_dir / "plots"
    out_dir.mkdir(exist_ok=True)

    # Plot and compute metrics for each mouse
    all_metrics = {}
    all_rmse = {}
    all_rmse_tf = {}
    for mid, preds in sorted(all_results.items()):
        if mid not in mice_map:
            print(f"  Warning: mouse {mid} not found in data, skipping")
            continue

        print(f"Processing {mid} ({len(preds)} sessions)...")

        # Plot: teacher-forced predictions (3-panel overlay)
        plot_mouse_all_sessions(
            mid, preds, mice_map[mid],
            save_path=out_dir / f"{mid}_{method_label.lower()}_full.png",
            method_label=method_label,
        )

        # Plot: rollout comparison (on-policy, q_model style)
        rmse_result = plot_mouse_rollout_comparison(
            mid, preds, mice_map[mid],
            save_path=out_dir / f"{mid}_{method_label.lower()}_rollout.png",
            method_label=method_label,
        )
        if rmse_result:
            all_rmse[mid] = rmse_result

        # Plot: teacher-forced comparison (off-policy, same layout)
        rmse_tf = plot_mouse_rollout_comparison(
            mid, preds, mice_map[mid],
            save_path=out_dir / f"{mid}_{method_label.lower()}_teacher_forced.png",
            method_label=method_label,
            teacher_forced=True,
        )
        if rmse_tf:
            all_rmse_tf[mid] = rmse_tf

        # Metrics
        metrics = compute_mouse_metrics(preds, mice_map[mid])
        all_metrics[mid] = metrics

    # Save metrics
    with open(args.lomo_dir / "evaluation_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Print summary table
    print(f"\n{'='*70}")
    print(f"{method_label} Evaluation Summary")
    print(f"{'='*70}")
    print(f"{'Mouse':<8} {'Spont NLL':>10} {'Go NLL':>10} {'NoGo NLL':>10} "
          f"{'Spont Brier':>12} {'Go Brier':>10} {'NoGo Brier':>10}")
    print("-" * 70)

    spont_nlls, go_nlls, nogo_nlls = [], [], []
    for mid in sorted(all_metrics.keys()):
        m = all_metrics[mid]
        s_nll = m.get("spont_nll", float("nan"))
        g_nll = m.get("go_nll", float("nan"))
        n_nll = m.get("nogo_nll", float("nan"))
        s_bri = m.get("spont_brier", float("nan"))
        g_bri = m.get("go_brier", float("nan"))
        n_bri = m.get("nogo_brier", float("nan"))
        print(f"{mid:<8} {s_nll:>10.4f} {g_nll:>10.4f} {n_nll:>10.4f} "
              f"{s_bri:>12.4f} {g_bri:>10.4f} {n_bri:>10.4f}")
        if not np.isnan(s_nll): spont_nlls.append(s_nll)
        if not np.isnan(g_nll): go_nlls.append(g_nll)
        if not np.isnan(n_nll): nogo_nlls.append(n_nll)

    print("-" * 70)
    print(f"{'MEAN':<8} {np.mean(spont_nlls):>10.4f} {np.mean(go_nlls):>10.4f} "
          f"{np.mean(nogo_nlls):>10.4f}")
    # RMSE summary (rollout vs data)
    if all_rmse:
        print(f"\n{'='*60}")
        print(f"Rollout RMSE Summary (smoothed curves)")
        print(f"{'='*60}")
        print(f"{'Mouse':<8} {'Hit RMSE':>10} {'FA RMSE':>10} {'Spont RMSE':>12} {'Global RMSE':>12}")
        print("-" * 60)
        r_go, r_nogo, r_spont, r_global = [], [], [], []
        for mid in sorted(all_rmse.keys()):
            r = all_rmse[mid]
            print(f"{mid:<8} {r['rmse_go']:>10.4f} {r['rmse_nogo']:>10.4f} "
                  f"{r['rmse_spont']:>12.4f} {r['rmse_global']:>12.4f}")
            r_go.append(r["rmse_go"])
            r_nogo.append(r["rmse_nogo"])
            r_spont.append(r["rmse_spont"])
            r_global.append(r["rmse_global"])
        print("-" * 60)
        print(f"{'MEAN':<8} {np.mean(r_go):>10.4f} {np.mean(r_nogo):>10.4f} "
              f"{np.mean(r_spont):>12.4f} {np.mean(r_global):>12.4f}")

        # Save RMSE to file
        with open(args.lomo_dir / "rollout_rmse.json", "w") as f:
            json.dump(all_rmse, f, indent=2)

    # Teacher-forced RMSE summary
    if all_rmse_tf:
        print(f"\n{'='*60}")
        print(f"Teacher-Forced RMSE Summary (smoothed curves)")
        print(f"{'='*60}")
        print(f"{'Mouse':<8} {'Hit RMSE':>10} {'FA RMSE':>10} {'Spont RMSE':>12} {'Global RMSE':>12}")
        print("-" * 60)
        tf_go, tf_nogo, tf_spont, tf_global = [], [], [], []
        for mid in sorted(all_rmse_tf.keys()):
            r = all_rmse_tf[mid]
            print(f"{mid:<8} {r['rmse_go']:>10.4f} {r['rmse_nogo']:>10.4f} "
                  f"{r['rmse_spont']:>12.4f} {r['rmse_global']:>12.4f}")
            tf_go.append(r["rmse_go"])
            tf_nogo.append(r["rmse_nogo"])
            tf_spont.append(r["rmse_spont"])
            tf_global.append(r["rmse_global"])
        print("-" * 60)
        print(f"{'MEAN':<8} {np.mean(tf_go):>10.4f} {np.mean(tf_nogo):>10.4f} "
              f"{np.mean(tf_spont):>12.4f} {np.mean(tf_global):>12.4f}")

        with open(args.lomo_dir / "teacher_forced_rmse.json", "w") as f:
            json.dump(all_rmse_tf, f, indent=2)

    print(f"\nPlots saved to: {out_dir}")
    print(f"Metrics saved to: {args.lomo_dir / 'evaluation_metrics.json'}")

    # Run session diagnostics automatically
    print(f"\n{'='*60}")
    print("Running session-level diagnostics...")
    print(f"{'='*60}")
    import subprocess
    subprocess.run([
        sys.executable,
        str(project_root / "scripts" / "09_session_diagnostics.py"),
        "--lomo-dir", str(args.lomo_dir),
        "--data-dir", str(args.data_dir),
    ])


if __name__ == "__main__":
    main()
