"""
09_session_diagnostics.py
-------------------------
Session-level diagnostic analysis comparing real vs rollout data.

Produces:
1. Per-session RMSE breakdown (which sessions are hardest?)
2. Engaged trials analysis using chunk states (real vs rollout)
3. Delta weight vs delta performance scatter (like the paper figure)
4. Session-by-session scatter + R² for n_engaged and performance

Usage:
    python scripts/09_session_diagnostics.py --lomo-dir runs/lomo_v3_satiation_mlp_bias
    python scripts/09_session_diagnostics.py --lomo-dir runs/lomo_v2_session_bias --data-dir q_model_data
"""

import argparse
import colorsys
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from licking_modeling.data.loader import load_all_mice


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def session_shade(base_rgb, frac):
    """
    Get a shade of base_rgb based on session position.
    frac=0 → dark, frac=1 → light.
    """
    r, g, b = base_rgb
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    # Lightness range: 0.15 (dark) to 0.65 (light)
    new_l = 0.15 + 0.50 * frac
    nr, ng, nb = colorsys.hls_to_rgb(h, new_l, max(s, 0.01))
    return (nr, ng, nb)


def get_mouse_session_fracs(all_metrics, mouse_id):
    """
    Return dict mapping session_idx -> fractional position (0=first, 1=last)
    for a single mouse.
    """
    sessions = sorted(
        [m for m in all_metrics if m["mouse_id"] == mouse_id],
        key=lambda m: m["session_idx"],
    )
    n = len(sessions)
    fracs = {}
    for i, s in enumerate(sessions):
        fracs[s["session_idx"]] = i / max(n - 1, 1)
    return fracs


# Base colors for each metric
COLOR_N_ENGAGED = (0.72, 0.53, 0.04)  # ochre
COLOR_PERF = (0.12, 0.25, 0.70)       # blue
COLOR_DISC_PERF = (0.42, 0.47, 0.05)  # olive green
COLOR_GRAY = (0.3, 0.3, 0.3)          # gray base for delta-delta


# ---------------------------------------------------------------------------
# Smoothing & chunk state helpers (replicated from 08_evaluate_lomo.py)
# ---------------------------------------------------------------------------

def smooth_curve(values, window=60):
    """Rolling mean smoothing."""
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def density_ratio_smooth(numerator_bool, denominator_bool, window=60):
    """
    Compute smoothed conditional rate via density-ratio smoothing.
    E.g., hit rate = smooth(is_hit) / smooth(is_go).
    """
    num_smooth = np.convolve(numerator_bool.astype(float), np.ones(window), mode="same")
    den_smooth = np.convolve(denominator_bool.astype(float), np.ones(window), mode="same")
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.clip(num_smooth / (den_smooth + 1e-6), 0, 1)
    return rate


def calculate_chunk_states(
    p_go, p_nogo, p_spont,
    detection_threshold=0.3, early_lick_threshold=0.3,
    probability_gap=0.2, sequential_limit_ratio=0.75,
    padding_size=0,
):
    """
    Classify trial phases: 0=Disengaged, 1=Hyper, 2=Detecting, 3=Discriminating.
    """
    T = len(p_go)
    chunk_states = np.zeros(T, dtype=int)

    for i in range(T):
        g, ng, el = p_go[i], p_nogo[i], p_spont[i]
        if el >= early_lick_threshold:
            chunk_states[i] = 1
        elif max(g, ng) >= detection_threshold and (max(g, ng) - el >= probability_gap):
            if (g - ng) >= probability_gap:
                chunk_states[i] = 3
            else:
                chunk_states[i] = 2
        else:
            chunk_states[i] = 0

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


# ---------------------------------------------------------------------------
# Per-session metric extraction
# ---------------------------------------------------------------------------

def compute_session_metrics(sess, preds, smooth_window=60, n_padding=200):
    """
    Compute per-session metrics for both real (empirical) and rollout data.

    Returns dict with:
        mouse_id, session_idx, num_trials, initial_weight,
        n_engaged_real, n_engaged_rollout,
        perf_real, perf_rollout,
        disc_perf_real, disc_perf_rollout,
        frac_disc_real, frac_disc_rollout,
        rmse_go, rmse_nogo, rmse_spont, rmse_session
    """
    n = len(sess.trials)
    if n == 0:
        return None

    # --- Real data: empirical smoothed rates ---
    is_go = np.array([t.is_go for t in sess.trials], dtype=float)
    is_hit = np.array([t.is_hit for t in sess.trials], dtype=float)
    is_nogo = np.array([t.is_nogo for t in sess.trials], dtype=float)
    is_fa = np.array([t.is_fa for t in sess.trials], dtype=float)
    is_spont = np.array([t.is_spont for t in sess.trials], dtype=float)

    emp_go = density_ratio_smooth(is_hit, is_go, smooth_window)
    emp_nogo = density_ratio_smooth(is_fa, is_nogo, smooth_window)
    emp_spont = smooth_curve(is_spont, smooth_window)

    # --- Rollout data ---
    if not preds.get("rollout_p_go") or len(preds["rollout_p_go"]) == 0:
        return None

    roll_go_raw = np.array(preds["rollout_p_go"])[:n]
    roll_nogo_raw = np.array(preds["rollout_p_nogo"])[:n]
    roll_spont_raw = np.array(preds["rollout_p_spont"])[:n]

    # Smooth rollout for chunk detection and RMSE
    kernel = np.ones(smooth_window) / smooth_window
    roll_go = np.convolve(roll_go_raw, kernel, mode="same")
    roll_nogo = np.convolve(roll_nogo_raw, kernel, mode="same")
    roll_spont = np.convolve(roll_spont_raw, kernel, mode="same")

    # --- Add padding for chunk state sequential enforcement ---
    pad = np.zeros(n_padding)
    emp_go_pad = np.concatenate([emp_go, pad])
    emp_nogo_pad = np.concatenate([emp_nogo, pad])
    emp_spont_pad = np.concatenate([emp_spont, pad])
    roll_go_pad = np.concatenate([roll_go, pad])
    roll_nogo_pad = np.concatenate([roll_nogo, pad])
    roll_spont_pad = np.concatenate([roll_spont, pad])

    # --- Chunk states ---
    cs_real = calculate_chunk_states(
        emp_go_pad, emp_nogo_pad, emp_spont_pad, padding_size=n_padding
    )[:n]  # trim back to real trials
    cs_rollout = calculate_chunk_states(
        roll_go_pad, roll_nogo_pad, roll_spont_pad, padding_size=n_padding
    )[:n]

    # --- Engagement counts ---
    engaged_real = (cs_real != 0)
    engaged_rollout = (cs_rollout != 0)
    n_engaged_real = int(engaged_real.sum())
    n_engaged_rollout = int(engaged_rollout.sum())

    # --- Performance over engaged trials ---
    perf_real_curve = (emp_go + (1.0 - emp_nogo)) / 2.0
    perf_roll_curve = (roll_go + (1.0 - roll_nogo)) / 2.0

    perf_real = float(np.mean(perf_real_curve[engaged_real])) if n_engaged_real > 0 else np.nan
    perf_rollout = float(np.mean(perf_roll_curve[engaged_rollout])) if n_engaged_rollout > 0 else np.nan

    # --- Discrimination performance ---
    disc_real = (cs_real == 3)
    disc_rollout = (cs_rollout == 3)

    disc_perf_real = float(np.mean(perf_real_curve[disc_real])) if disc_real.sum() > 0 else np.nan
    disc_perf_rollout = float(np.mean(perf_roll_curve[disc_rollout])) if disc_rollout.sum() > 0 else np.nan

    frac_disc_real = float(disc_real.sum() / n_engaged_real) if n_engaged_real > 0 else 0.0
    frac_disc_rollout = float(disc_rollout.sum() / n_engaged_rollout) if n_engaged_rollout > 0 else 0.0

    # --- Per-session RMSE (smoothed curves, real trials only) ---
    def rmse(a, b):
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.sum() == 0:
            return float("nan")
        return float(np.sqrt(np.mean((a[valid] - b[valid]) ** 2)))

    rmse_go = rmse(roll_go, emp_go)
    rmse_nogo = rmse(roll_nogo, emp_nogo)
    rmse_spont = rmse(roll_spont, emp_spont)

    all_roll = np.concatenate([roll_go, roll_nogo, roll_spont])
    all_emp = np.concatenate([emp_go, emp_nogo, emp_spont])
    rmse_session = rmse(all_roll, all_emp)

    # --- Teacher-forced data (if available) ---
    has_tf = preds.get("p_go") and len(preds["p_go"]) > 0

    if has_tf:
        tf_go_raw = np.array(preds["p_go"])[:n]
        tf_nogo_raw = np.array(preds["p_nogo"])[:n]
        tf_spont_raw = np.array(preds["p_spont"])[:n]

        tf_go = np.convolve(tf_go_raw, kernel, mode="same")
        tf_nogo = np.convolve(tf_nogo_raw, kernel, mode="same")
        tf_spont = np.convolve(tf_spont_raw, kernel, mode="same")

        tf_go_pad = np.concatenate([tf_go, pad])
        tf_nogo_pad = np.concatenate([tf_nogo, pad])
        tf_spont_pad = np.concatenate([tf_spont, pad])

        cs_tf = calculate_chunk_states(
            tf_go_pad, tf_nogo_pad, tf_spont_pad, padding_size=n_padding
        )[:n]

        engaged_tf = (cs_tf != 0)
        n_engaged_tf = int(engaged_tf.sum())

        perf_tf_curve = (tf_go + (1.0 - tf_nogo)) / 2.0
        perf_tf = float(np.mean(perf_tf_curve[engaged_tf])) if n_engaged_tf > 0 else np.nan

        disc_tf = (cs_tf == 3)
        disc_perf_tf = float(np.mean(perf_tf_curve[disc_tf])) if disc_tf.sum() > 0 else np.nan
        frac_disc_tf = float(disc_tf.sum() / n_engaged_tf) if n_engaged_tf > 0 else 0.0

        rmse_go_tf = rmse(tf_go, emp_go)
        rmse_nogo_tf = rmse(tf_nogo, emp_nogo)
        rmse_spont_tf = rmse(tf_spont, emp_spont)

        all_tf = np.concatenate([tf_go, tf_nogo, tf_spont])
        rmse_session_tf = rmse(all_tf, all_emp)
    else:
        n_engaged_tf = np.nan
        perf_tf = np.nan
        disc_perf_tf = np.nan
        frac_disc_tf = np.nan
        rmse_go_tf = np.nan
        rmse_nogo_tf = np.nan
        rmse_spont_tf = np.nan
        rmse_session_tf = np.nan

    return {
        "mouse_id": sess.mouse_id,
        "session_idx": sess.session_idx,
        "num_trials": n,
        "initial_weight": float(sess.initial_weight) if sess.initial_weight is not None else np.nan,
        "n_engaged_real": n_engaged_real,
        "n_engaged_rollout": n_engaged_rollout,
        "perf_real": perf_real,
        "perf_rollout": perf_rollout,
        "disc_perf_real": disc_perf_real,
        "disc_perf_rollout": disc_perf_rollout,
        "frac_disc_real": frac_disc_real,
        "frac_disc_rollout": frac_disc_rollout,
        "rmse_go": rmse_go,
        "rmse_nogo": rmse_nogo,
        "rmse_spont": rmse_spont,
        "rmse_session": rmse_session,
        # Teacher-forced metrics
        "n_engaged_tf": n_engaged_tf,
        "perf_tf": perf_tf,
        "disc_perf_tf": disc_perf_tf,
        "frac_disc_tf": frac_disc_tf,
        "rmse_go_tf": rmse_go_tf,
        "rmse_nogo_tf": rmse_nogo_tf,
        "rmse_spont_tf": rmse_spont_tf,
        "rmse_session_tf": rmse_session_tf,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _add_regression(ax, all_x, all_y, line_color="k"):
    """Add regression line and stats to an axis. Returns (r, r2, p)."""
    valid = [(x, y) for x, y in zip(all_x, all_y) if np.isfinite(x) and np.isfinite(y)]
    if len(valid) <= 2:
        return None
    vx, vy = zip(*valid)
    r, p = stats.pearsonr(vx, vy)
    slope, intercept, _, _, _ = stats.linregress(vx, vy)
    xs = np.linspace(min(vx), max(vx), 100)
    ax.plot(xs, slope * xs + intercept, color=line_color, linewidth=2, alpha=0.6)
    return r, r**2, p


def plot_per_session_rmse(all_session_metrics, save_path, mode="rollout"):
    """Bar chart of per-session RMSE, grouped by mouse, colored by metric.
    mode: 'rollout' or 'tf' (teacher-forced).
    """
    suffix = "_tf" if mode == "tf" else ""
    go_key = f"rmse_go{suffix}"
    nogo_key = f"rmse_nogo{suffix}"
    spont_key = f"rmse_spont{suffix}"
    session_key = f"rmse_session{suffix}"
    mode_label = "Teacher-Forced" if mode == "tf" else "Rollout"

    mice = sorted(set(m["mouse_id"] for m in all_session_metrics))

    fig, axes = plt.subplots(len(mice), 1, figsize=(14, 2.2 * len(mice)), sharex=False)
    if len(mice) == 1:
        axes = [axes]

    for ax, mid in zip(axes, mice):
        sessions = sorted(
            [m for m in all_session_metrics if m["mouse_id"] == mid],
            key=lambda m: m["session_idx"],
        )
        x = np.arange(len(sessions))
        w = 0.25

        go_vals = [s[go_key] for s in sessions]
        nogo_vals = [s[nogo_key] for s in sessions]
        spont_vals = [s[spont_key] for s in sessions]

        ax.bar(x - w, go_vals, w, label="Hit", color="green", alpha=0.7)
        ax.bar(x, nogo_vals, w, label="FA", color="red", alpha=0.7)
        ax.bar(x + w, spont_vals, w, label="Spont", color="black", alpha=0.5)

        ax.set_ylabel("RMSE")
        ax.set_title(f"{mid}  ({mode_label} global={np.nanmean([s[session_key] for s in sessions]):.3f})")
        ax.set_xticks(x)
        ax.set_xticklabels([f"S{s['session_idx']}" for s in sessions], fontsize=8)
        ax.set_ylim(0, max(0.5, max(go_vals + nogo_vals) * 1.1))
        if mid == mice[0]:
            ax.legend(fontsize=7, loc="upper right")

    plt.suptitle(f"Per-Session RMSE ({mode_label})", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def plot_engaged_scatter(all_session_metrics, save_path, mode="rollout"):
    """
    Session-by-session scatter: real vs model for n_engaged and performance.
    mode: 'rollout' or 'tf' (teacher-forced).
    Colors: brown (n_engaged), blue (perf), dark green (disc perf).
    Within each mouse, shades go from dark (early session) to light (late session).
    """
    suffix = "_rollout" if mode == "rollout" else "_tf"
    eng_key = f"n_engaged{suffix}"
    perf_key = f"perf{suffix}"
    disc_key = f"disc_perf{suffix}"
    mode_label = "Teacher-Forced" if mode == "tf" else "Rollout"

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    mice = sorted(set(m["mouse_id"] for m in all_session_metrics))

    # Precompute session fracs for shading
    all_fracs = {}
    for mid in mice:
        all_fracs[mid] = get_mouse_session_fracs(all_session_metrics, mid)

    # --- Panel 1: n_engaged (brown) ---
    ax = axes[0]
    all_x, all_y = [], []
    for m in all_session_metrics:
        if np.isnan(m[eng_key]):
            continue
        frac = all_fracs[m["mouse_id"]][m["session_idx"]]
        c = session_shade(COLOR_N_ENGAGED, frac)
        ax.scatter(m["n_engaged_real"], m[eng_key],
                   color=c, s=35, alpha=0.8, edgecolors="none")
        all_x.append(m["n_engaged_real"])
        all_y.append(m[eng_key])

    if all_x:
        lims = [0, max(max(all_x), max(all_y)) * 1.1]
        ax.plot(lims, lims, "k--", alpha=0.3, label="Identity")
    result = _add_regression(ax, all_x, all_y, line_color=COLOR_N_ENGAGED)
    if result:
        r, r2, p = result
        ax.set_title(f"N Engaged Trials\nR={r:.3f}  R²={r2:.3f}  p={p:.2e}")
    ax.set_xlabel("Real")
    ax.set_ylabel(mode_label)

    # --- Panel 2: Performance (blue) ---
    ax = axes[1]
    all_x, all_y = [], []
    for m in all_session_metrics:
        if np.isnan(m["perf_real"]) or np.isnan(m[perf_key]):
            continue
        frac = all_fracs[m["mouse_id"]][m["session_idx"]]
        c = session_shade(COLOR_PERF, frac)
        ax.scatter(m["perf_real"], m[perf_key],
                   color=c, s=35, alpha=0.8, edgecolors="none")
        all_x.append(m["perf_real"])
        all_y.append(m[perf_key])

    ax.plot([0.4, 1.0], [0.4, 1.0], "k--", alpha=0.3)
    result = _add_regression(ax, all_x, all_y, line_color=COLOR_PERF)
    if result:
        r, r2, p = result
        ax.set_title(f"Performance (Engaged Trials)\nR={r:.3f}  R²={r2:.3f}  p={p:.2e}")
    ax.set_xlabel("Real")
    ax.set_ylabel(mode_label)
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.4, 1.0)

    # --- Panel 3: Discrimination performance (dark green) ---
    ax = axes[2]
    all_x, all_y = [], []
    for m in all_session_metrics:
        if np.isnan(m["disc_perf_real"]) or np.isnan(m[disc_key]):
            continue
        frac = all_fracs[m["mouse_id"]][m["session_idx"]]
        c = session_shade(COLOR_DISC_PERF, frac)
        ax.scatter(m["disc_perf_real"], m[disc_key],
                   color=c, s=35, alpha=0.8, edgecolors="none")
        all_x.append(m["disc_perf_real"])
        all_y.append(m[disc_key])

    ax.plot([0.4, 1.0], [0.4, 1.0], "k--", alpha=0.3)
    result = _add_regression(ax, all_x, all_y, line_color=COLOR_DISC_PERF)
    if result:
        r, r2, p = result
        ax.set_title(f"Discrim Performance\nR={r:.3f}  R²={r2:.3f}  p={p:.2e}")
    ax.set_xlabel("Real")
    ax.set_ylabel(mode_label)
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.4, 1.0)

    plt.suptitle(f"Session Metrics: Real vs {mode_label}", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def plot_session_duration_scatter(all_session_metrics, save_path, mode="rollout"):
    """
    Scatter of session duration (n_engaged): real vs model.
    mode: 'rollout' or 'tf' (teacher-forced).
    Brown shading, dark=early session, light=late session.
    """
    suffix = "_rollout" if mode == "rollout" else "_tf"
    eng_key = f"n_engaged{suffix}"
    mode_label = "Teacher-Forced" if mode == "tf" else "Rollout"

    fig, ax = plt.subplots(1, 1, figsize=(7, 6))

    mice = sorted(set(m["mouse_id"] for m in all_session_metrics))
    all_fracs = {}
    for mid in mice:
        all_fracs[mid] = get_mouse_session_fracs(all_session_metrics, mid)

    all_x, all_y = [], []
    for m in all_session_metrics:
        if np.isnan(m[eng_key]):
            continue
        frac = all_fracs[m["mouse_id"]][m["session_idx"]]
        c = session_shade(COLOR_N_ENGAGED, frac)
        ax.scatter(m["n_engaged_real"], m[eng_key],
                   color=c, s=40, alpha=0.8, edgecolors="none")
        all_x.append(m["n_engaged_real"])
        all_y.append(m[eng_key])

    if all_x:
        lims = [0, max(max(all_x), max(all_y)) * 1.1]
        ax.plot(lims, lims, "k--", alpha=0.3, label="Identity")
    result = _add_regression(ax, all_x, all_y, line_color=COLOR_N_ENGAGED)
    if result:
        r, r2, p = result
        ax.set_title(f"Session Duration ({mode_label})\nR={r:.3f}  R²={r2:.3f}  p={p:.2e}")
    ax.set_xlabel("Real")
    ax.set_ylabel(mode_label)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def plot_delta_weight_vs_delta_perf(all_session_metrics, save_path):
    """
    Delta initial weight vs delta performance across consecutive sessions.
    3 panels: Real, Rollout, Teacher-Forced.
    Gray shading: dark=early transitions, light=late transitions.
    """
    mice = sorted(set(m["mouse_id"] for m in all_session_metrics))

    # Check if TF data is available
    has_tf = any(np.isfinite(m.get("perf_tf", np.nan)) for m in all_session_metrics)

    # Compute deltas per mouse, with transition fracs for shading
    all_deltas_real = []   # (dw, dp, frac)
    all_deltas_rollout = []
    all_deltas_tf = []

    for mid in mice:
        sessions = sorted(
            [m for m in all_session_metrics if m["mouse_id"] == mid],
            key=lambda m: m["session_idx"],
        )
        if len(sessions) < 2:
            continue

        n_trans = len(sessions) - 1
        for i in range(n_trans):
            w1 = sessions[i]["initial_weight"]
            w2 = sessions[i + 1]["initial_weight"]
            p1_r = sessions[i]["perf_real"]
            p2_r = sessions[i + 1]["perf_real"]
            p1_m = sessions[i]["perf_rollout"]
            p2_m = sessions[i + 1]["perf_rollout"]

            if any(np.isnan(v) for v in [w1, w2, p1_r, p2_r, p1_m, p2_m]):
                continue

            delta_w = w2 - w1
            frac = i / max(n_trans - 1, 1)

            all_deltas_real.append((delta_w, p2_r - p1_r, frac))
            all_deltas_rollout.append((delta_w, p2_m - p1_m, frac))

            if has_tf:
                p1_tf = sessions[i].get("perf_tf", np.nan)
                p2_tf = sessions[i + 1].get("perf_tf", np.nan)
                if np.isfinite(p1_tf) and np.isfinite(p2_tf):
                    all_deltas_tf.append((delta_w, p2_tf - p1_tf, frac))

    # --- Pooled scatter ---
    n_panels = 3 if has_tf else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6))

    def _plot_panel(ax, deltas, title_prefix):
        for dw_val, dp_val, frac in deltas:
            c = session_shade(COLOR_GRAY, frac)
            ax.scatter(dw_val, dp_val, color=c, s=40, alpha=0.8, edgecolors="none")
        if len(deltas) > 2:
            dx = [d[0] for d in deltas]
            dy = [d[1] for d in deltas]
            r, p = stats.pearsonr(dx, dy)
            slope, intercept, _, _, _ = stats.linregress(dx, dy)
            xs = np.linspace(min(dx), max(dx), 100)
            ax.plot(xs, slope * xs + intercept, "k-", linewidth=2, alpha=0.7)
            ax.set_title(f"{title_prefix}\nR={r:.3f}  R²={r**2:.3f}  p={p:.2e}  n={len(dx)}")
        ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
        ax.axvline(0, color="gray", linestyle="--", alpha=0.4)
        ax.set_xlabel("Delta Initial Weight (g)")
        ax.set_ylabel("Delta Performance (engaged)")

    _plot_panel(axes[0], all_deltas_real, "REAL DATA")
    _plot_panel(axes[1], all_deltas_rollout, "ROLLOUT")
    if has_tf:
        _plot_panel(axes[2], all_deltas_tf, "TEACHER-FORCED")

    plt.suptitle("Delta Weight vs Delta Performance (Consecutive Sessions)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def plot_delta_weight_vs_delta_perf_per_mouse(all_session_metrics, save_dir):
    """
    Individual per-mouse panels: delta weight vs delta perf, real vs rollout vs TF overlaid.
    Shaded by transition order: dark=early, light=late.
    """
    mice = sorted(set(m["mouse_id"] for m in all_session_metrics))
    has_tf = any(np.isfinite(m.get("perf_tf", np.nan)) for m in all_session_metrics)

    n_mice = len(mice)
    cols = 4
    rows = (n_mice + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
    axes = axes.flatten()

    for idx, mid in enumerate(mice):
        ax = axes[idx]
        sessions = sorted(
            [m for m in all_session_metrics if m["mouse_id"] == mid],
            key=lambda m: m["session_idx"],
        )

        n_trans = len(sessions) - 1
        for i in range(n_trans):
            w1 = sessions[i]["initial_weight"]
            w2 = sessions[i + 1]["initial_weight"]
            p1_r = sessions[i]["perf_real"]
            p2_r = sessions[i + 1]["perf_real"]
            p1_m = sessions[i]["perf_rollout"]
            p2_m = sessions[i + 1]["perf_rollout"]

            if any(np.isnan(v) for v in [w1, w2, p1_r, p2_r, p1_m, p2_m]):
                continue

            frac = i / max(n_trans - 1, 1)
            dw = w2 - w1

            c_real = session_shade((0.0, 0.2, 0.7), frac)   # blue shades
            c_roll = session_shade((0.15, 0.15, 0.15), frac)  # black/gray shades

            ax.scatter(dw, p2_r - p1_r, color=c_real, s=40, alpha=0.8, zorder=3,
                       edgecolors="none")
            ax.scatter(dw, p2_m - p1_m, color=c_roll, s=40, alpha=0.8, zorder=3,
                       marker="s", edgecolors="none")
            # Connect real to rollout
            ax.plot([dw, dw], [p2_r - p1_r, p2_m - p1_m],
                    color="gray", alpha=0.3, linewidth=1)

            # Teacher-forced
            if has_tf:
                p1_tf = sessions[i].get("perf_tf", np.nan)
                p2_tf = sessions[i + 1].get("perf_tf", np.nan)
                if np.isfinite(p1_tf) and np.isfinite(p2_tf):
                    c_tf = session_shade((0.6, 0.1, 0.1), frac)  # red shades
                    ax.scatter(dw, p2_tf - p1_tf, color=c_tf, s=40, alpha=0.8, zorder=3,
                               marker="D", edgecolors="none")

        ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
        ax.axvline(0, color="gray", linestyle="--", alpha=0.4)
        ax.set_title(f"{mid} ({n_trans} trans.)", fontsize=10)
        ax.set_xlabel("dW (g)", fontsize=8)
        ax.set_ylabel("dPerf", fontsize=8)
        if idx == 0:
            # Manual legend
            ax.scatter([], [], color=(0.0, 0.2, 0.7), s=30, label="Real")
            ax.scatter([], [], color=(0.15, 0.15, 0.15), s=30, marker="s", label="Rollout")
            if has_tf:
                ax.scatter([], [], color=(0.6, 0.1, 0.1), s=30, marker="D", label="Teacher-Forced")
            ax.legend(fontsize=7)

    # Hide unused axes
    for idx in range(len(mice), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle("Per-Mouse: Delta Weight vs Delta Performance", fontsize=13, y=1.01)
    plt.tight_layout()
    save_path = save_dir / "delta_weight_perf_per_mouse.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def print_summary_table(all_session_metrics):
    """Print per-mouse summary of session-level metrics (rollout + teacher-forced)."""
    mice = sorted(set(m["mouse_id"] for m in all_session_metrics))
    has_tf = any(np.isfinite(m.get("perf_tf", np.nan)) for m in all_session_metrics)

    # --- Rollout table ---
    print(f"\n{'='*110}")
    print(f"Per-Mouse Session Diagnostic Summary (ROLLOUT)")
    print(f"{'='*110}")
    print(f"{'Mouse':<8} {'nSess':>5} {'EngReal':>8} {'EngRoll':>8} "
          f"{'PerfReal':>9} {'PerfRoll':>9} {'dW-dP_R':>8} {'dW-dP_M':>8} "
          f"{'RMSE_go':>8} {'RMSE_ng':>8} {'RMSE_sp':>8}")
    print("-" * 110)

    for mid in mice:
        sessions = sorted(
            [m for m in all_session_metrics if m["mouse_id"] == mid],
            key=lambda m: m["session_idx"],
        )
        n_sess = len(sessions)
        avg_eng_r = np.nanmean([s["n_engaged_real"] for s in sessions])
        avg_eng_m = np.nanmean([s["n_engaged_rollout"] for s in sessions])
        avg_perf_r = np.nanmean([s["perf_real"] for s in sessions])
        avg_perf_m = np.nanmean([s["perf_rollout"] for s in sessions])
        avg_rmse_go = np.nanmean([s["rmse_go"] for s in sessions])
        avg_rmse_ng = np.nanmean([s["rmse_nogo"] for s in sessions])
        avg_rmse_sp = np.nanmean([s["rmse_spont"] for s in sessions])

        dw_r, dp_r, dp_m = [], [], []
        for i in range(len(sessions) - 1):
            w1, w2 = sessions[i]["initial_weight"], sessions[i + 1]["initial_weight"]
            p1_r, p2_r = sessions[i]["perf_real"], sessions[i + 1]["perf_real"]
            p1_m, p2_m = sessions[i]["perf_rollout"], sessions[i + 1]["perf_rollout"]
            if all(np.isfinite(v) for v in [w1, w2, p1_r, p2_r, p1_m, p2_m]):
                dw_r.append(w2 - w1)
                dp_r.append(p2_r - p1_r)
                dp_m.append(p2_m - p1_m)

        r_real = stats.pearsonr(dw_r, dp_r)[0] if len(dw_r) > 2 else np.nan
        r_model = stats.pearsonr(dw_r, dp_m)[0] if len(dw_r) > 2 else np.nan

        print(f"{mid:<8} {n_sess:>5} {avg_eng_r:>8.0f} {avg_eng_m:>8.0f} "
              f"{avg_perf_r:>9.3f} {avg_perf_m:>9.3f} {r_real:>8.3f} {r_model:>8.3f} "
              f"{avg_rmse_go:>8.3f} {avg_rmse_ng:>8.3f} {avg_rmse_sp:>8.3f}")

    print("-" * 110)

    # Pooled rollout stats
    all_eng_r = [m["n_engaged_real"] for m in all_session_metrics]
    all_eng_m = [m["n_engaged_rollout"] for m in all_session_metrics]
    r_eng, p_eng = stats.pearsonr(all_eng_r, all_eng_m)
    print(f"\nPooled N_engaged (Rollout) R={r_eng:.3f}, R²={r_eng**2:.3f}, p={p_eng:.2e}")

    valid_perf = [(m["perf_real"], m["perf_rollout"]) for m in all_session_metrics
                  if np.isfinite(m["perf_real"]) and np.isfinite(m["perf_rollout"])]
    if valid_perf:
        pr, pm = zip(*valid_perf)
        r_perf, p_perf = stats.pearsonr(pr, pm)
        print(f"Pooled Perf(engaged) (Rollout) R={r_perf:.3f}, R²={r_perf**2:.3f}, p={p_perf:.2e}")

    valid_disc = [(m["disc_perf_real"], m["disc_perf_rollout"]) for m in all_session_metrics
                  if np.isfinite(m["disc_perf_real"]) and np.isfinite(m["disc_perf_rollout"])]
    if valid_disc:
        dr, dm = zip(*valid_disc)
        r_disc, p_disc = stats.pearsonr(dr, dm)
        print(f"Pooled DiscPerf (Rollout) R={r_disc:.3f}, R²={r_disc**2:.3f}, p={p_disc:.2e}")

    # --- Teacher-forced table ---
    if has_tf:
        print(f"\n{'='*110}")
        print(f"Per-Mouse Session Diagnostic Summary (TEACHER-FORCED)")
        print(f"{'='*110}")
        print(f"{'Mouse':<8} {'nSess':>5} {'EngReal':>8} {'EngTF':>8} "
              f"{'PerfReal':>9} {'PerfTF':>9} {'dW-dP_R':>8} {'dW-dP_TF':>8} "
              f"{'RMSE_go':>8} {'RMSE_ng':>8} {'RMSE_sp':>8}")
        print("-" * 110)

        for mid in mice:
            sessions = sorted(
                [m for m in all_session_metrics if m["mouse_id"] == mid],
                key=lambda m: m["session_idx"],
            )
            n_sess = len(sessions)
            avg_eng_r = np.nanmean([s["n_engaged_real"] for s in sessions])
            avg_eng_tf = np.nanmean([s["n_engaged_tf"] for s in sessions])
            avg_perf_r = np.nanmean([s["perf_real"] for s in sessions])
            avg_perf_tf = np.nanmean([s["perf_tf"] for s in sessions])
            avg_rmse_go = np.nanmean([s["rmse_go_tf"] for s in sessions])
            avg_rmse_ng = np.nanmean([s["rmse_nogo_tf"] for s in sessions])
            avg_rmse_sp = np.nanmean([s["rmse_spont_tf"] for s in sessions])

            dw_r, dp_r, dp_tf = [], [], []
            for i in range(len(sessions) - 1):
                w1, w2 = sessions[i]["initial_weight"], sessions[i + 1]["initial_weight"]
                p1_r, p2_r = sessions[i]["perf_real"], sessions[i + 1]["perf_real"]
                p1_tf = sessions[i].get("perf_tf", np.nan)
                p2_tf = sessions[i + 1].get("perf_tf", np.nan)
                if all(np.isfinite(v) for v in [w1, w2, p1_r, p2_r, p1_tf, p2_tf]):
                    dw_r.append(w2 - w1)
                    dp_r.append(p2_r - p1_r)
                    dp_tf.append(p2_tf - p1_tf)

            r_real = stats.pearsonr(dw_r, dp_r)[0] if len(dw_r) > 2 else np.nan
            r_tf = stats.pearsonr(dw_r, dp_tf)[0] if len(dw_r) > 2 else np.nan

            print(f"{mid:<8} {n_sess:>5} {avg_eng_r:>8.0f} {avg_eng_tf:>8.0f} "
                  f"{avg_perf_r:>9.3f} {avg_perf_tf:>9.3f} {r_real:>8.3f} {r_tf:>8.3f} "
                  f"{avg_rmse_go:>8.3f} {avg_rmse_ng:>8.3f} {avg_rmse_sp:>8.3f}")

        print("-" * 110)

        # Pooled TF stats
        valid_eng_tf = [(m["n_engaged_real"], m["n_engaged_tf"]) for m in all_session_metrics
                        if np.isfinite(m.get("n_engaged_tf", np.nan))]
        if valid_eng_tf:
            er, et = zip(*valid_eng_tf)
            r_eng_tf, p_eng_tf = stats.pearsonr(er, et)
            print(f"\nPooled N_engaged (TF) R={r_eng_tf:.3f}, R²={r_eng_tf**2:.3f}, p={p_eng_tf:.2e}")

        valid_perf_tf = [(m["perf_real"], m["perf_tf"]) for m in all_session_metrics
                         if np.isfinite(m["perf_real"]) and np.isfinite(m.get("perf_tf", np.nan))]
        if valid_perf_tf:
            pr, pt = zip(*valid_perf_tf)
            r_perf_tf, p_perf_tf = stats.pearsonr(pr, pt)
            print(f"Pooled Perf(engaged) (TF) R={r_perf_tf:.3f}, R²={r_perf_tf**2:.3f}, p={p_perf_tf:.2e}")

        valid_disc_tf = [(m["disc_perf_real"], m["disc_perf_tf"]) for m in all_session_metrics
                         if np.isfinite(m["disc_perf_real"]) and np.isfinite(m.get("disc_perf_tf", np.nan))]
        if valid_disc_tf:
            dr, dt = zip(*valid_disc_tf)
            r_disc_tf, p_disc_tf = stats.pearsonr(dr, dt)
            print(f"Pooled DiscPerf (TF) R={r_disc_tf:.3f}, R²={r_disc_tf**2:.3f}, p={p_disc_tf:.2e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_diagnostics(lomo_dir, data_dir, smooth_window=60):
    """
    Run session diagnostics programmatically (called from 08_evaluate_lomo.py).
    Returns the session metrics list.
    """
    lomo_dir = Path(lomo_dir)
    data_dir = Path(data_dir)

    # Load results
    results_file = lomo_dir / "all_results.json"
    if not results_file.exists():
        all_results = {}
        for mouse_dir in lomo_dir.glob("mouse_*"):
            pred_file = mouse_dir / "all_predictions.json"
            if pred_file.exists():
                mid = mouse_dir.name.replace("mouse_", "")
                with open(pred_file) as f:
                    all_results[mid] = json.load(f)
    else:
        print(f"Loading results from {results_file}")
        with open(results_file) as f:
            all_results = json.load(f)

    if not all_results:
        print("No results found for diagnostics.")
        return []

    # Load original data
    print(f"Loading original data from {data_dir}...")
    mice = load_all_mice(data_dir, exclude_synthetic=True)
    mice_map = {m.mouse_id: m for m in mice}

    # Compute per-session metrics
    print("Computing per-session metrics...")
    all_session_metrics = []

    for mid, preds_list in sorted(all_results.items()):
        if mid not in mice_map:
            continue

        mouse = mice_map[mid]
        sessions = sorted(mouse.sessions, key=lambda s: s.session_idx)
        preds_map = {p["session_idx"]: p for p in preds_list}

        for sess in sessions:
            if sess.session_idx not in preds_map:
                continue
            preds = preds_map[sess.session_idx]
            metrics = compute_session_metrics(sess, preds, smooth_window=smooth_window)
            if metrics is not None:
                all_session_metrics.append(metrics)

    print(f"Computed metrics for {len(all_session_metrics)} sessions")

    # Create output directory
    diag_dir = lomo_dir / "diagnostics"
    diag_dir.mkdir(exist_ok=True)

    # Save raw metrics
    def clean_for_json(obj):
        if isinstance(obj, float) and np.isnan(obj):
            return None
        if isinstance(obj, dict):
            return {k: clean_for_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean_for_json(v) for v in obj]
        return obj

    with open(diag_dir / "session_metrics.json", "w") as f:
        json.dump(clean_for_json(all_session_metrics), f, indent=2)

    # Print summary
    print_summary_table(all_session_metrics)

    # Check if TF data is available
    has_tf = any(np.isfinite(m.get("perf_tf", np.nan)) for m in all_session_metrics)

    # Generate plots — Rollout
    print("\nGenerating diagnostic plots (Rollout)...")
    plot_per_session_rmse(all_session_metrics, diag_dir / "per_session_rmse.png", mode="rollout")
    plot_engaged_scatter(all_session_metrics, diag_dir / "engaged_scatter.png", mode="rollout")
    plot_session_duration_scatter(all_session_metrics, diag_dir / "session_duration_scatter.png", mode="rollout")
    plot_delta_weight_vs_delta_perf(all_session_metrics, diag_dir / "delta_weight_perf_pooled.png")
    plot_delta_weight_vs_delta_perf_per_mouse(all_session_metrics, diag_dir)

    # Generate plots — Teacher-Forced
    if has_tf:
        print("\nGenerating diagnostic plots (Teacher-Forced)...")
        plot_per_session_rmse(all_session_metrics, diag_dir / "per_session_rmse_tf.png", mode="tf")
        plot_engaged_scatter(all_session_metrics, diag_dir / "engaged_scatter_tf.png", mode="tf")
        plot_session_duration_scatter(all_session_metrics, diag_dir / "session_duration_scatter_tf.png", mode="tf")

    print(f"All diagnostics saved to: {diag_dir}")
    return all_session_metrics


def main():
    parser = argparse.ArgumentParser(description="Session-level diagnostics")
    parser.add_argument("--lomo-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("q_model_data"))
    parser.add_argument("--smooth-window", type=int, default=60)
    args = parser.parse_args()

    run_diagnostics(args.lomo_dir, args.data_dir, args.smooth_window)


if __name__ == "__main__":
    main()
