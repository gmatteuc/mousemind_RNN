"""
Q-learner visualization — self-contained copy.

Copied from mousemind-q_codebase/src/q_model_utils.py (visualize_all_sampled_sessions).
Produces 4-panel plots: smoothed rates + chunk shading, trial outcomes scatter,
weights, session metrics.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .utils import calculate_smoothed_estimates, calculate_chunk_states


def visualize_all_sampled_sessions(sessions_data, mouse_name="Unknown", save_path=None,
                                   show_plot=False):
    """
    Visualizes all sessions concatenated with chunking and performance metrics.

    For synthetic data: no detrending, no ground_truth overlay. Just raw weights
    and the standard 4-panel layout.

    Args:
        sessions_data (list): List of session dicts with 'full_trajectory', 'initial_weight'.
        mouse_name (str): Label for the plot.
        save_path (str): File path to save the plot.
        show_plot (bool): Whether to display the plot interactively.
    """
    all_hit_rates = []
    all_fa_rates = []
    all_early_rates = []
    all_perf_rates = []
    all_chunk_states = []

    all_hit_bool = []
    all_miss_bool = []
    all_fa_bool = []
    all_cr_bool = []
    all_early_bool = []

    session_boundaries = []
    session_start_indices = []
    session_weights = []

    session_metrics = {
        'avg_performance': [],
        'avg_discrimination_perf': [],
        'fraction_discrimination': []
    }

    current_step = 0
    smooth_par = 60

    for i, session in enumerate(sessions_data):
        trajectory = session.get('full_trajectory', [])
        n_trials = len(trajectory)

        if n_trials == 0:
            continue

        # Extract arrays
        contexts = []
        actions = []

        for t in trajectory:
            if 'action' in t:
                actions.append(t['action'])
            elif isinstance(t, (list, tuple)):
                actions.append(t[1])
            else:
                actions.append(0)

            if isinstance(t, dict):
                if t.get('type') == 'early_lick':
                    contexts.append(2)
                elif 'stimulus' in t:
                    contexts.append(t['stimulus'])
                elif 'context' in t:
                    contexts.append(t['context'])
                else:
                    contexts.append(-1)
            elif isinstance(t, (list, tuple)):
                contexts.append(t[0])
            else:
                contexts.append(-1)

        contexts = np.array(contexts)
        actions = np.array(actions)

        is_go = (contexts == 0)
        is_nogo = (contexts == 1)
        is_spont = (contexts == 2)
        is_lick = (actions == 1)

        hit_bool = is_go & is_lick
        miss_bool = is_go & ~is_lick
        fa_bool = is_nogo & is_lick
        cr_bool = is_nogo & ~is_lick
        early_bool = is_spont & is_lick

        smoothed_estimates = calculate_smoothed_estimates(trajectory, smoothing_window=smooth_par)
        hit_rate = smoothed_estimates[:, 0]
        fa_rate = smoothed_estimates[:, 1]
        early_rate = smoothed_estimates[:, 2]
        perf_rate = (hit_rate + (1.0 - fa_rate)) / 2.0

        # Chunking for metrics
        probs_for_chunking = np.column_stack((hit_rate, fa_rate, early_rate))
        padding_count = sum(1 for t in trajectory if isinstance(t, dict) and t.get('is_padding', False))
        filtered_chunk_states = calculate_chunk_states(probs_for_chunking, padding_size=padding_count)

        # Calculate metrics
        is_discrimination = (filtered_chunk_states == 3)
        is_engaged = (filtered_chunk_states != 0)

        if np.sum(is_engaged) > 0:
            frac_disc = np.sum(is_discrimination) / np.sum(is_engaged)
            avg_perf = np.mean(perf_rate[is_engaged])
        else:
            frac_disc = 0.0
            avg_perf = 0.0

        if np.sum(is_discrimination) > 0:
            avg_disc_perf = np.mean(perf_rate[is_discrimination])
        else:
            avg_disc_perf = np.nan

        session_metrics['avg_performance'].append(avg_perf)
        session_metrics['avg_discrimination_perf'].append(avg_disc_perf)
        session_metrics['fraction_discrimination'].append(frac_disc)

        all_hit_rates.append(hit_rate)
        all_fa_rates.append(fa_rate)
        all_early_rates.append(early_rate)
        all_perf_rates.append(perf_rate)
        all_chunk_states.append(filtered_chunk_states)

        all_hit_bool.append(hit_bool)
        all_miss_bool.append(miss_bool)
        all_fa_bool.append(fa_bool)
        all_cr_bool.append(cr_bool)
        all_early_bool.append(early_bool)

        session_start_indices.append(current_step)
        current_step += n_trials
        session_boundaries.append(current_step)

        weight = session.get('initial_weight')
        if weight is None:
            weight = np.nan
        session_weights.append(weight)

    if not all_hit_rates:
        print("No valid data found.")
        return

    # --- Plotting ---
    fig, axes = plt.subplots(4, 1, figsize=(16, 20), sharex=False,
                             gridspec_kw={'height_ratios': [2, 2, 1, 1]})
    plt.subplots_adjust(hspace=0.4)

    # Subplot 1: Smoothed Curves
    ax = axes[0]
    for i in range(len(all_hit_rates)):
        start_idx = session_start_indices[i]
        steps = np.arange(start_idx, start_idx + len(all_hit_rates[i]))
        ax.plot(steps, all_hit_rates[i], color='green', linewidth=2, label='Hit' if i == 0 else "")
        ax.plot(steps, all_fa_rates[i], color='red', linewidth=2, label='FA' if i == 0 else "")
        ax.plot(steps, all_early_rates[i], color='black', linewidth=2, label='Early' if i == 0 else "")
        ax.plot(steps, all_perf_rates[i], color='gray', linewidth=2, linestyle=':', alpha=0.5)

        chunk_states = all_chunk_states[i]
        ax.fill_between(steps, 0, 1, where=(chunk_states == 1), color='black', alpha=0.1,
                         transform=ax.get_xaxis_transform())
        ax.fill_between(steps, 0, 1, where=(chunk_states == 2), color='orange', alpha=0.1,
                         transform=ax.get_xaxis_transform())
        ax.fill_between(steps, 0, 1, where=(chunk_states == 3), color='green', alpha=0.1,
                         transform=ax.get_xaxis_transform())

    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)

    ax.set_ylabel('Probability / Rate')
    ax.set_title(f'{mouse_name} - Synthetic Sessions - Behavioral Rates (Smooth={smooth_par})')
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, current_step)
    ax.legend(loc='upper right', fontsize='small')
    ax.grid(True, alpha=0.3)

    # Subplot 2: Event Booleans (Realization)
    ax = axes[1]
    for i in range(len(all_hit_bool)):
        start_idx = session_start_indices[i]
        steps = np.arange(start_idx, start_idx + len(all_hit_bool[i]))

        ax.scatter(steps[all_hit_bool[i]], np.full(np.sum(all_hit_bool[i]), 1.1),
                   color='green', s=20, marker='|')
        ax.scatter(steps[all_fa_bool[i]], np.full(np.sum(all_fa_bool[i]), 0.9),
                   color='red', s=20, marker='|')
        ax.scatter(steps[all_early_bool[i]], np.full(np.sum(all_early_bool[i]), 1.0),
                   color='black', s=20, marker='x')
        ax.scatter(steps[all_miss_bool[i]], np.full(np.sum(all_miss_bool[i]), 0.1),
                   color='green', s=10, marker='.', alpha=0.5)
        ax.scatter(steps[all_cr_bool[i]], np.full(np.sum(all_cr_bool[i]), -0.1),
                   color='red', s=10, marker='.', alpha=0.5)

    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)

    ax.set_yticks([0, 1])
    ax.set_yticklabels(['No Lick', 'Lick'])
    ax.set_ylabel('Response')
    ax.set_title('Trial Outcomes (Realization)')
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(0, current_step)
    ax.grid(True, alpha=0.3, axis='x')

    # Subplot 3: Initial Weights (raw, no detrending)
    ax = axes[2]
    valid_indices = [i for i, w in enumerate(session_weights) if not np.isnan(w)]
    valid_starts = [session_start_indices[i] for i in valid_indices]
    valid_weights = [session_weights[i] for i in valid_indices]
    if valid_weights:
        ax.plot(valid_starts, valid_weights, color='black', linestyle='--', linewidth=1.5,
                label='Sampled Weight')
        ax.scatter(valid_starts, valid_weights, color='black', s=40, marker='o', zorder=5)

    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)

    ax.set_ylabel('Weight (g)')
    ax.set_title('Session Initial Weights (Sampled)')
    ax.set_xlim(0, current_step)
    ax.grid(True, alpha=0.3)
    if valid_weights:
        ax.legend(loc='upper right', fontsize='small')

    # Subplot 4: Session Metrics
    ax = axes[3]
    sessions = np.arange(1, len(session_metrics['avg_performance']) + 1)

    ax.plot(sessions, session_metrics['avg_performance'], color='blue', marker='o',
            label='Avg Perf', linestyle='-')
    ax.plot(sessions, session_metrics['avg_discrimination_perf'], color='darkgreen', marker='s',
            label='Avg Discrim Perf', linestyle='-')
    ax.plot(sessions, session_metrics['fraction_discrimination'], color='green', marker='^',
            label='Frac Discrim', linestyle='--')

    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylabel('Metric Value')
    ax.set_xlabel('Session Number')
    ax.set_title('Session Performance Metrics')
    ax.set_ylim(0, 1.05)
    if len(sessions) <= 20:
        ax.set_xticks(sessions)
    ax.legend(loc='lower right', fontsize='small')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)
