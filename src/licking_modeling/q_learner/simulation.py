"""
Q-learner simulation — self-contained copy.

Copied from mousemind-q_codebase/src/q_model_fitting.py (generate_synthetic_data only).
"""

import numpy as np
from .agent import QAgent, DiscreteEnvironment, QModel


def generate_synthetic_data(true_agent_params, task_settings, num_sessions=5,
                            trials_per_session=200, moving_thirst=True, moving_q=True,
                            thirst_decay_params=None, weight_params=None,
                            forced_thirst_schedule=None, stimulus_sequences=None,
                            verbose=True):
    """
    Generates synthetic data for self-consistency testing.
    Returns a list of session dictionaries.

    trials_per_session: int or list of ints.
    moving_thirst: If True, thirst decays across sessions using thirst_decay_params.
    moving_q: If True, Q-values persist across sessions (learning).
    weight_params: dict with 'stable_weight', 'thirst_scale', 'noise_std'
    forced_thirst_schedule: Optional list of initial thirst values per session (overrides decay).
    stimulus_sequences: Optional list of stimulus sequences per session.
    verbose: If True, print progress messages.
    """
    if verbose:
        print("Generating synthetic data...")

    # Handle variable session lengths
    if isinstance(trials_per_session, int):
        trials_schedule = [trials_per_session] * num_sessions
    else:
        trials_schedule = trials_per_session
        if len(trials_schedule) != num_sessions:
            num_sessions = len(trials_schedule)

    # Initialize Environment
    env = DiscreteEnvironment(task_settings)

    # Filter params for QAgent (remove non-agent params)
    excluded_params = ['stable_weight', 'thirst_scale', 'effort_scale', 'effort_ratio',
                       'fitted_initial_weight']
    excluded_params.extend(['confusion_max', 'confusion_t_mid', 'confusion_t_low'])

    agent_params = {k: v for k, v in true_agent_params.items() if k not in excluded_params}

    # Handle Confusion Params Construction
    conf_max = true_agent_params.get('confusion_max', 0.0)
    conf_t_mid = true_agent_params.get('confusion_t_mid', 0.8)
    conf_t_low = true_agent_params.get('confusion_t_low', 0.2)

    if conf_max > 0.0:
        c_mat = np.array([
            [1.0 - conf_max, conf_max, 0.0],
            [conf_max, 1.0 - conf_max, 0.0],
            [0.0, 0.0, 1.0]
        ])
        agent_params['confusion_target_matrix'] = c_mat
        if 'confusion_anchors' not in agent_params or agent_params['confusion_anchors'] is None:
            agent_params['confusion_anchors'] = [100.0, conf_t_mid, conf_t_low]

    agent = QAgent(**agent_params)
    model = QModel(agent, env)

    sessions_data = []
    initial_thirst_start = true_agent_params.get('initial_thirst', 0.05)

    for s in range(num_sessions):
        current_trials = trials_schedule[s]

        # 1. Handle Q-values (Moving vs Static)
        if not moving_q:
            agent.q_values = np.copy(agent.initial_q)
            agent.avg_reward_rate = 0.0

        # 2. Set initial thirst for this session
        if forced_thirst_schedule is not None and s < len(forced_thirst_schedule):
            agent.thirst = forced_thirst_schedule[s]
        elif moving_thirst and thirst_decay_params:
            t_start = thirst_decay_params['start']
            t_end = thirst_decay_params['end']
            if num_sessions > 1:
                ratio = t_end / t_start
                current_thirst = t_start * (ratio ** (s / (num_sessions - 1)))
            else:
                current_thirst = t_start
            agent.thirst = current_thirst
        else:
            agent.thirst = initial_thirst_start

        session_start_thirst = agent.thirst

        # Generate noisy weight measurement if params provided
        initial_weight = None
        if weight_params:
            w_stable = weight_params.get('stable_weight', 25.0)
            t_scale = weight_params.get('thirst_scale', 1.0)
            noise = weight_params.get('noise_std', 0.0)
            true_weight = w_stable * (1.0 - session_start_thirst / t_scale)
            observed_weight = true_weight + np.random.normal(0, noise)
            initial_weight = observed_weight
        else:
            true_weight = None

        # Reset internal state for new session
        agent.unabsorbed_water = 0.0
        agent.delayed_water_queue = []

        # Run simulation
        stim_seq = None
        if stimulus_sequences is not None and s < len(stimulus_sequences):
            stim_seq = stimulus_sequences[s]

        trajectory = model.simulate(current_trials, stimulus_sequence=stim_seq)

        # Standardize the data format
        session_trials = []
        for t in trajectory:
            if t['type'] == 'early_lick':
                context = 2
            else:
                context = t['stimulus']
            session_trials.append({
                'context': context,
                'action': t['action'],
                'reward': t['reward'],
                'duration': t['duration']
            })

        sessions_data.append({
            'initial_thirst': session_start_thirst,
            'initial_weight': initial_weight,
            'true_weight': true_weight,
            'trials': session_trials,
            'full_trajectory': trajectory
        })

    return sessions_data
