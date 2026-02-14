"""
Q-Model Utilities Module
-------------------------
This module contains utility functions for the MouseMind Q-Model pipeline.

Functions include:
- Data pre-processing (augmentation, detrending)
- Simulation plotting and visualization (real time traces, summaries)
- Smoothing and estimation of behavioral rates
- Model replay logic (Open-Loop evaluation)
- Metrics calculation (NLL, RMSE)

Dependencies: numpy, matplotlib, scipy (implied usage)
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
import copy

def augment_data_with_quiet_period(sessions_data, task_settings, n_trials=600):
    """
    Augments data with post-session quiet period to constrain thirst decay.
    This adds a "quiet" tail of trials where no action is taken.
    """
    # Perform Data Augmentation to constrain thirst decay adding a "quiet" tail of session to each session
    sessions_data_for_fitting = copy.deepcopy(sessions_data)
    # Derive augmentation parameters from task settings
    probs = task_settings['stimulus_probabilities']
    # Normalize probabilities for Go/NoGo
    total_p = probs['go'] + probs['nogo']
    p_go = probs['go'] / total_p
    p_nogo = probs['nogo'] / total_p
    ts = task_settings['time_settings']
    aug_duration = ts['quiet'] + ts['response'] + ts['ITI']

    print(f"Augmenting data with post-session quiet period ({n_trials} trials, dur={aug_duration}s) to constrain thirst decay...")    
    for session in sessions_data_for_fitting:
        contexts = np.random.choice([0, 1], size=n_trials, p=[p_go, p_nogo])
        for ctx in contexts:
            session['trials'].append({
                'context': int(ctx), 
                'action': 0,  # No Lick
                'reward': 0,
                'duration': aug_duration,
                'is_padding': True
            })
            # Update full_trajectory for visualization
            if 'full_trajectory' in session:
                session['full_trajectory'].append({
                    'probabilities': [0.0, 0.0, 0.0],
                    'q_values': [0.0, 0.0, 0.0],
                    'thirst': 0.0,
                    'avg_reward_rate': 0.0,
                    'action': 0,
                    'reward': 0,
                    'context': int(ctx),
                    'type': 'trial',
                    'is_padding': True
                })
    return sessions_data_for_fitting

def apply_weight_detrending(sessions_data, should_detrend):
    """
    Applies cubic polynomial detrending to initial weights if requested.
    """
    polynomial_trend = None
    if should_detrend:
        print("Applying Weight Detrending (Pre-Processing)...")
        weights = []
        indices = []
        for i, s in enumerate(sessions_data):
            w = s.get('initial_weight')
            if w is not None and not np.isnan(w):
                weights.append(w)
                indices.append(i)
        if len(weights) > 3:
            # Fit polynomial (Degree 3)
            z = np.polyfit(indices, weights, 3)
            polynomial_trend = np.poly1d(z)
            trend = polynomial_trend(indices)
            mean_weight = np.mean(weights)
            detrended_values = mean_weight + (weights - trend)
            for idx, val in zip(indices, detrended_values):
                sessions_data[idx]['original_weight'] = sessions_data[idx]['initial_weight']
                sessions_data[idx]['initial_weight'] = val
            print("Weights detrended successfully.")
        else:
            print("Not enough data points for detrending. Skipping.")
    return sessions_data

def apply_parameter_overrides(param_config, mouse_name, mouse_params_dict):
    """
    Applies mouse-specific parameter overrides to the configuration.
    Supports two modes for overrides:
    1. Bounds (tuple/list): Sets new bounds and forces 'fit'=True.
    2. Fixed Value (scalar): Sets fixed value and forces 'fit'=False.
    """
    if mouse_name in mouse_params_dict:
        print(f"Applying custom parameters for {mouse_name}...")
        for param, override_val in mouse_params_dict[mouse_name].items():
            if param in param_config:
                # Check if override is a scalar (Fixed Value Mode)
                if isinstance(override_val, (int, float)) and not isinstance(override_val, bool):
                     param_config[param]['value'] = float(override_val)
                     param_config[param]['fit'] = False
                     print(f"  - Fixed {param} to {override_val} (Fit Disabled)")
                
                # Check if override is a Dictionary (Detailed Mode)
                elif isinstance(override_val, dict):
                    for k, v in override_val.items():
                        param_config[param][k] = v
                    print(f"  - Detailed override for {param}: {override_val}")

                # Check if override is a tuple/list (Bounds Mode)
                elif isinstance(override_val, (tuple, list)) and len(override_val) == 2:
                    bounds = override_val
                    param_config[param]['bounds'] = bounds
                    # Enable fitting if we are specifying bounds (assuming we want to fit it)
                    if not param_config[param]['fit']:
                         param_config[param]['fit'] = True
                         print(f"  - Enabled fitting for {param}")
                    
                    # Also update initial value to be within new bounds if necessary
                    mid_point = (bounds[0] + bounds[1]) / 2
                    param_config[param]['initial'] = mid_point
                    # Update value as well since initial is used for perturbation
                    param_config[param]['value'] = mid_point 
                    print(f"  - Overrode {param}: bounds={bounds}, initial={mid_point}")
                else:
                    print(f"  ! Warning: Invalid override format for {param}: {override_val}. Ignored.")
    return param_config

def replay_model_on_data(sessions_data, full_params, simulation_config):
    """
    Replays the model on the OBSERVED data sequence (Open-Loop).
    Instead of simulating choices, the model observes the actual choice and reward
    at each step and updates its internal state (Q, Thirst) accordingly.
    
    This generates the exact probability trace P(Lick_t | History_{0:t}) for the fitted parameters,
    allowing for a fair "goodness of fit" visualization without stochastic divergence.
    """
    # Import locally to avoid circular dependency
    from src.q_model_definition import QAgent
    
    effort_scale_fallback = 1.0
    # Reconstruct vector params if necessary (simplified here, assuming full_params is already clean)
    
    # Initialize agents for each session
    replayed_sessions = []
    
    # Config
    moving_q = simulation_config.get('moving_q', True)
    moving_thirst = simulation_config.get('moving_thirst', True)
    
    # Global Agent (persists Q-values across sessions if moving_q=True)
    # We create a new agent instance just to initialize it
    # Note: We must replicate the initialization logic from generate_synthetic_data/fit_q_model
    
    # Extract known scalar params with defaults
    agent_params = {
        'learning_rate_pos': full_params.get('learning_rate_pos', 0.1),
        'learning_rate_neg': full_params.get('learning_rate_neg', 0.1),
        'beta': full_params.get('beta', 5.0),
        'effort_cost': full_params.get('effort_cost', [0.1, 0.1, 0.2]),
        'action_bias_scale': full_params.get('action_bias_scale', 1.0),
        'action_bias_threshold': full_params.get('action_bias_threshold', 0.0),
        'perseveration_scale': full_params.get('perseveration_scale', 0.0),
        'perseveration_threshold': full_params.get('perseveration_threshold', 1.0),
        'perseveration_plateau': full_params.get('perseveration_plateau', 0.5),
        'initial_q': full_params.get('initial_q', [0,0,0]),
        'initial_thirst': full_params.get('initial_thirst', 0.05),
        'tau_absorption': full_params.get('tau_absorption', 60.0),
        'reward_size': full_params.get('reward_size', 0.005),
        'absorption_delay': full_params.get('absorption_delay', 0),
        'avg_reward_learning_rate': full_params.get('avg_reward_learning_rate', 0.001)
    }

    # Handle Confusion Params (if present in full_params, e.g. from manual GUI tuning)
    conf_max = full_params.get('confusion_max', 0.0)
    conf_t_mid = full_params.get('confusion_t_mid', 0.8)
    conf_t_low = full_params.get('confusion_t_low', 0.2)
    
    if conf_max > 0.0:
        c_mat = np.array([
            [1.0 - conf_max, conf_max, 0.0],
            [conf_max, 1.0 - conf_max, 0.0],
            [0.0, 0.0, 1.0]
        ])
        agent_params['confusion_target_matrix'] = c_mat
        
        # Determine anchors. 
        # If passed explicitly, use them. Else construct.
        if 'confusion_anchors' in full_params and full_params['confusion_anchors'] is not None:
             agent_params['confusion_anchors'] = full_params['confusion_anchors']
        else:
             agent_params['confusion_anchors'] = [100.0, conf_t_mid, conf_t_low]
    else:
        # Pass defaults explicitly if needed, or rely on QAgent defaults (None)
        agent_params['confusion_target_matrix'] = full_params.get('confusion_target_matrix', None)
        agent_params['confusion_anchors'] = full_params.get('confusion_anchors', None)
    
    agent = QAgent(**agent_params)
    agent.learning_enabled = moving_q # If not moving Q, we might still update R_bar? No, check definition.

    # Stable Weight / Thirst Scale
    stable_weight = full_params.get('stable_weight', 25.0)
    thirst_scale = full_params.get('thirst_scale', 1.0)
    fitted_weights = full_params.get('fitted_initial_weight', [])
    
    # Iterate Sessions
    for s_idx, session in enumerate(sessions_data):
        # 1. Reset State
        if not moving_q:
            agent.q_values = np.copy(agent.initial_q)
            agent.avg_reward_rate = 0.0 # Reset R_bar too? fits usually assume independent sessions if !moving_q
            
        # 2. Determine Initial Thirst
        w_obs = None
        # Flexible Fit Priority
        if s_idx < len(fitted_weights):
            w_obs = fitted_weights[s_idx]
        elif session.get('initial_weight') is not None:
             w_obs = session['initial_weight']
             
        if w_obs is not None:
            # Estimate thirst from weight
            estimated_thirst = thirst_scale * (1.0 - w_obs / stable_weight)
            agent.thirst = max(0.0, estimated_thirst)
        else:
            # Use ground truth or fixed initial thirst
            agent.thirst = session.get('initial_thirst', agent_params['initial_thirst'])

        agent.unabsorbed_water = 0.0
        agent.delayed_water_queue = []
        
        # 3. Replay Trials
        session_trajectory = []
        
        for t_idx, trial in enumerate(session['trials']):
            context = trial['context']
            observed_action = trial['action']
            observed_reward = trial['reward']
            duration = trial['duration']
            
            # A. Calculate Probability (Before Outcome)
            agent._update_confusion_matrix()
            
            # Marginalize over perceived
            if hasattr(agent, 'confusion_matrix'):
                p_perceived = agent.confusion_matrix[context]
            else:
                p_perceived = np.zeros(3); p_perceived[context] = 1.0
                
            p_lick_given_perceived = np.array([
                agent.get_action_probability(0),
                agent.get_action_probability(1),
                agent.get_action_probability(2)
            ])
            p_lick = np.dot(p_perceived, p_lick_given_perceived)

            # --- Calculate Effective Probabilities per Context (Confusion Adjusted) ---
            # Used for visualization so curves reflect mixed perception
            if hasattr(agent, 'confusion_matrix'):
                effective_probs = agent.confusion_matrix @ p_lick_given_perceived
            else:
                effective_probs = p_lick_given_perceived
            
            # Store State Snapshot
            snapshot = {
                'type': 'trial',
                'context': context,
                'stimulus': context, # Add stimulus key for plotter compatibility
                'action': observed_action, # OBSERVED
                'reward': observed_reward, # OBSERVED
                'full_probabilities': p_lick_given_perceived.tolist(), # [Go, NoGo, Spont] (Raw, no confusion)
                'probabilities': effective_probs.tolist(), # [Eff_Go, Eff_NoGo, Eff_Spont] (With confusion)
 
                                                     # Wait, the plotter expects [P_Go(if context=0), P_NoGo(if context=1), P_Spont]. 
                                                     # It's context specific.
                'q_values': agent.q_values.tolist(),
                'thirst': agent.thirst,
                'avg_reward_rate': agent.avg_reward_rate,
                'is_padding': trial.get('is_padding', False)
            }
            # Refine probabilities structure for compatibility with visualize_all_sampled_sessions
            # The plotter usually reads specific indices or just "probabilities"
            # let's store the full vector in 'probabilities'
            snapshot['probabilities'] = effective_probs.tolist() 
            
            # --- Added for "Open Loop Sampling" Visualization ---
            # Sample a "simulated action" based on the modeled probability, 
            # even though we proceed with the observed action for the update.
            snapshot['simulated_action'] = 1 if np.random.random() < p_lick else 0
            
            session_trajectory.append(snapshot)
            
            # B. Update Agent (Force Outcome)
            # Proxy for perceived stimulus (as in fitting)
            perceived_stim_proxy = context 
            agent.update(perceived_stim_proxy, observed_action, observed_reward, duration)
            
            # Update Thirst
            # Calculate water_in based on OBSERVED reward
            water_in = agent.reward_size if (observed_reward > 0 and observed_action == 1) else 0.0
            # Note: trial['reward'] might be binary or amount. Assuming amount > 0 means reward.
            # If trial['reward'] is 1 (binary), we multiply by reward_size. If it's amount, use it.
            # In synthetic data def, reward is binary 1/0 usually?
            # Let's check `q_model_fitting.py`: "water_in = agent.reward_size if (observed_reward > 0...)"
            # This implies observed_reward is an indicator or checks > 0.
            # Safe bet: use agent.reward_size logic as in standard update.
            
            agent.update_thirst(water_in, duration)
            
        # Reconstruct session dict
        replayed_session = {
            'trials': session['trials'], # Keep original trials
            'full_trajectory': session_trajectory,
            'initial_weight': w_obs, # Store the weight used
            # Add other metadata needed
        }
        replayed_sessions.append(replayed_session)
        
    return replayed_sessions




def get_simulation_config(mode='full'):
    """
    Returns the simulation configuration based on the mode.
    
    Modes:
    - 'full': Both Q-learning and Thirst dynamics are active.
    - 'allostatic': Only Thirst dynamics (moving_q=False).
    - 'sensorimotor': Only Q-learning (moving_thirst=False).
    """
    mode = mode.lower()
    if mode == 'full':
        return {'moving_q': True, 'moving_thirst': True}
    elif mode == 'allostatic':
        return {'moving_q': False, 'moving_thirst': True}
    elif mode == 'sensorimotor':
        return {'moving_q': True, 'moving_thirst': False}
    else:
        raise ValueError(f"Unknown simulation mode: {mode}. Choose from 'full', 'allostatic', 'sensorimotor'.")

def perturb_value(val, bounds=None, fraction=0.25, method='range'):
    """
    Perturb a value for robustness testing.
    method='range': fraction of the bound range (centered on val)
    method='value': fraction of the value itself
    """
    if method == 'range' and bounds is not None:
        b_low, b_high = bounds
        bound_range = b_high - b_low
        noise = np.random.uniform(-0.5, 0.5) * bound_range * fraction
        new_val = val + noise
        
        # Apply margin to avoid sitting exactly on the bound
        margin = bound_range * 1e-3
        new_val = max(b_low + margin, min(new_val, b_high - margin))
        return new_val
    else:
        # Fallback or 'value' method
        if val == 0:
            noise = np.random.uniform(-0.5, 0.5) * fraction # Absolute noise if 0
        else:
            noise = np.random.uniform(-0.5, 0.5) * val * fraction # Relative noise
        
        # If bounds are provided, clamp with margin
        if bounds is not None:
            b_low, b_high = bounds
            # Estimate range for margin if not available, or just use small epsilon
            margin = (b_high - b_low) * 1e-3 if (b_high > b_low) else 1e-6
            new_val = val + noise
            new_val = max(b_low + margin, min(new_val, b_high - margin))
            return new_val
            
        return val + noise

def perturb_initial_guess(initial_guess, bounds, fraction=0.25):
    """
    Perturbs the initial guess vector within bounds.
    """
    perturbed_guess = []
    for i, val in enumerate(initial_guess):
        b_low, b_high = bounds[i]
        new_val = perturb_value(val, bounds=(b_low, b_high), fraction=fraction, method='range')
        perturbed_guess.append(new_val)
    return perturbed_guess

def perturb_fixed_params(param_config, fraction=0.1):
    """
    Perturbs fixed scalar parameters in the config.
    Returns a dictionary of perturbed values.
    """
    perturbed_record = {}
    for name, config in param_config.items():
        if not config['fit'] and not isinstance(config['value'], list) and not isinstance(config['value'], np.ndarray):
            # Perturb scalar fixed params
            original_val = config['value']
            new_val = perturb_value(original_val, fraction=fraction, method='value')
            config['value'] = new_val
            perturbed_record[name] = new_val
    return perturbed_record

def perturb_config_initial_values(param_config, fraction=0.25, method='range'):
    """
    Perturbs the 'value' in param_config for fitted parameters.
    This effectively changes the initial guess for the optimizer.
    """
    print(f"Perturbing initial values in config (fraction={fraction}, method={method})...")
    for name, config in param_config.items():
        if config['fit']:
            scale = config['scale']
            
            # Handle scalar
            if not (isinstance(config['value'], list) or isinstance(config['value'], np.ndarray)):
                val_real = config['value']
                val_opt = val_real / scale
                b_low, b_high = config['bounds']
                
                # Normalize bounds to optimization space
                b_low_opt = b_low / scale
                b_high_opt = b_high / scale
                
                # Perturb in optimization space
                new_val_opt = perturb_value(val_opt, bounds=(b_low_opt, b_high_opt), fraction=fraction, method=method)
                
                new_val_real = new_val_opt * scale
                config['value'] = new_val_real
                print(f"  {name}: {val_real:.4f} -> {new_val_real:.4f}")
                
            # Handle vector
            elif isinstance(config['value'], list):
                 vals_real = config['value']
                 bounds_list = config['bounds']
                 
                 # Handle vector scale (it might be a list or a scalar)
                 scales = config['scale']
                 if not (isinstance(scales, list) or isinstance(scales, np.ndarray)):
                     scales = [scales] * len(vals_real)
                 
                 # Handle vector bounds
                 if isinstance(bounds_list, list) and len(bounds_list) == len(vals_real) and (isinstance(bounds_list[0], tuple) or isinstance(bounds_list[0], list)):
                     pass 
                 else:
                     bounds_list = [bounds_list] * len(vals_real)

                 new_vals_real = []
                 for i, v_real in enumerate(vals_real):
                     current_scale = scales[i]
                     v_opt = v_real / current_scale
                     
                     b_low, b_high = bounds_list[i]
                     # Normalize bounds
                     b_low_opt = b_low / current_scale
                     b_high_opt = b_high / current_scale
                     
                     new_v_opt = perturb_value(v_opt, bounds=(b_low_opt, b_high_opt), fraction=fraction, method=method)
                     new_vals_real.append(new_v_opt * current_scale)
                 config['value'] = new_vals_real
                 print(f"  {name}: {vals_real} -> {new_vals_real}")
    return param_config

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
    # Avoid overflow
    arg = -slope * (thirst - threshold)
    arg = np.clip(arg, -500, 500)
    return max_prob / (1.0 + np.exp(arg))

def plot_simulation_results(sessions_data, title, filename, params_summary=None, params_summary_left=None, ground_truth_data=None, show_plot=True):
    """
    Plots the simulation results (Probabilities, Q-Values, Thirst, Metrics).
    """
    print(f"Plotting {title}...")
    
    # Extract ground truth data if available
    gt_probs = None
    gt_q_values = None
    gt_thirst = None
    
    if ground_truth_data:
        gt_probs = []
        gt_q_values = []
        gt_thirst = []
        for session in ground_truth_data:
            for t in session['full_trajectory']:
                gt_probs.append(t['probabilities'])
                gt_q_values.append(t['q_values'])
                gt_thirst.append(t['thirst'])
        gt_probs = np.array(gt_probs)
        gt_q_values = np.array(gt_q_values)
        gt_thirst = np.array(gt_thirst)
    
    # 1. Extract Data from sessions_data
    all_probs = []
    all_q_values = []
    all_thirst = []
    all_avg_reward_rates = []
    all_actions = [] # Store actions for realization plot
    all_contexts = [] # Store context (0=Go, 1=NoGo, 2=Spont)
    
    # Reconstruct session boundaries
    session_boundaries = []
    current_step = 0
    
    # Metrics storage
    session_metrics = {
        'avg_performance': [],
        'avg_discrimination_perf': [],
        'fraction_discrimination': []
    }
    
    all_filtered_chunks = []
    
    for session in sessions_data:
        trajectory = session['full_trajectory']
        
        # Collect step data
        session_probs = []
        for t in trajectory:
            all_probs.append(t['probabilities'])
            all_q_values.append(t['q_values'])
            all_thirst.append(t['thirst'])
            all_avg_reward_rates.append(t['avg_reward_rate'])
            all_actions.append(t['action']) # 0 or 1
            
            # Determine context
            if t['type'] == 'early_lick':
                all_contexts.append(2) # Spont
            else:
                all_contexts.append(t['stimulus']) # 0 or 1
                
            session_probs.append(t['probabilities'])
            
        current_step += len(trajectory)
        session_boundaries.append(current_step)
        
        # Compute Session Metrics & Chunks
        session_probs = np.array(session_probs)
        p_go = session_probs[:, 0]
        p_nogo = session_probs[:, 1]
        p_spont = session_probs[:, 2]
        
        # Performance
        perf = (p_go + (1.0 - p_nogo)) / 2.0
        
        # Count padding trials for correct heuristic
        padding_count = sum(1 for t in trajectory if t.get('is_padding', False))

        # Chunking Logic
        chunk_states = calculate_chunk_states(session_probs, padding_size=padding_count)
        full_chunk_states = chunk_states # Rename for clarity if needed or just use chunk_states
        
        # Filtering chunk states to ensure sequential progression
        # (The calculate_chunk_states function already performs the filtering/sequential enforcement)
        filtered_chunk_states = chunk_states

        # Store filtered chunks
        all_filtered_chunks.append(filtered_chunk_states)


        # Metrics
        is_discrimination = (filtered_chunk_states == 3)
        is_engaged = (filtered_chunk_states != 0)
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
        # Store metrics
        session_metrics['avg_performance'].append(avg_perf)
        session_metrics['avg_discrimination_perf'].append(avg_disc_perf)
        session_metrics['fraction_discrimination'].append(frac_disc)

    # --- Plotting ---
    all_probs = np.array(all_probs)
    all_q_values = np.array(all_q_values)
    all_thirst = np.array(all_thirst)
    all_avg_reward_rates = np.array(all_avg_reward_rates)
    all_actions = np.array(all_actions)
    all_contexts = np.array(all_contexts)
    
    steps = np.arange(len(all_probs))

    c_go = 'green'
    c_nogo = 'red'
    c_spont = 'gray'
    
    fig, axes = plt.subplots(5, 1, figsize=(16, 18))
    plt.subplots_adjust(left=0.3, right=0.8, hspace=0.4)
    
    # 1. Conditional Lick Probabilities & Chunks
    ax = axes[0]
    full_chunk_states = np.concatenate(all_filtered_chunks)
    
    ax.fill_between(steps, 0, 1, where=(full_chunk_states == 1), color='black', alpha=0.1, transform=ax.get_xaxis_transform())
    ax.fill_between(steps, 0, 1, where=(full_chunk_states == 2), color='orange', alpha=0.1, transform=ax.get_xaxis_transform())
    ax.fill_between(steps, 0, 1, where=(full_chunk_states == 3), color='green', alpha=0.1, transform=ax.get_xaxis_transform())
    
    ax.plot(steps, all_probs[:, 0], color=c_go, label='Go', linewidth=1.5)
    ax.plot(steps, all_probs[:, 1], color=c_nogo, label='No Go', linewidth=1.5)
    ax.plot(steps, all_probs[:, 2], color=c_spont, label='Spont', linewidth=1.5)
    
    if ground_truth_data:
        ax.plot(steps, gt_probs[:, 0], color=c_go, linestyle=':', linewidth=1.5, alpha=0.6) # Go GT
        ax.plot(steps, gt_probs[:, 1], color=c_nogo, linestyle=':', linewidth=1.5, alpha=0.6) # NoGo GT
        ax.plot(steps, gt_probs[:, 2], color=c_spont, linestyle=':', linewidth=1.5, alpha=0.6) # Spont GT
    
    full_perf = (all_probs[:, 0] + (1.0 - all_probs[:, 1])) / 2.0
    ax.plot(steps, full_perf, color='blue', linestyle='--', label='Performance', linewidth=1.0, alpha=0.7)
    
    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)
        
    ax.set_ylabel('Lick Probabilities')
    ax.set_title(f'{title} - Lick Probabilities')
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, len(steps))
    # ax.legend(bbox_to_anchor=(-0.1, 1), loc='upper right')
    ax.grid(True, alpha=0.3)

    # 2. Realization (Actions & Stimuli)
    ax = axes[1]
    
    # Create masks for each context
    mask_go = (all_contexts == 0)
    mask_nogo = (all_contexts == 1)
    mask_spont = (all_contexts == 2)
    
    # Filter for Licks Only (Action=1)
    mask_go_lick = mask_go & (all_actions == 1)
    mask_nogo_lick = mask_nogo & (all_actions == 1)
    mask_spont_lick = mask_spont & (all_actions == 1)
    
    # Plot Licks (Top Band)
    ax.scatter(steps[mask_go_lick], np.full(np.sum(mask_go_lick), 1.15), color=c_go, s=20, marker='|', label='Go Lick')
    ax.scatter(steps[mask_nogo_lick], np.full(np.sum(mask_nogo_lick), 0.85), color=c_nogo, s=20, marker='|', label='NoGo Lick')
    ax.scatter(steps[mask_spont_lick], np.full(np.sum(mask_spont_lick), 1.0), color=c_spont, s=20, marker='x', label='Spont Lick')
    
    # Plot Outcomes (Bottom Band)
    # Reward: Go Lick
    ax.scatter(steps[mask_go_lick], np.full(np.sum(mask_go_lick), 0.15), color='blue', s=30, marker='+', label='Reward')
    
    # Punishment: NoGo Lick OR Spont Lick
    mask_punishment = mask_nogo_lick | mask_spont_lick
    ax.scatter(steps[mask_punishment], np.full(np.sum(mask_punishment), -0.15), color='black', s=30, marker='x', label='Punishment')
    
    # Add reference zones
    ax.axhspan(0.7, 1.3, color='gray', alpha=0.05) # Lick Zone
    ax.axhspan(-0.3, 0.3, color='gray', alpha=0.05) # Outcome Zone
    
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Outcome', 'Lick'])
    
    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)
        
    ax.set_ylabel('Response')
    ax.set_title('Realization (Stimulus & Response)')
    ax.set_xlim(0, len(steps))
    ax.set_ylim(-0.4, 1.4)
    # ax.legend(bbox_to_anchor=(-0.1, 1), loc='upper right', fontsize='small', markerscale=0.8)
    ax.grid(True, alpha=0.3, axis='x')

    # 3. Q-Values
    ax = axes[2]
    ax.plot(steps, all_q_values[:, 0], color=c_go, label='Q(Go)', linewidth=1.5)
    ax.plot(steps, all_q_values[:, 1], color=c_nogo, label='Q(NoGo)', linewidth=1.5)
    ax.plot(steps, all_q_values[:, 2], color=c_spont, label='Q(Spont)', linewidth=1.5)
    
    if ground_truth_data:
        ax.plot(steps, gt_q_values[:, 0], color=c_go, linestyle=':', linewidth=1.5, alpha=0.6)
        ax.plot(steps, gt_q_values[:, 1], color=c_nogo, linestyle=':', linewidth=1.5, alpha=0.6)
        ax.plot(steps, gt_q_values[:, 2], color=c_spont, linestyle=':', linewidth=1.5, alpha=0.6)
    
    ax.plot(steps, all_avg_reward_rates, color='blue', linestyle='--', label='Avg Reward Rate', linewidth=1.5, alpha=0.7)
    ax.axhline(0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)

    ax.set_ylabel('Q-Values')
    ax.set_title('Q-Value Evolution')
    ax.set_xlim(0, len(steps))
    # ax.legend(bbox_to_anchor=(-0.1, 1), loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # 4. Thirst
    ax = axes[3]
    ax.plot(steps, all_thirst, color='black', linewidth=1.5, label='Thirst Level')
    if ground_truth_data:
        ax.plot(steps, gt_thirst, color='black', linestyle=':', linewidth=1.5, alpha=0.6)
    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylabel('Thirst Level')
    ax.set_title('Thirst Dynamics')
    ax.set_xlim(0, len(steps))
    # ax.legend(bbox_to_anchor=(-0.1, 1), loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # Secondary Axis for Weights
    # Collect Weights for Plotting
    w_starts = []
    w_true = []
    w_obs = []
    w_fit = []
    
    has_weights = False
    
    for i, s in enumerate(sessions_data):
        # Calculate start step
        start_step = 0 if i == 0 else session_boundaries[i-1]
        
        # Extract Weights
        wt = s.get('true_weight')
        wo = s.get('initial_weight') # Observed
        wf = s.get('fitted_weight') # Fitted
        
        if wt is not None or wo is not None or wf is not None:
             has_weights = True
             w_starts.append(start_step)
             w_true.append(wt if wt is not None else np.nan)
             w_obs.append(wo if wo is not None else np.nan)
             w_fit.append(wf if wf is not None else np.nan)

    if has_weights:
        ax2 = ax.twinx()
        
        # True -> Circle, Lightest (CornflowerBlue)
        # Filter NaNs for plotting
        valid_t = [(w_starts[i], w_true[i]) for i in range(len(w_true)) if not np.isnan(w_true[i])]
        if valid_t:
             vt_x, vt_y = zip(*valid_t)
             ax2.scatter(vt_x, vt_y, color='cornflowerblue', marker='o', s=40, label='True W', zorder=10)
             
        # Observed -> X, Medium (Blue)
        valid_o = [(w_starts[i], w_obs[i]) for i in range(len(w_obs)) if not np.isnan(w_obs[i])]
        if valid_o:
             vo_x, vo_y = zip(*valid_o)
             ax2.scatter(vo_x, vo_y, color='blue', marker='x', s=50, label='Obs W', zorder=10, linewidths=2)

        # Fitted -> Plus, Darkest (Navy)
        valid_f = [(w_starts[i], w_fit[i]) for i in range(len(w_fit)) if not np.isnan(w_fit[i])]
        if valid_f:
             vf_x, vf_y = zip(*valid_f)
             ax2.scatter(vf_x, vf_y, color='navy', marker='+', s=80, label='Fit W', zorder=10, linewidths=2.5)

        ax2.set_ylabel('Weight (g)', color='navy')
        ax2.tick_params(axis='y', labelcolor='navy')
        
        # Add legend for weight markers manually to not interfere with thirst line
        # Check if we have any valid points to legend
        if valid_t or valid_o or valid_f:
             ax2.legend(loc='upper right', fontsize='small', framealpha=0.8)

    # 5. Session Metrics
    ax = axes[4]
    sessions = np.arange(1, len(sessions_data) + 1)
    ax.plot(sessions, session_metrics['avg_performance'], color='blue', marker='o', label='Avg Perf', linestyle='-')
    ax.plot(sessions, session_metrics['avg_discrimination_perf'], color='darkgreen', marker='s', label='Avg Discrim Perf', linestyle='-')
    ax.plot(sessions, session_metrics['fraction_discrimination'], color='green', marker='^', label='Frac Discrim', linestyle='--')
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylabel('Metric Value')
    ax.set_xlabel('Session')
    ax.set_title('Session Performance Metrics')
    ax.set_ylim(0, 1.05)
    ax.set_xticks(sessions)
    # ax.legend(bbox_to_anchor=(-0.1, 1), loc='upper right')
    ax.grid(True, alpha=0.3)

    # Add Params Summary (Right)
    if params_summary:
        fig.text(0.82, 0.5, params_summary, fontsize=10, verticalalignment='center', family='monospace')

    # Add Params Summary (Left)
    if params_summary_left:
        fig.text(0.02, 0.5, params_summary_left, fontsize=10, verticalalignment='center', family='monospace')

    # Maximize window
    try:
        manager = plt.get_current_fig_manager()
        if hasattr(manager, 'window'):
            if hasattr(manager.window, 'state'):
                manager.window.state('zoomed')  # TkAgg
            elif hasattr(manager.window, 'showMaximized'):
                manager.window.showMaximized()  # Qt
            elif hasattr(manager.window, 'maximize'):
                manager.window.maximize() # Wx
    except Exception as e:
        print(f"Could not maximize window: {e}")

    # Save
    if filename:
        if os.path.dirname(filename):
            save_path = filename
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        else:
            output_dir = 'q_model_output'
            os.makedirs(output_dir, exist_ok=True)
            save_path = f'{output_dir}/{filename}'
            
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    
    if show_plot:
        print("Close the plot window to continue...")
        plt.show() # Show the plot
    else:
        plt.close() # Close the figure to free memory

def format_fitting_results(fitted_values, fixed_params, initial_values, param_bounds, true_params=None, metrics=None):
    """
    Generates formatted text summaries for fitting results.
    
    Args:
        fitted_values (dict): Map of fitted parameter names to their final values.
        fixed_params (dict): Map of fixed parameter names to their values.
        initial_values (dict): Map of parameter names to their initial values (before fitting).
        param_bounds (dict): Map of parameter names to their bounds (tuple).
        true_params (dict, optional): Map of true parameter names to values (for consistency checks).
        metrics (dict, optional): Dictionary of metrics like 'initial_nll', 'final_nll', 'rmse_go', etc.
        
    Returns:
        tuple: (summary_right_text, summary_left_text)
    """
    
    # 1. Abbreviation Helper
    def abbreviate(name):
        return name.replace('learning_rate', 'LR').replace('avg_reward', 'AvgR') \
                   .replace('effort_cost_go', 'EffGo').replace('effort_cost_nogo', 'EffNo').replace('effort_cost_spont', 'EffSp') \
                   .replace('effort_cost', 'Effort') \
                   .replace('action_bias_scale', 'BiasScl').replace('action_bias_threshold', 'BiasThr') \
                   .replace('perseveration_scale', 'PersScl').replace('perseveration_threshold', 'PersThr').replace('perseveration_plateau', 'PersPlat') \
                   .replace('tau_absorption', 'Tau').replace('absorption_delay', 'Delay') \
                   .replace('initial_q', 'InitQ').replace('initial_thirst', 'InitThirst') \
                   .replace('reward_size', 'RwdSize').replace('stable_weight', 'StableW').replace('thirst_scale', 'T_Scale') \
                   .replace('effort_scale', 'EffScl').replace('effort_ratio', 'EffRatio')

    # --- RIGHT SIDE: Parameter Values ---
    summary_lines_right = ["Fitted Parameters:", "------------------"]
    
    # Fitted Params
    for name, val in fitted_values.items():
        d_name = abbreviate(name)
        summary_lines_right.append(f"{d_name:<8}: {val:.4f}")
        
    summary_lines_right.append("")
    summary_lines_right.append("Fixed Parameters:")
    summary_lines_right.append("------------------")
    
    # Fixed Params
    # We need to be careful not to show redundant info (e.g. Effort vector if components are shown)
    
    # Determine if components are fitted
    eff_scale_fitted = 'effort_scale' in fitted_values
    eff_ratio_fitted = 'effort_ratio' in fitted_values
    
    for name, val in fixed_params.items():
        # Skip if it's a coupled param that is already fitted (e.g. LR_neg)
        if name == 'learning_rate_neg' and 'learning_rate_pos' in fitted_values: continue
        
        # Skip Effort Vector (we handle it specially)
        if name == 'effort_cost': continue
        
        # Skip base LR if unused
        if name == 'learning_rate': continue
        
        d_name = abbreviate(name)
        
        if isinstance(val, float):
            val_str = f"{val:.4f}"
        elif isinstance(val, (list, np.ndarray)):
            val_str = str(val) # Simplify vector display if needed
        else:
            val_str = str(val)
            
        summary_lines_right.append(f"{d_name:<8}: {val_str}")
        
    # Explicitly handle Effort Components if they are FIXED
    if not eff_ratio_fitted and 'effort_ratio' in fixed_params:
        summary_lines_right.append(f"{'EffRatio':<8}: {fixed_params['effort_ratio']:.4f}")
        
    if not eff_scale_fitted and 'effort_scale' in fixed_params:
        summary_lines_right.append(f"{'EffScl':<8}: {fixed_params['effort_scale']:.4f}")
        
    # If BOTH are fixed, we can also show the resulting vector for clarity, or just the components
    # The user preferred components, so let's stick to that.
    # But if 'effort_cost' is in fixed_params and we haven't shown components (e.g. legacy), show vector?
    # For now, assuming the new standard where ratio/scale are always present in config.
    
    summary_right_text = "\n".join(summary_lines_right)
    
    # --- LEFT SIDE: Diagnostics & Truth ---
    summary_lines_left = []
    if true_params is not None:
        summary_lines_left.append("Diagnostics & Truth:")
    else:
        summary_lines_left.append("Diagnostics:")
    summary_lines_left.append("--------------------")
    
    if metrics:
        if 'initial_nll' in metrics: summary_lines_left.append(f"Init NLL : {metrics['initial_nll']:.4f}")
        
        # Breakdown Final NLL if penalty exists
        final_nll = metrics.get('final_nll')
        nll_data = metrics.get('nll_data')
        nll_penalty = metrics.get('nll_penalty')
        
        if final_nll is not None:
            if nll_penalty and nll_penalty > 0:
                 summary_lines_left.append(f"Final NLL: {final_nll:.4f}")
                 summary_lines_left.append(f"  Data   : {nll_data:.4f}")
                 summary_lines_left.append(f"  Penalty: {nll_penalty:.4f}")
            else:
                 summary_lines_left.append(f"Final NLL: {final_nll:.4f}")
        
        if 'rmse_go' in metrics: summary_lines_left.append(f"RMSE Go  : {metrics['rmse_go']:.4f}")
        if 'rmse_nogo' in metrics: summary_lines_left.append(f"RMSE NoGo: {metrics['rmse_nogo']:.4f}")
        if 'rmse_spont' in metrics: summary_lines_left.append(f"RMSE Spnt: {metrics['rmse_spont']:.4f}")
        
        # Add Weight RMSEs
        if 'rmse_weight_fit' in metrics:
            summary_lines_left.append(f"RMSE W(Fit): {metrics['rmse_weight_fit']:.4f}")
        if 'rmse_weight_obs' in metrics:
            summary_lines_left.append(f"RMSE W(Obs): {metrics['rmse_weight_obs']:.4f}")
    
    summary_lines_left.append("-" * 20)
    
    # Helper to get true value
    def get_true_val(name):
        if true_params is None: return None
        
        # Direct match
        if name in true_params: return true_params[name]
        
        # Special cases
        if name == 'effort_cost_go': return true_params.get('effort_cost', [None]*3)[0]
        if name == 'effort_cost_nogo': return true_params.get('effort_cost', [None]*3)[1]
        if name == 'effort_cost_spont': return true_params.get('effort_cost', [None]*3)[2]
        
        # Handle effort_scale derived from effort_cost vector
        if name == 'effort_scale' and 'effort_cost' in true_params:
            return true_params['effort_cost'][2]
            
        # Handle effort_ratio derived from effort_cost vector
        if name == 'effort_ratio' and 'effort_cost' in true_params:
            ec = true_params['effort_cost']
            if ec[2] != 0:
                return ec[0] / ec[2]
        
        # Vector components (name_index)
        parts = name.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
             base_name = parts[0]
             idx = int(parts[1])
             if base_name in true_params and isinstance(true_params[base_name], (list, np.ndarray)):
                 return true_params[base_name][idx]
                 
        return None

    # Filter individual fitted weights to avoid clutter
    main_params = {k: v for k, v in fitted_values.items() if 'fitted_initial_weight' not in k}

    # Table 1: Truth Comparison (if available)
    if true_params is not None:
        summary_lines_left.append(f"{'Param':<8} {'True':<8} {'Err':<6} {'Bounds'}")
        
        for name, val in main_params.items():
            true_v = get_true_val(name)
            d_name = abbreviate(name)
            
            # Bounds
            if name in param_bounds:
                b_low, b_high = param_bounds[name]
                bounds_str = f"[{b_low:.1g}, {b_high:.1g}]"
            else:
                bounds_str = ""
            
            if true_v is not None:
                if true_v != 0:
                    rel_err = abs(val - true_v) / abs(true_v) * 100
                    err_str = f"{rel_err:.1f}%"
                else:
                    err_str = "N/A" # Can't compute % error of 0
                true_v_str = f"{true_v:<8.4f}"
            else:
                true_v_str = "N/A     "
                err_str = "N/A"
                
            summary_lines_left.append(f"{d_name:<8} {true_v_str} {err_str:<6} {bounds_str}")
    
    # Check for fitted weights
    fitted_weights = {}
    for k, v in fitted_values.items():
        if 'fitted_initial_weight' in k:
            idx = int(k.rsplit('_', 1)[1])
            fitted_weights[idx] = v
            
    if fitted_weights:
        summary_lines_left.append("")
        summary_lines_left.append(f"Flexible Weights (N={len(fitted_weights)}):")
        # Calc Mean Absolute Deviation from Observed if available?
        # We don't have observed easily here without passing it.
        # Just list range
        vals = list(fitted_weights.values())
        summary_lines_left.append(f"Range: [{min(vals):.2f}, {max(vals):.2f}]")
        
        # Add Weight RMSEs here (where user pointed)
        if metrics and 'rmse_weight_fit' in metrics:
            summary_lines_left.append(f"RMSE Fit vs True: {metrics['rmse_weight_fit']:.4f}")
        if metrics and 'rmse_weight_obs' in metrics:
            summary_lines_left.append(f"RMSE Obs vs True: {metrics['rmse_weight_obs']:.4f}")
            
        summary_lines_left.append("See plots for details.")

    # Table 2: Parameter Movement
    summary_lines_left.append("")
    summary_lines_left.append("Parameter Movement:")
    summary_lines_left.append("-------------------")
    summary_lines_left.append(f"{'Param':<8} {'Init':<9} {'Final':<9} {'Delta'}")
    
    # Filter again for movement table
    for name, val in main_params.items():
        d_name = abbreviate(name)
        init_val = initial_values.get(name, np.nan)
        delta = val - init_val
        summary_lines_left.append(f"{d_name:<8} {init_val:<9.4g} {val:<9.4g} {delta:<+9.4g}")
        
    # Initial Weights (if passed in metrics or separate arg? Let's assume metrics for now)
    if metrics and 'initial_weights' in metrics:
        summary_lines_left.append("")
        summary_lines_left.append("Initial Weights (Obs):")
        summary_lines_left.append("----------------------")
        weights = metrics['initial_weights']
        for i in range(0, len(weights), 2):
            w1 = weights[i]
            s1 = f"S{i+1}: {w1:.2f}" if w1 is not None else "N/A"
            if i+1 < len(weights):
                w2 = weights[i+1]
                s2 = f"S{i+2}: {w2:.2f}" if w2 is not None else "N/A"
                summary_lines_left.append(f"{s1:<12} {s2}")
            else:
                summary_lines_left.append(f"{s1}")
                
    summary_left_text = "\n".join(summary_lines_left)
    
    return summary_right_text, summary_left_text

def evaluate_and_plot_fit(fit_result, sessions_data, task_settings, simulation_config, true_params=None, plot_title="Fitted Model", output_dir=".", filename_prefix="fit_result", show_plot=True, visualization_mode='generative'):
    """
    Evaluates the fit by generating synthetic data and plotting the results.
    visualization_mode: 'generative' (On-Policy) or 'replay' (Off-Policy)
    """
    from src.q_model_fitting import generate_synthetic_data
    
    fitted_values = fit_result['fitted_values']
    fixed_params = fit_result['fixed_params']
    
    # Reconstruct full parameters
    full_params = fixed_params.copy()
    
    # Handle Vector Parameters reconstruction
    vector_params = {}
    for name, val in fitted_values.items():
        parts = name.rsplit('_', 1)
        if len(parts) == 2 and parts[1].isdigit():
            base_name = parts[0]
            idx = int(parts[1])
            if base_name not in vector_params:
                vector_params[base_name] = {}
            vector_params[base_name][idx] = val
        else:
            full_params[name] = val
            
    for base_name, indices in vector_params.items():
        max_idx = max(indices.keys())
        vec = [0.0] * (max_idx + 1)
        for idx, val in indices.items():
            vec[idx] = val
        full_params[base_name] = vec
        
    # Handle Coupled Params (e.g. learning_rate_neg)
    if 'learning_rate_pos' in fitted_values and 'learning_rate_neg' not in full_params:
         # Only if not explicitly fixed or fitted separately
         full_params['learning_rate_neg'] = fitted_values['learning_rate_pos']

    # Handle Effort Vector (if not already in fixed_params or fitted)
    # It should be in fixed_params if prepared correctly, but let's ensure consistency
    if 'effort_cost' not in full_params:
        e_scale = full_params.get('effort_scale', 0.2)
        e_ratio = full_params.get('effort_ratio', 0.25)
        full_params['effort_cost'] = [e_scale * e_ratio, e_scale * e_ratio, e_scale]

    # Generate Simulation
    # Calculate Forced Thirst Schedule
    forced_thirst_schedule = []
    w_stable = full_params.get('stable_weight', 25.0)
    t_scale = full_params.get('thirst_scale', 1.0)
    
    # Check for fitted initial weights
    fitted_initial_weights = full_params.get('fitted_initial_weight', [])

    for i, s_data in enumerate(sessions_data):
        w_obs = None
        
        # Priority 1: Fitted Weight
        if i < len(fitted_initial_weights):
            w_obs = fitted_initial_weights[i]
        # Priority 2: Observed Weight (from data)
        elif s_data.get('initial_weight') is not None:
             w_obs = s_data['initial_weight']
             
        if w_obs is not None:
             t_est = t_scale * (1.0 - w_obs / w_stable)
             forced_thirst_schedule.append(max(0.0, t_est))
        else:
             if 'initial_thirst' in s_data:
                 forced_thirst_schedule.append(s_data['initial_thirst'])
             else:
                 forced_thirst_schedule.append(full_params.get('initial_thirst', 0.0))

    # --- Replay vs Generate Switch ---
    # To accurately visualize the "GOODNESS OF FIT", we can use Replay (Off-Policy).
    # To visualize the "SIMULATION DYNAMICS", we use Generative (On-Policy).
    
    if visualization_mode == 'replay':
        print("Using OFF-POLICY visualization (Replay Model on Data)")
        fitted_sessions_data = replay_model_on_data(sessions_data, full_params, simulation_config)
    else:
        print("Using ON-POLICY visualization (Generative Simulation)")
        # Generative Approach
        stimulus_sequences = []
        for s in sessions_data:
            # Extract stimulus sequence: 0/1 for stimuli, ignore Spont/EarlyLick
            seq = []
            for t in s['trials']:
                c = t.get('context')
                if c == 0 or c == 1:
                    seq.append(c)
            stimulus_sequences.append(seq)
    
        fitted_sessions_data = generate_synthetic_data(
            full_params, 
            task_settings, 
            num_sessions=len(sessions_data), 
            trials_per_session=[len(s['trials']) for s in sessions_data],
            moving_thirst=simulation_config['moving_thirst'],
            moving_q=simulation_config['moving_q'],
            thirst_decay_params=None, 
            forced_thirst_schedule=forced_thirst_schedule,
            stimulus_sequences=stimulus_sequences
        )

    # Inject original weights into fitted data for visualization
    # We store the observed weight as 'observed_weight'
    # We store the fitted weight (if available) as 'fitted_weight'
    
    # Updated: replay_model_on_data already sets 'initial_weight' to the one used (which accounts for fitting).
    # We just need to add 'observed_weight' (original measurement) and 'fitted_weight' property explicitly for plot
    
    fitted_weights_vector = full_params.get('fitted_initial_weight', [])
    
    for i, fit_session in enumerate(fitted_sessions_data):
        if i < len(sessions_data):
            # 1. Store Observed Weight (The raw measurement)
            # Check if original_weight exists (from detrending/augmentation preservation)
            if 'original_weight' in sessions_data[i]:
                 fit_session['observed_weight'] = sessions_data[i]['original_weight']
            else:
                 fit_session['observed_weight'] = sessions_data[i].get('initial_weight')
            
            # 2. Store Fitted Weight (The parameter used)
            if i < len(fitted_weights_vector):
                fit_session['fitted_weight'] = fitted_weights_vector[i]
            else:
                fit_session['fitted_weight'] = None
            
            # 3. Store True Weight (if available) - CRITICAL FOR CONSISTENCY PLOTS
            fit_session['true_weight'] = sessions_data[i].get('true_weight')

            # 4. For backward compatibility with plot function, keep 'initial_weight' as Observed
            # UNLESS we want to swap them. Let's keep initial_weight = Observed for now,
            # and update the plotter to look for 'fitted_weight'
            fit_session['initial_weight'] = sessions_data[i].get('initial_weight')

    # Calculate RMSE
    rmse_go, rmse_nogo, rmse_spont = None, None, None
    weight_rmse_fit, weight_rmse_obs = None, None
    
    # 1. Probability RMSE
    if true_params is not None: # Or just compare to data
        try:
            # Compare fitted probabilities to data probabilities
            data_probs = np.concatenate([np.array([t['probabilities'] for t in s['full_trajectory']]) for s in sessions_data])
            fit_probs = np.concatenate([np.array([t['probabilities'] for t in s['full_trajectory']]) for s in fitted_sessions_data])
            if data_probs.shape == fit_probs.shape:
                rmse = np.sqrt(np.mean((data_probs - fit_probs)**2, axis=0))
                rmse_go, rmse_nogo, rmse_spont = rmse[0], rmse[1], rmse[2]
        except Exception:
            pass

    # 2. Weight RMSE (Only if True Weights exist)
    # Collect vector data
    vec_true = []
    vec_obs = []
    vec_fit = []
    
    for fs in fitted_sessions_data:
        # Check if 'true_weight' exists (from synthetic data)
        wt = fs.get('true_weight')
        wo = fs.get('observed_weight')
        wf = fs.get('fitted_weight')
        
        # We can only calc RMSE if True Weight is known
        if wt is not None:
             vec_true.append(wt)
             # If Observed/Fitted missing (e.g. N/A), use NaN or skip?
             # Let's assume consistent lists for now, or match length
             vec_obs.append(wo if wo is not None else np.nan)
             vec_fit.append(wf if wf is not None else np.nan)
             
    if vec_true and len(vec_true) > 0:
        vec_true = np.array(vec_true)
        vec_obs = np.array(vec_obs)
        vec_fit = np.array(vec_fit)
        
        # Calc RMSE ignoring NaNs
        # Fitted vs True
        mask_fit = ~np.isnan(vec_fit) & ~np.isnan(vec_true)
        if np.any(mask_fit):
             weight_rmse_fit = np.sqrt(np.mean((vec_fit[mask_fit] - vec_true[mask_fit])**2))
             
        # Observed vs True
        mask_obs = ~np.isnan(vec_obs) & ~np.isnan(vec_true)
        if np.any(mask_obs):
             weight_rmse_obs = np.sqrt(np.mean((vec_obs[mask_obs] - vec_true[mask_obs])**2))

    # Prepare Summary
    initial_values = {}
    param_bounds = {}
    if 'params_to_fit' in fit_result:
        for p in fit_result['params_to_fit']:
            initial_values[p['name']] = p['initial'] * p['scale']
            param_bounds[p['name']] = (p['bounds'][0] * p['scale'], p['bounds'][1] * p['scale'])
    
    # Fixed Params Display
    fixed_params_display = full_params.copy()
    for name in fitted_values.keys():
        if name in fixed_params_display:
            del fixed_params_display[name]
    for base_name in vector_params.keys():
        if base_name in fixed_params_display:
            del fixed_params_display[base_name]

    metrics = {
        'initial_nll': fit_result.get('initial_nll'),
        'final_nll': fit_result['nll'],
        'nll_data': fit_result.get('nll_data'),
        'nll_penalty': fit_result.get('nll_penalty'),
        'initial_weights': [s.get('initial_weight') for s in sessions_data]
    }
    if rmse_go is not None:
        metrics['rmse_go'] = rmse_go
        metrics['rmse_nogo'] = rmse_nogo
        metrics['rmse_spont'] = rmse_spont
        
    if weight_rmse_fit is not None:
        metrics['rmse_weight_fit'] = weight_rmse_fit
    if weight_rmse_obs is not None:
        metrics['rmse_weight_obs'] = weight_rmse_obs
    
    param_str_right, param_str_left = format_fitting_results(
        fitted_values, 
        fixed_params_display, 
        initial_values, 
        param_bounds, 
        true_params=true_params, 
        metrics=metrics
    )
    
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filepath = None
    if filename_prefix:
        filename = f"{filename_prefix}_{timestamp}.png"
        filepath = os.path.join(output_dir, filename)
    
    # Only show ground truth if we actually have the true parameters (and thus the true internal states)
    ground_truth_for_plot = sessions_data if true_params is not None else None
    
    if filepath or show_plot:
        plot_simulation_results(
            fitted_sessions_data, 
            plot_title, 
            filepath,
            params_summary=param_str_right,
            params_summary_left=param_str_left,
            ground_truth_data=ground_truth_for_plot,
            show_plot=show_plot
        )
    
    return fitted_sessions_data

def smooth_moving_average(x, window_size=60):
    """
    Applies a moving average smoothing to the input array x.
    """
    if len(x) == 0:
        return np.array([])
    window = np.ones(int(window_size)) / float(window_size)
    return np.convolve(x, window, mode='same')

def calculate_chunk_states(probs, detection_threshold=0.3, early_lick_threshold=0.3, probability_gap=0.2, sequential_limit_ratio=0.75, padding_size=0):
    """
    Classifies trial phases based on probability dynamics (Hypermotivated, Detecting, Discrimination).
    
    Args:
        probs (np.ndarray): Array of shape (T, 3) containing [p_go, p_nogo, p_spont].
        sequential_limit_ratio (float): Fraction of session duration (0.0-1.0). 
                                        Lower states (Hyper, Detect) occurring after this point 
                                        are ignored for sequential boundary enforcement to prevent 
                                        late-session dips from overwriting earlier success.
        padding_size (int): Number of padding trials at the end of the session (e.g. quiet period).
                            These are excluded from the sequential limit calculation.
        
    Returns:
        np.array: Array of states (0=Disengaged, 1=Hyper, 2=Detect, 3=Discrim).
    """
    # Handle both (T, 3) input or separate arrays if needed, but assuming (T,3) for consistency
    if probs.ndim == 2 and probs.shape[1] >= 3:
        p_go = probs[:, 0]
        p_nogo = probs[:, 1]
        p_spont = probs[:, 2]
    else:
        # Fallback if specific format handling is needed, but let's assume standard format
        return np.zeros(len(probs), dtype=int)

    chunk_states = np.zeros(len(probs), dtype=int) 
    for i in range(len(probs)):
        g, ng, el = p_go[i], p_nogo[i], p_spont[i]
        
        if el >= early_lick_threshold:
            chunk_states[i] = 1 # Hypermotivated
        elif max(g, ng) >= detection_threshold and (max(g, ng) - el >= probability_gap):
            if (g - ng) >= probability_gap:
                chunk_states[i] = 3 # Discrimination
            else:
                chunk_states[i] = 2 # Detecting
        else:
            chunk_states[i] = 0 # Disengaged

    # Enforce sequential progression
    filtered = chunk_states.copy()
    T = len(probs)
    # Calculate effective length for heuristic (ignoring padding)
    effective_T = T - padding_size
    limit_index = int(effective_T * sequential_limit_ratio)
    
    idx_hyper = np.where(filtered == 1)[0]
    # Restrict boundary enforcement to ignore late-session reversions
    idx_hyper_limited = idx_hyper[idx_hyper < limit_index]
    last_hyper = idx_hyper_limited[-1] if len(idx_hyper_limited) > 0 else -1
    
    idx_detect = np.where(filtered == 2)[0]
    # Restrict boundary enforcement to ignore late-session reversions
    idx_detect_limited = idx_detect[idx_detect < limit_index]
    last_detect = idx_detect_limited[-1] if len(idx_detect_limited) > 0 else -1
    
    idx_discrim = np.where(filtered == 3)[0]
    last_discrim = idx_discrim[-1] if len(idx_discrim) > 0 else -1 
    
    if last_hyper >= 0:
        filtered[:last_hyper+1] = 1
    if last_detect > last_hyper:
        filtered[last_hyper+1 : last_detect+1] = 2
    
    start_discrim = max(last_hyper, last_detect)
    if last_discrim > start_discrim:
        filtered[start_discrim+1 : last_discrim+1] = 3
        
    start_disengaged = max(last_hyper, last_detect, last_discrim)
    if start_disengaged < len(filtered) - 1:
        filtered[start_disengaged+1:] = 0
        
    return filtered

def calculate_smoothed_estimates(trajectory, smoothing_window=60):
    """
    Calculates smoothed probability estimates from a trajectory.
    If 'probabilities' key exists in trajectory items (e.g. from Model Replay), uses that.
    Otherwise, calculates from binary actions (e.g. Real Data).
    """
    if not trajectory: return None

    # Check if we have explicit probabilities (Model)
    has_probs = isinstance(trajectory[0], dict) and 'probabilities' in trajectory[0]
    
    # Store explicit probs if available
    explicit_p_go = []
    explicit_p_nogo = []
    explicit_p_spont = []

    # Extract data from trajectory
    actions_list = []
    traj_types_list = []
    raw_stims = []
    
    for t in trajectory:
        # 1. Handle explicit probs
        if has_probs and isinstance(t, dict):
             p_vec = t.get('probabilities', [0,0,0])
             explicit_p_go.append(p_vec[0])
             explicit_p_nogo.append(p_vec[1])
             if len(p_vec) > 2: explicit_p_spont.append(p_vec[2])
             else: explicit_p_spont.append(0.0)

        # 2. Handle Action / Type / Context extraction for fallback or standard use
        if isinstance(t, dict):
            actions_list.append(t.get('action', 0))
            traj_types_list.append(t.get('type', 'stimulus'))
            
            if 'stimulus' in t: raw_stims.append(t['stimulus'])
            elif 'context' in t: raw_stims.append(t['context'])
            else: raw_stims.append(None)
        elif isinstance(t, (tuple, list)):
             # Legacy support
             traj_types_list.append('stimulus')
             raw_stims.append(t[0])
             actions_list.append(t[1])
        else:
             actions_list.append(0)
             traj_types_list.append('stimulus')
             raw_stims.append(None)

    # BLOCK A: Return Explicit Probabilities (Smoothed)
    if has_probs:
        p_go = smooth_moving_average(np.array(explicit_p_go), smoothing_window)
        p_nogo = smooth_moving_average(np.array(explicit_p_nogo), smoothing_window)
        p_spont = smooth_moving_average(np.array(explicit_p_spont), smoothing_window)
        return np.column_stack((p_go, p_nogo, p_spont))

    # BLOCK B: Estimate from Binary Actions (Real Data or Replay w/o explicit probs)
    actions = np.array(actions_list)
    traj_types = np.array(traj_types_list)
    
    # Filter valid trials for Go/NoGo
    # We accept 'stimulus' (standard) and 'trial' (simulation) types
    valid_trial_types = ['stimulus', 'trial']
    
    is_go = np.array([
        (t in valid_trial_types and s == 0) for t, s in zip(traj_types, raw_stims)
    ])
    is_nogo = np.array([
        (t in valid_trial_types and s == 1) for t, s in zip(traj_types, raw_stims)
    ])
    
    # Spont/Early handling
    # Note: 'early_lick' type might be used, or just context check
    is_early_lick_event = np.array([(t == 'early_lick' or s == 2) for t, s in zip(traj_types, raw_stims)])
    
    # Assuming spon opportunity is always present in this model context
    is_spont_opportunity = np.ones(len(trajectory), dtype=bool)
    
    is_lick = (actions == 1)
    
    go_density = smooth_moving_average(is_go.astype(float), smoothing_window)
    hit_density = smooth_moving_average((is_go & is_lick).astype(float), smoothing_window)
    
    nogo_density = smooth_moving_average(is_nogo.astype(float), smoothing_window)
    fa_density = smooth_moving_average((is_nogo & is_lick).astype(float), smoothing_window)
    
    spont_density = smooth_moving_average(is_spont_opportunity.astype(float), smoothing_window)
    early_density = smooth_moving_average((is_early_lick_event & is_lick).astype(float), smoothing_window)
    
    epsilon = 1e-6
    est_p_go = np.clip(hit_density / (go_density + epsilon), 0.0, 1.0)
    est_p_nogo = np.clip(fa_density / (nogo_density + epsilon), 0.0, 1.0)
    
    # For spont, if we use the opportunity model (always available), density is just lick rate effectively?
    # In consistency_sigmoidal_analysis, it used:
    # is_spont_opportunity = np.ones...
    # chunk_states uses p_spont.
    # We should match the logic.
    # But wait, early_lick events are fundamentally different in some traces.
    # Let's trust the logic I copied from consistency_sigmoidal_analysis:
    # est_p_spont = np.clip(early_density / (spont_density + epsilon), 0.0, 1.0)
    
    est_p_spont = np.clip(early_density / (spont_density + epsilon), 0.0, 1.0)
    
    return np.column_stack((est_p_go, est_p_nogo, est_p_spont))


def visualize_all_sampled_sessions(sessions_data, mouse_name="Unknown", save_path=None, detrended_weights=None, polynomial_trend=None, show_plot=True, ground_truth_data=None):
    """
    Visualizes all sessions concatenated with chunking and performance metrics.
    
    Args:
        sessions_data (list): List of session dicts (The Model/Sampled data).
        mouse_name (str): Label for the plot.
        save_path (str): File path to save the plot.
        detrended_weights: Optional weight data.
        polynomial_trend: Optional trend line.
        show_plot (bool): Whether to display the plot.
        ground_truth_data (list): Optional list of session dicts (The Real Data) for comparison.
    """
    # Initialize lists to store session data (list of arrays)
    # ground_truth_data argument is now accepted directly
    all_hit_rates = []
    all_fa_rates = []
    all_early_rates = []
    all_perf_rates = []
    all_chunk_states = [] # Store chunk states for plotting
    
    all_hit_bool = []
    all_miss_bool = []
    all_fa_bool = []
    all_cr_bool = []
    all_early_bool = []

    session_boundaries = []
    session_start_indices = []
    session_weights = []
    
    # Metrics storage
    session_metrics = {
        'avg_performance': [],
        'avg_discrimination_perf': [],
        'fraction_discrimination': []
    }
    
    current_step = 0
    smooth_par = 60
    
    for i, session in enumerate(sessions_data):
        trajectory = session['full_trajectory']
        n_trials = len(trajectory)
        
        if n_trials == 0:
            continue
            
        # Extract arrays
        contexts = []
        actions = []
        
        for t in trajectory:
            # Handle Action
            if 'action' in t:
                # If dealing with generative output stored as dicts
                actions.append(t['action'])
            elif isinstance(t, list) or isinstance(t, tuple):
                 # Fallback for tuple format (legacy)
                 actions.append(t[1])
            else:
                actions.append(0) # Default or error?
                
            # Handle Context (Unified Format: type + stimulus)
            if isinstance(t, dict):
                if t.get('type') == 'early_lick':
                    contexts.append(2) # Spont
                elif 'stimulus' in t:
                    contexts.append(t['stimulus'])
                elif 'context' in t:
                    contexts.append(t['context'])
                else:
                    contexts.append(-1) # Unknown
            elif isinstance(t, list) or isinstance(t, tuple):
                 contexts.append(t[0])
            else:
                 contexts.append(-1)

        contexts = np.array(contexts)
        actions = np.array(actions)
        
        # Define Boolean Arrays
        is_go = (contexts == 0)
        is_nogo = (contexts == 1)
        is_spont = (contexts == 2)
        is_lick = (actions == 1)
        
        # Outcomes
        hit_bool = is_go & is_lick
        miss_bool = is_go & ~is_lick
        fa_bool = is_nogo & is_lick
        cr_bool = is_nogo & ~is_lick
        early_bool = is_spont & is_lick
        
        # Smoothed Rates (using centralized helper)
        smoothed_estimates = calculate_smoothed_estimates(trajectory, smoothing_window=smooth_par)
        
        hit_rate = smoothed_estimates[:, 0]
        fa_rate = smoothed_estimates[:, 1]
        early_rate = smoothed_estimates[:, 2]
        
        # Performance: (Hit Rate + (1 - FA Rate)) / 2
        perf_rate = (hit_rate + (1.0 - fa_rate)) / 2.0

        
        # --- Chunking Logic for Metrics ---
        # Construct probs array for the helper function [Go, NoGo, Spont]
        probs_for_chunking = np.column_stack((hit_rate, fa_rate, early_rate))
        
        # Count padding trials for correct heuristic
        padding_count = sum(1 for t in trajectory if isinstance(t, dict) and t.get('is_padding', False))
        
        filtered_chunk_states = calculate_chunk_states(probs_for_chunking, padding_size=padding_count)


        # Calculate Metrics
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
        
        # Append Data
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
        
        # Extract weight
        weight = session.get('initial_weight')
        if weight is None:
            weight = np.nan
        session_weights.append(weight)
        
    # Pre-calculate Ground Truth Rates if available
    gt_hit_rates = []
    gt_fa_rates = []
    gt_early_rates = []
    
    fitted_weights = [session.get('fitted_weight') for session in sessions_data]

    if ground_truth_data is not None:
        for session in ground_truth_data:
            tr = session.get('full_trajectory', [])
            if len(tr) == 0:
                gt_hit_rates.append([])
                gt_fa_rates.append([])
                gt_early_rates.append([])
                continue
            sm = calculate_smoothed_estimates(tr, smoothing_window=smooth_par)
            gt_hit_rates.append(sm[:, 0])
            gt_fa_rates.append(sm[:, 1])
            gt_early_rates.append(sm[:, 2])

    if not all_hit_rates:
        print("No valid data found.")
        return
    
    # --- Plotting ---
    fig, axes = plt.subplots(4, 1, figsize=(16, 20), sharex=False, gridspec_kw={'height_ratios': [2, 2, 1, 1]})
    plt.subplots_adjust(hspace=0.4)
    
    # Subplot 1: Smoothed Curves (Chunked by Session)
    ax = axes[0]
    
    for i in range(len(all_hit_rates)):
        start_idx = session_start_indices[i]
        steps = np.arange(start_idx, start_idx + len(all_hit_rates[i]))
        
        # Plot Ground Truth (Data) if available - LIGHTER / DASHED
        if ground_truth_data and i < len(gt_hit_rates) and len(gt_hit_rates[i]) > 0:
            gt_steps = np.arange(start_idx, start_idx + len(gt_hit_rates[i]))
            ax.plot(gt_steps, gt_hit_rates[i], color='green', linewidth=1.5, alpha=0.4, linestyle='--')
            ax.plot(gt_steps, gt_fa_rates[i], color='red', linewidth=1.5, alpha=0.4, linestyle='--')
            ax.plot(gt_steps, gt_early_rates[i], color='black', linewidth=1.5, alpha=0.4, linestyle='--')

        # Plot Model (Fit) - SOLID / BOLD
        ax.plot(steps, all_hit_rates[i], color='green', linewidth=2, label='Hit' if i==0 else "")
        ax.plot(steps, all_fa_rates[i], color='red', linewidth=2, label='FA' if i==0 else "")
        ax.plot(steps, all_early_rates[i], color='black', linewidth=2, label='Early' if i==0 else "")
        ax.plot(steps, all_perf_rates[i], color='gray', linewidth=2, linestyle=':', alpha=0.5)
        
        # Add shading for chunk states
        chunk_states = all_chunk_states[i]
        ax.fill_between(steps, 0, 1, where=(chunk_states == 1), color='black', alpha=0.1, transform=ax.get_xaxis_transform())
        ax.fill_between(steps, 0, 1, where=(chunk_states == 2), color='orange', alpha=0.1, transform=ax.get_xaxis_transform())
        ax.fill_between(steps, 0, 1, where=(chunk_states == 3), color='green', alpha=0.1, transform=ax.get_xaxis_transform())
    
    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)
        
    ax.set_ylabel('Probability / Rate')
    ax.set_title(f'{mouse_name} - All Sessions - Behavioral Rates (Smooth={smooth_par})')
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, current_step)
    ax.grid(True, alpha=0.3)
    
    # Subplot 2: Event Booleans (Realization)
    ax = axes[1]
    
    for i in range(len(all_hit_bool)):
        start_idx = session_start_indices[i]
        steps = np.arange(start_idx, start_idx + len(all_hit_bool[i]))
        
        # Go Licks (Hits)
        ax.scatter(steps[all_hit_bool[i]], np.full(np.sum(all_hit_bool[i]), 1.1), color='green', s=20, marker='|')
        # NoGo Licks (FAs)
        ax.scatter(steps[all_fa_bool[i]], np.full(np.sum(all_fa_bool[i]), 0.9), color='red', s=20, marker='|')
        # Spont Licks (Early)
        ax.scatter(steps[all_early_bool[i]], np.full(np.sum(all_early_bool[i]), 1.0), color='black', s=20, marker='x')
        # Misses (Go, No Lick)
        ax.scatter(steps[all_miss_bool[i]], np.full(np.sum(all_miss_bool[i]), 0.1), color='green', s=10, marker='.', alpha=0.5)
        # CRs (NoGo, No Lick)
        ax.scatter(steps[all_cr_bool[i]], np.full(np.sum(all_cr_bool[i]), -0.1), color='red', s=10, marker='.', alpha=0.5)
    
    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)
        
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['No Lick', 'Lick'])
    ax.set_ylabel('Response')
    ax.set_title('Trial Outcomes (Realization)')
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(0, current_step)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Subplot 3: Initial Weights
    ax = axes[2]
    
    # Filter out NaNs for plotting lines
    valid_indices = [i for i, w in enumerate(session_weights) if not np.isnan(w)]
    valid_starts = [session_start_indices[i] for i in valid_indices]
    valid_weights = [session_weights[i] for i in valid_indices]
    if valid_weights:
        ax.plot(valid_starts, valid_weights, color='black', linestyle='--', linewidth=1.5, label='Observed Weight')
        ax.scatter(valid_starts, valid_weights, color='black', s=40, marker='o', zorder=5)

    # Plot Fitted Weights if available
    valid_fitted_indices = [i for i, w in enumerate(fitted_weights) if w is not None]
    if valid_fitted_indices:
        valid_fitted_starts = [session_start_indices[i] for i in valid_fitted_indices]
        valid_fitted_vals = [fitted_weights[i] for i in valid_fitted_indices]
        
        ax.plot(valid_fitted_starts, valid_fitted_vals, color='darkblue', linestyle='-', linewidth=2.0, label='Fitted Weight')
        ax.scatter(valid_fitted_starts, valid_fitted_vals, color='darkblue', s=50, marker='D', zorder=6)
        
    if polynomial_trend is not None and valid_indices:
        # Create smooth x-axis in session index space
        x_smooth_sess = np.linspace(min(valid_indices), max(valid_indices), 200)
        # Evaluate polynomial
        y_smooth_trend = polynomial_trend(x_smooth_sess)
        # Map session index to step index (plot x-axis)
        x_smooth_plot = np.interp(x_smooth_sess, valid_indices, valid_starts)
        
        ax.plot(x_smooth_plot, y_smooth_trend, color='black', linestyle='-', linewidth=2.0, alpha=0.6, label='Trend Fit')

    if detrended_weights is not None:
        valid_detrended = [detrended_weights[i] for i in valid_indices]
        ax.plot(valid_starts, valid_detrended, color='gray', linestyle=':', linewidth=2.0, label='Detrended Weight')
        ax.scatter(valid_starts, valid_detrended, color='gray', s=40, marker='x', zorder=5)
    
    for b in session_boundaries[:-1]:
        ax.axvline(b, color='gray', linestyle=':', alpha=0.5)
        
    ax.set_ylabel('Weight (g)')
    ax.set_title('Session Initial Weights')
    ax.set_xlim(0, current_step)
    ax.grid(True, alpha=0.3)
    
    # Subplot 4: Session Metrics
    ax = axes[3]
    sessions = np.arange(1, len(sessions_data) + 1)
    
    ax.plot(sessions, session_metrics['avg_performance'], color='blue', marker='o', label='Avg Perf', linestyle='-')
    ax.plot(sessions, session_metrics['avg_discrimination_perf'], color='darkgreen', marker='s', label='Avg Discrim Perf', linestyle='-')
    ax.plot(sessions, session_metrics['fraction_discrimination'], color='green', marker='^', label='Frac Discrim', linestyle='--')
    
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylabel('Metric Value')
    ax.set_xlabel('Session Number')
    ax.set_title('Session Performance Metrics')
    ax.set_ylim(0, 1.05)
    ax.set_xticks(sessions)
    # ax.legend(loc='lower right', fontsize='small') # Removed legend as requested
    ax.grid(True, alpha=0.3)
    
    # Maximize window
    try:
        manager = plt.get_current_fig_manager()
        if hasattr(manager, 'window'):
            if hasattr(manager.window, 'state'):
                manager.window.state('zoomed')  # TkAgg
            elif hasattr(manager.window, 'showMaximized'):
                manager.window.showMaximized()  # Qt
            elif hasattr(manager.window, 'maximize'):
                manager.window.maximize() # Wx
    except Exception as e:
        print(f"Could not maximize window: {e}")
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

def print_config_vs_ground_truth(param_config, true_params, output_dir, mouse_name, run_timestamp):
    """
    Prints and saves a table comparing the current configuration 
    against known ground truth parameters (for synthetic data),
    handling vector-to-scalar mappings (e.g. Effort Vector -> Ratio/Scale).
    """
    print("\n" + "="*80)
    print(" SYNTHETIC DATA CONFIGURATION VS FITTING CONFIGURATION ")
    print("="*80)
    
    summary_lines = []
    header = f"{'PARAMETER':<30} | {'GROUND TRUTH':<15} | {'FIT STATUS':<10} | {'CONFIG VALUE / BOUNDS'}"
    print(header)
    print("-" * len(header))
    summary_lines.append(header)
    summary_lines.append("-" * len(header))
    
    for param_name in sorted(param_config.keys()):
        if param_name == 'fitted_initial_weight': continue 
        
        config = param_config[param_name]
        is_fitted = config.get('fit', False)
        
        # Extract Config Info
        if is_fitted:
            fit_status = "FITTED"
            bounds = config.get('bounds')
            config_str = f"Bounds: {bounds}"
        else:
            fit_status = "FIXED"
            val = config.get('value')
            config_str = f"Value: {val}"
        
        # Extract True Value
        if param_name == 'effort_ratio':
             t_val_vec = true_params.get('effort_cost')
             if t_val_vec is not None and len(t_val_vec) >= 3:
                 # ratio = (SpontCost - GoCost) or actually Ratio = Go / Spont ?? 
                 # Wait, Effort Cost vector = [Go, NoGo, Spont] ?? NO.
                 # In q_model_fitting: fixed_params['effort_cost'] = [e_scale * e_ratio, e_scale * e_ratio, e_scale]
                 # So:
                 # Cost[0] = Scale * Ratio
                 # Cost[2] = Scale
                 # => Ratio = Cost[0] / Cost[2]
                 if t_val_vec[2] != 0:
                    t_val = t_val_vec[0] / t_val_vec[2]
                 else:
                    t_val = 0.0
             else:
                 t_val = "N/A (Virtual)"
        elif param_name == 'effort_scale':
              t_val_vec = true_params.get('effort_cost')
              if t_val_vec is not None and len(t_val_vec) >= 3:
                  # Scale corresponds to Spontaneous Cost (Index 2)
                  t_val = t_val_vec[2]
              else:
                  t_val = "N/A (Virtual)"
        else:
             t_val = true_params.get(param_name, "MISSING")
        
        # Format strings
        if isinstance(t_val, float): t_val_str = f"{t_val:.4f}"
        else: t_val_str = str(t_val)
        
        line = f"{param_name:<30} | {t_val_str:<15} | {fit_status:<10} | {config_str}"
        print(line)
        summary_lines.append(line)
        
    print("="*80 + "\n")
    
    # Save summary
    summary_path = os.path.join(output_dir, f"{mouse_name}_config_comparison_{run_timestamp}.txt")
    with open(summary_path, 'w') as f:
        f.write("\n".join(summary_lines))
    print(f"Configuration summary saved to: {summary_path}\n")



