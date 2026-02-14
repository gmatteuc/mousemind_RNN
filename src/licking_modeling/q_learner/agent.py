"""
Q-Model Definition Module — self-contained copy.

Copied from mousemind-q_codebase/src/q_model_definition.py.
Contains: QAgent, DiscreteEnvironment, QModel.
"""

import numpy as np
from .utils import beta_softplus, sigmoid_fixed_max


class QAgent:
    """
    A minimal agent based on Q-learning.
    Maintains Q-values for Licking in each state (Go, NoGo, Spont).
    """
    def __init__(self, learning_rate_pos=0.1, learning_rate_neg=0.1, beta=5.0,
                 effort_cost=[0.1, 0.1, 0.2], action_bias_scale=1.0, action_bias_threshold=0.0,
                 perseveration_scale=0.0, perseveration_threshold=1.0, perseveration_plateau=0.5,
                 initial_q=None, initial_thirst=0.05,
                 tau_absorption=60.0, reward_size=0.005,
                 absorption_delay=0,
                 confusion_matrix=None, confusion_anchors=None, confusion_target_matrix=None,
                 avg_reward_learning_rate=0.001):

        # --- Agent Parameters ---
        self.learning_rate_pos = learning_rate_pos
        self.learning_rate_neg = learning_rate_neg
        self.avg_reward_learning_rate = avg_reward_learning_rate
        self.beta = beta
        self.effort_cost = np.array(effort_cost)
        self.action_bias_scale = action_bias_scale
        self.action_bias_threshold = action_bias_threshold

        self.perseveration_scale = perseveration_scale
        self.perseveration_threshold = perseveration_threshold
        self.perseveration_plateau = perseveration_plateau

        self.tau_absorption = tau_absorption
        self.reward_size = reward_size
        self.absorption_delay = absorption_delay

        # --- Confusion Matrix Parameters ---
        self.confusion_matrix = np.eye(3) if confusion_matrix is None else np.array(confusion_matrix)
        self.base_confusion_matrix = np.copy(self.confusion_matrix)
        self.confusion_anchors = confusion_anchors
        self.confusion_target_matrix = np.array(confusion_target_matrix) if confusion_target_matrix is not None else None

        # --- Internal State ---
        self.initial_q = np.array(initial_q) if initial_q is not None else np.zeros(3)
        self.q_values = np.copy(self.initial_q)

        self.initial_thirst = initial_thirst
        self.thirst = self.initial_thirst
        self.unabsorbed_water = 0.0
        self.delayed_water_queue = []
        self.avg_reward_rate = 0.0

        self.learning_enabled = True
        self.last_trial_was_hit = False

    def reset(self, reset_avg_reward=False):
        """Resets the agent's internal state to initial conditions."""
        self.q_values = np.copy(self.initial_q)
        self.thirst = self.initial_thirst
        self.unabsorbed_water = 0.0
        self.delayed_water_queue = []
        self.confusion_matrix = np.copy(self.base_confusion_matrix)
        self.last_trial_was_hit = False
        if reset_avg_reward:
            self.avg_reward_rate = 0.0

    def _update_confusion_matrix(self):
        """Updates the confusion matrix based on current thirst and anchors."""
        if self.confusion_anchors is None or self.confusion_target_matrix is None:
            return

        t_high, t_mid, t_low = self.confusion_anchors

        w = 0.0
        if self.thirst >= t_high:
            w = 0.0
        elif self.thirst <= t_low:
            w = 0.0
        else:
            if self.thirst > t_mid:
                if t_high != t_mid:
                    w = (t_high - self.thirst) / (t_high - t_mid)
            else:
                if t_mid != t_low:
                    w = (self.thirst - t_low) / (t_mid - t_low)

        w = np.clip(w, 0.0, 1.0)
        self.confusion_matrix = (1.0 - w) * self.base_confusion_matrix + w * self.confusion_target_matrix
        row_sums = self.confusion_matrix.sum(axis=1, keepdims=True)
        self.confusion_matrix = self.confusion_matrix / row_sums

    def get_perceived_stimulus(self, true_stimulus_idx):
        """Sample a perceived stimulus based on the confusion matrix."""
        probs = self.confusion_matrix[true_stimulus_idx]
        probs = probs / np.sum(probs)
        return np.random.choice(3, p=probs)

    def get_action_probability(self, stimulus_idx):
        """
        Calculate P(Lick | Stimulus) based on Q-value, Thirst, and Effort.
        """
        eff_val = self.effort_cost[stimulus_idx]
        bias_val = beta_softplus(self.thirst, self.action_bias_scale, self.action_bias_threshold)
        reward_val = self.q_values[stimulus_idx] * self.thirst
        v_lick = reward_val + bias_val - eff_val

        exponent = -self.beta * v_lick
        clip_exponent_th = 700
        if exponent > clip_exponent_th:
            p_lick = 0.0
        elif exponent < -clip_exponent_th:
            p_lick = 1.0
        else:
            p_lick = 1.0 / (1.0 + np.exp(exponent))

        if stimulus_idx in [0, 1]:
            p_spont = self.get_action_probability(2)
            p_lick = 1.0 - (1.0 - p_lick) * (1.0 - p_spont)

        if stimulus_idx == 2 and self.last_trial_was_hit:
            p_induced = sigmoid_fixed_max(
                self.thirst, self.perseveration_scale, self.perseveration_threshold, self.perseveration_plateau
            )
            p_lick = 1.0 - (1.0 - p_lick) * (1.0 - p_induced)

        return p_lick

    def get_action(self, stimulus_idx):
        """Sample action (1=Lick, 0=NoLick). Returns (action, perceived_stimulus_idx)."""
        self._update_confusion_matrix()
        perceived_idx = self.get_perceived_stimulus(stimulus_idx)
        p_lick = self.get_action_probability(perceived_idx)
        if np.random.rand() < p_lick:
            return 1, perceived_idx
        else:
            return 0, perceived_idx

    def update(self, stimulus_idx, action, reward, duration=1.0):
        """Update Q-values based on outcome (Average Reward RL)."""
        delta_r = reward - (self.avg_reward_rate * duration)
        self.avg_reward_rate += self.avg_reward_learning_rate * delta_r

        if action == 1 and reward > 0:
            self.last_trial_was_hit = True
        else:
            self.last_trial_was_hit = False

        if not self.learning_enabled:
            return

        if action == 1:
            effective_reward = delta_r
            alpha = self.learning_rate_pos if reward > 0 else self.learning_rate_neg
            current_q = self.q_values[stimulus_idx]
            self.q_values[stimulus_idx] = current_q + alpha * (effective_reward - current_q)

    def update_thirst(self, reward_amount, duration=1.0):
        """Update thirst dynamics based on water consumption and time passage."""
        if reward_amount > 0:
            self.delayed_water_queue.append([reward_amount, self.absorption_delay])

        new_queue = []
        water_to_absorb = 0.0
        for item in self.delayed_water_queue:
            item[1] -= duration
            if item[1] <= 0:
                water_to_absorb += item[0]
            else:
                new_queue.append(item)

        self.delayed_water_queue = new_queue
        self.unabsorbed_water += water_to_absorb

        decay_factor = np.exp(-duration / self.tau_absorption)
        new_unabsorbed = self.unabsorbed_water * decay_factor
        absorption = self.unabsorbed_water - new_unabsorbed

        self.thirst = max(0.0, self.thirst - absorption)
        self.unabsorbed_water = new_unabsorbed


class DiscreteEnvironment:
    """Discrete trial environment for Q-learning agent."""
    def __init__(self, task_settings):
        self.task_settings = task_settings

        raw_go = task_settings["stimulus_probabilities"]["go"]
        raw_nogo = task_settings["stimulus_probabilities"]["nogo"]
        total_stim = raw_go + raw_nogo
        self.p_go = raw_go / total_stim
        self.p_nogo = raw_nogo / total_stim

        self.false_alarm_punishment = task_settings.get("false_alarm_punishment", 10.0)
        self.early_lick_punishment = task_settings.get("early_lick_punishment", 10.0)

        self.time_settings = task_settings.get("time_settings", {
            "quiet": 2.0, "response": 2.0, "consumption": 4.0, "ITI": 3.0, "timeout": 5.0
        })

        self.base_duration = (self.time_settings["quiet"] + self.time_settings["response"] +
                              self.time_settings["consumption"] + self.time_settings["ITI"])

        self.duration_cr = self.base_duration
        self.duration_miss = self.base_duration
        self.duration_hit = self.base_duration
        self.duration_fa = self.base_duration + self.false_alarm_punishment
        self.duration_spont = self.base_duration + self.early_lick_punishment

    def get_stimulus_type(self):
        """Returns 0 for Go, 1 for NoGo based on settings."""
        if np.random.rand() < self.p_go:
            return 0
        else:
            return 1

    def get_outcome(self, context, action):
        """Returns (reward_value, is_water, duration) for a given context and action."""
        if action == 0:
            if context == 1:
                return 0.0, False, self.duration_cr
            else:
                return 0.0, False, self.duration_miss

        if context == 0:
            return 5.0, True, self.duration_hit
        elif context == 1:
            return 0.0, False, self.duration_fa
        elif context == 2:
            return 0.0, False, self.duration_spont

        return 0.0, False, 1.0


class QModel:
    """Simulation wrapper for QAgent and DiscreteEnvironment."""
    def __init__(self, agent, environment):
        self.agent = agent
        self.env = environment

    def simulate(self, num_trials, stimulus_sequence=None):
        """Runs the simulation for a specified number of trials."""
        trajectory = []

        stim_iterator = None
        if stimulus_sequence is not None:
            clean_seq = [s for s in stimulus_sequence if s is not None]
            stim_iterator = iter(clean_seq)

        for t in range(num_trials):
            # --- Phase 1: Quiet window (Spontaneous Opportunity) ---
            spont_context = 2
            spont_action, spont_perceived = self.agent.get_action(spont_context)

            if spont_action == 1:
                reward_val, is_water, duration = self.env.get_outcome(spont_context, spont_action)
                self.agent.update(spont_perceived, spont_action, reward_val, duration)
                water_in = self.agent.reward_size if is_water else 0.0
                self.agent.update_thirst(water_in, duration)

                raw_probs = np.array([self.agent.get_action_probability(0),
                                      self.agent.get_action_probability(1),
                                      self.agent.get_action_probability(2)])

                if hasattr(self.agent, 'confusion_matrix'):
                    effective_probs = self.agent.confusion_matrix @ raw_probs
                else:
                    effective_probs = raw_probs

                step_data = {
                    'trial': t,
                    'type': 'early_lick',
                    'stimulus': None,
                    'perceived_stimulus': spont_perceived,
                    'action': 1,
                    'reward': reward_val,
                    'duration': duration,
                    'q_values': np.copy(self.agent.q_values),
                    'probabilities': effective_probs,
                    'raw_probabilities': raw_probs,
                    'thirst': self.agent.thirst,
                    'avg_reward_rate': self.agent.avg_reward_rate
                }
                trajectory.append(step_data)
                continue

            # --- Phase 2: Stimulus Presentation (Standard Trial) ---
            stim_type = None
            if stim_iterator is not None:
                try:
                    stim_type = next(stim_iterator)
                except StopIteration:
                    stim_type = None

            if stim_type is None:
                stim_type = self.env.get_stimulus_type()

            action, perceived_stim = self.agent.get_action(stim_type)
            reward_val, is_water, duration = self.env.get_outcome(stim_type, action)

            self.agent.update(perceived_stim, action, reward_val, duration)
            self.agent.update_thirst(self.agent.reward_size if is_water else 0.0, duration)

            raw_probs = np.array([self.agent.get_action_probability(0),
                                  self.agent.get_action_probability(1),
                                  self.agent.get_action_probability(2)])

            if hasattr(self.agent, 'confusion_matrix'):
                effective_probs = self.agent.confusion_matrix @ raw_probs
            else:
                effective_probs = raw_probs

            step_data = {
                'trial': t,
                'type': 'stimulus',
                'stimulus': stim_type,
                'perceived_stimulus': perceived_stim,
                'action': action,
                'reward': reward_val,
                'duration': duration,
                'q_values': np.copy(self.agent.q_values),
                'probabilities': effective_probs,
                'raw_probabilities': raw_probs,
                'thirst': self.agent.thirst,
                'avg_reward_rate': self.agent.avg_reward_rate
            }
            trajectory.append(step_data)

        return trajectory
