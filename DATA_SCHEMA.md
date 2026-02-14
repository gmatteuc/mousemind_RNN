# Data Schema Documentation

This document describes the structure of the `.pkl` files in `q_model_data/`.

## File Naming Convention

- Mouse data files: `{MOUSE_ID}_q_model_data.pkl` (e.g., `MG235_q_model_data.pkl`)
- Synthetic data files: `synthetic_data_{MODE}.pkl` where MODE is `FULL`, `ALLOSTATIC`, or `SENSORIMOTOR`

## Top-Level Structure

Each `.pkl` file contains a dictionary with the following keys:

| Key | Type | Description |
|-----|------|-------------|
| `sessions` | `list[dict]` | List of session dictionaries |
| `task_settings` | `dict` | Task timing and stimulus parameters |
| `true_params` | `dict` or `None` | Model parameters (present in synthetic data, often None in real data) |
| `weight_params` | `dict` or `None` | Weight-related parameters |
| `thirst_decay_params` | `dict` or `None` | Thirst decay parameters |

## Session Structure

Each session in `sessions` is a dictionary with:

| Key | Type | Description |
|-----|------|-------------|
| `initial_weight` | `float` | Mouse weight at session start (grams), proxy for thirst |
| `initial_thirst` | `float` | Initial thirst level (often NaN in real data) |
| `trials` | `list[dict]` | List of trial dictionaries |
| `full_trajectory` | `list[dict]` | Detailed trajectory with model states (same length as trials) |

## Trial Structure

Each trial in `trials` contains:

| Key | Type | Values | Description |
|-----|------|--------|-------------|
| `context` | `int` | `0`, `1`, `2` | Trial type: 0=Go, 1=NoGo, 2=Early/Spontaneous lick |
| `action` | `int` | `0`, `1` | Response: 0=No lick, 1=Lick |
| `reward` | `float` | `0.0`, `5.0` | Reward amount (0 if no reward, typically 5.0 if rewarded) |
| `duration` | `float` | varies | Trial duration in seconds |
| `is_padding` | `bool` | optional | True if this is an augmented padding trial |

### Context Encoding

- `context=0`: **Go trial** - stimulus presented, lick is correct (Hit if lick, Miss if no lick)
- `context=1`: **NoGo trial** - stimulus presented, no lick is correct (CR if no lick, FA if lick)
- `context=2`: **Early/Spontaneous lick** - mouse licked during quiet window, stimulus not delivered

### Action Encoding

- `action=0`: No lick during response window (or no response opportunity if early lick)
- `action=1`: Lick during relevant window

### Outcome Mapping

| Context | Action | Outcome | Reward |
|---------|--------|---------|--------|
| 0 (Go) | 1 | Hit | Yes |
| 0 (Go) | 0 | Miss | No |
| 1 (NoGo) | 1 | False Alarm | No (+ timeout) |
| 1 (NoGo) | 0 | Correct Rejection | No |
| 2 (Spont) | 1 | Spontaneous Lick | No (+ timeout) |

## Full Trajectory Structure

Each entry in `full_trajectory` provides detailed state information:

| Key | Type | Description |
|-----|------|-------------|
| `type` | `str` | `'stimulus'` or `'early_lick'` |
| `stimulus` | `int` | Presented stimulus: 0=Go, 1=NoGo, -1=None (early lick) |
| `action` | `int` | Same as trial action |
| `reward` | `float` | Same as trial reward |
| `duration` | `float` | Same as trial duration |
| `probabilities` | `list[float]` | Model probabilities [P(Go), P(NoGo), P(Spont)] |
| `q_values` | `list[float]` | Q-values [Q(Go), Q(NoGo), Q(Spont)] |
| `thirst` | `float` | Internal thirst state |
| `avg_reward_rate` | `float` | Average reward rate estimate |
| `is_padding` | `bool` | optional | True if padding trial |

### Additional keys in synthetic data trajectory:

| Key | Type | Description |
|-----|------|-------------|
| `trial` | `int` | Trial index |
| `perceived_stimulus` | `int` | Perceived stimulus (for confusion modeling) |
| `raw_probabilities` | `list[float]` | Probabilities before confusion adjustment |

## Task Settings

```python
task_settings = {
    'time_settings': {
        'quiet': 2.0,       # Quiet window duration (seconds)
        'response': 2.0,    # Response window duration (seconds)
        'consumption': 4.0, # Consumption window duration (seconds)
        'ITI': 3.0          # Inter-trial interval (seconds)
    },
    'stimulus_probabilities': {
        'go': 0.375,        # Probability of Go stimulus
        'nogo': 0.625,      # Probability of NoGo stimulus
        'catch': 0.0        # Probability of catch trial
    }
}
```

## True Parameters (Synthetic Data Only)

When present, `true_params` contains:

| Key | Type | Description |
|-----|------|-------------|
| `learning_rate_pos` | `float` | Learning rate for positive prediction errors |
| `learning_rate_neg` | `float` | Learning rate for negative prediction errors |
| `avg_reward_learning_rate` | `float` | Learning rate for average reward |
| `beta` | `float` | Softmax temperature |
| `action_bias_scale` | `float` | Action bias scaling |
| `action_bias_threshold` | `float` | Action bias threshold |
| `perseveration_scale` | `float` | Perseveration strength |
| `perseveration_threshold` | `float` | Perseveration threshold |
| `initial_q` | `list[float]` | Initial Q-values [Q_Go, Q_NoGo, Q_Spont] |
| `initial_thirst` | `float` | Initial thirst level |
| `tau_absorption` | `float` | Water absorption time constant |
| `reward_size` | `float` | Reward size (water amount) |
| `absorption_delay` | `float` | Delay before water absorption |
| `stable_weight` | `float` | Weight at zero thirst |
| `thirst_scale` | `float` | Thirst scaling factor |
| `effort_cost` | `list[float]` | Effort costs [Go, NoGo, Spont] |

## Behavioral Task Encoding

The task structure follows this sequence per trial:

1. **Quiet Window** (2s): Mouse must remain still
   - If mouse licks: Trial becomes `context=2` (spontaneous), stimulus aborted

2. **Stimulus Presentation**: Only if no spontaneous lick
   - Go (`context=0`) or NoGo (`context=1`) based on schedule

3. **Response Window** (2s): Mouse may lick
   - Response lick recorded as `action=1`

4. **Outcome**:
   - Hit (Go + Lick): Reward delivered
   - False Alarm (NoGo + Lick): Timeout/punishment (5s)
   - Spontaneous (Early lick): Timeout/punishment (5s)

5. **Consumption Window** (5s): If hit, mouse consumes reward

6. **ITI** (~4s average): Inter-trial interval

## Data Summary

| Mouse | Sessions | Trials (Session 0) |
|-------|----------|-------------------|
| MG235 | 14 | 168 |
| MG236 | varies | varies |
| MG747 | 10 | 632 |
| MG748 | varies | varies |
| ... | ... | ... |

## Notes

- Real mouse data has `initial_thirst=NaN` typically (must be inferred from weight)
- Synthetic data has complete `true_params` and `initial_thirst` values
- The `duration` field varies based on trial type and outcomes
- Typical durations: ~11s for normal trials, ~21s for trials with timeout
