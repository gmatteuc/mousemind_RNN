# Licking Behavior Prediction Model — Architecture Overview

## Problem Definition

We are building a generative model that predicts trial-by-trial licking behavior in a go/no-go whisker discrimination task. Mice are presented with tactile stimuli and must learn to lick (respond) to target stimulii ("go" trials) and withhold licking on non-target stimuli ("no-go" trials).

**On each trial, the mouse can:**
1. **Spontaneous lick** — lick during the quiet window before stimulus onset (independent of stimulus)
2. **Response lick** — lick after stimulus onset (correct on go trials = "hit", incorrect on no-go trials = "false alarm")
3. **No lick** — withhold (correct on no-go = "correct rejection", incorrect on go = "miss")

The model outputs **three probabilities per trial**:
- `p_spont`: P(spontaneous lick in quiet window)
- `p_go`: P(response lick | no spontaneous, go stimulus)
- `p_nogo`: P(response lick | no spontaneous, no-go stimulus)

These follow a **gated two-stage process**: first the spontaneous stage (Bernoulli with p_spont), then — only if no spontaneous lick — the response stage (Bernoulli with p_go or p_nogo depending on stimulus).

## Dataset

- **16 mice**, 175 sessions total (6–14 sessions per mouse)
- **~80,000 trials** across all sessions (300–800 trials per session)
- Sessions span the full learning trajectory: from naive (session 0) to well-trained (for now at the moment initial sessions are excluded)
- Each session has a different initial body weight, which correlates with thirst/motivation

## Evaluation Method: Leave-One-Mouse-Out (LOMO)

For each of the 16 mice, we train one model on all other 15 mice, then predict every session of the held-out mouse. This gives honest out-of-sample predictions (the model has never seen this mouse) while requiring only 16 training runs.

Two evaluation modes:
1. **Teacher-forced predictions** — model sees real trial outcomes as input features, predicts next trial. Measures trial-level accuracy.
2. **Generative rollout** — model runs autoregressively from session start, sampling its own predictions and feeding them back. Measures whether the model can reproduce realistic within-session behavioral dynamics (the "shape" of a session). This is the harder and more informative test.

## Current Model Architecture (v2)

### Feature Set (22 features)

All features at trial t use data from trials 0..t-1 only (no information leakage).

**Trial-level features (10)** — change within a session:

| # | Feature | Description |
|---|---------|-------------|
| 1 | `trial_idx` | Position in session (0, 1, 2, ...) |
| 2 | `scheduled_stimulus` | Current trial: go=0, no-go=1 |
| 3 | `cumulative_rewards` | Total hits so far (satiation signal) |
| 4 | `time_in_session` | Elapsed seconds |
| 5 | `reward_rate` | Fraction of trials that were hits |
| 6 | `timeout_rate` | Fraction of trials with timeouts |
| 7 | `prev_spont` | Was previous trial spontaneous? (binary) |
| 8 | `prev_response` | Did mouse lick on previous trial? (binary) |
| 9 | `prev_stimulus` | Previous trial's stimulus type (go=0, no-go=1) |
| 10 | `trials_since_last_reward` | Trials since last hit (local frustration signal) |

**Session-level features (12)** — constant within a session, encode session context:

| # | Feature | Description |
|---|---------|-------------|
| 11 | `thirst_fraction` | (stable_weight - initial_weight) / stable_weight. Mouse-relative thirst: 0 = full, 0.1 = thirsty. Comparable across mice. |
| 12 | `session_idx` | Session number (learning stage) |
| 13 | `prev_session_hit_rate` | Last session's hit rate |
| 14 | `prev_session_fa_rate` | Last session's false alarm rate |
| 15 | `prev_session_spont_rate` | Last session's spontaneous lick rate |
| 16 | `prev_session_performance` | Last session's (hit_rate + (1-fa_rate)) / 2 |
| 17 | `prev_session_n_engaged` | Last session's engaged trial count |
| 18–22 | `prev_all_mean_*` | Running means of the above across all previous sessions |

All features are z-score normalized (stats computed from training set per fold).

### Model Components

```
SESSION START
│
├─ 12 session-level features
│   │
│   └─ h₀ MLP: 12 → 32 (ReLU) → 128
│       Reshape to (2, 1, 64) → initial GRU hidden state
│       Purpose: encode session context (thirst, learning stage,
│                mouse behavioral history) into starting dynamics
│
├─ 22-feature vector per trial (z-score normalized)
│   │
│   └─ Input projection: Linear(22 → 64) + ReLU
│
├─ GRU: 2 layers, hidden_size=64, dropout=0.1
│   Input: (batch, T, 64), initial hidden: h₀ from MLP
│   Output: (batch, T, 64)
│
├─ Output head: Linear(64 → 64) → ReLU → Dropout → Linear(64 → 3)
│   + sigmoid → p_spont, p_go, p_nogo
│
└─ Loss: gated binary cross-entropy
    - Spontaneous term: always active
    - Response term: only when spont=0 (correctly handles the gated process)
```

**Total parameters**: ~60K

### Training Configuration

- Optimizer: AdamW (lr=1e-3, weight_decay=1e-5)
- LR scheduler: ReduceLROnPlateau (factor=0.5, patience=5)
- Early stopping: patience=10
- Gradient clipping: max_norm=1.0
- Batch size: 16 sessions
- Zero-padding: 200 synthetic "no-lick" trials appended to each session (teaches model to drive predictions to zero after disengagement)

## Current Results (v2, max_epochs=50)

### Rollout RMSE (smoothed curves, LOMO out-of-sample)

| Metric | RMSE |
|--------|------|
| Hit Rate | 0.344 |
| FA Rate | 0.255 |
| Spont Rate | 0.094 |
| **Global** | **0.255** |

### What Works
- **Within-session dynamics**: The model captures the characteristic arc of behavior within a session — hit rate ramps up, then declines as the mouse satiates. FA rate follows a similar pattern. Spontaneous lick rate is well-captured.
- **Population-level patterns**: General learning across sessions (early sessions = worse performance) is captured.
- **Autoregressive rollout**: The model can generate realistic-looking sessions when running freely (no teacher forcing).

### What Doesn't Work Yet
- **Session-to-session variation from weight/thirst**: When a mouse's weight drops (more thirsty → more motivated → better performance), the real data shows clear behavioral shifts. The model's rollouts don't track these changes — sessions look too similar to each other.
- **Hit rate undershooting**: The model systematically predicts lower hit rates than observed in rollout mode.

### Comparison with Q-Model Baseline

The MouseMind Q-model (mechanistic model with explicit motivation/learning parameters) achieves <0.1 Global RMSE and captures weight-dependent session variation through an explicit `motivation = f(weight, water)` mechanism. Our GRU must discover this relationship from data.

## Diagnosis and Next Steps

### Why session-level context is lost

The h₀ conditioning MLP sets the initial GRU hidden state based on session features (thirst, learning stage, behavioral history). However, over 600+ trials, the GRU gates converge to population-average dynamics — the h₀ information decays. Session-level features are also present in the per-trial input, but since they're constant within a session, the GRU gates learn to ignore them (zero trial-to-trial gradient signal).

### Immediate next step: increase training epochs

Analysis shows the model is **underfitting** — best epochs are 38-48 out of 50 max. Loss is still improving when training stops. Running with max_epochs=100 to see if convergence alone helps.

### Planned improvement: FiLM conditioning

**FiLM (Feature-wise Linear Modulation)** adds persistent session-level influence at every timestep:

```
# Runs once per session:
gamma, beta = FiLM_MLP(12 session features)   # shape (64,) each

# At every timestep:
modulated_output = gamma * gru_output + beta
→ feeds into output head → p_spont, p_go, p_nogo
```

This gives session context (thirst, learning stage) a **non-ignorable** influence on every trial's prediction. Unlike h₀ which decays, FiLM modulation persists throughout the entire session. Cost: ~4.6K additional parameters (~8% increase).

The intuition: FiLM lets the model learn things like "when thirst is high, amplify the hidden dimensions encoding high hit-rate tendency" — similar to what the Q-model does explicitly with its motivation parameter, but learned from data.
