# Licking Behavior Prediction Model — Technical Documentation

## Overview

A recurrent neural network that predicts trial-by-trial licking behavior of mice performing a whisker-based go/no-go discrimination task. The model takes trial-level and session-level features as input and outputs the probability of three behavioral outcomes on each trial: spontaneous licking, go-stimulus response licking, and no-go stimulus response licking. An auxiliary engagement head predicts when the mouse will disengage from the task.

The model generalizes across individuals: it is trained on data from N-1 mice and evaluated on the held-out mouse (Leave-One-Mouse-Out cross-validation), producing honest out-of-sample predictions for every mouse in the dataset.

**Current best run:** `lomo_v4_engagement_w01` (engagement head with weight=0.1)

---

## 1. Task and Data

### 1.1 Behavioral Task

Mice perform a whisker-based go/no-go detection/discrimination task under water restriction. On each trial:

1. **Quiet window:** If the mouse licks spontaneously during this period, the trial is classified as a spontaneous lick (timeout punishment, no stimulus presented).
2. **Stimulus presentation:** If no spontaneous lick, either a go or no-go whisker stimulus is presented.
3. **Response window:** The mouse either licks (response) or withholds.

Trial outcomes:
- **Hit:** Go stimulus + lick (reward: water drop)
- **Miss:** Go stimulus + no lick (no consequence)
- **False alarm (FA):** No-go stimulus + lick (timeout punishment)
- **Correct rejection (CR):** No-go stimulus + no lick (no consequence)
- **Spontaneous lick:** Lick during quiet window (timeout, no stimulus)

### 1.2 Dataset

| Property | Value |
|----------|-------|
| Mice | 16 (MG235, MG236, MG239, MG243, MG244, MG245, MG247, MG248, MG251, MG252, MG254, MG747, MG748, MG749, MG750, MG755) |
| Total sessions | 175 |
| Total trials | ~83,000 |
| Sessions per mouse | 6–14 |
| Trials per session | ~300–600 |
| Data format | Per-mouse pickle files containing session objects |

Each session records the mouse's pre-session body weight (a proxy for thirst/motivation — lower weight = more water-deprived = higher motivation).

### 1.3 Targets (Labels)

Three binary targets per trial:

| Target | Description | Applies to |
|--------|-------------|------------|
| `spont` | Spontaneous lick in quiet window (0/1) | All trials |
| `response` | Lick in response window (0/1/-1) | Non-spontaneous trials only (-1 if spont=1) |
| `stimulus` | Go (0) or no-go (1) stimulus | Non-spontaneous trials only (-1 if spont=1) |

**Engagement label** (auxiliary target): Binary label derived from the "last-lick boundary" — all trials up to and including the last trial with any lick are labeled engaged=1; trials after that are labeled engaged=0.

---

## 2. Architecture

### 2.1 Overview

```
Session features (12-dim) ──┬──→ h₀ MLP ──→ GRU initial hidden state
                            └──→ Session bias MLP ──→ logit bias (3-dim)
                                                          │
Trial features (23-dim) ──→ Linear(23→64) + ReLU ──→ GRU(64, 2 layers) ──→ MLP head ──→ logits (3)
                                                          │                                  │
                                                          │                            + logit bias
                                                          │                                  │
                                                          │                            sigmoid ──→ [p_spont, p_go, p_nogo]
                                                          │                                              │
                                                          └──→ Engagement proj(64→1) → sigmoid ──→ p_engaged
                                                                                                       │
                                                                                              multiplicative gate
                                                                                                       │
                                                                                            [p_spont×p_eng, p_go×p_eng, p_nogo×p_eng, p_eng]
```

### 2.2 Components

**Input projection:** `Linear(23 → 64) + ReLU`

**Recurrent core:** 2-layer GRU with hidden size 64, dropout 0.1, unidirectional. Handles variable-length sequences via `pack_padded_sequence`. Total GRU parameters: ~50K.

**h₀ conditioning MLP:** Maps 12 session-level features to the GRU's initial hidden state. Architecture: `Linear(12 → 32) + ReLU + Linear(32 → 128)` (128 = 2 layers × 64 hidden). This allows the model to start each session in a state informed by the mouse's thirst level, training history, and prior performance.

**Session-level logit bias MLP:** Direct path from session features to output logits, bypassing the GRU. Architecture: `Linear(12 → 16) + ReLU + Linear(16 → 3)`. Captures how session context shifts the baseline probability of each behavior.

**Behavioral output head:** 2-layer MLP: `Linear(64 → 64) + ReLU + Dropout(0.1) + Linear(64 → 3) + sigmoid`. Produces p_spont, p_go, p_nogo.

**Engagement head:** `Linear(64 → 1) + sigmoid → p_engaged`. Multiplicatively gates all three behavioral outputs. When p_engaged → 0, all licking probabilities → 0 regardless of the GRU's internal state. This enforces the structural constraint that a disengaged mouse produces no licks.

**Output:** (batch, seq_len, 4) — three gated behavioral probabilities + p_engaged.

**Total parameters:** ~60K

### 2.3 Design Rationale

- **Multiplicative engagement gating** rather than additive: enforces that disengagement zeroes all outputs, matching the biology (mice stop all licking abruptly, not gradually).
- **h₀ conditioning** rather than concatenating session features at every timestep: avoids redundant constant features consuming GRU capacity, while still informing the model's starting state.
- **Session logit bias** as a separate pathway: provides a direct, non-recurrent path from session context to outputs, complementing the GRU's sequential processing.

---

## 3. Input Features

### 3.1 Feature Regime C (Full Autoregressive) — 23 features

The model uses "Regime C" features, which include session-level context, online cumulative statistics, and autoregressive feedback from the previous trial.

**Trial-varying features (11):**

| # | Feature | Description |
|---|---------|-------------|
| 1 | `trial_idx` | Trial number within session |
| 2 | `scheduled_stimulus` | 0=go, 1=no-go |
| 3 | `cumulative_rewards` | Number of hits (water rewards) received so far |
| 4 | `time_in_session` | Elapsed time (sum of trial durations) |
| 5 | `reward_rate` | cumulative_rewards / trial_idx |
| 6 | `timeout_rate` | cumulative_timeouts / trial_idx |
| 7 | `satiation_interaction` | thirst_fraction × cumulative_rewards (explicit cross-product) |
| 8 | `prev_spont` | Previous trial's spontaneous lick (0/1) |
| 9 | `prev_response` | Previous trial's response lick (0/1) |
| 10 | `prev_stimulus` | Previous trial's stimulus type (0/1) |
| 11 | `trials_since_last_reward` | Counter since last hit |

**Session-level features (12, constant within a session):**

| # | Feature | Description |
|---|---------|-------------|
| 1 | `thirst_fraction` | (stable_weight − initial_weight) / stable_weight |
| 2 | `session_idx` | Sequential session number |
| 3 | `prev_session_hit_rate` | Hit rate from previous session (0.5 if first) |
| 4 | `prev_session_fa_rate` | FA rate from previous session (0.5 if first) |
| 5 | `prev_session_spont_rate` | Spontaneous rate from previous session (0.1 if first) |
| 6 | `prev_session_performance` | (hit_rate + 1 − fa_rate) / 2 from previous session |
| 7 | `prev_session_n_engaged` | Engaged trials in previous session |
| 8 | `prev_all_mean_hit_rate` | Mean hit rate across all prior sessions |
| 9 | `prev_all_mean_fa_rate` | Mean FA rate across all prior sessions |
| 10 | `prev_all_mean_spont_rate` | Mean spont rate across all prior sessions |
| 11 | `prev_all_mean_performance` | Mean performance across all prior sessions |
| 12 | `prev_all_mean_n_engaged` | Mean engaged trials across all prior sessions |

**No data leakage:** All features at trial t use data from trials 0..t−1 only. Session-level features use data from prior sessions only.

**Normalization:** Z-score normalization using training set statistics (per-feature mean and std). Statistics are computed once from the training set and applied to both training and held-out data.

### 3.2 The Satiation Interaction Feature

The GRU has difficulty learning the cross-product of two independently z-scored features. `satiation_interaction = thirst_fraction × cumulative_rewards` explicitly provides the satiation signal: a very thirsty mouse that has received many rewards is approaching satiation, which should reduce engagement.

---

## 4. Loss Function

### 4.1 Gated Behavioral Loss

The loss function respects the two-stage decision structure of each trial:

1. **Stage 1 (all trials):** Spontaneous lick? Binary cross-entropy on p_spont.
2. **Stage 2 (non-spontaneous trials only):** Response lick? Binary cross-entropy on p_go (go trials) or p_nogo (no-go trials). **Masked out when spont=1** — if the mouse licked spontaneously, no stimulus was presented and response is undefined.

```
L_behavioral = -[spont·log(p_spont) + (1−spont)·log(1−p_spont)]             # all trials
             + -[response·log(p_resp) + (1−response)·log(1−p_resp)] × 𝟙[spont=0]  # non-spont only
```

where p_resp = p_go on go trials, p_nogo on no-go trials.

### 4.2 Engagement Loss

Auxiliary binary cross-entropy on the engagement head's output:

```
L_engagement = engagement_weight × BCE(p_engaged, engaged_label)
```

With `engagement_weight = 0.1` (tuned via sweep; see Section 7).

### 4.3 Total Loss

```
L_total = L_behavioral + L_engagement
```

Computed only over valid (non-padded) trials. Reduction: mean over all valid trials in the batch.

---

## 5. Training Procedure

### 5.1 Leave-One-Mouse-Out (LOMO) Cross-Validation

For each of 16 mice:
1. **Training set:** All sessions from the other 15 mice (~160 sessions)
2. **Validation set:** 10% of training sessions (random split, ~16 sessions)
3. **Held-out test set:** All sessions from the target mouse (6–14 sessions)

One model is trained per held-out mouse (16 models total). Each model has never seen any data from the mouse it predicts.

### 5.2 Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | 1×10⁻³ |
| Weight decay | 1×10⁻⁵ |
| Batch size | 16 |
| Max epochs | 100 |
| Gradient clipping | Norm ≤ 1.0 |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=5) |
| Early stopping | Patience=10, min_delta=1×10⁻⁴ |
| Random seed | 42 |

### 5.3 Training Details

- Variable-length sequences within a batch are padded and handled via `pack_padded_sequence`.
- Loss is masked to exclude padded positions.
- Best model checkpoint saved based on validation loss.
- Typical best epoch: 30–70 (varies by held-out mouse).
- Training time: ~15–20 minutes per model on CPU (8 models in parallel via joblib, ~4 hours total for full LOMO).

---

## 6. Evaluation

### 6.1 Two Evaluation Modes

**On-policy (generative rollout):** The model autoregressively generates an entire session. At each trial, it samples from its own predicted distributions, uses the sampled outcomes to update history features, and feeds them back as input for the next trial. This is the model's actual use case — generating synthetic behavioral trajectories. 10 rollouts per session are averaged.

**Off-policy (teacher-forced):** The model receives the real observed trial outcomes as input features (no sampling). This isolates the model's per-step prediction quality from error compounding.

### 6.2 Metrics

**Trial-level RMSE (primary metric):** Smoothed model predictions vs. smoothed empirical rates (rolling window=60 trials):
- Hit rate RMSE: smoothed p_go vs. smoothed empirical hit rate (hits / go trials)
- FA rate RMSE: smoothed p_nogo vs. smoothed empirical FA rate
- Spontaneous rate RMSE: smoothed p_spont vs. smoothed empirical spont rate
- Global RMSE: RMSE across all three concatenated curves

Empirical rates use density-ratio smoothing: smooth(numerator) / smooth(denominator), e.g., hit_rate = smooth(is_hit) / smooth(is_go).

**Session-level diagnostics:**
- N_engaged: number of trials the model classifies as "engaged" (chunk state ≠ 0) vs. real
- Performance: mean (p_go + 1−p_nogo) / 2 over engaged trials, real vs. model
- Discrimination performance: same metric restricted to trials classified as "discriminating" (chunk state = 3)
- Delta weight → delta performance correlation: across consecutive sessions, does the model capture that weight changes predict performance changes?

**Chunk state classification:** Each trial is classified into one of four behavioral phases based on smoothed probability curves:
- **0 = Disengaged:** Low activity across all outputs
- **1 = Hypermotivated:** High spontaneous licking
- **2 = Detecting:** High go/nogo response but no discrimination
- **3 = Discriminating:** Hit rate significantly exceeds FA rate

---

## 7. Results

### 7.1 Model Version History

| Run | Architecture | Global RMSE | Notes |
|-----|-------------|-------------|-------|
| v2_h0_ep100 | GRU + h₀ MLP | 0.237 | Baseline |
| v2_session_bias | + session logit bias | 0.228 | Previous best |
| v3_satiation_mlp_bias | + nonlinear bias + interaction | 0.234 | Regressed |
| **v4_engagement_w01** | **+ engagement head (w=0.1)** | **0.213** | **Current best** |

### 7.2 Engagement Weight Sweep

The engagement loss weight was tuned via a systematic sweep. The relationship is non-monotonic:

| Weight | Hit RMSE | FA RMSE | Spont RMSE | Global RMSE | N_eng R² | Perf R² |
|--------|----------|---------|------------|-------------|----------|---------|
| 1.0 | 0.284 | 0.233 | 0.083 | 0.219 | 0.211 | 0.269 |
| 0.3 | 0.289 | 0.225 | 0.084 | 0.218 | 0.202 | 0.258 |
| **0.1** | **0.280** | **0.222** | **0.085** | **0.213** | **0.274** | **0.348** |
| 0.05 | 0.282 | 0.236 | 0.086 | 0.219 | 0.223 | 0.339 |

Too high (1.0): model overweights engagement boundary at the expense of behavioral dynamics. Too low (0.05): insufficient supervision for learning disengagement timing. Sweet spot at 0.1.

### 7.3 Per-Mouse Rollout RMSE (v4_engagement_w01)

| Mouse | Hit RMSE | FA RMSE | Spont RMSE | Global RMSE |
|-------|----------|---------|------------|-------------|
| MG235 | 0.264 | 0.151 | 0.068 | 0.212 |
| MG236 | 0.343 | 0.282 | 0.073 | 0.249 |
| MG239 | 0.300 | 0.220 | 0.074 | 0.209 |
| MG243 | 0.334 | 0.356 | 0.102 | 0.260 |
| MG244 | 0.294 | 0.211 | 0.086 | 0.182 |
| MG245 | 0.251 | 0.148 | 0.069 | 0.184 |
| MG247 | 0.377 | 0.306 | 0.117 | 0.261 |
| MG248 | 0.259 | 0.243 | 0.081 | 0.206 |
| MG251 | 0.383 | 0.305 | 0.096 | 0.256 |
| MG252 | 0.287 | 0.200 | 0.095 | 0.178 |
| MG254 | 0.378 | 0.316 | 0.113 | 0.252 |
| MG747 | 0.411 | 0.250 | 0.095 | 0.309 |
| MG748 | 0.332 | 0.196 | 0.087 | 0.238 |
| MG749 | 0.245 | 0.169 | 0.083 | 0.152 |
| MG750 | 0.324 | 0.194 | 0.123 | 0.174 |
| MG755 | 0.301 | 0.229 | 0.128 | 0.180 |
| **Average** | **0.318** | **0.236** | **0.093** | **0.222** |

Best individual mouse: MG749 (0.152). Hardest: MG747 (0.309).

### 7.4 Session-Level Diagnostics (Rollout)

| Metric | R | R² | p-value |
|--------|---|----|---------|
| N_engaged (session duration) | 0.524 | 0.274 | 1.0×10⁻¹³ |
| Performance (engaged trials) | 0.590 | 0.348 | 3.3×10⁻¹⁷ |
| Discrimination performance | 0.548 | 0.300 | 2.7×10⁻¹³ |

### 7.5 Teacher-Forced (Off-Policy) Evaluation

Teacher-forced evaluation uses real observed outcomes as input features, isolating model capacity from error compounding.

**RMSE comparison:**

| Mode | Hit RMSE | FA RMSE | Spont RMSE | Global RMSE |
|------|----------|---------|------------|-------------|
| Rollout | 0.280 | 0.222 | 0.085 | 0.213 |
| Teacher-Forced | 0.129 | 0.133 | 0.048 | 0.102 |

**Session diagnostic comparison:**

| Metric | Rollout R² | Teacher-Forced R² | Improvement |
|--------|-----------|-------------------|-------------|
| N_engaged (session duration) | 0.274 | **0.937** | 3.4× |
| Performance (engaged trials) | 0.348 | **0.717** | 2.1× |
| Discrimination performance | 0.300 | **0.604** | 2.0× |

**Interpretation:** The model's per-step prediction capacity is strong (R²=0.94 for engagement duration on held-out mice). The gap between teacher-forced and rollout performance quantifies error compounding: small prediction errors at each step corrupt the autoregressive features, cascading over 300–500 trials. Approximately 50% of rollout RMSE comes from error compounding rather than model capacity limitations.

The teacher-forced delta-weight → delta-performance correlations are substantially higher than rollout for most mice, confirming the model has learned the correct motivational chain (thirst → engagement → performance) even though this relationship is partially obscured during autoregressive rollout.

---

## 8. Outputs

### 8.1 Per-Session Predictions

For each held-out session, the model produces:

| Output | Shape | Description |
|--------|-------|-------------|
| `p_spont` | (T,) | Teacher-forced P(spontaneous lick) per trial |
| `p_go` | (T,) | Teacher-forced P(response lick \| go stimulus) per trial |
| `p_nogo` | (T,) | Teacher-forced P(response lick \| no-go stimulus) per trial |
| `p_engaged` | (T,) | Teacher-forced P(engaged) per trial |
| `rollout_p_spont` | (T,) | Mean rollout P(spont) across 10 rollouts |
| `rollout_p_go` | (T,) | Mean rollout P(go) across 10 rollouts |
| `rollout_p_nogo` | (T,) | Mean rollout P(nogo) across 10 rollouts |
| `rollout_p_engaged` | (T,) | Mean rollout P(engaged) across 10 rollouts |

### 8.2 File Structure

```
runs/lomo_v4_engagement_w01/
├── metadata.json                    # Experiment configuration
├── config.json                      # Full hyperparameters
├── all_results.json                 # Combined predictions for all mice
├── mouse_MG235/
│   ├── best_model.pt                # Trained model checkpoint
│   ├── feature_stats.json           # Normalization statistics
│   ├── history.json                 # Training curves
│   └── all_predictions.json         # Per-session predictions
├── mouse_MG236/
│   └── ...
├── plots/                           # Per-mouse rollout and teacher-forced comparison plots
│   ├── MG235_lomo_rollout.png
│   ├── MG235_lomo_teacher_forced.png
│   └── ...
├── diagnostics/                     # Session-level diagnostic plots
│   ├── engaged_scatter.png          # Real vs rollout scatter (3 panels)
│   ├── engaged_scatter_tf.png       # Real vs teacher-forced scatter
│   ├── session_duration_scatter.png
│   ├── session_duration_scatter_tf.png
│   ├── per_session_rmse.png
│   ├── per_session_rmse_tf.png
│   ├── delta_weight_perf_pooled.png # 3-panel: Real, Rollout, TF
│   ├── delta_weight_perf_per_mouse.png
│   └── session_metrics.json         # Raw per-session metrics
├── rollout_rmse.json                # Per-mouse rollout RMSE
└── teacher_forced_rmse.json         # Per-mouse teacher-forced RMSE
```

---

## 9. Reproducing Results

### 9.1 Training

```bash
python scripts/07_train_lomo.py \
    --engagement-head \
    --engagement-weight 0.1 \
    --max-epochs 100 \
    --n-jobs 8 \
    --output-dir runs/lomo_v4_engagement_w01
```

### 9.2 Evaluation

```bash
python scripts/08_evaluate_lomo.py \
    --lomo-dir runs/lomo_v4_engagement_w01
```

This automatically runs `09_session_diagnostics.py` at the end, generating all diagnostic plots and tables for both rollout and teacher-forced modes.

---

## 10. Key Source Files

| File | Purpose |
|------|---------|
| `src/licking_modeling/data/loader.py` | Data loading from pickle files |
| `src/licking_modeling/data/features.py` | Feature engineering (regimes A/B/C) |
| `src/licking_modeling/data/labels.py` | Target labels and engagement labels |
| `src/licking_modeling/models/gru_model.py` | Model architecture and loss function |
| `src/licking_modeling/models/training.py` | Training loop, optimizer, scheduling |
| `src/licking_modeling/models/generative_rollout.py` | Autoregressive rollout sampling |
| `scripts/07_train_lomo.py` | LOMO cross-validation pipeline |
| `scripts/08_evaluate_lomo.py` | Visual evaluation and RMSE computation |
| `scripts/09_session_diagnostics.py` | Session-level diagnostic analysis |
