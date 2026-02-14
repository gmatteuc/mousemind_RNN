
## 2026-02-04: Feature Normalization, Bug Fixes, and Architecture Redesign

### Context

After the initial LOMO run (DEV_LOG_UPDATE_4), we evaluated the generative rollout plots and found the GRU model was producing **cookie-cutter sessions** — nearly identical rollout shapes regardless of initial weight, session number, or mouse identity. The model had collapsed to a population-average within-session arc, ignoring all session-level context.

Comparison with the MouseMind Q-model (which achieves <0.1 RMSE and captures weight-dependent session variation) made the limitations clear.

### Diagnosis: Three Bugs in Feature Pipeline

**Bug 1: No feature normalization.** Features spanned 4 orders of magnitude:
- `time_in_session`: 0–14,673
- `cumulative_water`: 0–1,035
- `trial_idx`: 0–1,013
- `initial_weight`: 18.2–25.5 (only 7.3g range)
- `reward_rate`, `prev_spont`, etc.: 0–1

The GRU's gradients were dominated by large-scale features. `initial_weight`'s 7.3g range was ~2000x smaller than `time_in_session`, making it invisible to the optimizer.

**Bug 2: Catastrophic sentinel values.** `prev_outcome = -999` on each session's first trial (no previous trial). This massive outlier distorted training. Similarly `prev_spont = -1` and `prev_response = -1`.

**Bug 3: `effective_weight` was redundant and numerically broken.** Defined as `initial_weight - alpha * cumulative_water`, it went from ~20 to ~-1000 within a session. Numerically redundant with `initial_weight` + `cumulative_water`.

### Fix Applied (Feb 3)

1. **Z-score normalization**: Added `compute_feature_stats()` and `normalize_features()` to `features.py`. Stats computed per-fold from training sessions (after padding). Training creates normalized copies (originals preserved for rollout). `feature_stats` saved to disk alongside model checkpoints.

2. **Sentinel values fixed**: All first-trial defaults changed to 0 (`prev_spont=0`, `prev_response=0`, `prev_outcome=0`).

3. **`effective_weight` removed** from feature set. Kept `cumulative_water` (later also removed, see below).

4. **Generative rollout updated**: Works in raw feature space for accumulating values, normalizes only at model-call boundary. `feature_stats` parameter threaded through.

### Normalized Run Results (Feb 3-4)

The first run crashed midway (8 of 16 mice trained, no predictions saved). Added resume logic to `07_train_lomo.py`:
- Checks for `all_predictions.json` (full completion) → skip
- Checks for `best_model.pt` without predictions → load model, recompute feature stats, skip to rollout
- Error handling around checkpoint loading (corrupted files from crash)
- The corrupted checkpoint files couldn't be loaded (incomplete tar archives), so full retraining was needed.

Retraining completed in ~162 minutes (4 parallel jobs). Training now takes much longer because the model actually learns with normalized features (all folds train for full 50 epochs, best epochs at 47-49, vs early stopping at epoch 7-15 before).

**RMSE Results — Normalized vs Unnormalized:**

| Metric      | Before (no norm) | After (z-score) | Change |
|-------------|------------------|-----------------|--------|
| Hit RMSE    | 0.267            | 0.290           | +0.023 |
| FA RMSE     | 0.216            | 0.262           | +0.046 |
| Spont RMSE  | 0.081            | 0.091           | +0.010 |
| Global RMSE | 0.205            | 0.233           | +0.028 |

RMSE slightly worse, but the model now shows *some* session-to-session variation (no longer pure cookie-cutter). The normalization fixed the feature scaling but confirmed the **architectural limitation**: the GRU with LOMO has no mechanism to translate session-level context into session-level behavior.

### Root Cause Analysis: Why the GRU Ignores Session Context

After the normalized run, we analyzed why the model still fails to capture the weight-performance dependency (e.g., MG254: weight drops from 21.5g to 20.0g, real data shows dramatic performance decline, rollout is oblivious).

**Problem 1: Absolute weight is meaningless across mice.**
MG748 at 19.5g is *full* (top of its weight range). MG244 at 19.5g is *thirsty* (bottom of its range). Z-scoring doesn't help — same z-score, opposite motivational states. The model can't learn "low weight → low performance" because the mapping is mouse-relative.

**Problem 2: Constant features get gated out by the GRU.**
`initial_weight` is identical on all 600+ trials in a session. GRU gates (update gate z_t, reset gate r_t) learn to respond to *changes* in input. A feature that never changes provides zero trial-to-trial gradient signal — the gates learn to ignore it.

**Problem 3: h₀ = 0 always.**
Every session starts from the same zero hidden state. The model must "read" static features on trial 0 and reconfigure its dynamics. But the GRU gate weights are shared across all 800 timesteps — they must simultaneously handle "set initial conditions from weight" (trial 0) and "process within-session dynamics" (trials 1-800). These are fundamentally different jobs, and the gates compromise.

**Why the Q-model works:** It has explicit mechanisms — `motivation = f(initial_weight - alpha * cumulative_water)` — that directly translate session conditions into behavioral dynamics. The GRU has to discover this from data and can't.

### Planned Architecture Changes

We designed a set of changes to address these limitations:

#### 1. Feature Redesign (22 features)

**New features added:**
- `thirst_fraction` = (estimated_stable_weight - initial_weight) / estimated_stable_weight, where estimated_stable = median(mouse_weights) + 1.0. Replaces absolute `initial_weight`. Makes thirst comparable across mice (0.10 = thirsty regardless of absolute weight).
- `prev_stimulus` — scheduled stimulus of previous trial (go=0, nogo=1). Needed because `prev_response=1` is ambiguous without knowing if previous trial was go (→ hit) or nogo (→ FA).
- `trials_since_last_reward` — counts up from 0, resets on each hit. Captures local frustration/engagement signal that `reward_rate` (cumulative average) misses.
- `prev_session_hit_rate`, `prev_session_fa_rate`, `prev_session_spont_rate` — last session's rates (vs running mean across all sessions). Captures recent behavioral state.
- `prev_session_performance` = (hit_rate + (1-fa_rate)) / 2 from last session.
- `prev_session_n_engaged` — engaged trial count from last session (trials up to last lick). Measures last session's motivation/duration.
- `prev_all_mean_performance` — running mean of performance across all previous sessions.
- `prev_all_mean_n_engaged` — running mean of engaged trial counts.

**Features removed:**
- `initial_weight` → replaced by `thirst_fraction`
- `num_prev_sessions` → redundant with `session_idx`
- `cumulative_water` → equals `cumulative_rewards * reward_size` (perfectly collinear)
- `cumulative_timeouts` → derivable from `timeout_rate * trial_idx`
- `prev_outcome` → decomposed into `prev_stimulus` + existing `prev_spont`/`prev_response` (three binary features are cleaner than one non-ordinal integer where miss=0 and CR=0 are conflated)

**Final feature set (22 features):**

```
TRIAL-LEVEL (10, change within session):
 1. trial_idx                     — position in session
 2. scheduled_stimulus            — current trial: go=0, nogo=1
 3. cumulative_rewards            — satiation signal (rewards 0..t-1)
 4. time_in_session               — elapsed seconds (0..t-1)
 5. reward_rate                   — hit fraction (0..t-1)
 6. timeout_rate                  — timeout fraction (0..t-1)
 7. prev_spont                    — binary: prev trial spontaneous?
 8. prev_response                 — binary: prev trial lick?
 9. prev_stimulus                 — prev trial go=0/nogo=1
10. trials_since_last_reward      — trials since last hit (resets on reward)

SESSION-LEVEL (12, constant within session, all → h₀ MLP):
11. thirst_fraction               — (stable_weight - initial_weight) / stable_weight
12. session_idx                   — session number (learning stage)
13. prev_session_hit_rate         — last session's hit rate
14. prev_session_fa_rate          — last session's FA rate
15. prev_session_spont_rate       — last session's spont rate
16. prev_session_performance      — last session's (hit+(1-fa))/2
17. prev_session_n_engaged        — last session's engaged trial count
18. prev_all_mean_hit_rate        — running mean hit rate
19. prev_all_mean_fa_rate         — running mean FA rate
20. prev_all_mean_spont_rate      — running mean spont rate
21. prev_all_mean_performance     — running mean performance
22. prev_all_mean_n_engaged       — running mean engaged trials
```

All features are z-score normalized. No information leakage — all trial-level features use data from trials 0..t-1 only (verified: the update-after-append pattern in create_trial_features is correct).

#### 2. h₀ Conditioning MLP

Instead of `h₀ = zeros`, add a small MLP that maps the 12 session-level features → initial GRU hidden state:

```
h₀ MLP: 12 → 32 (ReLU) → 128 → reshape (2, 1, 64)
```

This serves dual purpose:
- **Session conditioning**: thirst_fraction + session_idx set the motivational/learning context
- **Mouse personality encoding**: accumulated stats (prev_all_mean_*) encode the mouse's behavioral profile

For a new mouse (session 0): inputs are defaults (thirst_fraction from weight, session_idx=0, prev_* = defaults). The MLP learns a "naive mouse" starting state. By session 5+, the accumulated stats reliably encode mouse identity.

This replaces the need for a separate mouse meta-embedding — the h₀ MLP IS the meta-embedding function, mapping observable behavioral history to a latent personality vector (the initial hidden state).

#### 3. Complete Model Architecture

```
SESSION START
│
├─ Compute thirst_fraction per mouse:
│    stable_weight = median(mouse_weights) + 1.0
│    thirst_fraction = (stable_weight - initial_weight) / stable_weight
│
├─ Build 22-feature vector per trial
│    (all features use data from trials 0..t-1 only)
│
├─ Z-score normalize all 22 features (stats from training set)
│
├─ Extract h₀ inputs from normalized trial 0:
│    features [11-22] = 12 session-level values
│
├─ h₀ MLP: 12 → 32 (ReLU) → 128
│    reshape to (2, 1, 64) → initial hidden state
│
├─ GRU: input (1, T, 22), hidden h₀
│    → output (1, T, 64)
│
├─ Output head: Linear(64 → 3) + sigmoid
│    → p_spont, p_go, p_nogo per trial
│
└─ Loss: gated binary cross-entropy (unchanged)
```

During generative rollout: same architecture, h₀ computed from session features, GRU runs autoregressively from h₀, sampling outcomes and updating trial-level features at each step.

### Design Decisions and Reasoning

**Why not a Transformer?** Considered but rejected for now:
- Sequence length (600-800 trials) makes O(n²) attention expensive
- Small dataset (~170 sessions) favors GRU's stronger inductive bias
- Rollout is inherently sequential — can't use transformer's parallel advantage
- The problem is session-level conditioning, not within-session long-range dependencies

**Why not separate mouse embeddings?** Redundant with h₀ conditioning:
- The h₀ MLP maps observable stats → initial state, which IS the mouse personality encoding
- Separate embeddings would need meta-learning or adaptation for LOMO (held-out mouse has no trained embedding)
- The h₀ MLP handles the new-mouse case naturally (session 0 defaults → "naive mouse" h₀)

**Why keep session-level features in per-trial input?** Belt and suspenders:
- h₀ provides primary session conditioning
- Per-trial constants provide persistent "reminder" as h₀ information decays over 800 timesteps
- Even if GRU gates partially ignore the constants, h₀ already encoded the information

**n_engaged_trials definition:** Trials up to last lick (response or spontaneous). Simple first approximation. Could later refine to smoothed-rate threshold (<0.2) as used in visualization code. Exact definition matters less than having the signal.

### Implementation Plan

Files to modify:
1. `src/licking_modeling/data/features.py` — new feature set, thirst_fraction, session history features, compute_engaged_trials, prev_stimulus, trials_since_last_reward
2. `src/licking_modeling/models/gru_model.py` — add h₀ conditioning MLP to LickingGRU
3. `src/licking_modeling/models/training.py` — extract h₀ features, pass to model
4. `src/licking_modeling/models/generative_rollout.py` — compute h₀, update prev_stimulus and trials_since_last_reward during rollout
5. `scripts/07_train_lomo.py` — pass stable_weight estimates, updated feature regime

Then retrain all 16 LOMO folds and evaluate.

### Implementation Results (Feb 4-5)

All planned changes were implemented:
- `features.py`: 22-feature set with thirst_fraction, session history, prev_stimulus, trials_since_last_reward
- `gru_model.py`: h₀ conditioning MLP (12 → 32 → 128), h0_features threaded through dataset/collation
- `training.py`: h₀ features extracted, normalized, and passed to model in train/val/predict
- `generative_rollout.py`: h₀ computed via MLP, old features removed (prev_outcome, cumulative_water), new features updated during rollout
- `07_train_lomo.py`: stable_weight computed per mouse, prev_session_summary + prev_all_summary passed correctly, h0_input_size=12

**Bug found during implementation**: `prepare_sessions_for_mouse()` had broken argument passing — `alpha` was being passed as `stable_weight`, and only the aggregate summary was passed (no individual prev_session_summary). Fixed.

**Training issues**: joblib parallel workers hang during generative rollout on Windows (likely torch + fork deadlock). Workaround: use n_jobs=1 for rollout-heavy phases, or split into parallel training + sequential rollout.

LOMO training completed (50 epochs, 16 mice). Cleanly-trained mice show best epochs at 38-48, confirming model is learning. 8 of 16 mice were trained in an interrupted run and resumed from checkpoint.

**RMSE Results — v2 (h₀ MLP + 22 features) vs previous:**

| Metric      | v1 (no norm) | v1.5 (z-score) | v2 (h₀ MLP) | v2 vs v1 | v2 vs v1.5 |
|-------------|-------------|----------------|-------------|----------|------------|
| Hit RMSE    | 0.267       | 0.290          | 0.344       | +0.077   | +0.054     |
| FA RMSE     | 0.216       | 0.262          | 0.255       | +0.039   | -0.007     |
| Spont RMSE  | 0.081       | 0.091          | 0.094       | +0.013   | +0.003     |
| Global RMSE | 0.205       | 0.233          | 0.255       | +0.050   | +0.022     |

**Qualitative assessment**: Rollouts are no longer pure cookie-cutter — sessions show visible variation. But the variation does NOT track weight changes. The h₀ MLP adds some session differentiation but the GRU dynamics wash out the h₀ signal over 600+ trials. Hit rate is systematically undershooting real data.

**Training analysis (7 cleanly-trained mice)**:
- Best epochs: 38-48 out of 50 max → **underfitting** (training cut short)
- Train-val gap: 0.03-0.06 → mild overfitting for some mice, but small
- Primary bottleneck is underfitting, not overfitting
- Next step: increase max_epochs to 100

### Why h₀ Alone Is Insufficient

The h₀ MLP successfully conditions the initial hidden state, but over 600+ GRU timesteps the gates converge to learned population-average dynamics. The session-level features in the per-trial input (belt-and-suspenders) are constant across trials, so GRU gates learn to ignore them (zero trial-to-trial gradient signal). This confirms the diagnosis from the root cause analysis.

### Proposed Next Step: FiLM Conditioning

**FiLM (Feature-wise Linear Modulation)** would add persistent session-level influence at every timestep, not just at h₀:

```
# Small MLP runs ONCE per session:
gamma, beta = FiLM_MLP(session_features)   # both shape (hidden_size,)

# At EVERY timestep t:
modulated_t = gamma * gru_output_t + beta
# This feeds into the output head → p_spont, p_go, p_nogo
```

Key properties:
- **Persistent**: Acts at every trial, cannot be washed out by GRU gates
- **Lightweight**: ~4.6K additional parameters (12 → 32 → 128), ~8% increase over current 60K
- **Complementary to h₀**: h₀ sets initial dynamics, FiLM modulates output throughout
- **Proven**: FiLM is well-established in vision/audio for conditioning neural networks on metadata

Alternative designs considered:
- FiLM on 3 output logits (more interpretable, less expressive)
- Multiplicative motivation gate: `sigmoid(MLP(thirst)) * p_hit` (closest to Q-model's explicit mechanism)
- Hypernetwork-lite: session features generate output head weights (most powerful, heaviest)

**Implementation plan**: Add FiLM on 64-dim GRU output (best power/simplicity balance). Keep h₀ MLP. First test max_epochs=100 without FiLM to isolate underfitting effect, then add FiLM.

### 100-Epoch Training Results (Feb 5)

Ran full LOMO with max_epochs=100 (vs 50 before). Training took ~7.8 hours with 6 parallel workers.

**Training convergence improved:**
- Best epochs now range 25-89 (vs 38-48 with 50 epochs)
- Most mice early-stopped between 50-80 epochs
- Only MG236 hit the 100 epoch limit (best at epoch 89)

**RMSE Results — 100 epochs vs 50 epochs:**

| Metric      | v2 (50 ep) | v2 (100 ep) | Change |
|-------------|-----------|-------------|--------|
| Hit RMSE    | 0.344     | 0.319       | -0.025 |
| FA RMSE     | 0.255     | 0.239       | -0.016 |
| Spont RMSE  | 0.094     | 0.084       | -0.010 |
| Global RMSE | 0.255     | 0.237       | -0.018 |

**Qualitative assessment**: Marginal improvement in RMSE but rollouts still don't track weight/thirst variations. Sessions with low weight (high thirst) should show better performance, but model produces near-identical rollouts regardless of weight. The h₀ signal is confirmed to wash out over 600+ trials.

### Alternative Approaches Under Consideration

#### 1. FiLM Conditioning (architectural)
As described above — persistent session modulation at every timestep. Addresses the "washout" problem directly.

#### 2. Synthetic Data Augmentation (data-driven)
Use the Q-model to generate synthetic training sessions:
- Q-model explicitly encodes weight → motivation → behavior
- Generate 500-1000 synthetic sessions with controlled weight variations
- GRU learns to mimic Q-model's session-level sensitivity
- Essentially "knowledge distillation" from Q-model to GRU

**Pros:**
- Addresses small dataset problem (only 175 real sessions)
- Q-model already knows the mapping we want the GRU to learn
- No architectural changes needed

**Cons:**
- GRU limited by Q-model's accuracy on synthetic data
- Risk of overfitting to Q-model quirks vs real biology
- Need careful mix ratio (synthetic vs real)

**Hybrid approach**: Pre-train on synthetic, fine-tune on real, and/or add FiLM.

#### 3. Simpler/Cheaper Ideas to Try First

##### Option A: Additive Logit Bias (IMPLEMENTED Feb 6)

Direct path from session features to output logits, bypassing GRU entirely:

```python
# In __init__:
self.session_bias = nn.Linear(h0_input_size, 3, bias=False)  # 12 → 3 = 36 params

# In forward, after output_proj but before sigmoid:
if h0_features is not None:
    bias = self.session_bias(h0_features)  # (batch, 3)
    logits = logits + bias.unsqueeze(1)    # broadcast across seq_len
```

**Rationale**: If the GRU gates learn to ignore constant session features, this gives session context a direct, non-ignorable influence on every output. Only 36 parameters. If this helps, proves the problem is gradient flow, not capacity.

**Changes made**:
- `gru_model.py`: Added `self.session_bias` layer in `__init__`, applied in `forward()`
- `generative_rollout.py`: Pass `h0_features=h0_tensor` to model forward call during rollout

##### Option B: Concat Session Features to Output Head

Concatenate session features to GRU output before final projection:

```python
# session_expanded: (batch, 1, 12) → expand to (batch, T, 12)
combined = torch.cat([gru_out, session_expanded], dim=-1)  # (batch, T, 64+12)
# Modify output_proj to take 76 inputs instead of 64
```

~800 more parameters. More expressive than Option A but still lightweight.
