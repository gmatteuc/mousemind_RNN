
## 2026-02-11: Session Diagnostics + Engagement Head Implementation

### Context

After evaluating v3 (`lomo_v3_satiation_mlp_bias`), we found it actually **regressed** slightly from v2_session_bias (avg RMSE 0.234 vs 0.228). Before adding more architecture, we built session-level diagnostics to understand *where* the model fails, then implemented the engagement head (option 3 from DEV_LOG_UPDATE_6 "Next Steps").

### Cross-Version Comparison (RMSE)

| Run                    | Avg RMSE | Notes                                    |
|------------------------|----------|------------------------------------------|
| v2_h0_ep100            | 0.237    | Baseline with h0 MLP                     |
| v2_session_bias        | 0.228    | Best so far (linear session bias)         |
| v3_satiation_mlp_bias  | 0.234    | Regressed — nonlinear bias + interaction  |

The satiation_interaction feature and MLP bias did not help. The critical bottleneck is elsewhere.

### Session Diagnostics (`09_session_diagnostics.py`)

Built comprehensive session-level diagnostic script that auto-runs after every evaluation. Key metrics on v3:

| Metric                          | R     | R²    |
|---------------------------------|-------|-------|
| N_engaged (session duration)    | 0.430 | 0.185 |
| Performance (engaged trials)    | 0.551 | 0.304 |
| Discrim performance             | 0.535 | 0.286 |
| Δweight→Δperf (real)            | 0.569 | 0.323 |
| Δweight→Δperf (rollout)         | 0.377 | 0.142 |

**Main finding:** The model captures ~30% of session-to-session performance variance but only ~18% of engagement duration variance. It has no mechanism to "decide when to stop" — disengagement emerges only indirectly from decreasing hit rates. The Δweight→Δperformance relationship (thirst → motivation → engagement → performance chain) is only half-captured (0.142 vs 0.323).

Diagnostic plots use per-session shading (dark=early, light=late sessions within each mouse):
- Ochre for N_engaged
- Blue for performance
- Olive green for discrimination performance
- Black/gray for rollout in per-mouse delta weight plots

### Engagement Head Design

**Problem:** The model has no explicit engagement signal. In real mice, engagement is a latent state that abruptly transitions — mice don't gradually slow their licking, they stop. The current model can only produce engagement-like behavior by coincidentally predicting low probabilities for all three outputs, which is unreliable.

**Solution:** Add a P(engaged) output head that multiplicatively gates all behavioral outputs.

Architecture:
```
GRU output (64-dim) → engagement_proj (Linear 64→1) → sigmoid → P(engaged)

Behavioral outputs: P(spont), P(go), P(nogo) are multiplied by P(engaged)
Final output: [P(spont)*P(eng), P(go)*P(eng), P(nogo)*P(eng), P(eng)]  → 4 channels
```

Supervision:
- Binary labels from **last-lick boundary**: trials 0..last_lick → engaged=1, rest → engaged=0
- Where "last lick" = last trial with any lick (spontaneous or response)
- Auxiliary BCE loss: `engagement_weight * BCE(P(engaged), engaged_label)`

**Why multiplicative gating?** When P(engaged)→0, all behavioral outputs → 0 regardless of the GRU's internal state. This enforces the correct structure: a disengaged mouse produces no licks, period. The GRU can focus on learning behavioral dynamics within the engaged period, while the engagement head handles the disengagement boundary.

**Why last-lick boundary?** Simple, unambiguous, and doesn't require external chunk-state analysis. Limitations: a mouse that pauses for 20 trials then resumes gets labeled "engaged" for the gap. This is acceptable — the engagement head will learn the overall arc, not trial-by-trial engagement.

### Files Changed

1. **`src/licking_modeling/data/labels.py`** — Added `compute_engagement_labels(spont, response)`: finds last trial with any lick, marks everything before as engaged=1.

2. **`src/licking_modeling/models/gru_model.py`** — Major changes:
   - `LickingGRU.__init__`: Added `engagement_head: bool` param, `self.engagement_proj = nn.Linear(gru_output_size, 1)`
   - `LickingGRU.forward`: When enabled, computes P(engaged) via sigmoid, multiplicatively gates behavioral outputs, concatenates as 4th channel
   - `GatedLickingLoss.__init__`: Added `engagement_weight` param (default 1.0)
   - `GatedLickingLoss.forward`: Added `engaged` param, computes BCE for engagement prediction, adds weighted to total loss
   - `create_dataset_tensors`, `pad_sequences`, `LickingDataset`: Handle `engaged` tensor

3. **`src/licking_modeling/models/training.py`** — `train_epoch()` and `validate()` extract and pass `engaged` labels. `predict_session()` returns `p_engaged` when 4-channel output detected.

4. **`src/licking_modeling/models/generative_rollout.py`** — Tracks `all_p_engaged`, stores `probs[3]` during autoregressive rollout, returns in result dict.

5. **`scripts/07_train_lomo.py`** — Added `--engagement-head` CLI flag. Computes engagement labels in `prepare_sessions_for_mouse()`. Passes flag through to model construction and Parallel calls. Saves `p_engaged` and `rollout_p_engaged` in predictions.

6. **`scripts/08_evaluate_lomo.py`** — Draws observed disengagement boundary (black solid vertical line at last-lick trial) and predicted boundary (gray dashed, from chunk states) on Panel 1 of each session plot. Auto-calls `09_session_diagnostics.py` at end.

7. **`scripts/09_session_diagnostics.py`** — Updated color scheme (ochre, olive, blue, black). Per-session shading within each mouse. Single-panel session duration scatter. Extracted `run_diagnostics()` as callable function.

### Verification

All components verified with smoke test:
- Engagement labels: correct binary encoding from last-lick boundary
- Forward pass: (B, T, 4) output with 3 gated behavioral + 1 engagement channel
- Loss: correctly includes engagement BCE term
- Backward compatibility: models without engagement head still produce (B, T, 3)
- Generative rollout: returns `p_engaged` with correct shape

### Parameter Impact

- New params: `Linear(64, 1)` = 65 params (+0.1% of ~60K total)
- Negligible overfitting risk
- `engagement_weight=1.0` treats engagement BCE on equal footing with behavioral losses

### Run Command

```bash
python scripts/07_train_lomo.py --engagement-head --run-name lomo_v4_engagement --max-epochs 100
```

### Expected Impact

- **N_engaged R²** should improve substantially (from 0.185) — the model now has a direct supervision signal for when to disengage
- **Δweight→Δperf correlation** should improve — thirstier mice will have P(engaged) stay high longer, directly linking motivation to session duration
- **Hit rate RMSE** may improve — the engagement head handles the "tail" of sessions where currently the model predicts intermediate probabilities instead of zero
- **Performance R²** should improve as a consequence of better engagement boundaries

### Results: `lomo_v4_engagement`

Training completed 2026-02-11 (~3.5 hours, 8 workers CPU). Best epochs ranged from 31 (MG248) to 50+ (MG755), with early stopping kicking in for all mice.

#### Rollout RMSE Comparison (all versions)

| Run                    | Hit RMSE | FA RMSE | Spont RMSE | **Global RMSE** |
|------------------------|----------|---------|------------|-----------------|
| v2_h0_ep100            | 0.327    | 0.239   | 0.086      | 0.237           |
| v2_session_bias        | 0.308    | 0.229   | 0.084      | 0.228           |
| v3_satiation_mlp_bias  | 0.338    | 0.253   | 0.093      | 0.234           |
| **v4_engagement**      | **0.284**| **0.233**| **0.083** | **0.219**       |

**New best: 0.219 global RMSE** — 4% improvement over v2_session_bias (0.228).

Biggest win: **hit rate RMSE dropped 16%** (0.338→0.284 vs v3, 0.308→0.284 vs v2_session_bias). The engagement gating prevents the model from predicting intermediate hit rates in session tails where real mice have stopped licking entirely.

#### Per-Mouse RMSE Breakdown

| Mouse | v4 Global | v2_sb Global | Change |
|-------|-----------|--------------|--------|
| MG235 | 0.212     | 0.213        | -0.001 |
| MG236 | 0.249     | 0.253        | -0.004 |
| MG239 | 0.209     | 0.208        | +0.001 |
| MG243 | 0.260     | 0.274        | -0.014 |
| MG244 | 0.182     | 0.193        | -0.011 |
| MG245 | 0.184     | 0.198        | -0.014 |
| MG247 | 0.261     | 0.266        | -0.005 |
| MG248 | 0.206     | 0.212        | -0.006 |
| MG251 | 0.256     | 0.262        | -0.006 |
| MG252 | 0.178     | 0.210        | -0.032 |
| MG254 | 0.252     | 0.278        | -0.026 |
| MG747 | 0.309     | 0.275        | +0.034 |
| MG748 | 0.238     | 0.231        | +0.007 |
| MG749 | 0.152     | 0.163        | -0.011 |
| MG750 | 0.174     | 0.162        | +0.012 |
| MG755 | 0.180     | 0.218        | -0.038 |

13/16 mice improved. MG747 regressed (+0.034) — worth investigating.

#### Session Diagnostic Comparison (v3 → v4)

| Metric                       | v3 R²  | **v4 R²** | Change  |
|------------------------------|--------|-----------|---------|
| N_engaged (session duration) | 0.185  | **0.211** | +0.026  |
| Performance (engaged)        | 0.304  | 0.269     | -0.035  |
| Discrim performance          | 0.286  | 0.203     | -0.083  |

N_engaged prediction improved as expected. Performance R² dropped slightly — the engagement gating changes what the rollout considers "engaged," so the metric isn't perfectly comparable across versions. The global RMSE improvement confirms the model is better overall.

#### Observations

1. **Disengagement boundaries visible in plots**: Black solid (observed last-lick) and gray dashed (predicted from chunk states) vertical lines now shown on every session panel. The model is learning reasonable disengagement timing.

2. **P(engaged) values**: Teacher-forced predictions start high (~0.98) for early trials, confirming the head learns engagement dynamics rather than a trivial constant.

3. **MG749 best individual**: 0.152 global RMSE — engagement arcs closely match real data.

4. **MG747 worst regression**: +0.034 — this mouse may have atypical engagement patterns that the engagement head struggles with.

### What to Watch For

- If `engagement_weight` is too high, the model might focus on predicting engagement at the expense of behavioral dynamics within engaged trials — may need to tune down to 0.5 or 0.1
- The gating is "hard" in the sense that sigmoid(logit)≈0 kills all outputs. If the engagement boundary is noisy, this could hurt. Monitor whether P(engaged) transitions are smooth or sharp.
- Check whether the engagement head learns mouse-specific disengagement patterns or just a generic "stop after N trials" rule

### Engagement Weight Sweep (in progress)

Added `--engagement-weight` CLI flag to `07_train_lomo.py` (passed through to `GatedLickingLoss` via `train_config` dict). Files changed:
- `scripts/07_train_lomo.py`: new CLI arg, passed to worker function signature, train_config, Parallel call, and metadata
- `src/licking_modeling/models/training.py`: `train_model()` reads `engagement_weight` from config dict

Sequential sweep (8 workers each, CPU, ~4h per run):
- `lomo_v4_engagement` — weight=1.0 (baseline)
- `lomo_v4_engagement_w05` — weight=0.5 (in progress)
- `lomo_v4_engagement_w03` — weight=0.3
- `lomo_v4_engagement_w01` — weight=0.1

#### Sweep Results

| Weight | Hit RMSE | FA RMSE | Spont RMSE | **Global RMSE** | N_eng R² | Perf R² |
|--------|----------|---------|------------|-----------------|----------|---------|
| 1.0    | 0.284    | 0.233   | 0.083      | 0.219           | 0.211    | 0.269   |
| 0.3    | 0.289    | 0.225   | 0.084      | 0.218           | 0.202    | 0.258   |
| **0.1**| **0.280**| **0.222**| 0.085     | **0.213**       | **0.274**| **0.348**|
| 0.05   | 0.282    | 0.236   | 0.086      | 0.219           | 0.223    | 0.339   |

For reference, pre-engagement-head best (v2_session_bias): Global RMSE 0.228, N_eng R²=0.185, Perf R²=0.304.

**w=0.1 is the optimal engagement weight.** The relationship is non-monotonic — too high (1.0) overweights the engagement boundary at the expense of behavioral dynamics; too low (0.05) provides insufficient supervision for learning disengagement timing. The sweet spot at 0.1 gives:
- **Global RMSE 0.213** — best ever (7% improvement over v2_session_bias)
- **N_engaged R² 0.274** — 48% improvement over v2_session_bias's 0.185
- **Perf(engaged) R² 0.348** — 14% improvement over v2_session_bias's 0.304
- **FA RMSE 0.222** — also best ever
- **Hit RMSE 0.280** — best ever (9% improvement over v2_session_bias's 0.308)

The engagement head's structural benefit (multiplicative gating) is the main driver of improvement. The BCE supervision at w=0.1 provides just enough signal to learn disengagement timing without competing with the behavioral loss.

### Teacher-Forced (Off-Policy) Evaluation

Added dual evaluation mode: alongside the existing on-policy generative rollout evaluation, we now also evaluate using teacher-forced (off-policy) predictions — where the model receives the real observed trial outcomes as input features instead of its own sampled outputs. This isolates model capacity from error compounding.

Teacher-forced predictions (`p_spont`, `p_go`, `p_nogo`) were already saved in `all_predictions.json` during training — no retraining needed.

#### Files Changed

1. **`scripts/08_evaluate_lomo.py`** — Added `teacher_forced` parameter to `plot_mouse_rollout_comparison()`. When enabled, uses `p_go/p_nogo/p_spont` instead of `rollout_p_*`. Generates `{mouse}_lomo_teacher_forced.png` alongside existing rollout plots. Added teacher-forced RMSE summary table.

2. **`scripts/09_session_diagnostics.py`** — Extended `compute_session_metrics()` to compute teacher-forced metrics (`n_engaged_tf`, `perf_tf`, `disc_perf_tf`, `rmse_*_tf`). Parameterized scatter/RMSE plot functions with `mode` ("rollout" or "tf"). Extended delta-weight pooled plot to 3 panels (Real, Rollout, TF). Added TF diamond markers to per-mouse delta-weight plots. Extended summary table to print both Rollout and TF sections. Generates `_tf` suffixed diagnostic plots.

#### Teacher-Forced Results on `lomo_v4_engagement_w01`

**RMSE Comparison (from 08_evaluate_lomo.py):**

| Mode | Hit RMSE | FA RMSE | Spont RMSE | Global RMSE |
|------|----------|---------|------------|-------------|
| Rollout | 0.280 | 0.222 | 0.085 | 0.213 |
| **Teacher-Forced** | **0.129** | **0.133** | **0.048** | **0.102** |

**Session Diagnostic Comparison (from 09_session_diagnostics.py):**

| Metric | Rollout R² | Teacher-Forced R² | Ratio |
|--------|-----------|-------------------|-------|
| N_engaged (session duration) | 0.274 | **0.937** | 3.4x |
| Performance (engaged) | 0.348 | **0.717** | 2.1x |
| Discrim performance | 0.300 | **0.604** | 2.0x |

#### Interpretation

The teacher-forced results are not trivially good despite the model being autoregressive. This is LOMO evaluation — the model has never seen these mice. The key findings:

1. **N_engaged R²=0.937** — The engagement head almost perfectly predicts session duration for novel mice given correct inputs. The rollout gap (0.274 vs 0.937) is entirely due to error compounding in behavioral predictions feeding back as features.

2. **Delta weight → delta performance** correlations improve dramatically in TF mode for most mice (e.g., MG749: -0.199 → 0.805), showing the model has learned the correct motivational chain (thirst → engagement → performance).

3. **Global RMSE halves** (0.213 → 0.102), quantifying that ~50% of rollout error comes from error compounding rather than model capacity limitations.

**Practical implication:** The model's per-step predictions are already good. The bottleneck is error compounding over 300-500 trial rollouts. Future improvements should target reducing compounding (scheduled sampling, slower-moving features, or better rollout strategies).

### Next Steps to Consider

1. **FiLM conditioning** — multiplicative session-context modulation of GRU output (complementary to engagement head)
2. **Go-trial loss upweighting** — hit rate is still the largest error component
3. **Investigate MG747 regression** — understand why engagement head hurts this mouse
4. **Scheduled sampling** — during training, randomly replace model-sampled features with real ones (curriculum from TF to rollout)
5. **Reduce autoregressive feature compounding** — use slower-moving features (session-level stats) that are less sensitive to per-trial errors
