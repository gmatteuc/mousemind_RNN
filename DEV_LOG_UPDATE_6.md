
## 2026-02-09: Satiation Interaction Feature + Nonlinear Session Bias

### Context

After the `lomo_v2_session_bias` run (DEV_LOG_UPDATE_5, Option A: additive logit bias), we evaluated rollout plots for MG235 (RMSE 0.242) and MG244 (RMSE 0.205). The session bias **did help** — initial per-session levels look more reasonable. But the model still doesn't capture **session duration / engagement arc shape** well: it sometimes predicts the hit rate dropping off too early or too late, and the within-session dynamics don't properly reflect thirst-dependent satiation.

### Diagnosis

The session bias adds a **constant offset** to logits across all trials within a session. This shifts the baseline but cannot modulate *dynamics*. The rise/plateau/decline shape is still controlled entirely by the GRU, which must learn the **thirst x satiation interaction** from two separate features:

- `thirst_fraction` — constant within session, gets gated out by GRU
- `cumulative_rewards` — varies trial-to-trial

The critical insight: after z-score normalization, a **linear combination** of these two features is something the model can already form (its linear layers do this). The only genuinely new information is the **product** `thirst_fraction * cumulative_rewards`, which is nonlinear and cannot be recovered from the individual z-scored features.

Additionally, the session bias was a `nn.Linear(12, 3)` with 36 params — purely linear mapping from session features to logit offsets. It cannot capture nonlinear session-context relationships (e.g., "very thirsty AND early in training" has a qualitatively different effect than either alone).

### Changes Implemented

#### 1. Satiation Interaction Feature (0 new params, 1 new feature: 22 → 23)

Added `satiation_interaction = thirst_fraction * cumulative_rewards` as a trial-level feature in `features.py`.

**Why the product and not `thirst - alpha * rewards`?** A linear combination is redundant with what the model's linear layers can compute from the two z-scored features. The product is the minimal feature that adds genuinely new information — it gives a trial-varying signal that is *modulated* by session thirst, which the GRU can't easily learn because the constant `thirst_fraction` gets gated out.

**Physical interpretation:** This feature is zero at session start, grows with each reward, and grows **faster** for thirstier mice (who also tend to have higher hit rates). The model can learn that high values → satiated → disengage. Critically, the threshold for disengagement is naturally higher for thirstier mice because the feature accumulates faster.

Files changed:
- `features.py`: Added to Regime B/C feature block (line ~240), docstring updated to 23 features
- `features.py`: Added to `add_zero_padding()` for consistency
- `generative_rollout.py`: Updated at each timestep during autoregressive rollout

#### 2. Nonlinear Session Bias MLP (36 → ~260 params)

Replaced `nn.Linear(h0_input_size, 3, bias=False)` with:
```python
nn.Sequential(
    nn.Linear(h0_input_size, 16),  # 12 → 16 = 208 params
    nn.ReLU(),
    nn.Linear(16, 3),              # 16 → 3 = 51 params
)
```

This lets session context capture nonlinear relationships between features. The ReLU hidden layer means the MLP can learn interaction effects (e.g., thirst × session_idx) and threshold effects (e.g., "if thirst > X, shift logits more aggressively").

File changed: `gru_model.py`, `__init__` method

### What Did NOT Change

- **h0 MLP**: Still 12 → 32 → 128, sets initial GRU hidden state
- **GRU architecture**: Still 2-layer, 64 hidden, dropout 0.1
- **Output head**: Still Linear(64→64)→ReLU→Dropout→Linear(64→3)→sigmoid
- **Loss function**: Still gated binary cross-entropy
- **Training config**: Same (AdamW, lr=1e-3, max 100 epochs, early stopping patience 10)
- **SESSION_LEVEL_FEATURES list**: Unchanged (12 features). The new `satiation_interaction` is trial-level (it varies within session)
- **h0_input_size**: Still 12 (only session-level features feed the h0 MLP and session bias)

### Expected Impact

- **Satiation interaction** directly gives the GRU the cross-product it's struggling to learn. Should improve the *shape* and *timing* of within-session engagement arcs, especially for mice with different thirst levels.
- **Nonlinear session bias** should improve per-session baseline accuracy, capturing interaction effects that the linear bias missed.
- Combined parameter increase: ~220 params (+0.4% of ~60K total). Negligible overfitting risk.

### Run Plan

Train as `lomo_v3_satiation_mlp_bias`:
```bash
python scripts/07_train_lomo.py --regime C --device cpu --n-jobs 6 --max-epochs 100 --output-dir runs/lomo_v3_satiation_mlp_bias
```

Then evaluate with existing plotting/evaluation scripts.

### Next Steps if This Doesn't Help Enough

1. **FiLM conditioning** (~4.6K params) — multiplicative + additive modulation of GRU output at every trial, conditioned on session features
2. **Go-trial loss upweighting** — hit rate RMSE is ~2x worse than FA or spont; rebalancing loss could help
3. **Explicit engagement head** — separate output predicting P(engaged), gating the other three outputs
