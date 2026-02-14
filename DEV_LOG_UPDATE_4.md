
## 2026-02-03: Leave-One-Mouse-Out (LOMO) Implementation

### Problem
The LOSO (Leave-One-Session-Out) pipeline required ~175 separate training runs (one per held-out session across all 16 mice). Even with 8 parallel CPU workers or the GTX 960M GPU, this was impractically slow (estimated 10-16 hours).

### Solution: LOMO Cross-Validation
Switched from LOSO to LOMO (Leave-One-Mouse-Out):
- **Only 16 training runs** instead of ~175
- Each model trains on all sessions from 15 mice, predicts all sessions of the held-out 16th mouse
- Still provides honest out-of-sample predictions for every session of every mouse
- Parallelized across 8 CPU cores (2 batches of 8)

### New Scripts
1. **`scripts/07_train_lomo.py`**: LOMO training with joblib parallelization
   - Supports `--n-jobs` for parallel execution
   - `--n-rollouts` for generative rollout (0 to skip for speed)
   - Skip-existing logic for resumability
   - Output format compatible with LOSO evaluation scripts

2. **`scripts/08_evaluate_lomo.py`**: Evaluation and visualization
   - Per-mouse concatenated session plots (empirical + model + rollout)
   - NLL and Brier score metrics per mouse and overall
   - Works with both LOMO and LOSO output formats

### Bug Fix
- Fixed `06_evaluate_loso.py` default `--data-dir` from `q_model_data/mat_files` to `q_model_data`.

### Results (Regime C, 50 epochs, 16 mice)
Total training time: ~153 minutes (8 parallel CPU jobs)

| Mouse | Val Loss | Best Epoch | Spont NLL | Go NLL | NoGo NLL |
|-------|----------|------------|-----------|--------|----------|
| MG235 | 0.8282   | 14         | 0.2774    | 0.5603 | 0.4519   |
| MG236 | 0.8347   | 29         | 0.3502    | 0.5640 | 0.6035   |
| MG239 | 0.7809   | 45         | 0.3766    | 0.5066 | 0.5212   |
| MG243 | 0.8364   | 35         | 0.3332    | 0.5204 | 0.6099   |
| MG244 | 0.8320   | 49         | 0.3323    | 0.4826 | 0.4938   |
| MG245 | 0.7889   | 49         | 0.3070    | 0.6499 | 0.4761   |
| MG247 | 0.8116   | 45         | 0.4401    | 0.5643 | 0.5547   |
| MG248 | 0.8235   | 49         | 0.2832    | 0.6146 | 0.4970   |
| MG251 | 0.8199   | 42         | 0.3167    | 0.7734 | 0.5227   |
| MG252 | 0.8273   | 7          | 0.2552    | 0.6453 | 0.4096   |
| MG254 | 0.8718   | 16         | 0.2522    | 0.5506 | 0.4482   |
| MG747 | 0.8330   | 42         | 0.3494    | 0.5282 | 0.4952   |
| MG748 | 0.8999   | 11         | 0.3014    | 0.4812 | 0.4245   |
| MG749 | 0.8863   | 13         | 0.3083    | 0.6156 | 0.5348   |
| MG750 | 0.8568   | 10         | 0.3725    | 0.7327 | 0.5263   |
| MG755 | 0.8255   | 48         | 0.4259    | 0.6834 | 0.5267   |
| **MEAN** | **0.8348** | - | **0.3301** | **0.5921** | **0.5060** |

### Observations
- **Spont prediction** is the strongest (NLL ~0.33), likely because spontaneous licking patterns are relatively consistent.
- **Go prediction** is hardest (NLL ~0.59), suggesting hit rates have more mouse-specific variability.
- **NoGo prediction** is intermediate (NLL ~0.51).
- Early stopping kicked in between epochs 7-49 depending on the fold, indicating varying model complexity needs.
- The model captures the characteristic within-session satiation curves (ramping up then declining) visible in the concatenated plots.

### Design Decision: LOMO vs LOSO
- **LOMO** (16 runs): Tests generalization **across mice**. The held-out mouse's data never appears in training.
- **LOSO** (175 runs): Tests generalization **across sessions within mouse**. The held-out session's mouse still contributes other sessions to training.
- LOMO is more conservative (harder test) but much faster. For a first-pass evaluation, LOMO is sufficient.
- If needed later, LOSO can be run within a single mouse (train on 15 mice + N-1 sessions of target mouse, predict the last session).
