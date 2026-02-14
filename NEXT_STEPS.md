# Next Steps (Updated 2026-02-03)

## Completed
- [x] Analyze FeatureRegime enum bug (Fixed)
- [x] Implement Generative Rollout (Done)
- [x] Add temporal features (`time_in_session`)
- [x] Remove leaking features (`trial_fraction`, `trial_idx_normalized`)
- [x] Implement Leave-One-Session-Out (LOSO) training pipeline
- [x] Create concatenated session visualization for LOSO results
- [x] Test LOSO on MG235 (Regime C)
- [x] Implement Leave-One-Mouse-Out (LOMO) pipeline (`scripts/07_train_lomo.py`)
- [x] Run full LOMO on all 16 mice (Regime C, 50 epochs, 8 parallel jobs)
- [x] Evaluation + plots for all mice (`scripts/08_evaluate_lomo.py`)

## Current Results (LOMO Regime C)
- Mean NLL: Spont=0.33, Go=0.59, NoGo=0.51
- 16 mice evaluated with honest out-of-sample predictions
- Results in `runs/lomo_full_regimeC/`
- Plots in `runs/lomo_full_regimeC/plots/`

## Immediate Next Steps
1. **Analyze LOMO results**: Review the 16 per-mouse plots for quality of predictions
   - Does the model capture within-session satiation curves?
   - Are sharp transitions captured?
   - How does generative rollout compare to teacher-forced predictions?
2. **Compare Regimes A vs B vs C** under LOMO to quantify predictability gains
   - Run: `python scripts/07_train_lomo.py --regime A --max-epochs 50 --n-jobs 8`
   - Run: `python scripts/07_train_lomo.py --regime B --max-epochs 50 --n-jobs 8`
3. **Consider LOSO within LOMO**: Train on 15 mice, then LOSO within the held-out mouse
   for finer-grained evaluation (if LOMO results are promising).

## Future
- Implement "Gated" model architectures (switching state dynamics)
- Add hyperparameter tuning for GRU size (currently 64)
- Transfer learning: Global pre-training + mouse-specific fine-tuning
- Cross-validation for hyperparameter selection
