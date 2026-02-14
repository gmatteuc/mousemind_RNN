
## 2026-02-02: LOSO Training Launch

### Status Update
- **Feature Engineering**: Removed `trial_fraction` and `trial_idx_normalized` to fix data leakage. Added `time_in_session`.
- **Pipeline**: Implemented `scripts/05_train_loso.py` for Leave-One-Session-Out cross-validation.
- **Run Launch**: Successfully launched the full population training run on CPU.
    - **Script**: `scripts/05_train_loso.py`
    - **Args**: `--regime C --device cpu --max-epochs 50 --train-mode global`
    - **Output**: `runs/loso_[timestamp]_global_regimeC/`
    - **Notes**: CPU training is slow but reliable given the driver mismatch. "Global" mode was selected to learn a robust population prior while using session history (hidden state) to adapt to individual mice.

### Next Steps
1. Monitor training progress.
2. Once complete, run `scripts/06_evaluate_loso.py` to generate the concatenated plots.
3. Analyze if the "sharp transitions" in behavior are better captured by the new features and valid evaluation scheme.
