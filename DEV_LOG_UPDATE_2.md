
## 2026-02-03: Performance Optimization & Troubleshooting

### GPU Driver Issue
User installed driver `582.28` (Notebook), but the system/PyTorch still detects version `10020` (CUDA 10.2 era). This indicates a restart is required or the installation did not replace the active kernel modules.

### Parallel CPU Training (Speedup Fix)
To address the critical "too slow" issue immediately without waiting for system debugging:
- **Refactored** `scripts/05_train_loso.py` to support parallel execution using `joblib`.
- **Logic**: The LOSO loop for a single mouse (training N separate models) is now parallelized.
- **Worker**: Extracted `train_single_session_loso` function.
- **Speedup**: Utilizing 8 CPU cores (`--n-jobs -1`). Theoretical speedup ~6-8x.
- **Status**: Run launched.
