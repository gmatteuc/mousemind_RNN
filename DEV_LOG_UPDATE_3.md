
## 2026-02-03: GPU Acceleration Enabled

### Status Update
- **GPU Fix**: Successfully verified NVIDIA driver installation (`v582.28`) and PyTorch CUDA availability (`GTX 960M`).
- **Training Relaunch**: Restarted the full LOSO training run using CUDA.
    - **Command**: `python scripts/05_train_loso.py --regime C --device cuda --max-epochs 50 --train-mode global --n-jobs 1`
    - **Note**: Using `--n-jobs 1` (sequential) to avoid VRAM saturation on the GTX 960M. While sequential, the GPU acceleration for matrix operations should provide a net speedup compared to CPU, or at least free up system resources.

### Next Steps
1. Wait for training to complete (all 16 mice).
2. Run `scripts/06_evaluate_loso.py` to generate plots.
3. Compare performance vs CPU run (if needed).
