# Licking Behavior Prediction

Sequence modeling pipeline for predicting mouse licking behavior using a GRU-based model with gated likelihood.

## Overview

This project implements a two-stage gated process model for predicting licking behavior across trials and sessions:

1. **Stage 1 (Spontaneous)**: Predict probability of spontaneous lick during quiet window
2. **Stage 2 (Response)**: If no spontaneous lick, predict response probability based on stimulus (Go/NoGo)

The model outputs three conditional probabilities per trial:
- `p_spont(t)`: P(spontaneous lick in quiet window)
- `p_go(t)`: P(response lick | no spontaneous, go stimulus)
- `p_nogo(t)`: P(response lick | no spontaneous, nogo stimulus)

## Installation

```bash
# Clone or navigate to project directory
cd C:\ai\behavior_prediction

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Project Structure

```
behavior_prediction/
├── src/licking_modeling/      # Main package
│   ├── data/                  # Data loading and preprocessing
│   │   ├── loader.py          # Load pkl files to canonical format
│   │   ├── labels.py          # Label creation and validation
│   │   ├── features.py        # Feature engineering (Regimes A/B/C)
│   │   └── splits.py          # Train/val/test splits
│   ├── models/                # Neural network models
│   │   ├── gru_model.py       # GRU model and gated loss
│   │   ├── baselines.py       # Mean curve and LR baselines
│   │   └── training.py        # Training loop
│   ├── evaluation/            # Evaluation metrics
│   │   ├── metrics.py         # NLL, Brier, calibration
│   │   └── predictability.py  # Prefix predictability analysis
│   ├── viz/                   # Visualization
│   │   ├── style.py           # Q-model style palette
│   │   └── plots.py           # Plotting functions
│   └── config.py              # Configuration management
├── scripts/                   # Executable scripts
│   ├── 01_inspect_and_build_dataset.py
│   ├── 02_dataset_qc.py
│   ├── 03_train_gru.py
│   └── 04_evaluate_and_plot.py
├── tests/                     # Pytest tests
├── q_model_data/              # Raw data (.pkl files)
├── processed_data/            # Processed datasets
└── runs/                      # Training outputs
```

## Usage

### 1. Build Dataset

Inspect raw pkl files and create canonical dataset:

```bash
python scripts/01_inspect_and_build_dataset.py --data-dir q_model_data --output-dir processed_data
```

### 2. Dataset QC

Generate quality control plots:

```bash
python scripts/02_dataset_qc.py --data-dir q_model_data
```

Outputs saved to `runs/YYYYMMDD_HHMMSS_qc/`.

### 3. Train Model

Train the GRU model with a specific feature regime:

```bash
# Regime A: Pre-session only (baseline predictability)
python scripts/03_train_gru.py --regime A --epochs 50

# Regime B: Online exogenous (add reward/water history)
python scripts/03_train_gru.py --regime B --epochs 50

# Regime C: Full autoregressive (add lick history)
python scripts/03_train_gru.py --regime C --epochs 50
```

Options:
- `--regime`: Feature regime (A, B, or C)
- `--epochs`: Maximum training epochs
- `--batch-size`: Training batch size
- `--hidden-size`: GRU hidden dimension
- `--lr`: Learning rate
- `--seed`: Random seed for reproducibility

### 4. Evaluate and Plot

Generate evaluation plots for a trained model:

```bash
python scripts/04_evaluate_and_plot.py --model-dir runs/YYYYMMDD_HHMMSS_train_regimeA
```

## Feature Regimes

### Regime A (Pre-session only)
- Trial index
- Scheduled stimulus (Go/NoGo)
- Initial weight (thirst proxy)
- Previous sessions summary

**Purpose**: Evaluate baseline predictability from pre-session information.

### Regime B (Online exogenous)
Regime A features plus:
- Cumulative water consumed
- Effective weight (initial - alpha * cumulative_water)
- Reward/timeout history

**Purpose**: Upper bound on predictability from observable external factors.

### Regime C (Full autoregressive)
Regime B features plus:
- Previous trial spontaneous lick
- Previous trial response
- Previous outcome

**Purpose**: Upper bound including behavioral history.

## Gated Loss Function

The loss correctly handles the two-stage gated process:

```
L(t) = -log P(spont=s_t | p_spont_t)
       + I[s_t=0] * -log P(response=r_t | p_go_t or p_nogo_t)
```

When `spont=1`, only the spontaneous term applies (response is undefined).
When `spont=0`, both terms apply.

## Tests

Run all tests:

```bash
pytest tests/ -v
```

Run specific test file:

```bash
pytest tests/test_gated_loss.py -v
```

## Outputs

Each training run saves to `runs/YYYYMMDD_HHMMSS_<tag>/`:
- `config.json`: Training configuration
- `history.json`: Training history (losses, learning rates)
- `training_curves.png`: Loss curves
- `best_model.pt`: Best model checkpoint
- `final_model.pt`: Final model checkpoint
- `results.json`: Test set metrics

Evaluation outputs:
- `test_metrics.json`: Aggregated test metrics
- `calibration_*.png`: Calibration plots
- `curves_*.png`: Predicted vs empirical curves
- `predictions.json`: Per-trial predictions

## Data Format

See `DATA_SCHEMA.md` for detailed documentation of the pkl file structure.

Key fields per trial:
- `context`: 0=Go, 1=NoGo, 2=Spontaneous
- `action`: 0=No lick, 1=Lick
- `reward`: Reward amount (0 or ~5)
- `duration`: Trial duration in seconds

## Citation

If you use this code, please cite the associated paper (TBD).

## License

MIT License
