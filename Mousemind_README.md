# Mouse Mind (Q-Model)

Python implementation of the MOUSEMIND model (Q-Learning variant).

**Created by:** Giulio Matteucci and Sami El-Boustani.  
*With contributions from Lucile Favero and Ludovico Grabau on previous versions.*

---

## Overview

**MOUSEMIND** (MOdeling Utility- Sensory- Effort- Motivation-based INtelligence and Decision-making) is a computational framework designed to simulate and analyze mouse behavior in perceptual decision-making tasks (specifically Go/NoGo paradigms).

This repository hosts the **Q-Model** version of the framework, which integrates **Average Reward Reinforcement Learning** with dynamic physiological states (**Thirst**) to capture the complex interplay between motivation, learning, satiety, and sensorimotor processing.

The model simulates mice as agents that:
1.  **Learn** task contingencies (Q-values) via reinforcement.
2.  **Modulate** decision-making based on internal thirst levels (Allostatic regulation).
3.  **Experience** physiological constraints like satiety, water absorption delays, and effort costs.
4.  **Perceive** stimuli through a thirst-dependent confusion mechanism (modeling the Yerkes-Dodson effect).

## Key Features

*   **Physiological RL Agent**: Combines standard Q-learning with a homeostatic thirst variable. Value estimation is a function of both learned Q-values and current thirst ($V = Q \cdot Thirst + Bias - Effort$).
*   **Flexible Perseveration Mechanism**: The plateau of the perseveration (consumption bleeding) sigmoid is now exposed as a fit parameter (`perseveration_plateau`, default 0.5), allowing for more flexible modeling and fitting. This parameter is fully retrocompatible and optional.
*   **Dynamic Thirst**: Thirst decays exponentially over sessions and updates intra-session based on reward consumption and absorption delays.
*   **Thirst-Dependent Perception**: Implements a confusion matrix that interpolates between accurate and noisy perception based on thirst levels (e.g., high confusion at very low or very high motivation).
*   **Robust Fitting Engine**: Includes tools to fit the model to behavioral data using `scipy.optimize` (L-BFGS-B) and Differential Evolution, with support for synthetic data generation and self-consistency testing.
*   **Simulation Modes**:
    *   **Full**: Active learning (Q-updates) + Active thirst dynamics.
    *   **Allostatic**: Fixed Q-values (steady-state) + Active thirst dynamics (satiety).
    *   **Sensorimotor**: Active learning + Constant thirst (no satiety).

## Repository Structure

### Core Library (`src/`)
*   `q_model_definition.py`: Defines the `QAgent` (decision logic, RL updates, physiology) and `DiscreteEnvironment` (task timing, outcomes).
*   `q_model_fitting.py`: Contains the optimization machinery, objective functions (NLL), and synthetic data generators.
*   `q_model_utils.py`: Helper functions for configuration, plotting, and robustness analysis.

### Simulation & Analysis Scripts
*   `generate_single_session_q_model.py`: Simulates a single session in detail, visualizing trial-by-trial dynamics of Thirst, Net Value, and Probabilities.
*   `generate_multi_session_q_model.py`: Simulates multiple consecutive sessions (e.g., over days) to visualize long-term trajectories and learning/satiety interactions.
*   `consistency_fit_q_model.py`: Runs a "Self-Consistency Test" to verify that the fitting engine can recover known parameters from synthetic data.
*   `data_fit_q_model.py`: Main script for fitting the model to experimental or synthetic datasets.
*   `data_fit_robustness_q_model.py`: Performs Monte Carlo analysis to evaluate the stability and robustness of the fitting process.
*   `visualize_sampled_data_q_model.py`: Visualizes Q-Model data from pickle files (useful for inspecting saved simulation outputs).
*   `convert_mat_data_to_pkl_q_model.py`: Utility to convert MATLAB `.mat` data files into the Python `.pkl` format required by the fitting engine.

### Documentation (`q_model_doc/`)
Contains detailed architectural documentation (`ARCHITECTURE_Q_MODEL.md`) and technical reports (`technical_report_q_model.tex`) describing the mathematical formulation.

## Installation & Usage

### 1. Environment Setup

It is recommended to use **Conda** to manage the environment.

**Option A: Using Conda (Recommended)**
This will create a dedicated environment named `mousemind` with all necessary dependencies.
```bash
conda env create -f environment.yml
conda activate mousemind
```

**Option B: Using Pip**
If you prefer standard python:
```bash
pip install -r requirements.txt
```

### 2. Interactive Parameter Tuning (GUI)
To manually explore the model parameters and fit behavior using the interactive dashboard:

```bash
python param_tuner_gui.py [path_to_fit_result.pkl]
```
*   If no file is provided, it will attempt to load the latest fit result or default initialization.
*   **Controls**: Use sliders to adjust parameters. The "Measured (Dyn)" blue line maps actual weight changes, while the "Satiety" blue line shows the model's simulation.

### 3. Running Simulations
**Multi-Session Simulation**:
To see the agent learn over multiple days (e.g., sessions):
```bash
python generate_multi_session_q_model.py
```
Outputs will be saved to `q_model_output/`.

**Single-Session Detail**:
To inspect intra-session dynamics (Thirst, Q-Values) for a single run:
```bash
python generate_single_session_q_model.py
```

### 4. Running Fits (Batch Processing)
To fit the model to data (fitting engine):
```bash
python data_fit_q_model.py
```
This script handles the rigorous optimization process (Differential Evolution + L-BFGS-B).

### 5. Consistency Check
To verify that the fitting engine can recover known parameters from synthetic data (sanity check):
```bash
python consistency_fit_q_model.py
```

---
*For detailed mathematical specifications, please refer to `q_model_doc/technical_report_q_model.tex`.*
