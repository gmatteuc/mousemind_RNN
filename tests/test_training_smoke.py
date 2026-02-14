"""
test_training_smoke.py
----------------------
Smoke tests for training: verify loss decreases on synthetic data.
"""

import pytest
import numpy as np
import torch
import random
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from licking_modeling.models.gru_model import (
    LickingGRU,
    GatedLickingLoss,
    LickingDataset,
    collate_sessions,
)
from licking_modeling.models.training import train_epoch, validate


def set_seed(seed: int):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_synthetic_sessions(
    n_sessions: int = 10,
    trials_per_session: int = 100,
    n_features: int = 5,
    seed: int = 42,
):
    """Generate synthetic session data for testing."""
    set_seed(seed)

    sessions = []
    for _ in range(n_sessions):
        T = trials_per_session

        # random features
        features = np.random.randn(T, n_features).astype(np.float32)

        # generate labels with some structure
        # base probabilities depend on first feature
        base_p = 1 / (1 + np.exp(-features[:, 0]))

        # generate spont (10% base rate)
        p_spont = 0.1 * np.ones(T)
        spont = (np.random.rand(T) < p_spont).astype(np.int32)

        # stimulus (random go/nogo)
        stimulus = np.random.choice([0, 1], size=T).astype(np.int32)
        stimulus[spont == 1] = -1

        # response depends on stimulus and features
        p_go = base_p * 0.8
        p_nogo = base_p * 0.3

        response = np.zeros(T, dtype=np.int32)
        for t in range(T):
            if spont[t] == 1:
                response[t] = -1
            elif stimulus[t] == 0:  # go
                response[t] = int(np.random.rand() < p_go[t])
            else:  # nogo
                response[t] = int(np.random.rand() < p_nogo[t])

        sessions.append({
            "features": features,
            "spont": spont,
            "response": response,
            "stimulus": stimulus,
        })

    return sessions


class TestTrainingSmoke:
    """Smoke tests for training."""

    def test_loss_decreases(self):
        """Test that loss decreases during training."""
        set_seed(42)

        # generate data
        sessions = generate_synthetic_sessions(n_sessions=5, trials_per_session=50)

        # create model
        model = LickingGRU(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            dropout=0.0,
        )

        # create dataset and dataloader
        dataset = LickingDataset(sessions)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=2,
            shuffle=True,
            collate_fn=collate_sessions,
        )

        # setup training
        criterion = GatedLickingLoss(reduction="mean")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        device = torch.device("cpu")

        # train for a few epochs
        losses = []
        for epoch in range(10):
            loss = train_epoch(model, dataloader, criterion, optimizer, device)
            losses.append(loss)

        # loss should decrease
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

        # loss should decrease by at least 10%
        improvement = (losses[0] - losses[-1]) / losses[0]
        assert improvement > 0.1, f"Loss improvement only {improvement*100:.1f}%"

    def test_deterministic_training(self):
        """Test that training is deterministic given seed."""
        losses_run1 = []
        losses_run2 = []

        for run_losses in [losses_run1, losses_run2]:
            set_seed(12345)

            sessions = generate_synthetic_sessions(n_sessions=3, trials_per_session=30)

            model = LickingGRU(input_size=5, hidden_size=16, num_layers=1, dropout=0.0)

            dataset = LickingDataset(sessions)
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=2, shuffle=True, collate_fn=collate_sessions
            )

            criterion = GatedLickingLoss(reduction="mean")
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            device = torch.device("cpu")

            for _ in range(5):
                loss = train_epoch(model, dataloader, criterion, optimizer, device)
                run_losses.append(loss)

        # losses should be identical
        for l1, l2 in zip(losses_run1, losses_run2):
            assert abs(l1 - l2) < 1e-6, f"Non-deterministic: {l1} != {l2}"

    def test_overfitting_small_data(self):
        """Test that model can overfit a small synthetic dataset."""
        set_seed(42)

        # very small dataset
        sessions = generate_synthetic_sessions(n_sessions=2, trials_per_session=20)

        model = LickingGRU(input_size=5, hidden_size=64, num_layers=2, dropout=0.0)

        dataset = LickingDataset(sessions)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=2, shuffle=True, collate_fn=collate_sessions
        )

        criterion = GatedLickingLoss(reduction="mean")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        device = torch.device("cpu")

        # train longer
        for _ in range(50):
            loss = train_epoch(model, dataloader, criterion, optimizer, device)

        # final loss should be low (model should overfit)
        assert loss < 1.0, f"Model did not overfit: loss={loss:.4f}"

    def test_validation_matches_training(self):
        """Test that validation loss computation is consistent."""
        set_seed(42)

        sessions = generate_synthetic_sessions(n_sessions=3, trials_per_session=30)

        model = LickingGRU(input_size=5, hidden_size=32, num_layers=1, dropout=0.0)

        dataset = LickingDataset(sessions)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=3, shuffle=False, collate_fn=collate_sessions
        )

        criterion = GatedLickingLoss(reduction="mean")
        device = torch.device("cpu")

        # get validation loss before any training
        val_loss1 = validate(model, dataloader, criterion, device)

        # validate again (should be same)
        val_loss2 = validate(model, dataloader, criterion, device)

        assert abs(val_loss1 - val_loss2) < 1e-6, "Validation loss not deterministic"
