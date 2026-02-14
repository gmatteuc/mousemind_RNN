"""
test_synthetic_data.py
----------------------
Tests for synthetic data generation and model overfitting.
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
from licking_modeling.models.training import train_epoch


def set_seed(seed: int):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_gated_synthetic_data(
    n_sessions: int = 5,
    trials_per_session: int = 100,
    n_features: int = 5,
    true_p_spont: float = 0.15,
    true_p_go: float = 0.75,
    true_p_nogo: float = 0.25,
    seed: int = 42,
):
    """
    Generate synthetic data that follows the gated trial structure.

    The data is generated with known true probabilities that the model
    should be able to learn.
    """
    set_seed(seed)

    sessions = []
    for _ in range(n_sessions):
        T = trials_per_session

        # simple features that correlate with outcomes
        features = np.zeros((T, n_features), dtype=np.float32)
        features[:, 0] = np.linspace(-1, 1, T)  # trial progression
        features[:, 1] = np.random.randn(T) * 0.1  # noise

        # stimulus schedule (go=0, nogo=1)
        stimulus = np.random.choice([0, 1], size=T, p=[0.4, 0.6]).astype(np.int32)

        # generate outcomes following gated process
        spont = np.zeros(T, dtype=np.int32)
        response = np.zeros(T, dtype=np.int32)

        for t in range(T):
            # stage 1: spontaneous
            if np.random.rand() < true_p_spont:
                spont[t] = 1
                stimulus[t] = -1  # no stimulus for spont
                response[t] = -1
            else:
                # stage 2: response
                spont[t] = 0
                if stimulus[t] == 0:  # go
                    response[t] = int(np.random.rand() < true_p_go)
                else:  # nogo
                    response[t] = int(np.random.rand() < true_p_nogo)

        sessions.append({
            "features": features,
            "spont": spont,
            "response": response,
            "stimulus": stimulus,
        })

    return sessions


class TestSyntheticDataGenerator:
    """Tests for synthetic data generator."""

    def test_generator_produces_valid_data(self):
        """Test that generated data has valid structure."""
        sessions = generate_gated_synthetic_data(n_sessions=3, trials_per_session=50)

        assert len(sessions) == 3

        for session in sessions:
            assert "features" in session
            assert "spont" in session
            assert "response" in session
            assert "stimulus" in session

            T = session["features"].shape[0]
            assert len(session["spont"]) == T
            assert len(session["response"]) == T
            assert len(session["stimulus"]) == T

    def test_generator_follows_gated_structure(self):
        """Test that generated data follows the gated structure."""
        sessions = generate_gated_synthetic_data(n_sessions=5, trials_per_session=200)

        for session in sessions:
            spont = session["spont"]
            response = session["response"]
            stimulus = session["stimulus"]

            # when spont=1, response should be -1
            assert np.all(response[spont == 1] == -1)

            # when spont=1, stimulus should be -1
            assert np.all(stimulus[spont == 1] == -1)

            # when spont=0, response should be 0 or 1
            assert np.all((response[spont == 0] == 0) | (response[spont == 0] == 1))

            # when spont=0, stimulus should be 0 or 1
            assert np.all((stimulus[spont == 0] == 0) | (stimulus[spont == 0] == 1))

    def test_generator_rates_match_true_params(self):
        """Test that generated data has approximately correct rates."""
        set_seed(42)

        true_p_spont = 0.2
        true_p_go = 0.8
        true_p_nogo = 0.3

        sessions = generate_gated_synthetic_data(
            n_sessions=10,
            trials_per_session=500,
            true_p_spont=true_p_spont,
            true_p_go=true_p_go,
            true_p_nogo=true_p_nogo,
        )

        # aggregate
        all_spont = np.concatenate([s["spont"] for s in sessions])
        all_response = np.concatenate([s["response"] for s in sessions])
        all_stimulus = np.concatenate([s["stimulus"] for s in sessions])

        # check spont rate
        emp_spont = np.mean(all_spont)
        assert abs(emp_spont - true_p_spont) < 0.03, f"Spont rate off: {emp_spont:.3f} vs {true_p_spont}"

        # check go rate (among non-spont go trials)
        go_mask = (all_spont == 0) & (all_stimulus == 0)
        emp_go = np.mean(all_response[go_mask])
        assert abs(emp_go - true_p_go) < 0.03, f"Go rate off: {emp_go:.3f} vs {true_p_go}"

        # check nogo rate (among non-spont nogo trials)
        nogo_mask = (all_spont == 0) & (all_stimulus == 1)
        emp_nogo = np.mean(all_response[nogo_mask])
        assert abs(emp_nogo - true_p_nogo) < 0.03, f"NoGo rate off: {emp_nogo:.3f} vs {true_p_nogo}"


class TestModelOverfitsSyntheticData:
    """Test that GRU can overfit synthetic data (smoke test for correctness)."""

    def test_model_learns_constant_rates(self):
        """Test that model can learn constant rate data."""
        set_seed(42)

        true_p_spont = 0.1
        true_p_go = 0.7
        true_p_nogo = 0.2

        # generate small dataset
        sessions = generate_gated_synthetic_data(
            n_sessions=3,
            trials_per_session=50,
            n_features=3,
            true_p_spont=true_p_spont,
            true_p_go=true_p_go,
            true_p_nogo=true_p_nogo,
            seed=42,
        )

        # create model
        model = LickingGRU(
            input_size=3,
            hidden_size=32,
            num_layers=1,
            dropout=0.0,
        )

        # train
        dataset = LickingDataset(sessions)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=3,
            shuffle=True,
            collate_fn=collate_sessions,
        )

        criterion = GatedLickingLoss(reduction="mean")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        device = torch.device("cpu")

        # train for many epochs
        initial_loss = None
        final_loss = None

        for epoch in range(100):
            loss = train_epoch(model, dataloader, criterion, optimizer, device)
            if epoch == 0:
                initial_loss = loss
            final_loss = loss

        # loss should decrease significantly (at least 40% reduction)
        assert final_loss < initial_loss * 0.6, (
            f"Model did not learn: {initial_loss:.4f} -> {final_loss:.4f}"
        )

        # check learned probabilities
        model.eval()
        with torch.no_grad():
            # get predictions for first session
            features = torch.tensor(sessions[0]["features"]).unsqueeze(0)
            probs, _ = model(features)
            probs = probs.squeeze(0).numpy()

            # average predictions
            avg_p_spont = np.mean(probs[:, 0])
            avg_p_go = np.mean(probs[:, 1])
            avg_p_nogo = np.mean(probs[:, 2])

            # predictions should be in reasonable range (not necessarily exact)
            assert 0.0 < avg_p_spont < 0.5, f"P(spont) out of range: {avg_p_spont:.3f}"
            assert 0.3 < avg_p_go < 1.0, f"P(go) out of range: {avg_p_go:.3f}"
            assert 0.0 < avg_p_nogo < 0.7, f"P(nogo) out of range: {avg_p_nogo:.3f}"
