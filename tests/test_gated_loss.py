"""
test_gated_loss.py
------------------
Tests for the gated loss function.
"""

import pytest
import numpy as np
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from licking_modeling.models.gru_model import GatedLickingLoss


class TestGatedLoss:
    """Tests for GatedLickingLoss."""

    def setup_method(self):
        """Setup for each test."""
        self.loss_fn = GatedLickingLoss(reduction="none")

    def test_spont_trial_ignores_response(self):
        """Test that spontaneous trials only use spont term."""
        # single spont trial
        probs = torch.tensor([[[0.8, 0.9, 0.1]]])  # p_spont=0.8, p_go=0.9, p_nogo=0.1
        spont = torch.tensor([[1.0]])  # spontaneous
        response = torch.tensor([[-1.0]])  # undefined
        stimulus = torch.tensor([[-1.0]])  # no stimulus

        loss = self.loss_fn(probs, spont, response, stimulus)

        # should only include -log(0.8) from spont term
        expected = -np.log(0.8)
        assert abs(loss.item() - expected) < 1e-5

    def test_non_spont_trial_includes_response(self):
        """Test that non-spont trials include both terms."""
        # single go trial with lick
        probs = torch.tensor([[[0.1, 0.7, 0.5]]])  # p_spont=0.1, p_go=0.7, p_nogo=0.5
        spont = torch.tensor([[0.0]])  # not spontaneous
        response = torch.tensor([[1.0]])  # licked
        stimulus = torch.tensor([[0.0]])  # go

        loss = self.loss_fn(probs, spont, response, stimulus)

        # spont term: -log(1-0.1) = -log(0.9)
        # response term: -log(0.7) (go trial with lick)
        expected = -np.log(0.9) - np.log(0.7)
        assert abs(loss.item() - expected) < 1e-5

    def test_nogo_trial_uses_p_nogo(self):
        """Test that nogo trials use p_nogo for response."""
        # single nogo trial with lick (FA)
        probs = torch.tensor([[[0.1, 0.3, 0.6]]])  # p_spont=0.1, p_go=0.3, p_nogo=0.6
        spont = torch.tensor([[0.0]])
        response = torch.tensor([[1.0]])  # licked
        stimulus = torch.tensor([[1.0]])  # nogo

        loss = self.loss_fn(probs, spont, response, stimulus)

        # spont term: -log(0.9)
        # response term: -log(0.6) (nogo trial with lick)
        expected = -np.log(0.9) - np.log(0.6)
        assert abs(loss.item() - expected) < 1e-5

    def test_batch_loss(self):
        """Test loss computation on a batch."""
        # batch of 2 sequences, each with 2 trials
        probs = torch.tensor([
            [[0.2, 0.8, 0.3], [0.1, 0.9, 0.4]],  # seq 1
            [[0.3, 0.7, 0.5], [0.8, 0.6, 0.2]],  # seq 2
        ])
        spont = torch.tensor([
            [0.0, 1.0],  # seq 1: normal, spont
            [0.0, 0.0],  # seq 2: both normal
        ])
        response = torch.tensor([
            [1.0, -1.0],  # seq 1: lick, undefined
            [0.0, 1.0],   # seq 2: no lick, lick
        ])
        stimulus = torch.tensor([
            [0.0, -1.0],  # seq 1: go, spont
            [1.0, 0.0],   # seq 2: nogo, go
        ])

        loss = self.loss_fn(probs, spont, response, stimulus)

        assert loss.shape == (2, 2)

        # manually compute expected losses
        # seq 1, trial 0: -log(0.8) - log(0.8) = 0.223 + 0.223
        # seq 1, trial 1: -log(0.1) (spont only)
        # seq 2, trial 0: -log(0.7) - log(1-0.5) = 0.357 + 0.693
        # seq 2, trial 1: -log(0.7) - log(0.6) = 0.357 + 0.511

    def test_mask_ignores_padding(self):
        """Test that mask correctly ignores padded trials."""
        probs = torch.tensor([[[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]])
        spont = torch.tensor([[0.0, 0.0]])
        response = torch.tensor([[1.0, 1.0]])
        stimulus = torch.tensor([[0.0, 0.0]])
        mask = torch.tensor([[True, False]])  # second trial is padding

        loss_fn_mean = GatedLickingLoss(reduction="mean")
        loss = loss_fn_mean(probs, spont, response, stimulus, mask)

        # should only count first trial
        expected = -np.log(0.5) - np.log(0.5)
        assert abs(loss.item() - expected) < 1e-5

    def test_manual_calculation(self):
        """Test loss matches manual calculation."""
        # setup
        p_spont = 0.2
        p_go = 0.7
        p_nogo = 0.4

        probs = torch.tensor([[[p_spont, p_go, p_nogo]]])

        # case 1: go trial with hit
        spont1 = torch.tensor([[0.0]])
        response1 = torch.tensor([[1.0]])
        stimulus1 = torch.tensor([[0.0]])

        loss1 = self.loss_fn(probs, spont1, response1, stimulus1)
        expected1 = -np.log(1 - p_spont) - np.log(p_go)
        assert abs(loss1.item() - expected1) < 1e-5

        # case 2: go trial with miss
        response2 = torch.tensor([[0.0]])

        loss2 = self.loss_fn(probs, spont1, response2, stimulus1)
        expected2 = -np.log(1 - p_spont) - np.log(1 - p_go)
        assert abs(loss2.item() - expected2) < 1e-5

        # case 3: nogo trial with FA
        stimulus3 = torch.tensor([[1.0]])
        response3 = torch.tensor([[1.0]])

        loss3 = self.loss_fn(probs, spont1, response3, stimulus3)
        expected3 = -np.log(1 - p_spont) - np.log(p_nogo)
        assert abs(loss3.item() - expected3) < 1e-5

        # case 4: spont trial
        spont4 = torch.tensor([[1.0]])
        response4 = torch.tensor([[-1.0]])
        stimulus4 = torch.tensor([[-1.0]])

        loss4 = self.loss_fn(probs, spont4, response4, stimulus4)
        expected4 = -np.log(p_spont)
        assert abs(loss4.item() - expected4) < 1e-5
