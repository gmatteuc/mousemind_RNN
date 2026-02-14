"""
test_loader.py
--------------
Tests for data loading and validation.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import pickle

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from licking_modeling.data.loader import (
    Trial,
    Session,
    MouseData,
    load_mouse_data,
    validate_mouse_data,
)


class TestTrial:
    """Tests for Trial dataclass."""

    def test_go_hit_trial(self):
        """Test go trial with lick (hit)."""
        trial = Trial(
            trial_idx=0,
            context=0,  # go
            stimulus=0,
            action=1,  # lick
            reward=5.0,
            duration=11.0,
        )

        assert trial.is_go is True
        assert trial.is_nogo is False
        assert trial.is_spont is False
        assert trial.response_lick is True
        assert trial.is_hit is True
        assert trial.is_miss is False
        assert trial.has_timeout is False

    def test_go_miss_trial(self):
        """Test go trial without lick (miss)."""
        trial = Trial(
            trial_idx=0,
            context=0,
            stimulus=0,
            action=0,  # no lick
            reward=0.0,
            duration=11.0,
        )

        assert trial.is_go is True
        assert trial.response_lick is False
        assert trial.is_hit is False
        assert trial.is_miss is True

    def test_nogo_fa_trial(self):
        """Test nogo trial with lick (false alarm)."""
        trial = Trial(
            trial_idx=0,
            context=1,  # nogo
            stimulus=1,
            action=1,
            reward=0.0,
            duration=21.0,
        )

        assert trial.is_nogo is True
        assert trial.is_fa is True
        assert trial.is_cr is False
        assert trial.has_timeout is True

    def test_nogo_cr_trial(self):
        """Test nogo trial without lick (correct rejection)."""
        trial = Trial(
            trial_idx=0,
            context=1,
            stimulus=1,
            action=0,
            reward=0.0,
            duration=11.0,
        )

        assert trial.is_nogo is True
        assert trial.is_fa is False
        assert trial.is_cr is True
        assert trial.has_timeout is False

    def test_spont_trial(self):
        """Test spontaneous lick trial."""
        trial = Trial(
            trial_idx=0,
            context=2,  # spont
            stimulus=-1,
            action=1,
            reward=0.0,
            duration=21.0,
        )

        assert trial.is_spont is True
        assert trial.is_go is False
        assert trial.is_nogo is False
        assert trial.response_lick is None
        assert trial.has_timeout is True


class TestSession:
    """Tests for Session dataclass."""

    def test_session_arrays(self):
        """Test session array generation."""
        trials = [
            Trial(0, 0, 0, 1, 5.0, 11.0),  # go hit
            Trial(1, 1, 1, 0, 0.0, 11.0),  # nogo cr
            Trial(2, 2, -1, 1, 0.0, 21.0),  # spont
        ]
        session = Session(
            mouse_id="test",
            session_idx=0,
            initial_weight=25.0,
            trials=trials,
        )

        assert session.num_trials == 3
        assert session.num_go_trials == 1
        assert session.num_nogo_trials == 1
        assert session.num_spont_trials == 1

        spont_arr = session.get_spont_array()
        assert list(spont_arr) == [0, 0, 1]

        response_arr = session.get_response_array()
        assert list(response_arr) == [1, 0, -1]

        stimulus_arr = session.get_stimulus_array()
        assert list(stimulus_arr) == [0, 1, -1]


class TestValidation:
    """Tests for data validation."""

    def test_valid_mouse_data(self):
        """Test validation of valid mouse data."""
        trials = [
            Trial(0, 0, 0, 1, 5.0, 11.0),
            Trial(1, 1, 1, 0, 0.0, 11.0),
        ]
        session = Session("test", 0, 25.0, trials)
        mouse = MouseData("test", [session])

        errors = validate_mouse_data(mouse)
        assert len(errors) == 0

    def test_invalid_context(self):
        """Test validation catches invalid context."""
        trials = [
            Trial(0, 5, 0, 1, 5.0, 11.0),  # invalid context=5
        ]
        # manually bypass __post_init__ for testing
        trials[0].is_spont = False
        trials[0].is_go = False
        trials[0].is_nogo = False
        trials[0].context = 5

        session = Session("test", 0, 25.0, trials)
        mouse = MouseData("test", [session])

        errors = validate_mouse_data(mouse)
        assert len(errors) > 0
        assert "invalid context" in errors[0].lower()
