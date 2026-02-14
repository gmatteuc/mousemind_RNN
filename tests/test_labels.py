"""
test_labels.py
--------------
Tests for label creation and validation.
"""

import pytest
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from licking_modeling.data.loader import Trial, Session
from licking_modeling.data.labels import (
    create_trial_labels,
    create_label_arrays,
    validate_labels,
    TrialLabels,
)


class TestLabelCreation:
    """Tests for label creation."""

    def test_go_trial_labels(self):
        """Test labels for go trials."""
        trial = Trial(0, 0, 0, 1, 5.0, 11.0)  # go hit
        session = Session("test", 0, 25.0, [trial])

        labels = create_trial_labels(session)
        assert len(labels) == 1
        assert labels[0].spont == 0
        assert labels[0].response == 1
        assert labels[0].stimulus == 0
        assert labels[0].is_go_trial is True
        assert labels[0].is_spont_trial is False

    def test_nogo_trial_labels(self):
        """Test labels for nogo trials."""
        trial = Trial(0, 1, 1, 0, 0.0, 11.0)  # nogo cr
        session = Session("test", 0, 25.0, [trial])

        labels = create_trial_labels(session)
        assert labels[0].spont == 0
        assert labels[0].response == 0
        assert labels[0].stimulus == 1
        assert labels[0].is_nogo_trial is True

    def test_spont_trial_labels(self):
        """Test labels for spontaneous trials."""
        trial = Trial(0, 2, -1, 1, 0.0, 21.0)  # spont
        session = Session("test", 0, 25.0, [trial])

        labels = create_trial_labels(session)
        assert labels[0].spont == 1
        assert labels[0].response is None  # undefined for spont
        assert labels[0].stimulus == -1
        assert labels[0].is_spont_trial is True


class TestLabelArrays:
    """Tests for label array creation."""

    def test_label_array_shapes(self):
        """Test label arrays have correct shapes."""
        trials = [
            Trial(0, 0, 0, 1, 5.0, 11.0),
            Trial(1, 1, 1, 0, 0.0, 11.0),
            Trial(2, 2, -1, 1, 0.0, 21.0),
        ]
        session = Session("test", 0, 25.0, trials)
        labels = create_label_arrays(session)

        assert labels["spont"].shape == (3,)
        assert labels["response"].shape == (3,)
        assert labels["stimulus"].shape == (3,)

    def test_label_array_values(self):
        """Test label arrays have correct values."""
        trials = [
            Trial(0, 0, 0, 1, 5.0, 11.0),  # go hit
            Trial(1, 1, 1, 0, 0.0, 11.0),  # nogo cr
            Trial(2, 2, -1, 1, 0.0, 21.0),  # spont
        ]
        session = Session("test", 0, 25.0, trials)
        labels = create_label_arrays(session)

        # spont array
        assert list(labels["spont"]) == [0, 0, 1]

        # response array (-1 for spont)
        assert list(labels["response"]) == [1, 0, -1]

        # stimulus array
        assert list(labels["stimulus"]) == [0, 1, -1]

    def test_label_masks(self):
        """Test label masks are mutually exclusive."""
        trials = [
            Trial(0, 0, 0, 1, 5.0, 11.0),
            Trial(1, 1, 1, 0, 0.0, 11.0),
            Trial(2, 2, -1, 1, 0.0, 21.0),
        ]
        session = Session("test", 0, 25.0, trials)
        labels = create_label_arrays(session)

        # masks should be mutually exclusive
        mask_sum = (
            labels["go_mask"].astype(int) +
            labels["nogo_mask"].astype(int) +
            labels["spont_mask"].astype(int)
        )
        assert np.all(mask_sum == 1)

        # check specific masks
        assert labels["go_mask"][0] == True
        assert labels["nogo_mask"][1] == True
        assert labels["spont_mask"][2] == True


class TestLabelValidation:
    """Tests for label validation."""

    def test_valid_labels(self):
        """Test validation passes for valid labels."""
        labels = {
            "spont": np.array([0, 0, 1]),
            "response": np.array([1, 0, -1]),
            "stimulus": np.array([0, 1, -1]),
            "go_mask": np.array([True, False, False]),
            "nogo_mask": np.array([False, True, False]),
            "spont_mask": np.array([False, False, True]),
        }

        errors = validate_labels(labels)
        assert len(errors) == 0

    def test_response_undefined_when_spont(self):
        """Test response should be -1 when spont=1."""
        labels = {
            "spont": np.array([1]),
            "response": np.array([1]),  # should be -1
            "stimulus": np.array([-1]),
            "go_mask": np.array([False]),
            "nogo_mask": np.array([False]),
            "spont_mask": np.array([True]),
        }

        errors = validate_labels(labels)
        assert len(errors) > 0
        assert "response should be -1 when spont=1" in errors[0]

    def test_response_defined_when_not_spont(self):
        """Test response should be 0 or 1 when spont=0."""
        labels = {
            "spont": np.array([0]),
            "response": np.array([-1]),  # should be 0 or 1
            "stimulus": np.array([0]),
            "go_mask": np.array([True]),
            "nogo_mask": np.array([False]),
            "spont_mask": np.array([False]),
        }

        errors = validate_labels(labels)
        assert len(errors) > 0
        assert "response should be 0 or 1 when spont=0" in errors[0]
