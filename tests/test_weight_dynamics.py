"""
test_weight_dynamics.py
-----------------------
Tests for weight dynamics feature computation.
"""

import pytest
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from licking_modeling.data.loader import Trial, Session
from licking_modeling.data.features import compute_weight_dynamics


class TestWeightDynamics:
    """Tests for weight dynamics computation."""

    def test_no_rewards(self):
        """Test weight stays constant when no rewards."""
        # all nogo correct rejections (no rewards)
        trials = [
            Trial(i, 1, 1, 0, 0.0, 11.0) for i in range(5)
        ]
        session = Session("test", 0, 25.0, trials)

        dynamics = compute_weight_dynamics(session, alpha=1.0, reward_size=5.0)

        # cumulative water should be zero
        assert np.all(dynamics["cumulative_water"] == 0.0)

        # effective weight should equal initial weight
        assert np.all(dynamics["effective_weight"] == 25.0)

    def test_all_rewards(self):
        """Test weight decreases with rewards."""
        # all go hits (rewards)
        trials = [
            Trial(i, 0, 0, 1, 5.0, 11.0) for i in range(5)
        ]
        session = Session("test", 0, 25.0, trials)

        dynamics = compute_weight_dynamics(session, alpha=1.0, reward_size=5.0)

        # cumulative water should increase
        expected_water = [0.0, 5.0, 10.0, 15.0, 20.0]
        np.testing.assert_array_almost_equal(
            dynamics["cumulative_water"], expected_water
        )

        # effective weight should decrease
        expected_weight = [25.0, 20.0, 15.0, 10.0, 5.0]
        np.testing.assert_array_almost_equal(
            dynamics["effective_weight"], expected_weight
        )

    def test_monotonicity(self):
        """Test cumulative water is monotonically non-decreasing."""
        # mix of outcomes
        trials = [
            Trial(0, 0, 0, 1, 5.0, 11.0),  # hit
            Trial(1, 1, 1, 0, 0.0, 11.0),  # cr
            Trial(2, 0, 0, 0, 0.0, 11.0),  # miss
            Trial(3, 0, 0, 1, 5.0, 11.0),  # hit
            Trial(4, 2, -1, 1, 0.0, 21.0),  # spont
        ]
        session = Session("test", 0, 25.0, trials)

        dynamics = compute_weight_dynamics(session, alpha=1.0, reward_size=5.0)

        # check monotonicity
        diffs = np.diff(dynamics["cumulative_water"])
        assert np.all(diffs >= 0)

    def test_alpha_scaling(self):
        """Test alpha scales the weight change."""
        trials = [
            Trial(0, 0, 0, 1, 5.0, 11.0),  # hit
            Trial(1, 0, 0, 1, 5.0, 11.0),  # hit
        ]
        session = Session("test", 0, 25.0, trials)

        # alpha=1.0
        dynamics1 = compute_weight_dynamics(session, alpha=1.0, reward_size=5.0)

        # alpha=0.5
        dynamics2 = compute_weight_dynamics(session, alpha=0.5, reward_size=5.0)

        # cumulative water should be the same
        np.testing.assert_array_equal(
            dynamics1["cumulative_water"],
            dynamics2["cumulative_water"]
        )

        # effective weight change should differ by alpha
        expected_eff1 = 25.0 - 1.0 * dynamics1["cumulative_water"]
        expected_eff2 = 25.0 - 0.5 * dynamics2["cumulative_water"]

        np.testing.assert_array_almost_equal(
            dynamics1["effective_weight"], expected_eff1
        )
        np.testing.assert_array_almost_equal(
            dynamics2["effective_weight"], expected_eff2
        )

    def test_hand_checked_example(self):
        """Test a hand-calculated example."""
        # 3 trials: hit, miss, hit
        trials = [
            Trial(0, 0, 0, 1, 5.0, 11.0),  # hit -> water=5
            Trial(1, 0, 0, 0, 0.0, 11.0),  # miss -> no water
            Trial(2, 0, 0, 1, 5.0, 11.0),  # hit -> water=5
        ]
        session = Session("test", 0, 30.0, trials)

        dynamics = compute_weight_dynamics(session, alpha=0.8, reward_size=5.0)

        # cumulative water before each trial:
        # trial 0: 0 (no reward yet)
        # trial 1: 5 (trial 0 was hit)
        # trial 2: 5 (trial 1 was miss)
        expected_water = [0.0, 5.0, 5.0]
        np.testing.assert_array_almost_equal(
            dynamics["cumulative_water"], expected_water
        )

        # effective weight = initial_weight - alpha * cumulative_water
        # trial 0: 30 - 0.8 * 0 = 30
        # trial 1: 30 - 0.8 * 5 = 26
        # trial 2: 30 - 0.8 * 5 = 26
        expected_weight = [30.0, 26.0, 26.0]
        np.testing.assert_array_almost_equal(
            dynamics["effective_weight"], expected_weight
        )
