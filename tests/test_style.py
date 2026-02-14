"""
test_style.py
-------------
Tests for visualization style module.
"""

import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from licking_modeling.viz.style import (
    COLORS,
    ALPHAS,
    LINEWIDTHS,
    MARKER_SIZES,
    FIGURE_SIZES,
    apply_style,
    get_figure_size,
    get_outcome_color,
    get_chunk_color,
)


class TestColorPalette:
    """Tests for color palette."""

    def test_required_colors_exist(self):
        """Test that all required colors are defined."""
        required = [
            "go", "hit", "nogo", "fa", "spont", "early",
            "reward", "punishment",
            "weight_observed", "weight_fitted",
            "session_boundary",
            "train_loss", "val_loss",
        ]

        for color_name in required:
            assert color_name in COLORS, f"Missing color: {color_name}"

    def test_outcome_colors(self):
        """Test outcome color mapping."""
        # hit should be green
        color, alpha = get_outcome_color("hit")
        assert color == "green"

        # fa should be red
        color, alpha = get_outcome_color("fa")
        assert color == "red"

        # spont should be black
        color, alpha = get_outcome_color("spont")
        assert color == "black"

    def test_chunk_colors(self):
        """Test chunk state colors."""
        # disengaged (0) -> no fill
        color, alpha = get_chunk_color(0)
        assert alpha == 0.0

        # discrimination (3) -> green fill
        color, alpha = get_chunk_color(3)
        assert color == "green"
        assert alpha > 0


class TestFigureSizes:
    """Tests for figure sizes."""

    def test_figure_sizes_exist(self):
        """Test that figure sizes are defined."""
        expected = [
            "session_overview",
            "single_session",
            "training_curves",
            "calibration",
            "split_map",
        ]

        for size_name in expected:
            assert size_name in FIGURE_SIZES, f"Missing figure size: {size_name}"

    def test_get_figure_size(self):
        """Test figure size retrieval."""
        size = get_figure_size("calibration")
        assert isinstance(size, tuple)
        assert len(size) == 2
        assert all(isinstance(s, (int, float)) for s in size)

    def test_default_figure_size(self):
        """Test default figure size for unknown type."""
        size = get_figure_size("unknown_type")
        assert size == (10, 6)


class TestStyleApplication:
    """Tests for style application."""

    def test_apply_style_no_error(self):
        """Test that apply_style runs without error."""
        # should not raise
        apply_style()

    def test_apply_style_with_params(self):
        """Test apply_style with custom parameters."""
        apply_style(style_name="default", font_size=12, dpi=150)


class TestAlphasAndLinewidths:
    """Tests for alpha values and line widths."""

    def test_alphas_in_range(self):
        """Test that alpha values are in valid range."""
        for name, alpha in ALPHAS.items():
            assert 0 <= alpha <= 1, f"Invalid alpha for {name}: {alpha}"

    def test_linewidths_positive(self):
        """Test that line widths are positive."""
        for name, width in LINEWIDTHS.items():
            assert width > 0, f"Invalid linewidth for {name}: {width}"

    def test_marker_sizes_positive(self):
        """Test that marker sizes are positive."""
        for name, size in MARKER_SIZES.items():
            assert size > 0, f"Invalid marker size for {name}: {size}"
