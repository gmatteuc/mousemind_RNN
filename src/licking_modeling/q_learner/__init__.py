"""
Self-contained Q-learner simulation module.

Copied from mousemind-q_codebase (reference only — never import from there).
Contains the minimal code needed for synthetic data generation and visualization.
"""

from .agent import QAgent, DiscreteEnvironment, QModel
from .simulation import generate_synthetic_data

__all__ = ["QAgent", "DiscreteEnvironment", "QModel", "generate_synthetic_data"]
