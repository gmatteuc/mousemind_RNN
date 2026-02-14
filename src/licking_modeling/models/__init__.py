"""
models subpackage
-----------------
Neural network models for behavioral prediction.
"""

from .gru_model import LickingGRU, GatedLickingLoss
from .baselines import MeanCurveBaseline, LogisticRegressionBaseline

__all__ = [
    "LickingGRU",
    "GatedLickingLoss",
    "MeanCurveBaseline",
    "LogisticRegressionBaseline",
]
