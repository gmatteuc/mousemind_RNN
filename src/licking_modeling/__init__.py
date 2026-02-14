"""
licking_modeling
----------------
Sequence modeling pipeline for predicting mouse licking behavior.

This package implements a GRU-based model that predicts three conditional probabilities:
- p_spont(t): P(spontaneous lick in quiet window)
- p_go(t): P(response lick | no spontaneous, go stimulus)
- p_nogo(t): P(response lick | no spontaneous, nogo stimulus)
"""

__version__ = "0.1.0"
