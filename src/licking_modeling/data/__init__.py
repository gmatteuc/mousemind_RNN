"""
data subpackage
---------------
Data loading, preprocessing, and canonical dataset creation.
"""

from .loader import load_mouse_data, load_all_mice, create_canonical_dataset
from .labels import create_trial_labels, validate_labels
from .features import create_trial_features, FeatureRegime
from .splits import create_forward_chaining_splits, create_leave_one_mouse_out_splits

__all__ = [
    "load_mouse_data",
    "load_all_mice",
    "create_canonical_dataset",
    "create_trial_labels",
    "validate_labels",
    "create_trial_features",
    "FeatureRegime",
    "create_forward_chaining_splits",
    "create_leave_one_mouse_out_splits",
]
