"""
splits.py
---------
Train/validation/test split creation for licking behavior prediction.

Implements leakage-safe splits:
- Forward-chaining within each mouse (train earlier sessions, validate next, test last)
- Leave-one-mouse-out (optional)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .loader import Session, MouseData


@dataclass
class Split:
    """A train/val/test split specification."""
    name: str
    train_sessions: List[Tuple[str, int]]  # list of (mouse_id, session_idx)
    val_sessions: List[Tuple[str, int]]
    test_sessions: List[Tuple[str, int]]

    @property
    def num_train(self) -> int:
        return len(self.train_sessions)

    @property
    def num_val(self) -> int:
        return len(self.val_sessions)

    @property
    def num_test(self) -> int:
        return len(self.test_sessions)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "train_sessions": self.train_sessions,
            "val_sessions": self.val_sessions,
            "test_sessions": self.test_sessions,
        }


def create_forward_chaining_splits(
    mice_data: List[MouseData],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    min_train_sessions: int = 2,
) -> List[Split]:
    """
    Create forward-chaining splits within each mouse.

    For each mouse, earlier sessions are used for training, middle sessions
    for validation, and later sessions for testing. This prevents temporal
    leakage where future information is used to predict past behavior.

    Args:
        mice_data: List of MouseData objects
        val_fraction: Fraction of sessions for validation
        test_fraction: Fraction of sessions for testing
        min_train_sessions: Minimum number of training sessions per mouse

    Returns:
        List of Split objects (one per mouse)
    """
    splits = []

    for mouse in mice_data:
        n_sessions = mouse.num_sessions

        if n_sessions < min_train_sessions + 2:
            # not enough sessions for proper split
            continue

        # compute split indices
        n_test = max(1, int(n_sessions * test_fraction))
        n_val = max(1, int(n_sessions * val_fraction))
        n_train = n_sessions - n_val - n_test

        if n_train < min_train_sessions:
            n_train = min_train_sessions
            remaining = n_sessions - n_train
            n_test = max(1, remaining // 2)
            n_val = remaining - n_test

        # create session indices
        train_indices = list(range(n_train))
        val_indices = list(range(n_train, n_train + n_val))
        test_indices = list(range(n_train + n_val, n_sessions))

        # create tuples of (mouse_id, session_idx)
        train_sessions = [(mouse.mouse_id, i) for i in train_indices]
        val_sessions = [(mouse.mouse_id, i) for i in val_indices]
        test_sessions = [(mouse.mouse_id, i) for i in test_indices]

        split = Split(
            name=f"forward_chain_{mouse.mouse_id}",
            train_sessions=train_sessions,
            val_sessions=val_sessions,
            test_sessions=test_sessions,
        )
        splits.append(split)

    return splits


def create_leave_one_mouse_out_splits(
    mice_data: List[MouseData],
) -> List[Split]:
    """
    Create leave-one-mouse-out splits.

    For each mouse, use all other mice for training and the held-out mouse
    for testing. This tests generalization across mice.

    Args:
        mice_data: List of MouseData objects

    Returns:
        List of Split objects (one per mouse)
    """
    splits = []

    for test_mouse in mice_data:
        train_sessions = []
        test_sessions = []

        for mouse in mice_data:
            if mouse.mouse_id == test_mouse.mouse_id:
                # held-out mouse goes to test
                for session in mouse.sessions:
                    test_sessions.append((mouse.mouse_id, session.session_idx))
            else:
                # other mice go to train
                for session in mouse.sessions:
                    train_sessions.append((mouse.mouse_id, session.session_idx))

        # use first session of test mouse as validation
        val_sessions = test_sessions[:1] if test_sessions else []
        test_sessions = test_sessions[1:] if len(test_sessions) > 1 else test_sessions

        split = Split(
            name=f"lomo_{test_mouse.mouse_id}",
            train_sessions=train_sessions,
            val_sessions=val_sessions,
            test_sessions=test_sessions,
        )
        splits.append(split)

    return splits


def create_combined_forward_chain_split(
    mice_data: List[MouseData],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> Split:
    """
    Create a single combined split using forward-chaining within each mouse.

    This combines all mice into a single split where each mouse contributes
    its earlier sessions to training, middle to validation, and later to testing.

    Args:
        mice_data: List of MouseData objects
        val_fraction: Fraction of sessions for validation
        test_fraction: Fraction of sessions for testing

    Returns:
        Single Split object
    """
    train_sessions = []
    val_sessions = []
    test_sessions = []

    for mouse in mice_data:
        n_sessions = mouse.num_sessions

        if n_sessions < 3:
            # put all in training if not enough sessions
            for session in mouse.sessions:
                train_sessions.append((mouse.mouse_id, session.session_idx))
            continue

        # compute split indices
        n_test = max(1, int(n_sessions * test_fraction))
        n_val = max(1, int(n_sessions * val_fraction))
        n_train = n_sessions - n_val - n_test

        for i, session in enumerate(mouse.sessions):
            key = (mouse.mouse_id, session.session_idx)
            if i < n_train:
                train_sessions.append(key)
            elif i < n_train + n_val:
                val_sessions.append(key)
            else:
                test_sessions.append(key)

    return Split(
        name="combined_forward_chain",
        train_sessions=train_sessions,
        val_sessions=val_sessions,
        test_sessions=test_sessions,
    )


def get_split_statistics(
    split: Split,
    mice_data: List[MouseData],
) -> Dict:
    """
    Compute statistics for a split.

    Args:
        split: Split object
        mice_data: List of MouseData objects

    Returns:
        Dictionary with split statistics
    """
    # create lookup
    sessions_by_key = {}
    for mouse in mice_data:
        for session in mouse.sessions:
            sessions_by_key[(mouse.mouse_id, session.session_idx)] = session

    def count_trials(session_keys):
        total = 0
        for key in session_keys:
            if key in sessions_by_key:
                total += sessions_by_key[key].num_trials
        return total

    return {
        "name": split.name,
        "n_train_sessions": split.num_train,
        "n_val_sessions": split.num_val,
        "n_test_sessions": split.num_test,
        "n_train_trials": count_trials(split.train_sessions),
        "n_val_trials": count_trials(split.val_sessions),
        "n_test_trials": count_trials(split.test_sessions),
    }


def visualize_split_assignment(
    split: Split,
    mice_data: List[MouseData],
) -> np.ndarray:
    """
    Create a visualization matrix of split assignments.

    Args:
        split: Split object
        mice_data: List of MouseData objects

    Returns:
        Matrix where rows are mice, columns are sessions, values are:
            0 = train, 1 = val, 2 = test, -1 = not in split
    """
    # find max sessions across mice
    max_sessions = max(mouse.num_sessions for mouse in mice_data)
    n_mice = len(mice_data)

    # create assignment matrix
    matrix = np.full((n_mice, max_sessions), -1, dtype=np.int32)

    # create lookup for split assignments
    train_set = set(split.train_sessions)
    val_set = set(split.val_sessions)
    test_set = set(split.test_sessions)

    for i, mouse in enumerate(mice_data):
        for j, session in enumerate(mouse.sessions):
            key = (mouse.mouse_id, session.session_idx)
            if key in train_set:
                matrix[i, j] = 0
            elif key in val_set:
                matrix[i, j] = 1
            elif key in test_set:
                matrix[i, j] = 2

    return matrix
