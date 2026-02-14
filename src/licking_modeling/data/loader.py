"""
loader.py
---------
Data loading utilities for mouse licking behavior data.

Loads .pkl files and converts to canonical session format.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Trial:
    """Canonical trial representation."""
    trial_idx: int
    context: int  # 0=go, 1=nogo, 2=spont
    stimulus: int  # 0=go, 1=nogo, -1=none (spont)
    action: int  # 0=no lick, 1=lick
    reward: float  # reward amount
    duration: float  # trial duration in seconds

    # derived labels
    is_spont: bool = False  # spontaneous lick in quiet window
    is_go: bool = False  # go stimulus trial (when not spont)
    is_nogo: bool = False  # nogo stimulus trial (when not spont)
    response_lick: Optional[bool] = None  # lick in response window (None if spont)

    # outcome labels
    is_hit: bool = False  # go + lick
    is_miss: bool = False  # go + no lick
    is_fa: bool = False  # nogo + lick (false alarm)
    is_cr: bool = False  # nogo + no lick (correct rejection)
    has_timeout: bool = False  # fa or spont -> timeout

    def __post_init__(self):
        """Compute derived labels."""
        self.is_spont = self.context == 2
        self.is_go = self.context == 0
        self.is_nogo = self.context == 1

        if self.is_spont:
            # no response window for spontaneous trials
            self.response_lick = None
            self.has_timeout = True  # spont always has timeout
        else:
            self.response_lick = self.action == 1

            if self.is_go:
                self.is_hit = self.action == 1
                self.is_miss = self.action == 0
            elif self.is_nogo:
                self.is_fa = self.action == 1
                self.is_cr = self.action == 0
                self.has_timeout = self.is_fa


@dataclass
class Session:
    """Canonical session representation."""
    mouse_id: str
    session_idx: int
    initial_weight: float
    trials: List[Trial] = field(default_factory=list)

    # optional metadata
    initial_thirst: Optional[float] = None
    task_settings: Optional[Dict[str, Any]] = None

    @property
    def num_trials(self) -> int:
        return len(self.trials)

    @property
    def num_go_trials(self) -> int:
        return sum(1 for t in self.trials if t.is_go)

    @property
    def num_nogo_trials(self) -> int:
        return sum(1 for t in self.trials if t.is_nogo)

    @property
    def num_spont_trials(self) -> int:
        return sum(1 for t in self.trials if t.is_spont)

    def get_spont_array(self) -> np.ndarray:
        """Get binary array of spontaneous licks (1 if spont, 0 otherwise)."""
        return np.array([1 if t.is_spont else 0 for t in self.trials], dtype=np.int32)

    def get_response_array(self) -> np.ndarray:
        """Get response lick array (1 if lick, 0 if no lick, -1 if spont)."""
        return np.array(
            [-1 if t.is_spont else (1 if t.response_lick else 0) for t in self.trials],
            dtype=np.int32
        )

    def get_stimulus_array(self) -> np.ndarray:
        """Get stimulus array (0=go, 1=nogo, -1=spont)."""
        return np.array([t.stimulus for t in self.trials], dtype=np.int32)

    def get_context_array(self) -> np.ndarray:
        """Get context array (0=go, 1=nogo, 2=spont)."""
        return np.array([t.context for t in self.trials], dtype=np.int32)

    def get_reward_array(self) -> np.ndarray:
        """Get reward array."""
        return np.array([t.reward for t in self.trials], dtype=np.float32)

    def get_duration_array(self) -> np.ndarray:
        """Get duration array."""
        return np.array([t.duration for t in self.trials], dtype=np.float32)


@dataclass
class MouseData:
    """Data for a single mouse across all sessions."""
    mouse_id: str
    sessions: List[Session] = field(default_factory=list)
    task_settings: Optional[Dict[str, Any]] = None
    true_params: Optional[Dict[str, Any]] = None
    weight_params: Optional[Dict[str, Any]] = None
    thirst_decay_params: Optional[Dict[str, Any]] = None

    @property
    def num_sessions(self) -> int:
        return len(self.sessions)

    @property
    def total_trials(self) -> int:
        return sum(s.num_trials for s in self.sessions)


def load_mouse_data(path: Path) -> MouseData:
    """
    Load mouse data from a .pkl file.

    Args:
        path: Path to the .pkl file

    Returns:
        MouseData object with sessions in canonical format
    """
    with open(path, "rb") as f:
        raw_data = pickle.load(f)

    # extract mouse id from filename
    mouse_id = path.stem.replace("_q_model_data", "")

    # extract top-level fields
    task_settings = raw_data.get("task_settings")
    true_params = raw_data.get("true_params")
    weight_params = raw_data.get("weight_params")
    thirst_decay_params = raw_data.get("thirst_decay_params")

    # convert sessions
    sessions = []
    raw_sessions = raw_data.get("sessions", [])

    for sess_idx, raw_sess in enumerate(raw_sessions):
        initial_weight = raw_sess.get("initial_weight", np.nan)
        initial_thirst = raw_sess.get("initial_thirst")

        # handle NaN thirst
        if initial_thirst is not None and np.isnan(initial_thirst):
            initial_thirst = None

        trials = []
        raw_trials = raw_sess.get("trials", [])
        full_trajectory = raw_sess.get("full_trajectory", [])

        for trial_idx, raw_trial in enumerate(raw_trials):
            context = raw_trial.get("context", -1)
            action = raw_trial.get("action", 0)
            reward = raw_trial.get("reward", 0.0)
            duration = raw_trial.get("duration", 0.0)

            # determine stimulus from trajectory if available
            if trial_idx < len(full_trajectory):
                ft = full_trajectory[trial_idx]
                stimulus = ft.get("stimulus", -1 if context == 2 else context)
            else:
                stimulus = -1 if context == 2 else context

            trial = Trial(
                trial_idx=trial_idx,
                context=context,
                stimulus=stimulus,
                action=action,
                reward=reward,
                duration=duration,
            )
            trials.append(trial)

        session = Session(
            mouse_id=mouse_id,
            session_idx=sess_idx,
            initial_weight=initial_weight,
            trials=trials,
            initial_thirst=initial_thirst,
            task_settings=task_settings,
        )
        sessions.append(session)

    return MouseData(
        mouse_id=mouse_id,
        sessions=sessions,
        task_settings=task_settings,
        true_params=true_params,
        weight_params=weight_params,
        thirst_decay_params=thirst_decay_params,
    )


def load_all_mice(data_dir: Path, exclude_synthetic: bool = True) -> List[MouseData]:
    """
    Load data for all mice in a directory.

    Args:
        data_dir: Directory containing .pkl files
        exclude_synthetic: If True, exclude synthetic_data_*.pkl files

    Returns:
        List of MouseData objects
    """
    data_dir = Path(data_dir)
    pkl_files = sorted(data_dir.glob("*.pkl"))

    mice_data = []
    for pkl_path in pkl_files:
        # skip synthetic data files if requested
        if exclude_synthetic and pkl_path.stem.startswith("synthetic_data"):
            continue

        try:
            mouse_data = load_mouse_data(pkl_path)
            mice_data.append(mouse_data)
        except Exception as e:
            print(f"Warning: Failed to load {pkl_path}: {e}")

    return mice_data


def create_canonical_dataset(
    mice_data: List[MouseData],
    output_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Create a canonical dataset from multiple mice.

    Args:
        mice_data: List of MouseData objects
        output_path: Optional path to save the dataset

    Returns:
        Dictionary with canonical dataset structure
    """
    dataset = {
        "mice": {},
        "metadata": {
            "num_mice": len(mice_data),
            "total_sessions": 0,
            "total_trials": 0,
        }
    }

    for mouse in mice_data:
        mouse_dict = {
            "mouse_id": mouse.mouse_id,
            "num_sessions": mouse.num_sessions,
            "sessions": [],
            "task_settings": mouse.task_settings,
        }

        for session in mouse.sessions:
            session_dict = {
                "session_idx": session.session_idx,
                "initial_weight": session.initial_weight,
                "initial_thirst": session.initial_thirst,
                "num_trials": session.num_trials,
                "spont": session.get_spont_array().tolist(),
                "response": session.get_response_array().tolist(),
                "stimulus": session.get_stimulus_array().tolist(),
                "context": session.get_context_array().tolist(),
                "reward": session.get_reward_array().tolist(),
                "duration": session.get_duration_array().tolist(),
            }
            mouse_dict["sessions"].append(session_dict)

        dataset["mice"][mouse.mouse_id] = mouse_dict
        dataset["metadata"]["total_sessions"] += mouse.num_sessions
        dataset["metadata"]["total_trials"] += mouse.total_trials

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            pickle.dump(dataset, f)

    return dataset


def validate_mouse_data(mouse_data: MouseData) -> List[str]:
    """
    Validate mouse data for consistency.

    Args:
        mouse_data: MouseData object to validate

    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []

    for session in mouse_data.sessions:
        # check weight is valid
        if np.isnan(session.initial_weight):
            errors.append(
                f"Session {session.session_idx}: missing initial_weight"
            )

        for trial in session.trials:
            # check context is valid
            if trial.context not in [0, 1, 2]:
                errors.append(
                    f"Session {session.session_idx}, Trial {trial.trial_idx}: "
                    f"invalid context {trial.context}"
                )

            # check action is binary
            if trial.action not in [0, 1]:
                errors.append(
                    f"Session {session.session_idx}, Trial {trial.trial_idx}: "
                    f"invalid action {trial.action}"
                )

            # check response_lick is None for spont trials
            if trial.is_spont and trial.response_lick is not None:
                errors.append(
                    f"Session {session.session_idx}, Trial {trial.trial_idx}: "
                    f"spont trial should have response_lick=None"
                )

            # check response_lick is defined for non-spont trials
            if not trial.is_spont and trial.response_lick is None:
                errors.append(
                    f"Session {session.session_idx}, Trial {trial.trial_idx}: "
                    f"non-spont trial should have defined response_lick"
                )

    return errors
