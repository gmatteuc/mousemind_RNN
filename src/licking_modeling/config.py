"""
config.py
---------
Configuration management for the licking modeling pipeline.

Provides centralized configuration for paths, hyperparameters, and model settings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List
import yaml
import json

# Import FeatureRegime from features.py to have a single source of truth
from .data.features import FeatureRegime


@dataclass
class TaskSettings:
    """Task timing and structure settings."""
    quiet_window: float = 2.0  # seconds
    response_window: float = 2.0  # seconds
    consumption_window: float = 5.0  # seconds
    iti_mean: float = 4.0  # seconds (variable around this)
    timeout_duration: float = 5.0  # seconds added for false alarm/spont

    go_probability: float = 0.375
    nogo_probability: float = 0.625


@dataclass
class ModelConfig:
    """GRU model configuration."""
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    bidirectional: bool = False

    # output size is always 3: p_spont, p_go, p_nogo
    output_size: int = 3


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 100
    early_stopping_patience: int = 10
    gradient_clip_norm: float = 1.0

    # seeds for reproducibility
    seed: int = 42


@dataclass
class WeightConfig:
    """Weight/thirst proxy configuration."""
    alpha: float = 1.0  # scaling for cumulative water effect
    stable_weight: float = 25.0  # weight at zero thirst (grams)
    thirst_scale: float = 1.0  # thirst scaling factor


@dataclass
class PathConfig:
    """Path configuration."""
    data_dir: Path = field(default_factory=lambda: Path("q_model_data"))
    output_dir: Path = field(default_factory=lambda: Path("runs"))
    processed_dir: Path = field(default_factory=lambda: Path("processed_data"))

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)
        self.processed_dir = Path(self.processed_dir)


@dataclass
class Config:
    """Main configuration container."""
    task: TaskSettings = field(default_factory=TaskSettings)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    weight: WeightConfig = field(default_factory=WeightConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    feature_regime: FeatureRegime = FeatureRegime.A
    smoothing_window: int = 60  # for empirical curve computation

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data)

    @classmethod
    def from_json(cls, path: Path) -> "Config":
        """Load configuration from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: dict) -> "Config":
        """Create config from dictionary."""
        config = cls()

        if "task" in data:
            config.task = TaskSettings(**data["task"])
        if "model" in data:
            config.model = ModelConfig(**data["model"])
        if "training" in data:
            config.training = TrainingConfig(**data["training"])
        if "weight" in data:
            config.weight = WeightConfig(**data["weight"])
        if "paths" in data:
            config.paths = PathConfig(**data["paths"])
        if "feature_regime" in data:
            config.feature_regime = FeatureRegime[data["feature_regime"]]
        if "smoothing_window" in data:
            config.smoothing_window = data["smoothing_window"]

        return config

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            "task": {
                "quiet_window": self.task.quiet_window,
                "response_window": self.task.response_window,
                "consumption_window": self.task.consumption_window,
                "iti_mean": self.task.iti_mean,
                "timeout_duration": self.task.timeout_duration,
                "go_probability": self.task.go_probability,
                "nogo_probability": self.task.nogo_probability,
            },
            "model": {
                "hidden_size": self.model.hidden_size,
                "num_layers": self.model.num_layers,
                "dropout": self.model.dropout,
                "bidirectional": self.model.bidirectional,
                "output_size": self.model.output_size,
            },
            "training": {
                "batch_size": self.training.batch_size,
                "learning_rate": self.training.learning_rate,
                "weight_decay": self.training.weight_decay,
                "max_epochs": self.training.max_epochs,
                "early_stopping_patience": self.training.early_stopping_patience,
                "gradient_clip_norm": self.training.gradient_clip_norm,
                "seed": self.training.seed,
            },
            "weight": {
                "alpha": self.weight.alpha,
                "stable_weight": self.weight.stable_weight,
                "thirst_scale": self.weight.thirst_scale,
            },
            "paths": {
                "data_dir": str(self.paths.data_dir),
                "output_dir": str(self.paths.output_dir),
                "processed_dir": str(self.paths.processed_dir),
            },
            "feature_regime": self.feature_regime.name,
            "smoothing_window": self.smoothing_window,
        }

    def save_yaml(self, path: Path) -> None:
        """Save configuration to YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    def save_json(self, path: Path) -> None:
        """Save configuration to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()
