"""Generic ML and training building blocks, free of project imports. See README.md."""

from __future__ import annotations

from .callbacks import Callback
from .config import TrainerConfig, TwoPhaseConfig
from .environment import describe_environment
from .history import TrainingHistory
from .loss import Loss
from .preset import LoaderConfig, Loaders, Preset, Run, train
from .trainer import UnifiedTrainer
from .two_phase import run_two_phase

__all__ = [
    "Callback",
    "LoaderConfig",
    "Loaders",
    "Loss",
    "Preset",
    "Run",
    "TrainerConfig",
    "TrainingHistory",
    "TwoPhaseConfig",
    "UnifiedTrainer",
    "describe_environment",
    "run_two_phase",
    "train",
]
