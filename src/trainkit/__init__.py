"""Generic ML and training building blocks, free of project imports."""

from __future__ import annotations

from .artefacts import load_checkpoint, open_session, save_checkpoint, write_csv
from .callbacks import Callback
from .cli import add_run_flags, run_dtype, smoke_scope
from .config import TrainerConfig, TwoPhaseConfig
from .environment import describe_environment
from .history import TrainingHistory
from .loss import Loss
from .preset import LoaderConfig, Loaders, Preset, Run, train
from .ramp import linear_ramp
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
    "add_run_flags",
    "describe_environment",
    "linear_ramp",
    "load_checkpoint",
    "open_session",
    "run_dtype",
    "run_two_phase",
    "save_checkpoint",
    "smoke_scope",
    "train",
    "write_csv",
]
