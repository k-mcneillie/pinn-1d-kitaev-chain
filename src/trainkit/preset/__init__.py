"""Presets and the one generic ``train``."""

from __future__ import annotations

from .config import LoaderConfig
from .device import make_accelerator, needs_cpu, train_device
from .interface import Preset
from .model import Loaders, Run, collocation_loaders
from .train import default_dtype, default_output_root, train

__all__ = [
    "LoaderConfig",
    "Loaders",
    "Preset",
    "Run",
    "collocation_loaders",
    "default_dtype",
    "default_output_root",
    "make_accelerator",
    "needs_cpu",
    "train",
    "train_device",
]
