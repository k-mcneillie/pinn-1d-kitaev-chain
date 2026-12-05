"""Presets and the one generic ``train``. See README.md."""

from __future__ import annotations

from .config import LoaderConfig
from .interface import Preset
from .model import Loaders, Run
from .train import default_dtype, default_output_root, train

__all__ = [
    "LoaderConfig",
    "Loaders",
    "Preset",
    "Run",
    "default_dtype",
    "default_output_root",
    "train",
]
