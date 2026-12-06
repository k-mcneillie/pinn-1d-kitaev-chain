"""The study's four models and their controls as ``trainkit`` presets. See README.md."""

from __future__ import annotations

from .chiral import Chiral
from .chiral_symmetrised import ChiralSymmetrised
from .interface import EigenpairPreset
from .nambu import Nambu
from .semi_supervised import SemiSupervised
from .structural import Structural

__all__ = [
    "Chiral",
    "ChiralSymmetrised",
    "EigenpairPreset",
    "Nambu",
    "SemiSupervised",
    "Structural",
]
