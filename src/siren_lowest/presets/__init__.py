"""The four models of the study as presets for ``trainkit.train``. See README.md."""

from .chiral import Chiral
from .interface import EigenpairPreset
from .nambu import Nambu
from .semi_supervised import SemiSupervised
from .structural import Structural

__all__ = [
    "Chiral",
    "EigenpairPreset",
    "Nambu",
    "SemiSupervised",
    "Structural",
]
