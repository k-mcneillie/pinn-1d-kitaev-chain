"""The operator models of the study as presets for ``trainkit.train``. See README.md."""

from __future__ import annotations

from .config import Functional, Objective, Refinement, Supervised
from .deeponet import DeepONet
from .fno import FNO
from .interface import OperatorPreset
from .two_scale_fno import TwoScaleFNO

__all__ = [
    "FNO",
    "DeepONet",
    "Functional",
    "Objective",
    "OperatorPreset",
    "Refinement",
    "Supervised",
    "TwoScaleFNO",
]
