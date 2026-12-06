"""The operator models and their eigenpair adapter. See README.md."""

from __future__ import annotations

from .adapter import OperatorToBdGAdapter
from .deeponet import ChiralDeepONet, ModifiedMLP
from .fno import ChiralFNO1d
from .fold import apply_mu_fold
from .two_scale_fno import TwoScaleFNO1d

__all__ = [
    "ChiralDeepONet",
    "ChiralFNO1d",
    "ModifiedMLP",
    "OperatorToBdGAdapter",
    "TwoScaleFNO1d",
    "apply_mu_fold",
]
