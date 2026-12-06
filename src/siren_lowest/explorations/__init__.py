"""Approaches the study tried and set aside. See README.md."""

from __future__ import annotations

from .dual_head import SirenPINNDualHead
from .semi_supervised_loss import SemiSupervisedLoss

__all__ = ["SemiSupervisedLoss", "SirenPINNDualHead"]
