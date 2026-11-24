"""Approaches the study tried and set aside.

Nothing in the four-model comparison uses this package. It is kept so the
negative results the study reports stay reproducible.

- :mod:`~siren_lowest.explorations.dual_head`: a SIREN with separate energy and
  eigenvector heads. Superseded by taking the energy as the Rayleigh quotient
  of the predicted state (:class:`siren_lowest.models.SirenPINN`). Its loss,
  :class:`~siren_lowest.explorations.dual_head.SemiSupervisedLoss`, is superseded
  by :class:`siren_lowest.losses.SemiSupervisedFSMLoss`.
"""

from .dual_head import SemiSupervisedLoss, SirenPINNDualHead

__all__ = ["SemiSupervisedLoss", "SirenPINNDualHead"]
