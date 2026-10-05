"""Approaches the study tried and set aside.

Nothing in the four-model comparison uses this package. It is kept so the
negative results the study reports stay reproducible.

- :mod:`~kitaev.explorations.dual_head`: a SIREN with separate energy and
  eigenvector heads. Superseded by taking the energy as the Rayleigh quotient
  of the predicted state (:class:`kitaev.models.SirenPINN`).
"""

from .dual_head import SirenPINNDualHead

__all__ = ["SirenPINNDualHead"]
