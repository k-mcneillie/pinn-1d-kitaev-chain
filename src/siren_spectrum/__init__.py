"""The full-spectrum SIREN thread: model, loss, probe and preset."""

from __future__ import annotations

from .loss import ChiralSVDLoss
from .presets import ChiralSVD, ChiralSVDSymmetrised
from .probes import SpectrumEvaluationProbe
from .residuals import chiral_svd_pointwise_residual
from .sigma_source import SigmaSource
from .siren_chiral_full import ChiralFullToBdGAdapter, SirenPINNChiralFull
from .siren_chiral_full_symmetrised import SirenPINNChiralFullSymmetrised

__all__ = [
    "ChiralFullToBdGAdapter",
    "ChiralSVD",
    "ChiralSVDLoss",
    "ChiralSVDSymmetrised",
    "SigmaSource",
    "SirenPINNChiralFull",
    "SirenPINNChiralFullSymmetrised",
    "SpectrumEvaluationProbe",
    "chiral_svd_pointwise_residual",
]
