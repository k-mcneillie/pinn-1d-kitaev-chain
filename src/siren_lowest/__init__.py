"""The lowest-eigenpair SIREN thread: models, losses, probe, presets. See README.md."""

from __future__ import annotations

from .losses import ChiralFSMLoss, NambuFSMLoss, PinnedFSMLoss, SemiSupervisedFSMLoss
from .models import (
    ChiralToBdGAdapter,
    RayleighEnergyAdapter,
    SirenPINN,
    SirenPINNChiral,
    SirenPINNChiralSymmetrised,
    SirenPINNNambuFolded,
)
from .presets import (
    Chiral,
    ChiralSymmetrised,
    EigenpairPreset,
    Nambu,
    SemiSupervised,
    Structural,
)
from .probes import BdGEvaluationProbe

__all__ = [
    "BdGEvaluationProbe",
    "Chiral",
    "ChiralFSMLoss",
    "ChiralSymmetrised",
    "ChiralToBdGAdapter",
    "EigenpairPreset",
    "Nambu",
    "NambuFSMLoss",
    "PinnedFSMLoss",
    "RayleighEnergyAdapter",
    "SemiSupervised",
    "SemiSupervisedFSMLoss",
    "SirenPINN",
    "SirenPINNChiral",
    "SirenPINNChiralSymmetrised",
    "SirenPINNNambuFolded",
    "Structural",
]
