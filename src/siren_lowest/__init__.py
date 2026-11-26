"""The lowest-eigenpair SIREN thread: models, losses, probe, presets. See README.md."""

from .losses import ChiralFSMLoss, NambuFSMLoss, PinnedFSMLoss, SemiSupervisedFSMLoss
from .models import (
    ChiralToBdGAdapter,
    RayleighEnergyAdapter,
    SirenPINN,
    SirenPINNChiral,
    SirenPINNNambuFolded,
)
from .presets import Chiral, EigenpairPreset, Nambu, SemiSupervised, Structural
from .probes import BdGEvaluationProbe

__all__ = [
    "BdGEvaluationProbe",
    "Chiral",
    "ChiralFSMLoss",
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
    "SirenPINNNambuFolded",
    "Structural",
]
