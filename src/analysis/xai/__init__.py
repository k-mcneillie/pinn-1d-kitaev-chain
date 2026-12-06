"""Interpretability pipeline for the Kitaev-chain PINN study.

See README.md, Design notes: The pipeline.
"""

from __future__ import annotations

from .conditioning import ConditioningSweep, sweep_conditioning
from .dispersion import SeedDispersion, sweep_seed_dispersion
from .figures import (
    plot_conditioning,
    plot_residual_field,
    plot_seed_dispersion,
    plot_transparency_axis,
)
from .internalisation import KITAEV_PROFILES, InternalisationProfile
from .loading import load_seed_checkpoints, psi_only, read_comparison_errors
from .report import XaiAnalysis, save_xai_report, shared_dispersion_ylim
from .residual_field import ResidualField, sweep_residual_field

__all__ = [
    "ConditioningSweep",
    "sweep_conditioning",
    "SeedDispersion",
    "sweep_seed_dispersion",
    "ResidualField",
    "sweep_residual_field",
    "InternalisationProfile",
    "KITAEV_PROFILES",
    "read_comparison_errors",
    "load_seed_checkpoints",
    "psi_only",
    "plot_transparency_axis",
    "plot_conditioning",
    "plot_seed_dispersion",
    "plot_residual_field",
    "XaiAnalysis",
    "save_xai_report",
    "shared_dispersion_ylim",
]
