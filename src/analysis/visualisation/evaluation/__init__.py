"""Post-training evaluation sweeps against exact diagonalisation.

Each compares a trained ``(E, psi)`` model with the same Hamiltonian, diagonalised.
"""

from __future__ import annotations

from .model import (
    LowSpectrumSweep,
    ModelErrorBand,
    MuReflectionSweep,
    SeedDensitySweep,
    SpectralSweep,
    WavefunctionSweep,
    shared_transition,
)
from .spectral import (
    build_model_error_band,
    fsm_convergence_floor,
    mean_variance_residual,
    model_dtype,
    predict_eigenpair,
    sweep_low_spectrum,
    sweep_mu_reflection,
    sweep_spectrum,
)
from .svd import (
    MajoranaDensitySweep,
    SVDSpectrumSweep,
    frame_dispersions,
    sweep_majorana_densities,
    sweep_svd_spectrum,
)
from .svd_metrics import det_sign_agreement, lowest_pair_metrics, near_zero_criteria
from .wavefunctions import (
    near_zero_pair_density,
    positive_branch,
    predicted_pair_density,
    sweep_seed_densities,
    sweep_wavefunction_grid,
)

__all__ = [
    "LowSpectrumSweep",
    "MajoranaDensitySweep",
    "ModelErrorBand",
    "MuReflectionSweep",
    "SeedDensitySweep",
    "SpectralSweep",
    "SVDSpectrumSweep",
    "WavefunctionSweep",
    "shared_transition",
    "build_model_error_band",
    "det_sign_agreement",
    "frame_dispersions",
    "lowest_pair_metrics",
    "fsm_convergence_floor",
    "mean_variance_residual",
    "model_dtype",
    "positive_branch",
    "predict_eigenpair",
    "near_zero_criteria",
    "near_zero_pair_density",
    "predicted_pair_density",
    "sweep_low_spectrum",
    "sweep_majorana_densities",
    "sweep_mu_reflection",
    "sweep_seed_densities",
    "sweep_spectrum",
    "sweep_svd_spectrum",
    "sweep_wavefunction_grid",
]
