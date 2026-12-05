"""Post-training evaluation sweeps against exact diagonalisation.

Each compares a trained ``(E, psi)`` model with the same Hamiltonian, diagonalised.

See README.md, Design notes: Sweeps against exact diagonalisation.
"""

from __future__ import annotations

from .model import (
    LowSpectrumSweep,
    ModelErrorBand,
    MuReflectionSweep,
    SeedDensitySweep,
    SpectralSweep,
    WavefunctionSweep,
)
from .spectral import (
    build_model_error_band,
    fsm_convergence_floor,
    model_dtype,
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
from .svd_metrics import det_sign_agreement, near_zero_criteria
from .wavefunctions import (
    near_zero_pair_density,
    predicted_pair_density,
    sweep_seed_densities,
    sweep_wavefunction_grid,
    sweep_wavefunctions,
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
    "build_model_error_band",
    "det_sign_agreement",
    "frame_dispersions",
    "fsm_convergence_floor",
    "model_dtype",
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
    "sweep_wavefunctions",
]
