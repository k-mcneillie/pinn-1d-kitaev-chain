"""The project's standard figures, in the shared house style."""

from __future__ import annotations

from .comparison import plot_model_comparison
from .scaling import plot_budget_plateau, plot_gauge_gap_scaling
from .seeds import (
    plot_seed_density_dispersion_maps,
    plot_seed_density_slices,
    plot_seed_edge_weight_envelope,
)
from .spectrum import (
    plot_eigenvector_agreement,
    plot_energy_sweep,
    plot_mu_reflection,
    plot_spectral_fan,
)
from .spectrum_svd import (
    plot_det_sign,
    plot_frame_reproducibility,
    plot_full_spectrum,
    plot_majorana_densities,
    plot_spectrum_convergence,
)
from .training import plot_loss_history, plot_probe_history
from .wavefunctions import (
    plot_pair_density_waterfall,
    plot_wavefunction_grid,
    plot_wavefunction_waterfall,
)

__all__ = [
    "plot_budget_plateau",
    "plot_det_sign",
    "plot_eigenvector_agreement",
    "plot_energy_sweep",
    "plot_frame_reproducibility",
    "plot_full_spectrum",
    "plot_gauge_gap_scaling",
    "plot_loss_history",
    "plot_majorana_densities",
    "plot_model_comparison",
    "plot_mu_reflection",
    "plot_pair_density_waterfall",
    "plot_probe_history",
    "plot_seed_density_dispersion_maps",
    "plot_seed_density_slices",
    "plot_seed_edge_weight_envelope",
    "plot_spectral_fan",
    "plot_spectrum_convergence",
    "plot_wavefunction_grid",
    "plot_wavefunction_waterfall",
]
