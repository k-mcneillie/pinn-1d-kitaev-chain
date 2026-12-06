"""Tests for analysis.visualisation.evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from analysis.visualisation.evaluation import (
    build_model_error_band,
    fsm_convergence_floor,
    sweep_low_spectrum,
    sweep_mu_reflection,
    sweep_spectrum,
    sweep_wavefunction_grid,
    sweep_wavefunctions,
)
from kitaev import Problem
from kitaev.analytical import KitaevChainHamiltonian
from siren_lowest import RayleighEnergyAdapter, SirenPINN

N_SITES = 6  # large enough that the default n_edge_sites=2 windows don't overlap


@pytest.fixture
def hamiltonian() -> KitaevChainHamiltonian:
    return KitaevChainHamiltonian(n_sites=N_SITES, hopping=1.0, pairing=0.5)


@pytest.fixture
def e_psi_model() -> RayleighEnergyAdapter:
    model = SirenPINN(n_sites=2 * N_SITES, hidden_features=8, hidden_layers=1)
    return RayleighEnergyAdapter(model, Problem(n_sites=N_SITES))


def test_sweep_spectrum_edge_weight_matches_manual_diagonalisation(
    e_psi_model, hamiltonian
) -> None:
    sweep = sweep_spectrum(e_psi_model, hamiltonian, np.array([0.7]))

    psi = np.linalg.eigh(hamiltonian.build(0.7))[1][:, N_SITES]
    edge_sites = np.array([0, 1, N_SITES - 2, N_SITES - 1])  # default n_edge_sites=2
    expected = (psi[:N_SITES][edge_sites] ** 2).sum() + (
        psi[N_SITES:][edge_sites] ** 2
    ).sum()

    assert sweep.edge_weight_exact[0] == pytest.approx(expected)


def test_sweep_spectrum_edge_weight_pred_is_bounded_by_normalisation(
    e_psi_model, hamiltonian
) -> None:
    sweep = sweep_spectrum(e_psi_model, hamiltonian, np.linspace(-3, 3, 20))

    # A unit-norm psi_pred puts at most all of its weight on the edge sites.
    assert np.all(sweep.edge_weight_pred >= 0.0)
    assert np.all(sweep.edge_weight_pred <= 1.0 + 1e-5)


def test_sweep_wavefunctions_shapes_and_probability_normalisation(
    e_psi_model, hamiltonian
) -> None:
    probe_mus = [-2.5, 0.0, 1.5]

    sweep = sweep_wavefunctions(e_psi_model, hamiltonian, probe_mus)

    assert sweep.probe_mus == probe_mus
    assert sweep.sites.shape == (N_SITES,)
    for array in (
        sweep.particle_exact,
        sweep.hole_exact,
        sweep.particle_pred,
        sweep.hole_pred,
    ):
        assert array.shape == (3, N_SITES)

    # Exact eigenvectors are unit-normalised, as are model predictions
    # (SirenPINN L2-normalises psi_pred), so particle + hole
    # probability must sum to 1 across the full (2N-dim) vector for each row.
    total_exact = sweep.particle_exact.sum(axis=1) + sweep.hole_exact.sum(axis=1)
    total_pred = sweep.particle_pred.sum(axis=1) + sweep.hole_pred.sum(axis=1)
    assert total_exact == pytest.approx(np.ones(3), abs=1e-6)
    assert total_pred == pytest.approx(np.ones(3), abs=1e-5)


def test_sweep_spectrum_shapes_error_and_fidelity(e_psi_model, hamiltonian) -> None:
    mu_grid = np.linspace(-3, 3, 15)

    sweep = sweep_spectrum(e_psi_model, hamiltonian, mu_grid)

    for array in (
        sweep.energy_exact,
        sweep.energy_pred,
        sweep.abs_error,
        sweep.edge_weight_pred,
        sweep.subspace_fidelity,
    ):
        assert array.shape == (15,)
    # energy_exact must match a direct diagonalisation.
    expected = np.array(
        [np.linalg.eigvalsh(hamiltonian.build(float(m)))[N_SITES] for m in mu_grid]
    )
    assert sweep.energy_exact == pytest.approx(expected)
    manual_error = np.abs(sweep.energy_pred - sweep.energy_exact)
    assert sweep.abs_error == pytest.approx(manual_error)
    # ||P psi|| for a unit psi and a rank-2 projector is in [0, 1].
    assert np.all(sweep.subspace_fidelity >= 0.0)
    assert np.all(sweep.subspace_fidelity <= 1.0 + 1e-6)
    assert sweep.transition == pytest.approx(2.0)


def test_sweep_wavefunction_grid_manifold_density_is_topological_only(
    e_psi_model, hamiltonian
) -> None:
    probe_mus = [-3.0, 0.5, 3.0]  # trivial, topological, trivial

    sweep = sweep_wavefunction_grid(e_psi_model, hamiltonian, probe_mus)

    assert sweep.manifold_density.shape == (3, 2, N_SITES)
    assert np.isnan(sweep.manifold_density[0]).all()  # |mu| > 2t
    assert np.isfinite(sweep.manifold_density[1]).all()  # |mu| < 2t
    assert np.isnan(sweep.manifold_density[2]).all()
    # rho sums to 2 over the full 2N vector where it is defined.
    assert sweep.manifold_density[1].sum() == pytest.approx(2.0, abs=1e-6)
    assert sweep.branch is not None and len(sweep.branch) == 3
    assert set(sweep.branch) <= {"keep", "Xi-flip"}


def test_sweep_mu_reflection_shapes_and_non_negative_diff(e_psi_model) -> None:
    sweep = sweep_mu_reflection(e_psi_model, mu_max=4.0, n_points=50)

    assert sweep.mu_half.shape == (50,)
    assert sweep.energy_pos.shape == (50,)
    assert sweep.energy_neg.shape == (50,)
    assert sweep.mu_half[0] == 0.0 and sweep.mu_half[-1] == pytest.approx(4.0)
    assert sweep.max_abs_diff >= 0.0


class _EnergyOf(torch.nn.Module):
    """An ``(E, psi)`` model whose energy is ``fn(mu)``; ``psi`` is unused."""

    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.fn(x.reshape(-1)), torch.zeros(x.shape[0], 2 * N_SITES)


def test_sweep_mu_reflection_is_zero_for_an_even_energy() -> None:
    sweep = sweep_mu_reflection(_EnergyOf(lambda mu: mu**2), n_points=200)

    assert sweep.max_abs_diff == 0.0


def test_sweep_mu_reflection_is_the_largest_parity_violation() -> None:
    # ||mu + 1| - |1 - mu|| on [0, 4] peaks at mu = 4: |5 - 3| = 2.
    sweep = sweep_mu_reflection(_EnergyOf(lambda mu: mu + 1.0), n_points=200)

    assert sweep.max_abs_diff == pytest.approx(2.0)


def test_sweep_low_spectrum_levels_are_distinct_and_match_diagonalisation(
    hamiltonian,
) -> None:
    mu_grid = np.linspace(-3, 3, 9)

    low = sweep_low_spectrum(hamiltonian, mu_grid, n_levels=3)

    assert low.levels.shape == (9, 3)
    assert low.transition == pytest.approx(2.0)
    # ascending, non-negative, distinct (the +- pair is folded out)
    assert np.all(np.diff(low.levels, axis=1) >= -1e-9)
    assert np.all(low.levels >= 0.0)
    mid = len(mu_grid) // 2
    expected = np.linalg.eigvalsh(hamiltonian.build(0.0))[N_SITES : N_SITES + 3]
    assert low.levels[mid] == pytest.approx(expected)
    # sigma_1 is far smaller than sigma_2 deep in the topological phase
    assert low.levels[mid, 0] < 0.1 * low.levels[mid, 1]
    # and much smaller than sigma_1 out in the trivial phase
    assert low.levels[mid, 0] < low.levels[0, 0]


def test_build_model_error_band_reduces_over_seeds(e_psi_model, hamiltonian) -> None:
    mu_grid = np.linspace(-3, 3, 12)
    sweeps = [
        sweep_spectrum(e_psi_model, hamiltonian, mu_grid),
        sweep_spectrum(e_psi_model, hamiltonian, mu_grid),
    ]

    band = build_model_error_band("dual", sweeps)

    assert band.n_seeds == 2
    assert band.mu.shape == band.abs_error_median.shape == (12,)
    assert np.all(band.abs_error_lo <= band.abs_error_hi + 1e-12)
    assert len(band.mae_trivial) == len(band.mae_topological) == 2
    # identical sweeps -> a zero-width band
    assert band.abs_error_lo == pytest.approx(band.abs_error_hi)


def test_build_model_error_band_rejects_empty() -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_model_error_band("x", [])


def test_fsm_convergence_floor_matches_mean_lowest_eigenvalue_squared(
    hamiltonian,
) -> None:
    mu_samples = np.linspace(-4, 4, 21)

    floor = fsm_convergence_floor(hamiltonian, mu_samples)
    chiral_floor = fsm_convergence_floor(hamiltonian, mu_samples, factor=2.0)

    e1 = np.array(
        [np.linalg.eigvalsh(hamiltonian.build(float(m)))[N_SITES] for m in mu_samples]
    )
    assert floor == pytest.approx(float(np.mean(e1**2)))
    assert chiral_floor == pytest.approx(2.0 * floor)


def test_fsm_convergence_floor_divides_by_components_and_weights_points(
    hamiltonian,
) -> None:
    mu_samples = np.array([0.5, 3.5])
    weights = np.array([3.0, 1.0])
    e1 = np.array(
        [np.linalg.eigvalsh(hamiltonian.build(float(m)))[N_SITES] for m in mu_samples]
    )

    floor = fsm_convergence_floor(
        hamiltonian, mu_samples, factor=2.0, components=N_SITES, weights=weights
    )

    expected = 2.0 * float(np.average(e1**2, weights=weights)) / N_SITES
    assert floor == pytest.approx(expected)


def test_fsm_convergence_floor_rejects_non_positive_components(hamiltonian) -> None:
    with pytest.raises(ValueError, match="components"):
        fsm_convergence_floor(hamiltonian, np.array([1.0]), components=0)
