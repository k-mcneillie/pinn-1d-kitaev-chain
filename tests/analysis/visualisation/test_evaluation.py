"""Tests for analysis.visualisation.evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from analysis.visualisation.evaluation import (
    build_model_error_band,
    fsm_convergence_floor,
    mean_variance_residual,
    near_zero_pair_density,
    positive_branch,
    predict_eigenpair,
    sweep_low_spectrum,
    sweep_mu_reflection,
    sweep_spectrum,
    sweep_wavefunction_grid,
)
from kitaev import Problem
from kitaev.analytical import KitaevChainHamiltonian, exact_reference, exact_spectrum
from siren_lowest import RayleighEnergyAdapter, SirenPINN

N_SITES = 6  # large enough that the default n_edge_sites=2 windows don't overlap


@pytest.fixture
def hamiltonian() -> KitaevChainHamiltonian:
    return KitaevChainHamiltonian(n_sites=N_SITES, hopping=1.0, pairing=0.5)


@pytest.fixture
def e_psi_model() -> RayleighEnergyAdapter:
    model = SirenPINN(n_sites=N_SITES, hidden_features=8, hidden_layers=1)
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


def test_sweep_wavefunction_grid_shapes_and_probability_normalisation(
    e_psi_model, hamiltonian
) -> None:
    probe_mus = [-2.5, 0.0, 1.5]

    sweep = sweep_wavefunction_grid(e_psi_model, hamiltonian, probe_mus)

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


def test_sweep_wavefunction_grid_records_one_branch_per_probe(
    e_psi_model, hamiltonian
) -> None:
    probe_mus = [-3.0, 0.5, 3.0]  # trivial, topological, trivial

    sweep = sweep_wavefunction_grid(e_psi_model, hamiltonian, probe_mus)

    assert sweep.branch is not None and len(sweep.branch) == 3
    assert sweep.branch[1] == "keep"  # topological: never flipped
    assert set(sweep.branch) <= {"keep", "Xi-flip"}


class _ExactModel(torch.nn.Module):
    """Returns the exact lowest non-negative eigenvector, optionally Xi-swapped."""

    def __init__(self, hamiltonian: KitaevChainHamiltonian, *, swapped: bool) -> None:
        super().__init__()
        self.hamiltonian, self.swapped = hamiltonian, swapped

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.hamiltonian.n_sites
        rows = []
        for mu in x.flatten().tolist():
            psi = np.linalg.eigh(self.hamiltonian.build(mu))[1][:, n]
            rows.append(np.concatenate([psi[n:], psi[:n]]) if self.swapped else psi)
        return x, torch.tensor(np.array(rows), dtype=x.dtype)


def test_sweep_wavefunction_grid_picks_the_positive_branch_without_labels(
    hamiltonian,
) -> None:
    probe_mus = [-3.0, 3.0]  # trivial phase, where the branch is a real choice

    plain = sweep_wavefunction_grid(
        _ExactModel(hamiltonian, swapped=False), hamiltonian, probe_mus
    )
    swapped = sweep_wavefunction_grid(
        _ExactModel(hamiltonian, swapped=True), hamiltonian, probe_mus
    )

    assert plain.branch == ["keep", "keep"]
    assert swapped.branch == ["Xi-flip", "Xi-flip"]
    np.testing.assert_allclose(swapped.particle_pred, swapped.particle_exact, atol=1e-8)
    np.testing.assert_allclose(swapped.hole_pred, swapped.hole_exact, atol=1e-8)


def test_sweep_mu_reflection_shapes_and_non_negative_diff(
    e_psi_model, hamiltonian
) -> None:
    sweep = sweep_mu_reflection(e_psi_model, hamiltonian, mu_max=4.0, n_points=50)

    assert sweep.mu_half.shape == (50,)
    assert sweep.energy_pos.shape == (50,)
    assert sweep.energy_neg.shape == (50,)
    assert sweep.mu_half[0] == 0.0 and sweep.mu_half[-1] == pytest.approx(4.0)
    assert sweep.max_abs_diff >= 0.0
    assert sweep.transition == hamiltonian.transition == 2.0


class _EnergyOf(torch.nn.Module):
    """An ``(E, psi)`` model whose energy is ``fn(mu)``; ``psi`` is unused."""

    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.fn(x.reshape(-1)), torch.zeros(x.shape[0], 2 * N_SITES)


def test_sweep_mu_reflection_is_zero_for_an_even_energy(hamiltonian) -> None:
    sweep = sweep_mu_reflection(_EnergyOf(lambda mu: mu**2), hamiltonian, n_points=200)

    assert sweep.max_abs_diff == 0.0


def test_sweep_mu_reflection_is_the_largest_parity_violation(hamiltonian) -> None:
    # ||mu + 1| - |1 - mu|| on [0, 4] peaks at mu = 4: |5 - 3| = 2.
    sweep = sweep_mu_reflection(
        _EnergyOf(lambda mu: mu + 1.0), hamiltonian, n_points=200
    )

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


def test_positive_branch_never_flips_in_the_topological_phase(hamiltonian) -> None:
    n = N_SITES
    for mu in (-1.5, 0.0, 0.5, 1.9):
        psi = np.linalg.eigh(hamiltonian.build(mu))[1][:, n]
        swapped = np.concatenate([psi[n:], psi[:n]])
        for candidate in (psi, swapped):
            out, flipped = positive_branch(candidate, hamiltonian, mu)
            assert not flipped
            assert out is candidate


def test_positive_branch_returns_the_non_negative_rayleigh_branch(hamiltonian) -> None:
    n = N_SITES
    for mu in (-3.0, 3.0):
        psi = np.linalg.eigh(hamiltonian.build(mu))[1][:, n]
        swapped = np.concatenate([psi[n:], psi[:n]])
        out, flipped = positive_branch(swapped, hamiltonian, mu)
        assert flipped
        np.testing.assert_allclose(out, psi)
        out, flipped = positive_branch(psi, hamiltonian, mu)
        assert not flipped


def test_predict_eigenpair_returns_unit_rows_and_flat_energy(e_psi_model) -> None:
    energy, psi = predict_eigenpair(e_psi_model, np.linspace(-3, 3, 7))

    assert energy.shape == (7,)
    assert psi.shape == (7, 2 * N_SITES)
    np.testing.assert_allclose(np.linalg.norm(psi, axis=1), 1.0, atol=1e-6)


def test_mean_variance_residual_vanishes_on_exact_eigenvectors(hamiltonian) -> None:
    mu_grid = np.linspace(-3.0, 3.0, 9)
    exact = _ExactModel(hamiltonian, swapped=False)
    swapped = _ExactModel(hamiltonian, swapped=True)

    # Xi psi is an eigenvector of H at -E, so the swapped branch also vanishes.
    assert mean_variance_residual(exact, hamiltonian, mu_grid) == pytest.approx(
        0.0, abs=1e-10
    )
    assert mean_variance_residual(swapped, hamiltonian, mu_grid) == pytest.approx(
        0.0, abs=1e-10
    )


def test_mean_variance_residual_matches_the_definition(
    e_psi_model, hamiltonian
) -> None:
    mu_grid = np.array([-2.0, 0.3, 1.7])
    _, psi = predict_eigenpair(e_psi_model, mu_grid)

    expected = 0.0
    for mu, row in zip(mu_grid, psi.astype(np.float64), strict=True):
        h = hamiltonian.build(float(mu))
        r = h @ row - (row @ h @ row) * row
        expected += r @ r / len(mu_grid)

    assert mean_variance_residual(e_psi_model, hamiltonian, mu_grid) == pytest.approx(
        expected
    )


def test_near_zero_pair_density_is_the_projector_diagonal_of_the_two_smallest(
    hamiltonian,
) -> None:
    mu = np.linspace(-4.0, 4.0, 9)
    eigenvalues, eigenvectors = exact_spectrum(hamiltonian, mu, eigenvectors=True)

    particle, hole = near_zero_pair_density(exact_reference(hamiltonian, mu).near_zero)

    for i in range(mu.size):
        near = eigenvectors[i][:, np.argsort(np.abs(eigenvalues[i]))[:2]]
        np.testing.assert_allclose(
            particle[i], (near[:N_SITES] ** 2).sum(axis=1), atol=1e-12
        )
        np.testing.assert_allclose(
            hole[i], (near[N_SITES:] ** 2).sum(axis=1), atol=1e-12
        )
    assert particle.shape == hole.shape == (mu.size, N_SITES)
