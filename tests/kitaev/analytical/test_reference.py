"""Tests for kitaev.analytical.reference."""

from __future__ import annotations

import numpy as np
import pytest

from kitaev.analytical import (
    KitaevChainHamiltonian,
    edge_weight,
    exact_reference,
    exact_spectrum,
    subspace_fidelity,
)

N_SITES = 6


@pytest.fixture
def hamiltonian() -> KitaevChainHamiltonian:
    return KitaevChainHamiltonian(n_sites=N_SITES, hopping=1.0, pairing=0.5)


def test_shapes(hamiltonian) -> None:
    ref = exact_reference(hamiltonian, np.linspace(-4.0, 4.0, 9))

    assert ref.energy.shape == (9,)
    assert ref.edge_weight.shape == (9,)
    assert ref.near_zero.shape == (9, 2 * N_SITES, 2)


@pytest.mark.parametrize("mu", [-3.0, -0.5, 0.0, 1.0, 2.5])
def test_matches_direct_diagonalisation(hamiltonian, mu: float) -> None:
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian.build(mu))
    ground = eigenvectors[:, N_SITES]

    ref = exact_reference(hamiltonian, np.array([mu]), n_edge_sites=1)

    assert ref.energy[0] == pytest.approx(eigenvalues[N_SITES])
    assert ref.energy[0] >= 0.0
    assert ref.edge_weight[0] == pytest.approx(edge_weight(ground, 1))
    # The near-zero pair spans the lowest non-negative state and its
    # particle-hole partner, so the ground state lies wholly inside it.
    assert np.linalg.norm(ref.near_zero[0].T @ ground) == pytest.approx(1.0)


def test_exact_spectrum_shapes(hamiltonian) -> None:
    grid = np.linspace(-4.0, 4.0, 9)

    values = exact_spectrum(hamiltonian, grid)
    vectors_values, vectors = exact_spectrum(hamiltonian, grid, eigenvectors=True)

    assert values.shape == (9, 2 * N_SITES)
    assert vectors_values.shape == (9, 2 * N_SITES)
    assert vectors.shape == (9, 2 * N_SITES, 2 * N_SITES)
    assert values.dtype == np.float64


def test_exact_spectrum_is_sorted_and_particle_hole_symmetric(hamiltonian) -> None:
    values = exact_spectrum(hamiltonian, np.linspace(-4.0, 4.0, 17))

    assert np.all(np.diff(values, axis=1) >= 0.0)
    # Every +E has a -E partner, so the reversed, negated spectrum is itself.
    np.testing.assert_allclose(values, -values[:, ::-1], atol=1e-12)


def test_exact_spectrum_matches_direct_eigh(hamiltonian) -> None:
    grid = np.array([-2.5, 0.0, 0.7, 3.0])

    values = exact_spectrum(hamiltonian, grid)
    vector_values, vectors = exact_spectrum(hamiltonian, grid, eigenvectors=True)

    # Each row is the same single-matrix LAPACK call, so it matches exactly.
    for i, mu in enumerate(grid):
        h = hamiltonian.build(float(mu))
        expected_values, expected_vectors = np.linalg.eigh(h)
        assert np.array_equal(values[i], np.linalg.eigvalsh(h))
        assert np.array_equal(vector_values[i], expected_values)
        assert np.array_equal(vectors[i], expected_vectors)
        # The columns are eigenvectors: H v = E v.
        np.testing.assert_allclose(h @ vectors[i], vectors[i] * values[i], atol=1e-12)


def test_exact_spectrum_flattens_the_grid_and_accepts_an_empty_one(
    hamiltonian,
) -> None:
    column = exact_spectrum(hamiltonian, np.array([[0.5], [1.5]]))

    assert np.array_equal(column, exact_spectrum(hamiltonian, [0.5, 1.5]))
    assert exact_spectrum(hamiltonian, []).shape == (0, 2 * N_SITES)


def test_subspace_fidelity_is_the_projected_norm(hamiltonian) -> None:
    near_zero = exact_reference(hamiltonian, np.array([0.5, 3.0])).near_zero
    rng = np.random.default_rng(0)
    psi = rng.standard_normal((2, 2 * N_SITES))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)

    fidelity = subspace_fidelity(near_zero, psi)

    expected = [np.linalg.norm(near_zero[g].T @ psi[g]) for g in range(2)]
    assert fidelity.shape == (2,)
    assert np.allclose(fidelity, expected, rtol=0, atol=1e-15)


def test_subspace_fidelity_clamps_rounding_past_one(hamiltonian) -> None:
    near_zero = exact_reference(hamiltonian, np.array([0.5, 1.0])).near_zero
    long_psi = (1.0 + 1e-7) * near_zero[..., 1]  # float32-sized rounding excess

    infidelity = 1.0 - subspace_fidelity(near_zero, long_psi)

    assert np.all(infidelity == 0.0)
