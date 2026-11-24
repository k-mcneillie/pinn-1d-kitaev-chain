"""Tests for kitaev.analytical.reference."""

from __future__ import annotations

import numpy as np
import pytest

from kitaev.analytical import KitaevChainHamiltonian, edge_weight, exact_reference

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
