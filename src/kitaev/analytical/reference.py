"""Exact-diagonalisation reference that model predictions are scored against."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .hamiltonian import KitaevChainHamiltonian, edge_weight


class ExactReference(NamedTuple):
    """Exact low-energy reference over a mu grid; see :func:`exact_reference`."""

    energy: np.ndarray
    edge_weight: np.ndarray
    near_zero: np.ndarray


def exact_reference(
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: np.ndarray,
    n_edge_sites: int = 2,
) -> ExactReference:
    """Diagonalise ``H(mu)`` at each grid point and keep what the metrics need.

    The single exact reference behind the training probe and the spectral
    sweep, so both score a model against the same quantities.

    Args:
        hamiltonian: The Hamiltonian to diagonalise.
        mu_grid: 1D array of chemical-potential values.
        n_edge_sites: Sites counted at each end of the chain for the edge
            weight.

    Returns:
        ``energy``, the lowest non-negative eigenvalue, shape ``(n_mu,)``;
        ``edge_weight``, that eigenvector's edge weight, shape ``(n_mu,)``;
        and ``near_zero``, the two eigenvectors of smallest ``|E|``, shape
        ``(n_mu, 2N, 2)``. Their span is well defined even where the pair is
        degenerate and ``eigh`` returns an arbitrary basis of it.
    """
    n_sites = hamiltonian.n_sites
    n_mu = len(mu_grid)
    energy = np.zeros(n_mu)
    weight = np.zeros(n_mu)
    near_zero = np.zeros((n_mu, 2 * n_sites, 2))
    for i, mu in enumerate(mu_grid):
        eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian.build(float(mu)))
        energy[i] = eigenvalues[n_sites]
        weight[i] = edge_weight(eigenvectors[:, n_sites], n_edge_sites)
        near_zero[i] = eigenvectors[:, np.argsort(np.abs(eigenvalues))[:2]]
    return ExactReference(energy, weight, near_zero)
