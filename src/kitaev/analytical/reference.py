"""Exact-diagonalisation reference that model predictions are scored against."""

from __future__ import annotations

from typing import Literal, NamedTuple, overload

import numpy as np
import numpy.typing as npt

from .hamiltonian import KitaevChainHamiltonian, edge_weight


@overload
def exact_spectrum(
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.ArrayLike,
    *,
    eigenvectors: Literal[False] = False,
) -> np.ndarray: ...


@overload
def exact_spectrum(
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.ArrayLike,
    *,
    eigenvectors: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def exact_spectrum(
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.ArrayLike,
    *,
    eigenvectors: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Diagonalise ``H(mu)`` at every point of a mu grid.

    See README.md, Design notes: The exact spectrum.

    Args:
        hamiltonian: The Hamiltonian to diagonalise.
        mu_grid: Chemical-potential values, any shape; flattened to
            ``(n_mu,)``.
        eigenvectors: Also return the eigenvectors (``numpy.linalg.eigh``);
            otherwise only the eigenvalues (``numpy.linalg.eigvalsh``).

    Returns:
        The eigenvalues in ascending order, shape ``(n_mu, 2N)``, float64.
        With ``eigenvectors=True``, the pair ``(eigenvalues, eigenvectors)``,
        the eigenvectors as columns, shape ``(n_mu, 2N, 2N)``.
    """
    mu = np.asarray(mu_grid, dtype=float).reshape(-1)
    dim = hamiltonian.dim
    values = np.empty((mu.size, dim))
    if not eigenvectors:
        for i, value in enumerate(mu):
            values[i] = np.linalg.eigvalsh(hamiltonian.build(float(value)))
        return values
    vectors = np.empty((mu.size, dim, dim))
    for i, value in enumerate(mu):
        values[i], vectors[i] = np.linalg.eigh(hamiltonian.build(float(value)))
    return values, vectors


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
    eigenvalues, eigenvectors = exact_spectrum(hamiltonian, mu_grid, eigenvectors=True)
    energy = eigenvalues[:, n_sites]
    weight = edge_weight(eigenvectors[:, :, n_sites], n_edge_sites)
    nearest = np.argsort(np.abs(eigenvalues), axis=-1)[:, None, :2]
    near_zero = np.take_along_axis(eigenvectors, nearest, axis=-1)
    return ExactReference(energy, weight, near_zero)


def subspace_fidelity(near_zero: np.ndarray, psi_unit: np.ndarray) -> np.ndarray:
    """Return ``||P psi||``, the norm of each ``psi`` projected onto its subspace.

    See README.md, Design notes: The exact reference.

    Args:
        near_zero: Orthonormal subspace bases, shape ``(n_mu, 2N, k)``, such as
            :attr:`ExactReference.near_zero`.
        psi_unit: Unit-norm predicted eigenvectors, shape ``(n_mu, 2N)``.

    Returns:
        The fidelity at each mu, clamped to ``[0, 1]``, shape ``(n_mu,)``;
        ``1 -`` it is the subspace infidelity.
    """
    projection = np.einsum("gij,gi->gj", near_zero, psi_unit)
    fidelity: np.ndarray = np.clip(np.linalg.norm(projection, axis=1), 0.0, 1.0)
    return fidelity


if __name__ == "__main__":
    hamiltonian = KitaevChainHamiltonian(n_sites=20)
    mu_grid = np.array([0.5, 3.0])  # one point in each phase
    spectrum = exact_spectrum(hamiltonian, mu_grid)
    reference = exact_reference(hamiltonian, mu_grid)
    print("lowest E:", reference.energy, "edge weight:", reference.edge_weight)
    assert spectrum.shape == (2, 40)
    assert np.allclose(spectrum, -spectrum[:, ::-1])  # the +-E pairing
    assert np.all(np.diff(spectrum, axis=1) >= 0)  # ascending
    assert reference.energy[0] < 1e-3 < reference.energy[1]  # a zero mode for |mu| < 2t
    assert reference.edge_weight[0] > reference.edge_weight[1]  # on the chain's ends
    assert reference.near_zero.shape == (2, 40, 2)
    # A zero mode just past unit norm, as float32 rounding can leave a prediction.
    long_psi = (1.0 + 1e-7) * reference.near_zero[..., 0]
    fidelity = subspace_fidelity(reference.near_zero, long_psi)
    assert np.all(fidelity == 1.0)  # clamped: the infidelity is 0, never negative
