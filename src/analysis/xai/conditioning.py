"""Conditioning of the eigen-residual, as a function of the chemical potential.

See README.md, Design notes: Conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from kitaev import Problem
from kitaev.analytical import chiral_block, exact_spectrum

_VALID_BASES = ("nambu", "chiral")


@dataclass
class ConditioningSweep:
    """Residual-operator spectrum across a ``mu`` grid, for one basis.

    Attributes:
        mu: The chemical-potential grid swept over, shape ``(n_points,)``.
        sigma_min: The smallest non-zero gap in the residual operator at
            each ``mu`` (the spectral gap the loss relies on).
        sigma_max: The largest gap at each ``mu``.
        condition_number: ``sigma_max / sigma_min`` at each ``mu``.
        basis: Either ``"nambu"`` or ``"chiral"``.
        transition: The topological transition, ``2 * hopping``.
    """

    mu: npt.NDArray[np.float64]
    sigma_min: npt.NDArray[np.float64]
    sigma_max: npt.NDArray[np.float64]
    condition_number: npt.NDArray[np.float64]
    basis: str
    transition: float


def _nambu_gaps(
    mu_grid: npt.NDArray[np.float64], problem: Problem
) -> npt.NDArray[np.float64]:
    """Absolute distances ``|E_k - E|`` from every BdG level to the target.

    Returns:
        One distance per mu and BdG level, shape ``(n_mu, 2 * n_sites)``.
    """
    eigenvalues = exact_spectrum(problem.hamiltonian(), mu_grid)
    target = eigenvalues[:, problem.n_sites, None]  # lowest non-negative level
    gaps: npt.NDArray[np.float64] = np.abs(eigenvalues - target)
    return gaps


def _chiral_gaps(
    mu_grid: npt.NDArray[np.float64], problem: Problem
) -> npt.NDArray[np.float64]:
    """Absolute distances ``|sigma_k - sigma_1|`` between the singular values.

    Returns:
        One distance per mu and singular value, shape ``(n_mu, n_sites)``.
    """
    rows = []
    for mu in mu_grid:
        block = chiral_block(
            float(mu), problem.n_sites, problem.hopping, problem.pairing
        )
        singular_values = np.linalg.svd(block, compute_uv=False)
        rows.append(np.abs(singular_values - singular_values.min()))
    gaps: npt.NDArray[np.float64] = np.array(rows)
    return gaps


def sweep_conditioning(
    *,
    basis: str,
    problem: Problem,
    mu_grid: npt.NDArray[np.float64],
    tol: float = 1e-9,
) -> ConditioningSweep:
    """Sweep the residual-operator spectrum over ``mu_grid`` for one basis.

    Args:
        basis: ``"nambu"`` for the full ``2N x 2N`` eigen-residual or
            ``"chiral"`` for the ``N x N`` singular-value residual.
        problem: The chain.
        mu_grid: 1D array of chemical-potential values.
        tol: Gaps below this are treated as the residual's own null
            direction and excluded from ``sigma_min``.

    Returns:
        The populated :class:`ConditioningSweep`.

    Raises:
        ValueError: If ``basis`` is not one of ``"nambu"`` or ``"chiral"``.
    """
    if basis not in _VALID_BASES:
        raise ValueError(f"basis must be one of {_VALID_BASES}, got {basis!r}")

    mu_grid = np.asarray(mu_grid, dtype=float)
    gap_fn = _nambu_gaps if basis == "nambu" else _chiral_gaps

    sigma_min = np.empty_like(mu_grid)
    sigma_max = np.empty_like(mu_grid)
    for i, gaps in enumerate(gap_fn(mu_grid, problem)):
        non_zero = gaps[gaps > tol]
        sigma_min[i] = non_zero.min() if non_zero.size else float("nan")
        sigma_max[i] = gaps.max()

    return ConditioningSweep(
        mu=mu_grid,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        condition_number=sigma_max / sigma_min,
        basis=basis,
        transition=problem.transition,
    )
