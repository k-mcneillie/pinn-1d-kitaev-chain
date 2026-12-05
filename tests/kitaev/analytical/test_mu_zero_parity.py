"""The chiral block at ``mu = 0``: the parity of ``N`` decides ``sigma_1(0)``.

See src/siren_lowest/models/README.md, Design notes: SirenPINNChiral.
"""

from __future__ import annotations

import numpy as np
import pytest

from kitaev.analytical import chiral_block

T = 1.0
DELTA = 0.5


def _smallest_singular_triple(n_sites: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Return ``sigma_1(0)`` and its singular vectors ``u(0)``, ``v(0)`` in float64."""
    h = chiral_block(0.0, n_sites, T, DELTA)
    left, sigma, right_t = np.linalg.svd(h)
    return float(sigma[-1]), left[:, -1], right_t[-1]


def _signs(n_sites: int) -> np.ndarray:
    """Return ``D = (-1)^n`` with ``n`` counted from 0, the fold's convention."""
    return np.array([(-1.0) ** n for n in range(n_sites)])


@pytest.mark.parametrize("n_sites", [10, 20])
def test_even_n_is_nonsingular_and_folds_continuously(n_sites: int) -> None:
    """For even ``N``, ``sigma_1(0) > 0`` and ``-D u(0) = u(0)``."""
    sigma_1, u, v = _smallest_singular_triple(n_sites)
    signs = _signs(n_sites)

    assert u.shape == v.shape == (n_sites,)
    assert sigma_1 > 1e-8
    # u(0) lies on the odd indices and v(0) on the even ones.
    assert np.abs(u[0::2]).max() < 1e-10 and np.abs(v[1::2]).max() < 1e-10
    # The fold is linear in u, so the arbitrary SVD sign cancels.
    assert np.abs(-signs * u - u).max() < 1e-10
    assert np.abs(signs * v - v).max() < 1e-10


@pytest.mark.parametrize("n_sites", [9, 11, 19, 21])
def test_odd_n_is_singular_and_flips_u(n_sites: int) -> None:
    """For odd ``N``, ``sigma_1(0) = 0`` and the fold flips the sign of ``u(0)``."""
    sigma_1, u, v = _smallest_singular_triple(n_sites)
    signs = _signs(n_sites)

    assert sigma_1 < 1e-12
    # Both u(0) and v(0) lie on the even indices.
    assert np.abs(u[1::2]).max() < 1e-10 and np.abs(v[1::2]).max() < 1e-10
    assert np.abs(-signs * u + u).max() < 1e-10


def test_twenty_sites_sigma_1_is_a_local_maximum_at_zero() -> None:
    """At ``N = 20``, ``sigma_1`` falls on moving away from ``mu = 0``."""
    sigma = [
        np.linalg.svd(chiral_block(mu, 20, T, DELTA), compute_uv=False)[-1]
        for mu in (0.0, 0.01, 0.1)
    ]

    assert sigma[0] == pytest.approx(2.258e-5, rel=1e-3)
    assert sigma[0] > sigma[1] > sigma[2]
