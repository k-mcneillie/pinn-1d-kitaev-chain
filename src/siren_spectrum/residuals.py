"""The full-SVD model's physics residual, kept per chemical potential.

It is unweighted and normalised by ``N**2``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from kitaev import Problem
from kitaev.analytical import chiral_block_batched

from ._input import validate_mu_batch


def _svd_residual(
    mu: Tensor, u_mat: Tensor, sigma: Tensor, v_mat: Tensor, problem: Problem
) -> Tensor:
    """Return ``h(mu) V - U diag(sigma)`` before any reduction."""
    h_batch = chiral_block_batched(
        mu, problem.n_sites, problem.hopping, problem.pairing
    )
    return torch.bmm(h_batch, v_mat) - u_mat * sigma.unsqueeze(1)


def chiral_svd_pointwise_residual(
    model: nn.Module,
    mu: Tensor,
    problem: Problem = Problem(),
) -> Tensor:
    """Return the full-SVD residual of each ``mu``, normalised by ``N**2``.

    The per-``mu`` form of the unweighted :class:`ChiralSVDLoss` term,
    ``||h(mu) V - U diag(sigma)||_F**2 / N**2``, for residual-adaptive
    sampling. Its batch mean equals that term.

    Args:
        model: A model returning ``(U, sigma, V)`` with shapes ``(B, N, N)``,
            ``(B, N)`` and ``(B, N, N)``, e.g.
            :class:`siren_spectrum.SirenPINNChiralFull`. The diagonal can be signed.
        mu: Chemical-potential batch with shape ``(batch_size, 1)``.
        problem: The chain ``h(mu)`` is built for.

    Returns:
        A non-negative tensor of shape ``(batch_size,)`` containing one
        normalised squared Frobenius residual per chemical potential.

    Raises:
        ValueError: If ``mu`` does not have shape ``(batch_size, 1)``.
    """
    validate_mu_batch(mu)

    u_mat, sigma, v_mat = model(mu)
    residual = _svd_residual(mu, u_mat, sigma, v_mat, problem)

    # One squared Frobenius norm per sample, normalised by the N x N
    # matrix size.  The batch mean matches torch.mean(residual.square()).
    pointwise: Tensor = residual.square().sum(dim=(-2, -1)) / (problem.n_sites**2)
    return pointwise
