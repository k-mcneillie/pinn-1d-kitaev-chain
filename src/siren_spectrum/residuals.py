"""The full-SVD model's physics residual, kept per chemical potential.

See the README for why it is unweighted and normalised by ``N**2``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from kitaev import Problem
from kitaev.analytical import chiral_block_batched


def chiral_svd_pointwise_residual(
    model: nn.Module,
    mu: Tensor,
    problem: Problem | None = None,
) -> Tensor:
    """Return the full-SVD residual of each ``mu``, normalised by ``N**2``.

    The per-``mu`` form of the unweighted :class:`ChiralSVDLoss` term,
    ``||h(mu) V - U diag(sigma)||_F**2 / N**2``, for residual-adaptive
    sampling. Its batch mean equals that term.

    Args:
        model: A model returning ``(U, sigma, V)`` with shapes ``(B, N, N)``,
            ``(B, N)`` and ``(B, N, N)``, e.g.
            :class:`siren_spectrum.SirenPINNChiralFull`.
        mu: Chemical-potential batch with shape ``(batch_size, 1)``.
        problem: The Kitaev-chain parameters used to construct ``h(mu)``.
            If omitted, the default :class:`kitaev.Problem` is used.

    Returns:
        A non-negative tensor of shape ``(batch_size,)`` containing one
        normalised squared Frobenius residual per chemical potential.

    Raises:
        ValueError: If ``mu`` does not have shape ``(batch_size, 1)``.
    """
    if mu.ndim != 2 or mu.shape[1] != 1:
        raise ValueError(f"mu must have shape (batch_size, 1); got {tuple(mu.shape)}.")

    chain = Problem() if problem is None else problem
    n_sites = chain.n_sites

    u_mat, sigma, v_mat = model(mu)
    h_batch = chiral_block_batched(
        mu,
        n_sites,
        chain.hopping,
        chain.pairing,
    )

    # Scale columns of U by their corresponding singular values:
    # U @ diag(sigma), without materialising a diagonal matrix.
    residual = torch.bmm(h_batch, v_mat) - u_mat * sigma.unsqueeze(1)

    # One squared Frobenius norm per sample, normalised by the N x N
    # matrix size.  The batch mean matches torch.mean(residual.square()).
    pointwise: Tensor = residual.square().sum(dim=(-2, -1)) / (n_sites**2)
    return pointwise
