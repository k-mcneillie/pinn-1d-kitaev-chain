"""The full-SVD model's physics residual, kept per chemical potential.

The chiral and Nambu residuals are in :mod:`kitaev.residuals`; this one stays
beside :class:`kitaev.training.loss.ChiralSVDLoss`, the only model it serves.
"""

from __future__ import annotations

import torch

from kitaev import Problem
from kitaev.analytical import chiral_block_batched


def chiral_svd_pointwise_residual(
    model: torch.nn.Module, mu: torch.Tensor, problem: Problem = Problem()
) -> torch.Tensor:
    """Return the full-SVD Frobenius residual of each ``mu``, unreduced.

    The per-``mu`` form of :class:`ChiralSVDLoss`,
    ``|| h(mu) V - U diag(sigma) ||_F^2``, for residual-adaptive sampling.

    Args:
        model: A model returning ``(U, sigma, V)`` for a mu batch, e.g.
            :class:`kitaev.models.SirenPINNChiralFull`.
        mu: Chemical-potential values, shape ``(batch_size, 1)``.
        problem: The chain ``h(mu)`` is built for.

    Returns:
        Non-negative residuals, shape ``(batch_size,)``.
    """
    u_mat, sigma, v_mat = model(mu)
    h_batch = chiral_block_batched(
        mu, problem.n_sites, problem.hopping, problem.pairing
    )
    resid = torch.bmm(h_batch, v_mat) - u_mat * sigma.unsqueeze(1)
    out: torch.Tensor = (resid**2).flatten(1).sum(dim=1)
    return out
