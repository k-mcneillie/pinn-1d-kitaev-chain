"""Pointwise full-SVD physics residual for residual-adaptive sampling.

This module provides the unreduced, per-chemical-potential counterpart of
:class:`siren_spectrum.ChiralSVDLoss`.  It deliberately reports the *raw*
(unweighted) reconstruction error so adaptive sampling is driven by physical
SVD reconstruction quality, not by optional loss reweighting or curriculum
schedules.

The returned residual is normalised by ``N**2``.  Consequently, averaging it
over a batch gives the same quantity as the unweighted base term
``torch.mean(resid**2)`` in :class:`siren_spectrum.ChiralSVDLoss`.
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
    """Compute the normalised full-SVD residual independently for each ``mu``.

    The model must return ``(U, sigma, V)`` with batch shapes
    ``(B, N, N)``, ``(B, N)``, and ``(B, N, N)``.  The residual for sample
    ``b`` is

    ``||h(mu_b) V(mu_b) - U(mu_b) diag(sigma(mu_b))||_F**2 / N**2``.

    Normalising by ``N**2`` makes the scale comparable across chain lengths
    and ensures that the batch mean matches the unweighted reconstruction
    term used by :class:`siren_spectrum.ChiralSVDLoss`.

    This function intentionally does not apply ``reweight_eps``,
    ``curriculum_triples``, or gauge regularisation from the training loss.
    Adaptive sampling therefore responds to the actual full-matrix
    reconstruction error, rather than to a training-schedule-dependent
    objective.

    Args:
        model: A model returning the full chiral SVD ``(U, sigma, V)``, such
            as :class:`siren_spectrum.SirenPINNChiralFull`.
        mu: Chemical-potential batch with shape ``(batch_size, 1)``.
        problem: The Kitaev-chain parameters used to construct ``h(mu)``.
            If omitted, the default :class:`kitaev.Problem` is used.

    Returns:
        A non-negative tensor of shape ``(batch_size,)`` containing one
        normalised squared Frobenius residual per chemical potential.

    Raises:
        ValueError: If ``mu`` does not have shape ``(batch_size, 1)`` or if
            the problem has no sites.
    """
    if mu.ndim != 2 or mu.shape[1] != 1:
        raise ValueError(f"mu must have shape (batch_size, 1); got {tuple(mu.shape)}.")

    chain = Problem() if problem is None else problem
    n_sites = chain.n_sites
    if n_sites < 1:
        raise ValueError(f"problem.n_sites must be positive; got {n_sites}.")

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
