"""Residual terms the operator losses share."""

from __future__ import annotations

import torch

from kitaev.analytical import chiral_block_matvec

from ..params import split_params


def _rayleigh_terms(
    model: torch.nn.Module, params: torch.Tensor, hopping: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(u, v, h v, h^T u, lambda_R)`` for a parameter batch."""
    mu, pairing, _n_sites = split_params(params)
    u, v = model(params)
    h_v = chiral_block_matvec(mu, v, hopping=hopping, pairing=pairing)
    ht_u = chiral_block_matvec(mu, u, hopping=hopping, pairing=pairing, adjoint=True)
    lam = torch.sum(u * h_v, dim=1, keepdim=True)
    return u, v, h_v, ht_u, lam


def _per_row_sq_norm(x: torch.Tensor) -> torch.Tensor:
    """Return the batch mean of the per-row squared Euclidean norm."""
    return (x**2).sum(dim=1).mean()


def _sign_free_sq(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return the per-row ``min_s ||x - s target||^2`` over ``s in {+1, -1}``."""
    return torch.minimum(((x - target) ** 2).sum(dim=1), ((x + target) ** 2).sum(dim=1))
