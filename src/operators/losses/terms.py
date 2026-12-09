"""Residual terms the operator losses share."""

from __future__ import annotations

import torch

from kitaev.residuals import chiral_rayleigh_terms

from ..params import split_params


def _rayleigh_terms(
    model: torch.nn.Module, params: torch.Tensor, hopping: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(u, v, h v, h^T u, lambda_R)`` for a parameter batch."""
    mu, pairing, _n_sites = split_params(params)
    u, v = model(params)
    h_v, ht_u, lam = chiral_rayleigh_terms(mu, u, v, hopping=hopping, pairing=pairing)
    return u, v, h_v, ht_u, lam


def _functional_terms(
    u: torch.Tensor,
    v: torch.Tensor,
    h_v: torch.Tensor,
    ht_u: torch.Tensor,
    lam: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the chiral functional's folded-spectrum and eigenvector components."""
    loss_fsm = _per_row_sq_norm(h_v) + _per_row_sq_norm(ht_u)
    loss_var = _per_row_sq_norm(h_v - lam * u) + _per_row_sq_norm(ht_u - lam * v)
    return loss_fsm, loss_var


def _per_row_sq_norm(x: torch.Tensor) -> torch.Tensor:
    """Return the batch mean of the per-row squared Euclidean norm."""
    return (x**2).sum(dim=1).mean()


def sign_free_sq(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return the per-row ``min_s ||x - s target||^2`` over ``s in {+1, -1}``.

    Args:
        x: Predicted vectors, shape ``(batch, N)``.
        target: Reference vectors, the same shape.

    Returns:
        The sign-free squared distance of each row, shape ``(batch,)``.
    """
    return torch.minimum(((x - target) ** 2).sum(dim=1), ((x + target) ** 2).sum(dim=1))
