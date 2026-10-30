"""Physics residuals of the predicted state, kept per chemical potential.

The losses in :mod:`kitaev.training.loss.losses` reduce these quantities to
training objectives; the per-``mu`` forms here are reused unreduced by
residual-adaptive sampling and the interpretability pipeline.
"""

from __future__ import annotations

import torch

from kitaev.analytical import (
    bdg_block_batched,
    chiral_block_batched,
    chiral_block_matvec,
)


def chiral_pointwise_residual(
    model: torch.nn.Module,
    mu_batch: torch.Tensor,
    n_sites: int,
    *,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> torch.Tensor:
    """Per-sample chiral physics residual for residual-adaptive sampling.

    This is the same folded-spectrum + eigenvector-consistency quantity
    :class:`ChiralFSMLoss` sums into a scalar, but kept **per mu**:

        residual(mu) = ||h(mu) v||^2 + ||h(mu)^T u||^2
                     + ||h(mu) v - lambda_R u||^2
                     + ||h(mu)^T u - lambda_R v||^2

    with ``(u, v)`` the model output at ``mu`` and
    ``lambda_R = u^T h(mu) v``. Used by
    :class:`kitaev.training.sampling.AdaptiveSampling` to find the mu values
    where the model is currently doing worst.

    Args:
        model: A chiral model returning ``(u, v)`` for a mu batch.
        mu_batch: Chemical-potential values, shape ``(batch_size, 1)``.
        n_sites: Number of physical lattice sites, ``N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``.

    Returns:
        A tensor of shape ``(batch_size,)`` of non-negative residuals.
    """
    del n_sites  # inferred from the model output; kept for signature parity

    u, v = model(mu_batch)
    h_v = chiral_block_matvec(mu_batch, v, hopping=hopping, pairing=pairing)
    ht_u = chiral_block_matvec(
        mu_batch, u, hopping=hopping, pairing=pairing, adjoint=True
    )
    lam = torch.sum(u * h_v, dim=1, keepdim=True)

    fsm = (h_v**2).sum(dim=1) + (ht_u**2).sum(dim=1)
    var = ((h_v - lam * u) ** 2).sum(dim=1) + ((ht_u - lam * v) ** 2).sum(dim=1)
    residual: torch.Tensor = fsm + var
    return residual


def nambu_pointwise_residual(
    model: torch.nn.Module,
    mu_batch: torch.Tensor,
    n_sites: int,
    *,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> torch.Tensor:
    """Per-sample Nambu-basis eigen-residual, the counterpart of the chiral one.

    This is the quantity :class:`NambuFSMLoss` averages into a scalar, kept
    **per mu** so it can drive residual-adaptive sampling or serve as a
    difficulty map for the interpretability pipeline::

        residual(mu) = ||H(mu) psi||^2 + ||H(mu) psi - E_R psi||^2

    with ``psi`` the model output at ``mu`` and ``E_R = psi^T H(mu) psi`` the
    Rayleigh quotient. ``H(mu)`` is rebuilt from ``mu_batch`` via
    :func:`kitaev.analytical.bdg_block_batched`, so no ``(H_base, H_mu_diag)``
    pair has to be threaded through.

    Args:
        model: A model returning a ``(batch_size, 2 * n_sites)`` unit-norm
            Nambu eigenvector for a mu batch, e.g.
            :class:`kitaev.models.SirenPINN` or
            :class:`kitaev.models.SirenPINNNambuFolded`. An ``(E, psi)``
            model must be wrapped so its ``forward`` returns only ``psi``.
        mu_batch: Chemical-potential values, shape ``(batch_size, 1)``.
        n_sites: Number of physical lattice sites, ``N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``.

    Returns:
        A tensor of shape ``(batch_size,)`` of non-negative residuals.
    """
    psi = model(mu_batch)
    h_batch = bdg_block_batched(mu_batch, n_sites, hopping, pairing)

    h_psi = torch.bmm(h_batch, psi.unsqueeze(-1)).squeeze(-1)
    e_rayleigh = torch.sum(psi * h_psi, dim=1, keepdim=True)

    fsm = (h_psi**2).sum(dim=1)
    var = ((h_psi - e_rayleigh * psi) ** 2).sum(dim=1)
    residual: torch.Tensor = fsm + var
    return residual


def chiral_svd_pointwise_residual(
    model: torch.nn.Module,
    mu_batch: torch.Tensor,
    n_sites: int,
    *,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> torch.Tensor:
    """Per-sample full-SVD Frobenius residual for residual-adaptive sampling.

    The per-mu form of the quantity :class:`ChiralSVDLoss` averages into a
    scalar::

        residual(mu) = || h(mu) V - U diag(sigma) ||_F^2

    with ``(U, sigma, V)`` the model output at ``mu``. Used by
    :class:`kitaev.training.sampling.AdaptiveSampling` to concentrate
    collocation on the mu values the full-SVD model currently fits worst.

    Args:
        model: A model returning ``(U, sigma, V)`` for a mu batch, e.g.
            :class:`kitaev.models.SirenPINNChiralFull`.
        mu_batch: Chemical-potential values, shape ``(batch_size, 1)``.
        n_sites: Number of physical lattice sites, ``N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``.

    Returns:
        A tensor of shape ``(batch_size,)`` of non-negative residuals.
    """
    u_mat, sigma, v_mat = model(mu_batch)
    h_batch = chiral_block_batched(mu_batch, n_sites, hopping, pairing)
    resid = torch.bmm(h_batch, v_mat) - u_mat * sigma.unsqueeze(1)
    out: torch.Tensor = (resid**2).flatten(1).sum(dim=1)
    return out
