"""Per-``mu`` physics residuals of a model's predicted lowest eigenstate."""

from __future__ import annotations

import torch

from kitaev.analytical import bdg_block_batched, chiral_block_matvec

from .problem import Problem


def chiral_pointwise_residual(
    model: torch.nn.Module, mu: torch.Tensor, problem: Problem = Problem()
) -> torch.Tensor:
    """Return the chiral folded-spectrum residual of each ``mu``, unreduced.

    The per-``mu`` form of :class:`kitaev.training.loss.ChiralFSMLoss`.
    See README.md, Design notes: Pointwise residuals.

    Args:
        model: A chiral model returning unit-norm ``(u, v)``, each of shape
            ``(batch_size, n_sites)``.
        mu: Chemical-potential values, shape ``(batch_size, 1)``.
        problem: The chain ``h(mu)`` is built for.

    Returns:
        Non-negative residuals, shape ``(batch_size,)``.
    """
    u, v = model(mu)
    h_v = chiral_block_matvec(mu, v, hopping=problem.hopping, pairing=problem.pairing)
    ht_u = chiral_block_matvec(
        mu, u, hopping=problem.hopping, pairing=problem.pairing, adjoint=True
    )
    lam = torch.sum(u * h_v, dim=1, keepdim=True)

    fsm = (h_v**2).sum(dim=1) + (ht_u**2).sum(dim=1)
    var = ((h_v - lam * u) ** 2).sum(dim=1) + ((ht_u - lam * v) ** 2).sum(dim=1)
    residual: torch.Tensor = fsm + var
    return residual


def nambu_pointwise_residual(
    model: torch.nn.Module, mu: torch.Tensor, problem: Problem = Problem()
) -> torch.Tensor:
    """Return the Nambu-basis folded-spectrum residual of each ``mu``, unreduced.

    The per-``mu`` form of :class:`kitaev.training.loss.NambuFSMLoss`.
    See README.md, Design notes: Pointwise residuals.

    Args:
        model: A model returning a unit-norm Nambu eigenvector, shape
            ``(batch_size, 2 * n_sites)``. Wrap an ``(energy, psi)`` model so
            that it returns ``psi`` alone.
        mu: Chemical-potential values, shape ``(batch_size, 1)``.
        problem: The chain ``H(mu)`` is built for.

    Returns:
        Non-negative residuals, shape ``(batch_size,)``.
    """
    psi = model(mu)
    h_batch = bdg_block_batched(mu, problem.n_sites, problem.hopping, problem.pairing)

    h_psi = torch.bmm(h_batch, psi.unsqueeze(-1)).squeeze(-1)
    e_rayleigh = torch.sum(psi * h_psi, dim=1, keepdim=True)

    fsm = (h_psi**2).sum(dim=1)
    var = ((h_psi - e_rayleigh * psi) ** 2).sum(dim=1)
    residual: torch.Tensor = fsm + var
    return residual


if __name__ == "__main__":
    from kitaev.models import SirenPINNChiral

    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    mu = torch.linspace(0.05, 4.0, 5).unsqueeze(-1)
    with torch.no_grad():
        residual = chiral_pointwise_residual(SirenPINNChiral(n_sites=6), mu, problem)
    print("untrained chiral residual per mu:", [f"{r:.3f}" for r in residual.tolist()])
    assert residual.shape == (5,)
    assert bool((residual >= 0).all())
