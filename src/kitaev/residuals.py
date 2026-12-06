"""Per-``mu`` physics residuals of a model's predicted lowest eigenstate."""

from __future__ import annotations

import torch

from kitaev.analytical import bdg_block_batched, chiral_block_matvec

from .problem import Problem


def chiral_pointwise_residual(
    model: torch.nn.Module, mu: torch.Tensor, problem: Problem = Problem()
) -> torch.Tensor:
    """Return the chiral folded-spectrum residual of each ``mu``, unreduced.

    The per-``mu`` form of :class:`siren_lowest.ChiralFSMLoss`.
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

    The per-``mu`` form of :class:`siren_lowest.NambuFSMLoss`.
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
    from kitaev.analytical import chiral_block_batched

    problem = Problem(n_sites=6)

    class ExactChiral(torch.nn.Module):
        """The exact smallest singular pair ``(u, v)`` of ``h(mu)``."""

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Return ``(u, v)``, each of shape ``(batch_size, n_sites)``.

            Args:
                x: Chemical-potential values, shape ``(batch_size, 1)``.

            Returns:
                The left and right singular vectors of ``sigma_1``.
            """
            h = chiral_block_batched(
                x, problem.n_sites, problem.hopping, problem.pairing
            )
            u, _, vh = torch.linalg.svd(h)
            return u[..., -1], vh[..., -1, :]

    class ExactNambu(torch.nn.Module):
        """An exact BdG eigenvector of smallest ``|E|``."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return the eigenvector of ``+sigma_1``, shape ``(batch_size, 2N)``.

            Args:
                x: Chemical-potential values, shape ``(batch_size, 1)``.

            Returns:
                The unit-norm Nambu eigenvectors.
            """
            h = bdg_block_batched(x, problem.n_sites, problem.hopping, problem.pairing)
            _, vectors = torch.linalg.eigh(h)
            psi: torch.Tensor = vectors[..., problem.n_sites]
            return psi

    mu = torch.linspace(0.05, 4.0, 5, dtype=torch.float64).unsqueeze(-1)
    h = chiral_block_batched(mu, problem.n_sites, problem.hopping, problem.pairing)
    sigma_1 = torch.linalg.svdvals(h)[:, -1]
    chiral = chiral_pointwise_residual(ExactChiral(), mu, problem)
    nambu = nambu_pointwise_residual(ExactNambu(), mu, problem)
    print("sigma_1(mu):     ", [f"{s:.3e}" for s in sigma_1.tolist()])
    print("chiral residual: ", [f"{r:.3e}" for r in chiral.tolist()])
    print("Nambu residual:  ", [f"{r:.3e}" for r in nambu.tolist()])
    # At the exact state only the folded-spectrum floor remains.
    assert torch.allclose(chiral, 2 * sigma_1**2, atol=1e-12)
    assert torch.allclose(nambu, sigma_1**2, atol=1e-12)
