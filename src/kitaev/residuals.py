"""Per-``mu`` physics residuals of a model's predicted lowest eigenstate."""

from __future__ import annotations

import torch

from kitaev.analytical import bdg_block_batched, chiral_block_matvec

from .eigenpair import EigenpairModel
from .problem import Problem


def chiral_rayleigh_terms(
    mu: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    hopping: float,
    pairing: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the chiral block and its transpose to a candidate pair.

    Args:
        mu: Chemical potentials for the batch.
        u: Left vectors of shape ``(batch, N)``.
        v: Right vectors of shape ``(batch, N)``.
        hopping: The hopping amplitude.
        pairing: A shared pairing amplitude or one value per row.

    Returns:
        ``(h v, h^T u, u^T h v)`` for each row of the batch.
    """
    h_v = chiral_block_matvec(mu, v, hopping=hopping, pairing=pairing)
    ht_u = chiral_block_matvec(mu, u, hopping=hopping, pairing=pairing, adjoint=True)
    return h_v, ht_u, torch.sum(u * h_v, dim=1, keepdim=True)


def nambu_fsm_terms(
    H_batch: torch.Tensor, psi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the folded-spectrum and eigenvector residual vectors.

    Args:
        H_batch: BdG Hamiltonians of shape ``(batch, 2N, 2N)``.
        psi: Unit-norm candidate vectors of shape ``(batch, 2N)``.

    Returns:
        ``(H psi, E, H psi - E psi)`` with the Rayleigh energy ``E`` per row.
    """
    H_psi = torch.bmm(H_batch, psi.unsqueeze(-1)).squeeze(-1)
    energy = torch.sum(psi * H_psi, dim=1, keepdim=True)
    return H_psi, energy, H_psi - energy * psi


def pointwise_residual(
    model: EigenpairModel, mu: torch.Tensor, problem: Problem = Problem()
) -> torch.Tensor:
    """Return the Nambu-basis folded-spectrum residual of each ``mu``, unreduced.

    The per-``mu`` form of :class:`siren_lowest.NambuFSMLoss`, computed from the
    model's ``psi`` alone. In the chiral basis the folded-spectrum residual is
    :data:`kitaev.RESIDUAL_TERMS` times this value.

    Args:
        model: Any model presenting the ``(energy, psi)`` interface; only
            ``psi`` is read.
        mu: Chemical-potential values, shape ``(batch_size, 1)``.
        problem: The chain ``H(mu)`` is built for.

    Returns:
        Non-negative residuals, shape ``(batch_size,)``.
    """
    _energy, psi = model(mu)
    h_batch = bdg_block_batched(mu, problem.n_sites, problem.hopping, problem.pairing)

    h_psi, _rayleigh, eigenvector_residual = nambu_fsm_terms(h_batch, psi)
    fsm = (h_psi**2).sum(dim=1)
    var = (eigenvector_residual**2).sum(dim=1)
    residual: torch.Tensor = fsm + var
    return residual


if __name__ == "__main__":
    from kitaev.analytical import chiral_block_batched, chiral_pair_to_bdg

    problem = Problem(n_sites=6)

    class ExactChiral(EigenpairModel):
        """The exact smallest singular pair of ``h(mu)``, as ``(E, psi)``."""

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Return the eigenpair built from the smallest singular pair.

            Args:
                x: Chemical-potential values, shape ``(batch_size, 1)``.

            Returns:
                ``(energy, psi)`` with ``psi`` of shape ``(batch_size, 2N)``.
            """
            h = chiral_block_batched(
                x, problem.n_sites, problem.hopping, problem.pairing
            )
            u, _, vh = torch.linalg.svd(h)
            return chiral_pair_to_bdg(u[..., -1], vh[..., -1, :], h)

    class ExactNambu(EigenpairModel):
        """An exact BdG eigenpair of smallest ``|E|``."""

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Return the lowest non-negative eigenpair.

            Args:
                x: Chemical-potential values, shape ``(batch_size, 1)``.

            Returns:
                ``(energy, psi)`` with ``psi`` of shape ``(batch_size, 2N)``.
            """
            h = bdg_block_batched(x, problem.n_sites, problem.hopping, problem.pairing)
            values, vectors = torch.linalg.eigh(h)
            return values[:, problem.n_sites, None], vectors[..., problem.n_sites]

    mu = torch.linspace(0.05, 4.0, 5, dtype=torch.float64).unsqueeze(-1)
    h = chiral_block_batched(mu, problem.n_sites, problem.hopping, problem.pairing)
    sigma_1 = torch.linalg.svdvals(h)[:, -1]
    chiral = pointwise_residual(ExactChiral(), mu, problem)
    nambu = pointwise_residual(ExactNambu(), mu, problem)
    print("sigma_1(mu):     ", [f"{s:.3e}" for s in sigma_1.tolist()])
    print("chiral state:    ", [f"{r:.3e}" for r in chiral.tolist()])
    print("Nambu state:     ", [f"{r:.3e}" for r in nambu.tolist()])
    # At the exact state only the folded-spectrum floor remains.
    assert torch.allclose(chiral, sigma_1**2, atol=1e-12)
    assert torch.allclose(nambu, sigma_1**2, atol=1e-12)
