"""The Nambu losses' shared operators, and eigenvector sign alignment."""

from __future__ import annotations

from functools import cache

import torch

from kitaev import Problem
from kitaev.analytical import bdg_operator_split


def batched_hamiltonian(
    H_base: torch.Tensor, H_mu_diag: torch.Tensor, mu: torch.Tensor
) -> torch.Tensor:
    """Form ``H(mu) = H_base + mu * H_mu_diag`` for a batch of ``mu``.

    Args:
        H_base: The ``mu``-independent part, shape ``(2N, 2N)``.
        H_mu_diag: The coefficient of ``mu``, shape ``(2N, 2N)``.
        mu: Chemical-potential values, shape ``(batch_size, 1)``.

    Returns:
        The Hamiltonians, shape ``(batch_size, 2N, 2N)``.
    """
    return H_base.unsqueeze(0) + mu.unsqueeze(-1) * H_mu_diag.unsqueeze(0)


def bdg_operators(
    problem: Problem, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``problem``'s ``(H_base, H_mu_diag, Xi)`` on ``like``'s device and dtype.

    Built by :func:`kitaev.analytical.bdg_operator_split` once per problem,
    device and dtype, then reused. See README.md, Design
    notes: The Nambu losses' operators.

    Args:
        problem: The chain.
        like: Any tensor on the target device, in the target dtype.

    Returns:
        ``(H_base, H_mu_diag, Xi)``, each of shape ``(2N, 2N)``.
    """
    return _bdg_operators(problem, like.device, like.dtype)


@cache
def _bdg_operators(
    problem: Problem, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the cached :func:`bdg_operators` for one key, building them once."""
    H_base, H_mu_diag, Xi = bdg_operator_split(
        problem.n_sites, problem.hopping, problem.pairing, dtype=dtype
    )
    return H_base.to(device), H_mu_diag.to(device), Xi.to(device)


def align_sign(psi_pred: torch.Tensor, psi_target: torch.Tensor) -> torch.Tensor:
    """Return ``psi_target`` with each row's overall sign matched to ``psi_pred``.

    See README.md, Design notes: align_sign.

    Args:
        psi_pred: Predicted eigenvectors, shape ``(batch_size, 2N)``.
        psi_target: Target eigenvectors, the same shape.

    Returns:
        ``psi_target`` with rows negated where their overlap with
        ``psi_pred`` is negative; the sign carries no gradient.
    """
    with torch.no_grad():
        sign = torch.sign(torch.sum(psi_pred * psi_target, dim=1, keepdim=True))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return sign * psi_target


if __name__ == "__main__":
    problem = Problem(n_sites=6)
    mu = torch.tensor([[0.5], [3.0]], dtype=torch.float64)
    H_base, H_mu_diag, Xi = bdg_operators(problem, like=mu)
    H = batched_hamiltonian(H_base, H_mu_diag, mu)
    cached = bdg_operators(problem, mu)[0] is H_base
    print(f"H(mu) batch {tuple(H.shape)}; operators cached: {cached}")
    assert torch.allclose(Xi @ H[0] @ Xi, -H[0])  # particle-hole symmetry
    psi = torch.linalg.eigh(H).eigenvectors[:, :, problem.n_sites]
    assert torch.equal(align_sign(psi, -psi), psi)
