"""Rayleigh-quotient refinement of a predicted singular pair.

See README.md, Design notes: Rayleigh-quotient refinement.
"""

from __future__ import annotations

import torch

from kitaev.analytical import chiral_block_batched

from .params import split_params


def augmented_block(h_batch: torch.Tensor) -> torch.Tensor:
    """Build the symmetric ``(B, 2N, 2N)`` matrices ``[[0, h], [h^T, 0]]``.

    Args:
        h_batch: Chiral blocks, shape ``(B, N, N)``.

    Returns:
        The augmented matrices, in the dtype and on the device of ``h_batch``.
    """
    batch, n_sites, _ = h_batch.shape
    augmented = h_batch.new_zeros(batch, 2 * n_sites, 2 * n_sites)
    augmented[:, :n_sites, n_sites:] = h_batch
    augmented[:, n_sites:, :n_sites] = h_batch.transpose(1, 2)
    return augmented


def rqi_refine(
    u: torch.Tensor,
    v: torch.Tensor,
    h_batch: torch.Tensor,
    *,
    steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Refine singular pairs by ``steps`` Rayleigh-quotient iterations.

    Args:
        u: Left vectors, shape ``(B, N)``.
        v: Right vectors, shape ``(B, N)``.
        h_batch: The chiral blocks, shape ``(B, N, N)``, in the dtype and on
            the device the solves should run in.
        steps: Number of iterations, at least one.

    Returns:
        The refined ``(u, v)``, each unit norm, in the dtype and on the
        device of ``h_batch``. A row whose solve is singular or not finite
        keeps its last finite iterate.
    """
    n_sites = u.shape[1]
    augmented = augmented_block(h_batch)
    eye = torch.eye(2 * n_sites, dtype=h_batch.dtype, device=h_batch.device)
    x = torch.cat([u, v], dim=1).to(h_batch)
    x = x / x.norm(dim=1, keepdim=True)
    for _ in range(steps):
        lam = torch.einsum("bi,bij,bj->b", x, augmented, x)
        shifted = augmented - lam[:, None, None] * eye
        y, info = torch.linalg.solve_ex(shifted, x.unsqueeze(-1))
        y = y.squeeze(-1)
        ok = (info == 0) & torch.isfinite(y).all(dim=1)
        y = torch.where(ok[:, None], y, x)
        x = y / y.norm(dim=1, keepdim=True)
    u_out = x[:, :n_sites]
    v_out = x[:, n_sites:]
    return (
        u_out / u_out.norm(dim=1, keepdim=True),
        v_out / v_out.norm(dim=1, keepdim=True),
    )


def folded_energy(
    u: torch.Tensor, v: torch.Tensor, h_batch: torch.Tensor
) -> torch.Tensor:
    """Per-row ``||h v||^2 + ||h^T u||^2``, shape ``(B,)``.

    For unit vectors this is at least ``2 sigma_1^2``, with equality only at
    the smallest singular pair, and it equals ``2 sigma_k^2`` at the ``k``-th
    pair.

    Args:
        u: Left vectors, shape ``(B, N)``.
        v: Right vectors, shape ``(B, N)``.
        h_batch: Chiral blocks, shape ``(B, N, N)``.

    Returns:
        The folded energy of each row.
    """
    h_v = torch.einsum("bij,bj->bi", h_batch, v)
    ht_u = torch.einsum("bji,bj->bi", h_batch, u)
    energy: torch.Tensor = (h_v**2).sum(dim=1) + (ht_u**2).sum(dim=1)
    return energy


def refine_operator_output(
    params: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    hopping: float = 1.0,
    steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Refine an operator's prediction for a parameter batch on the CPU.

    Args:
        params: The ``(B, 3)`` parameter batch ``(mu, pairing, N)``.
        u: Predicted left vectors, shape ``(B, N)``, on any device.
        v: Predicted right vectors.
        hopping: Hopping ``t``.
        steps: Number of RQI steps.

    Returns:
        ``(u_ref, v_ref, energy_ref)`` in float64 on the CPU, without
        gradient: the refined pair and its :func:`folded_energy`, shape
        ``(B,)``.
    """
    with torch.no_grad():
        mu, pairing, n_sites = split_params(params.detach().cpu().double())
        h_batch = chiral_block_batched(mu, n_sites, hopping, pairing)
        u_ref, v_ref = rqi_refine(
            u.detach().cpu().double(),
            v.detach().cpu().double(),
            h_batch,
            steps=steps,
        )
        energy_ref = folded_energy(u_ref, v_ref, h_batch)
    return u_ref, v_ref, energy_ref


if __name__ == "__main__":
    from kitaev.analytical import chiral_block_batched

    torch.manual_seed(0)
    h = chiral_block_batched(torch.tensor([[3.0]], dtype=torch.float64), 12, 1.0, 0.5)
    left, sigma, right_t = torch.linalg.svd(h)
    u, v = left[..., -1], right_t[..., -1, :]
    u0 = u + 0.05 * torch.randn_like(u)
    v0 = v + 0.05 * torch.randn_like(v)
    u0, v0 = u0 / u0.norm(dim=1, keepdim=True), v0 / v0.norm(dim=1, keepdim=True)
    u1, v1 = rqi_refine(u0, v0, h, steps=2)
    before, after = folded_energy(u0, v0, h), folded_energy(u1, v1, h)
    floor = float(2 * sigma[0, -1] ** 2)
    print(f"folded energy {float(before):.4f} -> {float(after):.4f}, floor {floor:.4f}")
    assert torch.allclose(after.reshape(-1), 2 * sigma[:, -1] ** 2)  # reached sigma_1
