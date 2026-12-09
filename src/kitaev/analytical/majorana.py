"""The Majorana end mode: eigenvector reconstruction, branch and gauge fixing."""

from __future__ import annotations

import numpy as np
import torch

from .hamiltonian import KitaevChainHamiltonian


def resolve_singular_branch(
    u: torch.Tensor,
    v: torch.Tensor,
    h_batch: torch.Tensor,
    *,
    tol: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canonicalise a predicted singular pair onto the ``+lambda`` branch.

    Flips ``v`` wherever ``lambda_R = u^T h v < -tol``; the flip is detached
    from the graph. The tolerance exists because, below
    ``|lambda_R| < tol``, the sign of ``lambda_R`` is noise: flipping on it
    would swap ``psi`` and ``Xi psi`` between neighbouring ``mu`` (40 swaps
    on a trained ``chiral_symmetrised`` seed), so such rows are left as-is.

    Args:
        u: Left singular vectors, shape ``(batch_size, N)``.
        v: Right singular vectors, shape ``(batch_size, N)``.
        h_batch: The chiral blocks ``h(mu)``, shape
            ``(batch_size, N, N)`` (see :func:`chiral_block_batched`).
        tol: Half-width of the neighbourhood of zero within which the
            branch is treated as ambiguous and left as-is.

    Returns:
        ``(u, v, lambda_R)`` with ``v`` and ``lambda_R`` flipped as needed;
        ``lambda_R`` has shape ``(batch_size, 1)`` and is ``>= -tol``
        (non-negative wherever the branch was well defined).
    """
    h_v = torch.bmm(h_batch, v.unsqueeze(-1)).squeeze(-1)
    lam = torch.sum(u * h_v, dim=1, keepdim=True)

    flip = torch.where(
        lam < -tol, torch.full_like(lam, -1.0), torch.ones_like(lam)
    ).detach()

    return u, v * flip, lam * flip


def chiral_pair_to_bdg(
    u: torch.Tensor, v: torch.Tensor, h_batch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map a predicted singular pair of ``h(mu)`` to a BdG eigenpair.

    Canonicalises the pair onto the ``+lambda`` branch
    (:func:`resolve_singular_branch`), then reconstructs the eigenvector
    (:func:`reconstruct_bdg_eigenvectors`).

    Args:
        u: Left singular vectors, shape ``(batch_size, N)``.
        v: Right singular vectors, shape ``(batch_size, N)``.
        h_batch: The chiral blocks ``h(mu)``, shape ``(batch_size, N, N)``;
            a per-row pairing is carried by the blocks.

    Returns:
        ``(energy, psi)``: the Rayleigh energy ``u^T h v`` of shape
        ``(batch_size, 1)`` and the unit-norm Nambu eigenvector of shape
        ``(batch_size, 2 * N)``, laid out (particle block, hole block).
    """
    u, v, energy = resolve_singular_branch(u, v, h_batch)
    return energy, reconstruct_bdg_eigenvectors(u, v)


def majorana_decay_rate(
    mu: float | np.ndarray,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> np.ndarray:
    """Return the inverse localisation length ``1 / xi`` of the Majorana end mode.

    Args:
        mu: Chemical potential, scalar or array.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``, with
            ``0 < delta <= t``.

    Returns:
        ``1 / xi`` with the shape of ``mu``: ``inf`` at the sweet spot
        ``mu = 0, delta = t``, and ``nan`` in the trivial phase
        ``|mu| > 2t``, where no normalisable Majorana mode exists.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    transition = KitaevChainHamiltonian(hopping=hopping, pairing=pairing).transition
    disc = np.sqrt(mu_arr**2 - 4.0 * (hopping**2 - pairing**2) + 0j)
    z_max = np.maximum(np.abs(-mu_arr + disc), np.abs(-mu_arr - disc)) / (
        2.0 * (hopping + pairing)
    )
    with np.errstate(divide="ignore"):
        rate = np.maximum(-np.log(z_max), 0.0)
    return np.where(np.abs(mu_arr) <= transition, rate, np.nan)


def fill_skew(vec: torch.Tensor, n_sites: int) -> torch.Tensor:
    """Map free parameters to real skew-symmetric matrices.

    Args:
        vec: Free parameters, shape ``(..., n_sites * (n_sites - 1) // 2)``.
        n_sites: Matrix dimension ``N``.

    Returns:
        A tensor of shape ``(..., n_sites, n_sites)`` with each
        ``n_sites x n_sites`` slice real and antisymmetric.

    Raises:
        ValueError: If the last axis of ``vec`` is not
            ``n_sites * (n_sites - 1) // 2``.
    """
    expected = n_sites * (n_sites - 1) // 2
    if vec.shape[-1] != expected:
        raise ValueError(
            f"expected last dim {expected} for n_sites={n_sites}, got {vec.shape[-1]}"
        )

    lead = vec.shape[:-1]
    flat = vec.reshape(-1, expected)
    rows, cols = torch.triu_indices(n_sites, n_sites, offset=1, device=vec.device)

    upper = flat.new_zeros(flat.shape[0], n_sites, n_sites)
    upper[:, rows, cols] = flat
    skew = upper - upper.transpose(-2, -1)
    return skew.reshape(*lead, n_sites, n_sites)


def reconstruct_bdg_eigenvectors(
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    sign: int = 1,
) -> torch.Tensor:
    """Reconstruct BdG eigenvectors from singular pairs, along the last axis.

    ``psi = ((u + sign * v) / 2, (u - sign * v) / 2)``.

    Args:
        u: Left singular vectors, shape ``(..., N)``.
        v: Right singular vectors, shape ``(..., N)``.
        sign: ``+1`` for the ``+lambda`` eigenvector, ``-1`` for its
            particle-hole (``-lambda``) partner.

    Returns:
        A tensor of shape ``(..., 2 * N)`` laid out as (particle block,
        hole block), unit-norm along the last axis when ``u``, ``v`` are.
    """
    particle = (u + sign * v) / 2.0
    hole = (u - sign * v) / 2.0
    return torch.cat([particle, hole], dim=-1)


def svd_determinant_sign(
    u: torch.Tensor, v: torch.Tensor, diagonal: torch.Tensor | None = None
) -> torch.Tensor:
    """Read the determinant sign of a frame or its signed reconstruction.

    Args:
        u: Left square frame, one matrix per batch row.
        v: Right square frame, one matrix per batch row.
        diagonal: Signed reconstruction diagonal, if present. With an ordinary
            SVD the frame orientation supplies the sign, including at zero.

    Returns:
        One detached sign per row. A zero signed diagonal entry gives sign zero.
    """
    frame_sign: torch.Tensor = (
        torch.linalg.slogdet(u).sign * torch.linalg.slogdet(v).sign
    )
    if diagonal is not None:
        frame_sign = frame_sign * diagonal.sign().prod(dim=-1)
    return frame_sign.detach()


def resolve_svd_sign(
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fix the per-column ``(u_k, v_k) -> (-u_k, -v_k)`` gauge reproducibly.

    Args:
        u: Left singular vectors as columns, shape ``(..., N, K)``. A single
            pair is ``K = 1`` via ``u.unsqueeze(-1)``.
        v: Right singular vectors as columns, same shape as ``u``.
        tol: Magnitude below which a ``u`` component is treated as zero when
            picking the sign-defining entry.

    Returns:
        ``(u, v)`` with each column pair sign-canonicalised.
    """
    mask = (u.abs() > tol).to(torch.int8)
    first = torch.argmax(mask, dim=-2, keepdim=True)  # first non-zero row per column
    lead = torch.gather(u, -2, first).squeeze(-2)
    sign = torch.sign(lead)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign).detach()
    scale = sign.unsqueeze(-2)
    return u * scale, v * scale


if __name__ == "__main__":
    from .chiral import chiral_block_batched

    n_sites, mu = 6, 3.0  # the trivial phase, where the lowest pair is simple
    hamiltonian = KitaevChainHamiltonian(n_sites).build(mu)
    h = chiral_block_batched(torch.tensor([[mu]], dtype=torch.float64), n_sites)
    left, sigma, right_h = torch.linalg.svd(h)
    energy, psi = chiral_pair_to_bdg(left[:, :, -1], right_h[:, -1, :], h)
    residual = np.linalg.norm(
        hamiltonian @ psi[0].numpy() - sigma[0, -1].item() * psi[0].numpy()
    )
    print(f"sigma_1(3.0) = {sigma[0, -1]:.4f}; |H psi - sigma_1 psi| = {residual:.1e}")
    assert torch.isclose(psi.norm(), torch.tensor(1.0, dtype=torch.float64))
    assert torch.isclose(energy[0, 0], sigma[0, -1])
    assert residual < 1e-10
    assert np.isclose(majorana_decay_rate(0.5), 0.5 * np.log(3.0))
