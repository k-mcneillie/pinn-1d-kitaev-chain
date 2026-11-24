"""The Majorana basis: the map to it, eigenvector reconstruction and gauge fixing.

See README.md, Design notes: The Majorana (chiral) reduction.
"""

from __future__ import annotations

import numpy as np
import torch


def resolve_singular_branch(
    u: torch.Tensor,
    v: torch.Tensor,
    h_batch: torch.Tensor,
    *,
    tol: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canonicalise a predicted singular pair onto the ``+lambda`` branch.

    Flips ``v`` wherever ``lambda_R = u^T h v < -tol``; the flip is detached
    from the graph. See README.md, Design notes: Resolving the singular branch.

    Args:
        u: Left singular vectors, shape ``(batch_size, N)``.
        v: Right singular vectors, shape ``(batch_size, N)``.
        h_batch: The chiral blocks ``h(mu)``, shape
            ``(batch_size, N, N)`` (see :func:`chiral_block_batched`).
        tol: Half-width of the neighbourhood of zero within which the
            branch is treated as ambiguous and left as-is.

    Returns:
        ``(u, v, h_v, lambda_R)`` with ``v``, ``h_v`` and ``lambda_R``
        flipped as needed; ``lambda_R`` has shape ``(batch_size, 1)`` and is
        ``>= -tol`` (non-negative wherever the branch was well defined).
    """
    h_v = torch.bmm(h_batch, v.unsqueeze(-1)).squeeze(-1)
    lam = torch.sum(u * h_v, dim=1, keepdim=True)

    flip = torch.where(
        lam < -tol, torch.full_like(lam, -1.0), torch.ones_like(lam)
    ).detach()

    v = v * flip
    h_v = h_v * flip
    lam = lam * flip
    return u, v, h_v, lam


def majorana_basis_change(n_sites: int = 20) -> np.ndarray:
    """Build the fixed unitary ``Omega`` mapping the Nambu basis to Majoranas.

    See README.md, Design notes: The Majorana (chiral) reduction.

    Args:
        n_sites: Number of physical lattice sites, ``N``. The returned
            matrix is ``2N x 2N``.

    Returns:
        A complex NumPy array of shape ``(2 * n_sites, 2 * n_sites)``.
    """
    identity = np.eye(n_sites)
    top = np.hstack([identity, identity])
    bottom = np.hstack([-1j * identity, 1j * identity])
    omega: np.ndarray = np.vstack([top, bottom]) / np.sqrt(2.0)
    return omega


def reconstruct_bdg_eigenvector(
    u: np.ndarray,
    v: np.ndarray,
    *,
    sign: int = 1,
) -> np.ndarray:
    """Map a singular pair of ``h(mu)`` back to a BdG eigenvector.

    ``psi = ((u + v) / 2, (u - v) / 2)`` for the ``+lambda`` branch.
    See README.md, Design notes: Reconstructing a BdG eigenvector.

    Args:
        u: Left singular vector, shape ``(N,)``.
        v: Right singular vector, shape ``(N,)``.
        sign: ``+1`` for the ``+lambda`` eigenvector, ``-1`` for its
            particle-hole (``-lambda``) partner.

    Returns:
        A real NumPy array of shape ``(2 * N,)``.
    """
    particle = (u + sign * v) / 2.0
    hole = (u - sign * v) / 2.0
    return np.concatenate([particle, hole])


def majorana_decay_rate(
    mu: float | np.ndarray,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> np.ndarray:
    """Return the inverse localisation length ``1 / xi`` of the Majorana end mode.

    See README.md, Design notes: The Majorana decay rate.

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
    disc = np.sqrt(mu_arr**2 - 4.0 * (hopping**2 - pairing**2) + 0j)
    z_max = np.maximum(np.abs(-mu_arr + disc), np.abs(-mu_arr - disc)) / (
        2.0 * (hopping + pairing)
    )
    with np.errstate(divide="ignore"):
        rate = np.maximum(-np.log(z_max), 0.0)
    return np.where(np.abs(mu_arr) <= 2.0 * hopping, rate, np.nan)


def fill_skew(vec: torch.Tensor, n_sites: int) -> torch.Tensor:
    """Map free parameters to real skew-symmetric matrices.

    See README.md, Design notes: Skew-symmetric generators.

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

    The batched Torch counterpart of :func:`reconstruct_bdg_eigenvector`.
    See README.md, Design notes: Reconstructing a BdG eigenvector.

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


def resolve_svd_sign(
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fix the per-column ``(u_k, v_k) -> (-u_k, -v_k)`` gauge reproducibly.

    See README.md, Design notes: Fixing the SVD sign gauge.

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
    from .chiral import chiral_block
    from .hamiltonian import KitaevChainHamiltonian

    n_sites, mu = 6, 3.0  # the trivial phase, where the lowest pair is simple
    hamiltonian = KitaevChainHamiltonian(n_sites).build(mu)
    left, sigma, right_t = np.linalg.svd(chiral_block(mu, n_sites))
    psi = reconstruct_bdg_eigenvector(left[:, -1], right_t[-1, :])
    omega = majorana_basis_change(n_sites)
    residual = np.linalg.norm(hamiltonian @ psi - sigma[-1] * psi)
    print(f"sigma_1(3.0) = {sigma[-1]:.4f}; |H psi - sigma_1 psi| = {residual:.1e}")
    assert np.isclose(np.linalg.norm(psi), 1.0)
    assert np.allclose(hamiltonian @ psi, sigma[-1] * psi)
    assert np.allclose(omega @ omega.conj().T, np.eye(2 * n_sites))
    assert np.isclose(majorana_decay_rate(0.5), 0.5 * np.log(3.0))
