"""The chiral block ``h(mu)`` of the Kitaev chain, and fast operations on it.

See README.md, Design notes: The Majorana (chiral) reduction.
"""

from __future__ import annotations

import numpy as np
import torch


def chiral_block(
    mu: float,
    n_sites: int = 20,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> np.ndarray:
    """Assemble the ``N x N`` chiral block ``h(mu)`` of the Kitaev chain.

    See README.md, Design notes: The chiral block h(mu).

    Args:
        mu: Chemical potential at which to evaluate the block.
        n_sites: Number of physical lattice sites, ``N``. The returned
            matrix is ``N x N`` (not ``2N x 2N``).
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``.

    Returns:
        A real NumPy array of shape ``(n_sites, n_sites)``.
    """
    block = np.zeros((n_sites, n_sites), dtype=float)

    diagonal = np.arange(n_sites)
    block[diagonal, diagonal] = -mu

    upper = np.arange(n_sites - 1)
    block[upper, upper + 1] = -(hopping + pairing)
    block[upper + 1, upper] = -(hopping - pairing)

    return block


def chiral_block_batched(
    mu: torch.Tensor,
    n_sites: int,
    hopping: float = 1.0,
    pairing: float | torch.Tensor = 0.5,
) -> torch.Tensor:
    """Assemble the chiral block ``h(mu)`` for a batch of ``mu`` values.

    The batched Torch counterpart of :func:`chiral_block`. See README.md,
    Design notes: The chiral block h(mu).

    Args:
        mu: Chemical-potential values, shape ``(batch_size, 1)`` or
            ``(batch_size,)``.
        n_sites: Number of physical lattice sites, ``N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``: a scalar shared by
            the batch, or a ``(batch_size, 1)`` tensor giving each row its
            own ``delta`` (as the neural operators in
            :mod:`operators` need).

    Returns:
        A tensor of shape ``(batch_size, n_sites, n_sites)``, on the same
        device and dtype as ``mu``.
    """
    mu = mu.reshape(-1)
    block = mu.new_zeros(mu.shape[0], n_sites, n_sites)

    diagonal = torch.arange(n_sites, device=mu.device)
    block[:, diagonal, diagonal] = -mu.unsqueeze(-1)

    upper = torch.arange(n_sites - 1, device=mu.device)
    block[:, upper, upper + 1] = -(hopping + pairing)
    block[:, upper + 1, upper] = -(hopping - pairing)

    return block


def chiral_block_matvec(
    mu: torch.Tensor,
    vec: torch.Tensor,
    *,
    hopping: float = 1.0,
    pairing: float | torch.Tensor = 0.5,
    adjoint: bool = False,
) -> torch.Tensor:
    """Apply the chiral block ``h(mu)`` (or ``h(mu)^T``) without forming it.

    Equal to the dense product with :func:`chiral_block_batched`, at
    ``O(batch * N)`` cost. See README.md, Design notes: Applying h without forming it.

    Args:
        mu: Chemical-potential values, shape ``(batch_size, 1)`` or
            ``(batch_size,)``.
        vec: Vectors to apply ``h`` to, shape ``(batch_size, n_sites)``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``: a scalar, or a
            ``(batch_size, 1)`` tensor of per-row values.
        adjoint: Apply ``h(mu)^T`` instead of ``h(mu)``.

    Returns:
        ``h(mu) @ vec`` (or ``h(mu)^T @ vec``), shape
        ``(batch_size, n_sites)``, on the device and dtype of ``vec``.
    """
    mu = mu.reshape(-1, 1)

    zero = vec.new_zeros(vec.shape[0], 1)
    shift_up = torch.cat([vec[:, 1:], zero], dim=1)  # position n <- vec[n + 1]
    shift_down = torch.cat([zero, vec[:, :-1]], dim=1)  # position n <- vec[n - 1]

    super_coeff = -(hopping + pairing)
    sub_coeff = -(hopping - pairing)
    if adjoint:
        super_coeff, sub_coeff = sub_coeff, super_coeff

    return -mu * vec + super_coeff * shift_up + sub_coeff * shift_down


def chiral_block_det_sign(
    mu: torch.Tensor,
    n_sites: int,
    hopping: float = 1.0,
    pairing: float = 0.5,
) -> torch.Tensor:
    """Return the sign of ``det h(mu)`` for a batch of ``mu``, without forming ``h``.

    See README.md, Design notes: The sign of det h(mu).

    Args:
        mu: Chemical-potential values, shape ``(batch_size, 1)`` or
            ``(batch_size,)``.
        n_sites: Number of physical lattice sites, ``N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``.

    Returns:
        A tensor of shape ``(batch_size,)`` with values in ``{-1.0, +1.0}``
        (an exact zero determinant is mapped to ``+1.0``), on the device
        and dtype of ``mu``.

    Raises:
        ValueError: If ``n_sites < 1``.
    """
    mu = mu.reshape(-1)
    gap = hopping * hopping - pairing * pairing

    if n_sites < 1:  # pragma: no cover - a chain always has at least one site
        raise ValueError(f"n_sites must be >= 1, got {n_sites}")

    d_prev = torch.ones_like(mu)  # D_0
    d_curr = -mu  # D_1
    for _ in range(2, n_sites + 1):
        d_prev, d_curr = d_curr, -mu * d_curr - gap * d_prev
    det = d_curr

    sign = torch.sign(det)
    return torch.where(sign == 0, torch.ones_like(sign), sign)


if __name__ == "__main__":
    from .hamiltonian import KitaevChainHamiltonian

    torch.manual_seed(0)
    n_sites, mu = 6, 0.5
    h = chiral_block(mu, n_sites)
    singular = np.sort(np.linalg.svd(h, compute_uv=False))
    bdg = np.linalg.eigvalsh(KitaevChainHamiltonian(n_sites).build(mu))
    mus = torch.full((3, 1), mu, dtype=torch.float64)
    x = torch.randn(3, n_sites, dtype=torch.float64)
    dense = torch.bmm(chiral_block_batched(mus, n_sites), x.unsqueeze(-1)).squeeze(-1)
    print("singular values of h(0.5):", np.round(singular, 4))
    assert np.allclose(singular, bdg[n_sites:])  # the non-negative BdG energies
    assert torch.allclose(chiral_block_matvec(mus, x), dense)
    assert chiral_block_det_sign(mus, n_sites)[0] == np.sign(np.linalg.det(h))
