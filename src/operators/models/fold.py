"""The exact ``mu -> -mu`` reflection every operator model applies to its pair."""

from __future__ import annotations

from collections.abc import Callable

import torch

#: A fold: ``(mu, u, v)`` from the network to the pair at ``mu``.
MuFold = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
]


def _reflect(
    reflect: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``u -> -D u`` and ``v -> D v`` on the rows where ``reflect`` holds.

    Args:
        reflect: Boolean mask of the rows to reflect, shape ``(batch_size, 1)``.
        u: Left singular vectors, shape ``(batch_size, N)``.
        v: Right singular vectors, shape ``(batch_size, N)``.

    Returns:
        ``(u, v)`` with the reflection applied to the masked rows.
    """
    n_sites = u.shape[1]
    signs = 1.0 - 2.0 * (torch.arange(n_sites, device=u.device) % 2).to(u.dtype)
    return (
        torch.where(reflect, -signs * u, u),
        torch.where(reflect, signs * v, v),
    )


def fold_from_positive(
    mu: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map the pair the network gives at ``+|mu|`` to ``mu``.

    ``h(-mu) = -D h(mu) D`` gives ``u(-mu) = -D u(mu)`` and
    ``v(-mu) = D v(mu)``; the reflection is applied where ``mu < 0``.

    Args:
        mu: Chemical potentials, shape ``(batch_size, 1)``.
        u: Left singular vectors from the network, shape
            ``(batch_size, N)``.
        v: Right singular vectors from the network.

    Returns:
        ``(u, v)`` at ``mu``.
    """
    return _reflect(mu < 0, u, v)


def fold_from_negative(
    mu: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map the pair the network gives at ``-|mu|`` to ``mu``.

    The reflection of :func:`fold_from_positive`, applied where ``mu > 0``.

    Args:
        mu: Chemical potentials, shape ``(batch_size, 1)``.
        u: Left singular vectors from the network, shape
            ``(batch_size, N)``.
        v: Right singular vectors from the network.

    Returns:
        ``(u, v)`` at ``mu``.
    """
    return _reflect(mu > 0, u, v)


if __name__ == "__main__":
    torch.manual_seed(0)
    mu = torch.tensor([[-1.0], [2.0]])
    u, v = torch.randn(2, 6), torch.randn(2, 6)
    u_once, v_once = fold_from_positive(mu, u, v)
    u_twice, v_twice = fold_from_positive(mu, u_once, v_once)
    print("u at mu = -1 after the fold:", u_once[0].tolist())
    assert torch.equal(u_once[1], u[1])  # mu > 0 is the represented half
    assert torch.equal(u_twice, u) and torch.equal(v_twice, v)  # an involution
