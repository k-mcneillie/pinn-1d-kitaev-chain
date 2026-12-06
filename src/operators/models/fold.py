"""The exact ``mu -> -mu`` reflection every operator model applies to its pair."""

from __future__ import annotations

from typing import Literal

import torch

Representation = Literal["positive", "negative"]


def apply_mu_fold(
    mu: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    represent: Representation = "positive",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map the network's pair to ``mu`` through the exact reflection.

    ``h(-mu) = -D h(mu) D`` gives ``u(-mu) = -D u(mu)`` and
    ``v(-mu) = D v(mu)``. With ``represent="positive"`` the network's pair is
    the one at ``+|mu|`` and the reflection is applied where ``mu < 0``; with
    ``"negative"`` it is the pair at ``-|mu|`` and the reflection is applied
    where ``mu > 0``.

    Args:
        mu: Chemical potentials, shape ``(batch_size, 1)``.
        u: Left singular vectors from the network, shape
            ``(batch_size, N)``.
        v: Right singular vectors from the network.
        represent: Which half of the ``mu`` axis the network's pair belongs
            to.

    Returns:
        ``(u, v)`` at ``mu``.
    """
    n_sites = u.shape[1]
    signs = 1.0 - 2.0 * (torch.arange(n_sites, device=u.device) % 2).to(u.dtype)
    reflect = mu < 0 if represent == "positive" else mu > 0
    return (
        torch.where(reflect, -signs * u, u),
        torch.where(reflect, signs * v, v),
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    mu = torch.tensor([[-1.0], [2.0]])
    u, v = torch.randn(2, 6), torch.randn(2, 6)
    u_once, v_once = apply_mu_fold(mu, u, v)
    u_twice, v_twice = apply_mu_fold(mu, u_once, v_once)
    print("u at mu = -1 after the fold:", u_once[0].tolist())
    assert torch.equal(u_once[1], u[1])  # mu > 0 is the represented half
    assert torch.equal(u_twice, u) and torch.equal(v_twice, v)  # an involution
