"""The FNOs' input channels over the sites, and their output pair."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812


def _scalar_channels(
    mu: torch.Tensor, pairing: torch.Tensor, n_sites: int, mu_scale: float
) -> list[torch.Tensor]:
    """Return the constant channels ``|mu| / mu_scale`` and ``pairing`` per site."""
    batch = mu.shape[0]
    return [
        (mu.abs() / mu_scale).expand(batch, n_sites),
        pairing.expand(batch, n_sites),
    ]


def _end_channels(mu: torch.Tensor, n_sites: int) -> list[torch.Tensor]:
    """Return the left-end and right-end indicator channels over ``N`` sites."""
    ends = mu.new_zeros(2, n_sites)
    ends[0, 0] = 1.0
    ends[1, -1] = 1.0
    batch = mu.shape[0]
    return [ends[0].expand(batch, n_sites), ends[1].expand(batch, n_sites)]


def _grid_channel(mu: torch.Tensor, n_sites: int) -> torch.Tensor:
    """Return the normalised coordinate ``x = n / (N - 1)`` over ``N`` sites."""
    grid = torch.linspace(0.0, 1.0, n_sites, dtype=mu.dtype, device=mu.device)
    return grid.expand(mu.shape[0], n_sites)


def _pair_from_output(
    out: torch.Tensor, *, tie_reflection: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit-norm ``(u, v)`` from a ``(B, 1 or 2, N)`` output field.

    With ``tie_reflection`` the field has one channel, ``v``, and
    ``u = R v`` with ``R : n -> N - 1 - n``: the chain's reflection gives
    ``R h R = h^T``, so the smallest pair satisfies ``u = +-R v`` exactly,
    and the losses do not depend on the sign of ``u``.

    Returns:
        ``(u, v)``, each of shape ``(B, N)`` and unit norm per row.
    """
    if tie_reflection:
        v = F.normalize(out[:, 0], p=2, dim=1, eps=1e-12)
        return v.flip(1), v
    u = F.normalize(out[:, 0], p=2, dim=1, eps=1e-12)
    v = F.normalize(out[:, 1], p=2, dim=1, eps=1e-12)
    return u, v
