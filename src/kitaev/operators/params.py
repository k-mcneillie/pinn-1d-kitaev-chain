"""The parameter-batch convention shared by the Kitaev-chain neural operators.

A neural operator in this package maps the chain parameters to the chain's
lowest singular pair, so its input is a batch of parameter rows rather than
a batch of ``mu`` values. Each row is ``(mu, pairing, N)``: the chemical
potential, the p-wave pairing and the number of sites, all in units of the
hopping ``t``. The output length depends on ``N``, so every row of one batch
carries the same ``N``; the samplers in :mod:`kitaev.operators.sampling`
draw one ``N`` per batch, the way multi-resolution operator training groups
samples by grid size.

The batch travels through :class:`kitaev.training.UnifiedTrainer` as the
first tensor of each loss batch, which the trainer forwards without
inspecting it, so the operators train through the study's one training loop.
"""

from __future__ import annotations

import torch


def make_params(
    mu: torch.Tensor,
    pairing: float | torch.Tensor,
    n_sites: int,
) -> torch.Tensor:
    """Assemble a ``(batch_size, 3)`` parameter batch ``(mu, pairing, N)``.

    Args:
        mu: Chemical-potential values, shape ``(batch_size, 1)`` or
            ``(batch_size,)``.
        pairing: Pairing amplitude, a scalar shared by the batch or a tensor
            broadcastable to ``(batch_size, 1)``.
        n_sites: Number of lattice sites, shared by every row.

    Returns:
        A tensor of shape ``(batch_size, 3)`` on the device and dtype of
        ``mu``.
    """
    mu = mu.reshape(-1, 1)
    pairing_col = torch.as_tensor(pairing, dtype=mu.dtype, device=mu.device)
    pairing_col = pairing_col.reshape(-1, 1).expand_as(mu)
    n_col = torch.full_like(mu, float(n_sites))
    return torch.cat([mu, pairing_col, n_col], dim=1)


def split_params(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Split a parameter batch into ``mu``, ``pairing`` and the shared ``N``.

    Args:
        params: A ``(batch_size, 3)`` batch built by :func:`make_params` or
            drawn by :class:`kitaev.operators.OperatorParamSampler`.

    Returns:
        ``(mu, pairing, n_sites)`` with ``mu`` and ``pairing`` of shape
        ``(batch_size, 1)`` and ``n_sites`` a Python ``int``, read from the
        first row.
    """
    mu = params[:, 0:1]
    pairing = params[:, 1:2]
    n_sites = int(round(params[0, 2].item()))
    return mu, pairing, n_sites
