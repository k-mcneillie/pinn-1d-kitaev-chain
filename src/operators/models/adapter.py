"""Presents an operator as a ``kitaev.EigenpairModel`` on one chain."""

from __future__ import annotations

import torch
from torch import nn

from kitaev import EigenpairModel
from kitaev.analytical import (
    chiral_block_batched,
    chiral_pair_to_bdg,
)

from ..params import split_params


class OperatorToBdGAdapter(EigenpairModel):
    """Presents a chiral operator as an ``(E, psi)`` model.

    The operator counterpart of :class:`siren_lowest.ChiralToBdGAdapter`:
    ``E`` is the Rayleigh quotient ``u^T h v`` placed on the ``E >= 0``
    branch and ``psi`` the Nambu-basis eigenvector ``((u + v) / 2, (u - v) / 2)``
    by :func:`kitaev.analytical.chiral_pair_to_bdg`, with ``h``
    rebuilt from each row's ``(mu, pairing)`` at the batch's ``N``.

    Attributes:
        model: The wrapped operator.
        hopping: Hopping ``t`` used to rebuild ``h``.
    """

    def __init__(self, model: nn.Module, *, hopping: float = 1.0) -> None:
        """Wrap ``model``.

        Args:
            model: A chiral operator returning ``(u, v)`` for a parameter
                batch.
            hopping: Hopping ``t``; must match the value trained against.
        """
        super().__init__()
        self.model = model
        self.hopping = hopping

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the operator's eigenpair on each parameter row.

        Args:
            params: A ``(B, 3)`` batch ``(mu, pairing, N)`` with one shared ``N``.

        Returns:
            ``(E_pred, psi_pred)``, of shapes ``(B, 1)`` and ``(B, 2N)``.
        """
        mu, pairing, n_sites = split_params(params)
        u, v = self.model(params)
        h_batch = chiral_block_batched(mu, n_sites, self.hopping, pairing)
        return chiral_pair_to_bdg(u, v, h_batch)


if __name__ == "__main__":
    from ..layers import Padding
    from ..params import make_params
    from ..spectral import IndexBasis
    from .fno import ChiralFNO1d
    from .fold import fold_from_negative

    torch.manual_seed(0)
    model = ChiralFNO1d(
        basis=IndexBasis(6),
        padding=Padding(0.25, 8),
        fold=fold_from_negative,
        tie_reflection=False,
        width=16,
        n_layers=2,
    )
    adapter = OperatorToBdGAdapter(model)
    params = make_params(torch.linspace(0.05, 4.0, 5).unsqueeze(-1), 0.5, n_sites=10)
    with torch.no_grad():
        energy, psi = adapter(params)
    print("untrained energies:", [f"{e:.3f}" for e in energy.squeeze(-1)])
    assert energy.shape == (5, 1) and psi.shape == (5, 20)
    assert torch.allclose(psi.norm(dim=1), torch.ones(5), atol=1e-5)
