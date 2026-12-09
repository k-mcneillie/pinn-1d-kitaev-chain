"""Present a chiral lowest-mode model in the BdG basis."""

from __future__ import annotations

import torch

from kitaev import EigenpairModel, Problem
from kitaev.analytical import (
    chiral_block_batched,
    chiral_pair_to_bdg,
)

from .siren_chiral import SirenPINNChiral


class ChiralToBdGAdapter(EigenpairModel):
    """Presents a :class:`SirenPINNChiral` as an ``(E, psi)`` model.

    Attributes:
        model: The wrapped :class:`SirenPINNChiral`.
        problem: The chain ``h(mu)`` is rebuilt for.
    """

    def __init__(self, model: SirenPINNChiral, problem: Problem) -> None:
        """Wrap a chiral model in the ``(E, psi)`` interface.

        Args:
            model: The :class:`SirenPINNChiral` to wrap.
            problem: The chain the model was trained on.

        Raises:
            ValueError: If the model and problem have different site counts.
        """
        super().__init__()
        if problem.n_sites != model.n_sites:
            raise ValueError(
                f"Problem has {problem.n_sites} sites, model has {model.n_sites}."
            )
        self.model = model
        self.problem = problem

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(E_pred, psi_pred)`` for the wrapped chiral model.

        Args:
            x: Chemical-potential values, shape ``(batch_size, 1)``.

        Returns:
            A tuple ``(E_pred, psi_pred)`` of shapes ``(batch_size, 1)`` and
            ``(batch_size, 2 * n_sites)``.
        """
        u, v = self.model(x)
        problem = self.problem
        h_batch = chiral_block_batched(
            x, problem.n_sites, problem.hopping, problem.pairing
        )
        return chiral_pair_to_bdg(u, v, h_batch)
