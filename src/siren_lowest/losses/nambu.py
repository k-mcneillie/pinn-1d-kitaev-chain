"""The minimal Nambu-basis folded-spectrum loss (model 3)."""

from __future__ import annotations

import torch

from kitaev import Problem
from kitaev.analytical import bdg_block_batched
from kitaev.residuals import nambu_fsm_terms
from trainkit import Loss


class NambuFSMLoss(Loss):
    """Minimal folded-spectrum loss on the Nambu-basis BdG Hamiltonian.

    Attributes:
        problem: The chain ``H(mu)`` is built for.
    """

    def __init__(self, problem: Problem = Problem()) -> None:
        """Initialise the loss with its chain; it has no schedule or weights.

        Args:
            problem: The chain ``H(mu)`` is built for.
        """
        self.problem = problem

    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the folded-spectrum loss and its components for a batch.

        Args:
            model: The model being trained. Must return a
                ``(batch_size, 2N)`` unit-norm Nambu eigenvector when
                called on ``mu``.
            batch: ``(mu, ...)`` with ``mu`` of shape ``(batch_size, 1)``;
                anything after ``mu`` is ignored.
            epoch: Unused (this loss has no annealing schedule).

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics`` holds the
            two loss components and the mean absolute Rayleigh-quotient
            energy.
        """
        del epoch

        mu = batch[0]
        psi_pred = model(mu)
        H_batch = bdg_block_batched(
            mu, self.problem.n_sites, self.problem.hopping, self.problem.pairing
        )

        H_psi, E_rayleigh, residual = nambu_fsm_terms(H_batch, psi_pred)
        loss_fsm = torch.mean(H_psi**2)
        loss_var = torch.mean(residual**2)

        total_loss = loss_fsm + loss_var

        return total_loss, {
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "lam_mean": E_rayleigh.abs().mean().detach(),
        }
