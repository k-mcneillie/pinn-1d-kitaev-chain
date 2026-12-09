"""The Nambu baseline loss: folded spectrum with a pinned branch (model 2)."""

from __future__ import annotations

import torch

from kitaev import Problem
from kitaev.analytical import bdg_block_batched
from kitaev.residuals import nambu_fsm_terms
from trainkit import Loss, linear_ramp


class PinnedFSMLoss(Loss):
    """Physics loss combining an FSM residual with a pinned-eigenstate term.

    Attributes:
        problem: The chain ``H(mu)`` is built for.
        anneal_duration: Number of epochs over which ``pin_weight``
            decays from ``1.0`` to ``0.01``.
    """

    def __init__(
        self,
        problem: Problem = Problem(),
        *,
        anneal_duration: int = 2000,
    ) -> None:
        """Initialise the loss with its chain and annealing schedule.

        Args:
            problem: The chain ``H(mu)`` is built for.
            anneal_duration: Number of epochs over which ``pin_weight``
                decays from ``1.0`` to ``0.01``; at least ``1``.

        Raises:
            ValueError: If ``anneal_duration`` is below ``1``.
        """
        if anneal_duration < 1:
            raise ValueError("anneal_duration must be at least 1.")
        self.problem = problem
        self.anneal_duration = anneal_duration

    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the pinned-FSM loss and its component metrics for a batch.

        Args:
            model: The model being trained. Must return a unit-norm Nambu
                eigenvector, shape ``(batch_size, 2 * n_sites)``.
            batch: ``(mu, ...)`` with ``mu`` of shape ``(batch_size, 1)``;
                anything after ``mu`` is ignored.
            epoch: Current epoch number, used to anneal ``pin_weight``.

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics``
            contains the individual loss components, the mean absolute
            Rayleigh-quotient energy (``lam_mean``) and the current
            ``pin_weight``.
        """
        pin_weight = linear_ramp(
            epoch, start=1.0, end=0.01, duration=self.anneal_duration
        )

        mu = batch[0]
        psi_pred = model(mu)
        H_batch = bdg_block_batched(
            mu, self.problem.n_sites, self.problem.hopping, self.problem.pairing
        )

        H_psi, E_rayleigh, residual = nambu_fsm_terms(H_batch, psi_pred)
        loss_fsm = torch.mean(H_psi**2)
        loss_pin = torch.mean(torch.nn.functional.softplus(-E_rayleigh, beta=10.0))
        loss_var = torch.mean(residual**2)

        # Xi anticommutes with H and preserves norms, so the particle-hole term
        # equals the variance term; the 1.1 coefficient folds it in.
        total_loss = loss_fsm + 1.1 * loss_var + pin_weight * loss_pin

        return total_loss, {
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "pin": loss_pin.detach(),
            "lam_mean": E_rayleigh.abs().mean().detach(),
            "pin_wt": pin_weight,
        }
