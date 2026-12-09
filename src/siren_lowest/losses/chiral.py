"""The chiral folded-spectrum loss on the chiral block (model 4)."""

from __future__ import annotations

import torch

from kitaev import Problem
from kitaev.residuals import chiral_rayleigh_terms
from trainkit import Loss


class ChiralFSMLoss(Loss):
    """Folded-spectrum loss on the Majorana-basis chiral block ``h(mu)``.

    Attributes:
        problem: The chain ``h(mu)`` is built for.
        consistency_weight: Multiplier of the two eigenvector residuals.
    """

    def __init__(
        self, problem: Problem = Problem(), *, consistency_weight: float = 1.0
    ) -> None:
        """Initialise the loss with its chain.

        Args:
            problem: The chain ``h(mu)`` is built for.
            consistency_weight: Non-negative weight of the consistency term.

        Raises:
            ValueError: If the weight is negative or non-finite.
        """
        if not 0.0 <= consistency_weight < float("inf"):
            raise ValueError("consistency_weight must be finite and non-negative.")
        self.problem = problem
        self.consistency_weight = consistency_weight

    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the chiral folded-spectrum loss for a batch.

        Args:
            model: The model being trained. Must return a ``(u, v)`` tuple
                of unit-norm ``(batch_size, n_sites)`` tensors when called
                on ``mu``.
            batch: ``(mu, ...)`` with ``mu`` of shape ``(batch_size, 1)``;
                anything after ``mu`` is ignored.
            epoch: Unused (this loss has no annealing schedule).

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics`` holds the
            two loss components and the mean Rayleigh-quotient energy.
        """
        del epoch

        mu = batch[0]
        hopping, pairing = self.problem.hopping, self.problem.pairing
        u, v = model(mu)
        h_v, ht_u, lam_rayleigh = chiral_rayleigh_terms(
            mu, u, v, hopping=hopping, pairing=pairing
        )

        loss_fsm = torch.mean(h_v**2) + torch.mean(ht_u**2)
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and self.consistency_weight > 0
        ):
            loss_var = torch.mean((h_v - lam_rayleigh * u) ** 2) + torch.mean(
                (ht_u - lam_rayleigh * v) ** 2
            )
        total_loss = loss_fsm
        if self.consistency_weight > 0:
            total_loss = loss_fsm + self.consistency_weight * loss_var

        return total_loss, {
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "lam_mean": lam_rayleigh.abs().mean().detach(),
        }
