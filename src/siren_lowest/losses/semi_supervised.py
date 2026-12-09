"""The label-anchored folded-spectrum loss (model 1)."""

from __future__ import annotations

import torch

from kitaev import Problem
from kitaev.analytical import bdg_block_batched
from kitaev.residuals import nambu_fsm_terms
from trainkit import Loss, linear_ramp


def _align_sign(psi_pred: torch.Tensor, psi_target: torch.Tensor) -> torch.Tensor:
    """Return ``psi_target`` with each row's overall sign matched to ``psi_pred``.

    Args:
        psi_pred: Predicted eigenvectors, shape ``(batch_size, 2N)``.
        psi_target: Target eigenvectors, the same shape.

    Returns:
        ``psi_target`` with rows negated where their overlap with
        ``psi_pred`` is negative; the sign carries no gradient.
    """
    with torch.no_grad():
        sign = torch.sign(torch.sum(psi_pred * psi_target, dim=1, keepdim=True))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return sign * psi_target


class SemiSupervisedFSMLoss(Loss):
    """Label-anchored folded-spectrum loss for a single-head Nambu model.

    Attributes:
        problem: The chain ``H(mu)`` is built for.
        anneal_duration: Number of epochs over which ``w_phys`` rises from
            ``0.01`` to ``1.0``.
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
            anneal_duration: Number of epochs over which ``w_phys`` rises
                from ``0.01`` to ``1.0``; at least ``1``.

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
        """Compute the label-anchored folded-spectrum loss for a batch.

        Args:
            model: The single-head model being trained. Must return a
                ``(batch_size, 2N)`` unit-norm Nambu eigenvector when
                called on ``mu`` (e.g. :class:`siren_lowest.models.SirenPINN`).
            batch: ``(mu,)`` or ``(mu, energy, psi)``. ``mu`` has shape
                ``(batch_size, 1)``; ``energy``, shape ``(n_labeled, 1)``,
                and ``psi``, shape ``(n_labeled, 2 * n_sites)``, are the
                exact labels of the first ``n_labeled`` rows of ``mu``.
                Without them the data terms are off.
            epoch: Current epoch number, used to anneal ``w_phys``.

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics`` holds the
            four unweighted loss components, the mean absolute
            Rayleigh-quotient energy (``lam_mean``) and the current
            ``physics_wt``.
        """
        physics_weight = linear_ramp(
            epoch, start=0.01, end=1.0, duration=self.anneal_duration
        )

        mu = batch[0]
        psi_pred = model(mu)
        H_batch = bdg_block_batched(
            mu, self.problem.n_sites, self.problem.hopping, self.problem.pairing
        )

        H_psi, E_rayleigh, residual = nambu_fsm_terms(H_batch, psi_pred)
        loss_fsm = torch.mean(H_psi**2)
        loss_var = torch.mean(residual**2)

        if len(batch) >= 3:
            energy, psi = batch[1], batch[2]
            n_labeled = energy.shape[0]
            loss_e = torch.nn.functional.mse_loss(E_rayleigh[:n_labeled], energy)
            loss_psi = torch.nn.functional.mse_loss(
                psi_pred[:n_labeled], _align_sign(psi_pred[:n_labeled], psi)
            )
        else:
            loss_e = torch.zeros((), device=mu.device)
            loss_psi = torch.zeros((), device=mu.device)

        total_loss = loss_e + loss_psi + physics_weight * (loss_fsm + loss_var)

        return total_loss, {
            "e": loss_e.detach(),
            "psi": loss_psi.detach(),
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "lam_mean": E_rayleigh.abs().mean().detach(),
            "physics_wt": physics_weight,
        }
