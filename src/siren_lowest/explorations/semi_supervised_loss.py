"""The dual-head model's semi-supervised loss (superseded)."""

from __future__ import annotations

import torch

from kitaev import Problem
from trainkit import Loss

from ..losses.bdg import align_sign, batched_hamiltonian, bdg_operators


class SemiSupervisedLoss(Loss):
    """Semi-supervised loss combining exact-label data terms with FSM/PH residuals.

    See README.md, Design notes: SemiSupervisedLoss.

    Attributes:
        problem: The chain ``H(mu)`` is built for.
        anneal_duration: Number of epochs over which ``physics_weight``
            rises from ``0.01`` to ``1.0``.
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
            anneal_duration: Number of epochs over which
                ``physics_weight`` rises from ``0.01`` to ``1.0``.
        """
        self.problem = problem
        self.anneal_duration = anneal_duration

    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the semi-supervised loss and its component metrics for a batch.

        Args:
            model: The dual-head model being trained. Must return a
                ``(E_pred, psi_pred)`` tuple when called on ``mu``.
            batch: ``(mu,)`` or ``(mu, energy, psi)``. ``energy``, shape
                ``(n_labeled, 1)``, and ``psi``, shape
                ``(n_labeled, 2 * n_sites)``, are the exact labels of the
                first ``n_labeled`` rows of ``mu``. Without them the data
                terms are off.
            epoch: Current epoch number, used to anneal
                ``physics_weight``.

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics``
            contains the four individual (unweighted) loss components
            plus the current ``physics_wt``.
        """
        if epoch < self.anneal_duration:
            physics_weight = 0.01 + 0.99 * (epoch / self.anneal_duration)
        else:
            physics_weight = 1.0

        mu = batch[0]
        H_base, H_mu_diag, Xi = bdg_operators(self.problem, mu)
        E_pred, psi_pred = model(mu)
        H_batch = batched_hamiltonian(H_base, H_mu_diag, mu)

        H_psi = torch.bmm(H_batch, psi_pred.unsqueeze(-1)).squeeze(-1)
        residual = H_psi - E_pred * psi_pred
        loss_res = torch.mean(residual**2)

        Xi_psi = torch.matmul(psi_pred, Xi.T)
        H_Xi_psi = torch.bmm(H_batch, Xi_psi.unsqueeze(-1)).squeeze(-1)
        ph_residual = H_Xi_psi + E_pred * Xi_psi
        loss_ph = torch.mean(ph_residual**2)

        if len(batch) >= 3:
            energy, psi = batch[1], batch[2]
            n_labeled = energy.shape[0]
            loss_e = torch.nn.functional.mse_loss(E_pred[:n_labeled], energy)
            loss_psi = torch.nn.functional.mse_loss(
                psi_pred[:n_labeled], align_sign(psi_pred[:n_labeled], psi)
            )
        else:
            loss_e = torch.zeros((), device=mu.device)
            loss_psi = torch.zeros((), device=mu.device)

        total_loss = loss_e + loss_psi + physics_weight * (loss_res + loss_ph)

        return total_loss, {
            "e": loss_e.detach(),
            "psi": loss_psi.detach(),
            "res": loss_res.detach(),
            "ph": loss_ph.detach(),
            "physics_wt": physics_weight,
        }


if __name__ == "__main__":
    from kitaev.data import SupervisedKitaevDataset
    from trainkit.sampling import MuSampler, SamplingRegion

    from .dual_head import SirenPINNDualHead

    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    sampler = MuSampler([SamplingRegion(0.05, 4.0, 1.0)])
    labelled = SupervisedKitaevDataset(sampler, 16, problem.hamiltonian())
    mu = torch.cat([labelled.mu, sampler.sample(16)])  # labelled rows first
    model = SirenPINNDualHead(n_sites=12)
    loss, metrics = SemiSupervisedLoss(problem)(
        model, (mu, labelled.energy, labelled.psi), epoch=1
    )
    loss.backward()
    print(
        f"loss {loss.item():.4f};",
        ", ".join(f"{k} {float(v):.3g}" for k, v in metrics.items()),
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert all(p.grad is not None for p in model.parameters())
