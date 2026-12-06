"""The Nambu baseline loss: folded spectrum with a pinned branch (model 2)."""

from __future__ import annotations

import torch

from kitaev import Problem
from trainkit import Loss

from .bdg import batched_hamiltonian, bdg_operators


class PinnedFSMLoss(Loss):
    """Physics loss combining an FSM residual with a pinned-eigenstate term.

    See README.md, Design notes: PinnedFSMLoss.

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
                decays from ``1.0`` to ``0.01``.
        """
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
            contains the individual loss components plus the current
            ``pin_weight``.
        """
        if epoch < self.anneal_duration:
            pin_weight = 1.0 - 0.99 * (epoch / self.anneal_duration)
        else:
            pin_weight = 0.01

        mu = batch[0]
        H_base, H_mu_diag, Xi = bdg_operators(self.problem, mu)
        psi_pred = model(mu)
        H_batch = batched_hamiltonian(H_base, H_mu_diag, mu)

        H_psi = torch.bmm(H_batch, psi_pred.unsqueeze(-1)).squeeze(-1)
        loss_fsm = torch.mean(H_psi**2)

        E_rayleigh = torch.sum(psi_pred * H_psi, dim=1, keepdim=True)
        loss_pin = torch.mean(torch.nn.functional.softplus(-E_rayleigh, beta=10.0))
        loss_var = torch.mean((H_psi - E_rayleigh * psi_pred) ** 2)

        Xi_psi = torch.matmul(psi_pred, Xi.T)
        H_Xi_psi = torch.bmm(H_batch, Xi_psi.unsqueeze(-1)).squeeze(-1)
        PH_res = H_Xi_psi + E_rayleigh * Xi_psi
        loss_ph = torch.mean(PH_res**2)

        total_loss = loss_fsm + loss_var + 0.1 * loss_ph + pin_weight * loss_pin

        return total_loss, {
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "pin": loss_pin.detach(),
            "ph": loss_ph.detach(),
            "pin_wt": pin_weight,
        }


if __name__ == "__main__":
    from trainkit.sampling import MuSampler, SamplingRegion

    from ..models import SirenPINN

    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    model = SirenPINN(n_sites=12)
    mu = MuSampler([SamplingRegion(0.05, 4.0, 1.0)]).sample(32)
    loss, metrics = PinnedFSMLoss(problem)(model, (mu,), epoch=1)
    loss.backward()
    print(
        f"loss {loss.item():.4f};",
        ", ".join(f"{k} {float(v):.3g}" for k, v in metrics.items()),
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert set(metrics) == {"fsm", "var", "pin", "ph", "pin_wt"}
    assert all(p.grad is not None for p in model.parameters())
