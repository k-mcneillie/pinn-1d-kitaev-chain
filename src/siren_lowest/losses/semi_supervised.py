"""The label-anchored folded-spectrum loss (model 1)."""

from __future__ import annotations

import torch

from kitaev import Problem
from trainkit import Loss

from .bdg import align_sign, batched_hamiltonian, bdg_operators


class SemiSupervisedFSMLoss(Loss):
    """Label-anchored folded-spectrum loss for a single-head Nambu model.

    See README.md, Design notes: SemiSupervisedFSMLoss.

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
                from ``0.01`` to ``1.0``.
        """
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
        if epoch < self.anneal_duration:
            physics_weight = 0.01 + 0.99 * (epoch / self.anneal_duration)
        else:
            physics_weight = 1.0

        mu = batch[0]
        H_base, H_mu_diag, _Xi = bdg_operators(self.problem, mu)
        psi_pred = model(mu)
        H_batch = batched_hamiltonian(H_base, H_mu_diag, mu)

        H_psi = torch.bmm(H_batch, psi_pred.unsqueeze(-1)).squeeze(-1)
        loss_fsm = torch.mean(H_psi**2)

        E_rayleigh = torch.sum(psi_pred * H_psi, dim=1, keepdim=True)
        loss_var = torch.mean((H_psi - E_rayleigh * psi_pred) ** 2)

        if len(batch) >= 3:
            energy, psi = batch[1], batch[2]
            n_labeled = energy.shape[0]
            loss_e = torch.nn.functional.mse_loss(E_rayleigh[:n_labeled], energy)
            loss_psi = torch.nn.functional.mse_loss(
                psi_pred[:n_labeled], align_sign(psi_pred[:n_labeled], psi)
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


if __name__ == "__main__":
    from kitaev.data import SupervisedKitaevDataset
    from trainkit.sampling import MuSampler, SamplingRegion

    from ..models import SirenPINN

    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    sampler = MuSampler([SamplingRegion(0.05, 4.0, 1.0)])
    labelled = SupervisedKitaevDataset(sampler, 16, problem.hamiltonian())
    mu = torch.cat([labelled.mu, sampler.sample(16)])  # labelled rows first
    model = SirenPINN(n_sites=12)
    loss_fn = SemiSupervisedFSMLoss(problem)
    loss, metrics = loss_fn(model, (mu, labelled.energy, labelled.psi), epoch=1)
    loss.backward()
    print(
        f"loss {loss.item():.4f};",
        ", ".join(f"{k} {float(v):.3g}" for k, v in metrics.items()),
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert set(metrics) == {"e", "psi", "fsm", "var", "lam_mean", "physics_wt"}
    _, label_free = loss_fn(model, (mu,), epoch=1)  # a batch without labels
    assert float(label_free["e"]) == float(label_free["psi"]) == 0.0  # no data terms
