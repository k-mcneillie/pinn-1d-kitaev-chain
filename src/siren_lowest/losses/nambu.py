"""The minimal Nambu-basis folded-spectrum loss (model 3)."""

from __future__ import annotations

import torch

from kitaev import Problem
from trainkit import Loss

from .bdg import batched_hamiltonian, bdg_operators


class NambuFSMLoss(Loss):
    """Minimal folded-spectrum loss on the Nambu-basis BdG Hamiltonian.

    See README.md, Design notes: NambuFSMLoss.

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
        H_base, H_mu_diag, _Xi = bdg_operators(self.problem, mu)
        psi_pred = model(mu)
        H_batch = batched_hamiltonian(H_base, H_mu_diag, mu)

        H_psi = torch.bmm(H_batch, psi_pred.unsqueeze(-1)).squeeze(-1)
        loss_fsm = torch.mean(H_psi**2)

        E_rayleigh = torch.sum(psi_pred * H_psi, dim=1, keepdim=True)
        loss_var = torch.mean((H_psi - E_rayleigh * psi_pred) ** 2)

        total_loss = loss_fsm + loss_var

        return total_loss, {
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "lam_mean": E_rayleigh.abs().mean().detach(),
        }


if __name__ == "__main__":
    from trainkit.sampling import MuSampler, SamplingRegion

    from ..models import SirenPINNNambuFolded

    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    model = SirenPINNNambuFolded(n_sites=12)
    mu = MuSampler([SamplingRegion(0.05, 4.0, 1.0)]).sample(32)
    loss, metrics = NambuFSMLoss(problem)(model, (mu,), epoch=1)
    loss.backward()
    print(
        f"loss {loss.item():.4f};",
        ", ".join(f"{k} {float(v):.3g}" for k, v in metrics.items()),
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert set(metrics) == {"fsm", "var", "lam_mean"}
    assert all(p.grad is not None for p in model.parameters())
