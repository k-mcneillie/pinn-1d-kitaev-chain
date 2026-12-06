"""The chiral folded-spectrum loss on the chiral block (model 4)."""

from __future__ import annotations

import torch

from kitaev import Problem
from kitaev.analytical import (
    chiral_block_matvec,
)
from trainkit import Loss


class ChiralFSMLoss(Loss):
    """Folded-spectrum loss on the Majorana-basis chiral block ``h(mu)``.

    See README.md, Design notes: ChiralFSMLoss.

    Attributes:
        problem: The chain ``h(mu)`` is built for.
    """

    def __init__(self, problem: Problem = Problem()) -> None:
        """Initialise the loss with its chain.

        Args:
            problem: The chain ``h(mu)`` is built for.
        """
        self.problem = problem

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
        h_v = chiral_block_matvec(mu, v, hopping=hopping, pairing=pairing)
        ht_u = chiral_block_matvec(
            mu, u, hopping=hopping, pairing=pairing, adjoint=True
        )

        loss_fsm = torch.mean(h_v**2) + torch.mean(ht_u**2)

        lam_rayleigh = torch.sum(u * h_v, dim=1, keepdim=True)

        loss_var = torch.mean((h_v - lam_rayleigh * u) ** 2) + torch.mean(
            (ht_u - lam_rayleigh * v) ** 2
        )

        total_loss = loss_fsm + loss_var

        return total_loss, {
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "lam_mean": lam_rayleigh.abs().mean().detach(),
        }


if __name__ == "__main__":
    from trainkit.sampling import MuSampler, SamplingRegion

    from ..models import SirenPINNChiral

    torch.manual_seed(0)
    problem = Problem(n_sites=6)
    model = SirenPINNChiral(n_sites=6)
    mu = MuSampler([SamplingRegion(0.05, 4.0, 1.0)]).sample(32)
    loss, metrics = ChiralFSMLoss(problem)(model, (mu,), epoch=1)
    loss.backward()
    print(
        f"loss {loss.item():.4f};",
        ", ".join(f"{k} {float(v):.3g}" for k, v in metrics.items()),
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert set(metrics) == {"fsm", "var", "lam_mean"}
    assert all(p.grad is not None for p in model.parameters())
