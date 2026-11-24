"""The supervised control: exact singular pairs as labels."""

from __future__ import annotations

import torch

from trainkit import Loss

from .terms import _per_row_sq_norm, _rayleigh_terms, _sign_free_sq


class ChiralOperatorSupervisedLoss(Loss):
    """Supervised baseline: distance to the exact singular pair.

    See README.md, Design notes: ChiralOperatorSupervisedLoss.

    Attributes:
        hopping: Nearest-neighbour hopping amplitude, ``t``.
    """

    def __init__(self, *, hopping: float = 1.0) -> None:
        """Initialise the loss.

        Args:
            hopping: Nearest-neighbour hopping amplitude, ``t``, used only
                for the reported physics components.
        """
        self.hopping = hopping

    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the loss for a labelled parameter batch.

        Args:
            model: A chiral operator returning unit-norm ``(u, v)``.
            batch: ``(params, energy, psi)``: the ``(batch_size, 3)``
                parameter batch, the exact ``sigma_1``, shape
                ``(batch_size, 1)``, reported but not trained on, and the
                exact ``(u*, v*)``, shape ``(batch_size, 2N)``.
            epoch: Unused.

        Returns:
            ``(loss, metrics)``.

        Raises:
            ValueError: If the batch carries no labels.
        """
        del epoch
        if len(batch) < 3:
            raise ValueError("ChiralOperatorSupervisedLoss needs labelled batches.")
        params, energy, psi = batch[0], batch[1], batch[2]
        u, v, h_v, ht_u, lam = _rayleigh_terms(model, params, self.hopping)
        n_sites = u.shape[1]
        u_star, v_star = psi[:, :n_sites], psi[:, n_sites:]
        loss = _sign_free_sq(u, u_star).mean() + _sign_free_sq(v, v_star).mean()
        metrics: dict[str, torch.Tensor | float] = {
            "data": loss.detach(),
            "fsm": (_per_row_sq_norm(h_v) + _per_row_sq_norm(ht_u)).detach(),
            "var": (
                _per_row_sq_norm(h_v - lam * u) + _per_row_sq_norm(ht_u - lam * v)
            ).detach(),
            "lam_mean": lam.abs().mean().detach(),
        }
        metrics["sigma_mae"] = (lam.abs() - energy).abs().mean().detach()
        return loss, metrics


if __name__ == "__main__":
    from trainkit.sampling import SamplingRegion, stream

    from ..models import ChiralFNO1d
    from ..sampling import OperatorParamSampler

    torch.manual_seed(0)
    sampler = OperatorParamSampler(
        [SamplingRegion(0.05, 4.0, 1.0)], [8, 12], (0.2, 0.8), labels=True
    )
    batch = next(iter(stream(sampler, batch_size=16, steps_per_epoch=1)))
    model = ChiralFNO1d(width=16, n_layers=2, n_modes=6)
    loss, metrics = ChiralOperatorSupervisedLoss()(model, batch, epoch=1)
    loss.backward()
    print(
        f"loss {loss.item():.4f};",
        ", ".join(f"{k} {float(v):.3g}" for k, v in metrics.items()),
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert any(p.grad is not None for p in model.parameters())
