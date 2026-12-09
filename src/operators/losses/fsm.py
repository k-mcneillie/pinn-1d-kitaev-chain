"""The label-free chiral functional for an operator."""

from __future__ import annotations

import torch

from trainkit import Loss

from .terms import _functional_terms, _rayleigh_terms


class ChiralOperatorFSMLoss(Loss):
    """Label-free chiral folded-spectrum loss over a family of chains.

    Attributes:
        hopping: Nearest-neighbour hopping amplitude, ``t``.
    """

    def __init__(self, *, hopping: float = 1.0) -> None:
        """Initialise the loss.

        Args:
            hopping: Nearest-neighbour hopping amplitude, ``t``. ``mu`` and
                ``pairing`` come from each batch.
        """
        self.hopping = hopping

    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the loss for a parameter batch.

        Args:
            model: A chiral operator returning unit-norm ``(u, v)``.
            batch: ``(params, ...)`` with ``params`` the
                ``(batch_size, 3)`` parameter batch ``(mu, pairing, N)``;
                anything after it is ignored.
            epoch: Unused (no schedule).

        Returns:
            ``(loss, metrics)`` with the two components and the batch mean
            of ``|lambda_R|``.
        """
        del epoch
        u, v, h_v, ht_u, lam = _rayleigh_terms(model, batch[0], self.hopping)
        loss_fsm, loss_var = _functional_terms(u, v, h_v, ht_u, lam)
        total = loss_fsm + loss_var
        return total, {
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "lam_mean": lam.abs().mean().detach(),
        }


if __name__ == "__main__":
    from trainkit.sampling import SamplingRegion, stream

    from ..layers import Padding
    from ..models import ChiralFNO1d, fold_from_negative
    from ..sampling import OperatorParamSampler
    from ..spectral import IndexBasis

    torch.manual_seed(0)
    sampler = OperatorParamSampler(
        [SamplingRegion(0.05, 4.0, 1.0)], [8, 12], (0.2, 0.8)
    )
    batch = next(iter(stream(sampler, batch_size=16, steps_per_epoch=1)))
    model = ChiralFNO1d(
        basis=IndexBasis(6),
        padding=Padding(0.25, 8),
        fold=fold_from_negative,
        tie_reflection=False,
        width=16,
        n_layers=2,
    )
    loss, metrics = ChiralOperatorFSMLoss()(model, batch, epoch=1)
    loss.backward()
    print(
        f"loss {loss.item():.4f};",
        ", ".join(f"{k} {float(v):.3g}" for k, v in metrics.items()),
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert any(p.grad is not None for p in model.parameters())
