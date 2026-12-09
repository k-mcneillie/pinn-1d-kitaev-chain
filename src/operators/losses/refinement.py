"""The chiral functional on Rayleigh-quotient-refined operator outputs."""

from __future__ import annotations

import torch

from trainkit import Loss

from ..refinement import refine_operator_output
from .terms import _functional_terms, _rayleigh_terms, sign_free_sq


class ChiralOperatorRefinementLoss(Loss):
    """Label-free functional plus a Rayleigh-quotient refinement target.

    Attributes:
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        weight: Weight of the refinement term.
        steps: Rayleigh-quotient iterations per target.
        warmup_epochs: Epochs before the refinement term is switched on.
    """

    def __init__(
        self,
        *,
        hopping: float = 1.0,
        weight: float = 1.0,
        steps: int = 1,
        warmup_epochs: int,
    ) -> None:
        """Initialise the loss.

        Args:
            hopping: Nearest-neighbour hopping amplitude, ``t``.
            weight: Weight of the refinement term.
            steps: Rayleigh-quotient iterations per target.
            warmup_epochs: Epochs trained on the functional alone; the
                refinement term applies from epoch ``warmup_epochs + 1``.
        """
        self.hopping = hopping
        self.weight = weight
        self.steps = steps
        self.warmup_epochs = warmup_epochs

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
            epoch: The trainer's epoch number, which starts at one; sets the
                warm-up.

        Returns:
            ``(loss, metrics)``: the functional's components, the
            refinement term and the fraction of rows it was applied to.
        """
        params = batch[0]
        u, v, h_v, ht_u, lam = _rayleigh_terms(model, params, self.hopping)
        loss_fsm, loss_var = _functional_terms(u, v, h_v, ht_u, lam)
        total = loss_fsm + loss_var
        metrics: dict[str, torch.Tensor | float] = {
            "fsm": loss_fsm.detach(),
            "var": loss_var.detach(),
            "lam_mean": lam.abs().mean().detach(),
            "ref": 0.0,
            "ref_accepted": 0.0,
        }
        if epoch <= self.warmup_epochs:
            return total, metrics
        u_ref, v_ref, energy_ref = refine_operator_output(
            params, u, v, hopping=self.hopping, steps=self.steps
        )
        energy = ((h_v**2).sum(dim=1) + (ht_u**2).sum(dim=1)).detach().cpu().double()
        # Relative and absolute slack absorb the float32 rounding of `energy`.
        accept = energy_ref <= energy * (1.0 + 1e-6) + 1e-12
        accept = accept.to(device=u.device, dtype=u.dtype)
        u_ref = u_ref.to(device=u.device, dtype=u.dtype)
        v_ref = v_ref.to(device=u.device, dtype=u.dtype)
        per_row = sign_free_sq(u, u_ref) + sign_free_sq(v, v_ref)
        loss_ref = (accept * per_row).mean()
        metrics["ref"] = loss_ref.detach()
        metrics["ref_accepted"] = accept.mean().detach()
        return total + self.weight * loss_ref, metrics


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
    loss, metrics = ChiralOperatorRefinementLoss(warmup_epochs=0)(model, batch, epoch=1)
    loss.backward()
    print(
        f"loss {loss.item():.4f};",
        ", ".join(f"{k} {float(v):.3g}" for k, v in metrics.items()),
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert any(p.grad is not None for p in model.parameters())
