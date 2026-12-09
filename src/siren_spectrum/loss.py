"""The full-SVD model's training loss."""

from __future__ import annotations

import torch

from kitaev import Problem
from trainkit import Loss, linear_ramp

from .residuals import _svd_residual


class ChiralSVDLoss(Loss):
    """Single Frobenius residual for the full SVD of the chiral block.

    Each optional term is off when its argument is ``None``.

    Attributes:
        problem: The chain ``h(mu)`` is built for.
        gauge_weight: Weight of the frame-smoothness term, or ``None``.
        reweight_eps: Floor for the per-column ``1 / sigma_k^2``
            reweighting, or ``None``.
        curriculum_triples: Number of smallest triples under the curriculum
            weight, or ``None``.
        curriculum_hold: Epochs the curriculum weight is held at ``0``.
        curriculum_ramp: Epochs over which the curriculum weight rises to
            ``1.0``.
    """

    def __init__(
        self,
        problem: Problem = Problem(),
        *,
        gauge_weight: float | None = None,
        reweight_eps: float | None = None,
        curriculum_triples: int | None = None,
        curriculum_hold: int = 500,
        curriculum_ramp: int = 1000,
    ) -> None:
        """Initialise the loss with its chain and its optional terms.

        Args:
            problem: The chain ``h(mu)`` is built for.
            gauge_weight: Weight of the finite-difference frame-smoothness
                term, which compares the frames at ``mu`` and
                ``mu + 0.01``. ``None`` (the default) disables it.
            reweight_eps: Positive floor for the per-column
                ``1 / (sigma_k^2 + reweight_eps^2)`` reweighting.
                ``None`` (the default) disables the reweighting.
            curriculum_triples: Number of smallest predicted triples placed
                under the epoch-keyed curriculum weight. ``None`` (the
                default) disables the curriculum.
            curriculum_hold: Epochs to hold the curriculum weight at ``0``
                before ramping.
            curriculum_ramp: Epochs over which the curriculum weight rises
                linearly from ``0`` to ``1.0``.

        Raises:
            ValueError: If ``gauge_weight`` or ``reweight_eps`` is set and
                not positive, if ``curriculum_triples`` is set outside
                ``[1, n_sites]``, if ``curriculum_hold`` is negative, or if
                ``curriculum_ramp`` is below ``1``.
        """
        if gauge_weight is not None and gauge_weight <= 0.0:
            raise ValueError("gauge_weight must be positive when set.")
        if reweight_eps is not None and reweight_eps <= 0.0:
            raise ValueError("reweight_eps must be positive when set.")
        if curriculum_triples is not None and not (
            1 <= curriculum_triples <= problem.n_sites
        ):
            raise ValueError("curriculum_triples must lie in [1, n_sites] when set.")
        if curriculum_hold < 0:
            raise ValueError("curriculum_hold must be non-negative.")
        if curriculum_ramp < 1:
            raise ValueError("curriculum_ramp must be at least 1.")

        self.problem = problem
        self.gauge_weight = gauge_weight
        self.reweight_eps = reweight_eps
        self.curriculum_triples = curriculum_triples
        self.curriculum_hold = curriculum_hold
        self.curriculum_ramp = curriculum_ramp

    def _curriculum_fraction(self, epoch: int) -> float:
        """Return the curriculum weight on the smallest triples at ``epoch``.

        Args:
            epoch: The 1-based epoch.

        Returns:
            ``0.0`` through the hold, then linear to ``1.0`` over
            ``curriculum_ramp`` epochs, then ``1.0``.
        """
        return linear_ramp(
            epoch,
            start=0.0,
            end=1.0,
            duration=self.curriculum_ramp,
            hold=self.curriculum_hold,
        )

    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the full-SVD Frobenius residual for a batch.

        Args:
            model: The model being trained. Must return an
                ``(U, sigma, V)`` triple of shapes ``(batch_size, N, N)``,
                ``(batch_size, N)`` and ``(batch_size, N, N)`` when called
                on ``mu``. The reconstruction uses the supplied diagonal signs.
            batch: ``(mu, ...)`` with ``mu`` of shape ``(batch_size, 1)``;
                anything after ``mu`` is ignored.
            epoch: Drives the optional curriculum weight; ignored when
                ``curriculum_triples`` is ``None``.

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics`` holds the
            raw Frobenius residual (``svd``), the actually-minimised
            residual after any reweighting/curriculum (``svd_weighted``),
            the mean smallest and largest singular values, an orthogonality
            tripwire for ``U``, the frame-smoothness term (``gauge``, zero
            when it is off) and the curriculum weight (``curriculum_wt``,
            ``1.0`` when the curriculum is off).
        """
        mu = batch[0]
        n_sites = self.problem.n_sites
        u_mat, sigma, v_mat = model(mu)
        resid = _svd_residual(mu, u_mat, sigma, v_mat, self.problem)
        loss_resid = torch.mean(resid**2)
        magnitudes = sigma.abs()

        curriculum_frac = (
            1.0 if self.curriculum_triples is None else self._curriculum_fraction(epoch)
        )
        if self.reweight_eps is None and self.curriculum_triples is None:
            loss_svd = loss_resid
        else:
            col_sq = (resid**2).sum(dim=1)  # (batch, N): per-column residual
            col_weight = torch.ones_like(col_sq)
            if self.reweight_eps is not None:
                col_weight = col_weight / (sigma**2 + self.reweight_eps**2)
            if self.curriculum_triples is not None:
                smallest = torch.topk(
                    magnitudes, self.curriculum_triples, dim=1, largest=False
                ).indices
                ramp = torch.ones_like(col_sq)
                ramp.scatter_(1, smallest, curriculum_frac)
                col_weight = col_weight * ramp
            loss_svd = torch.mean(col_sq * col_weight.detach()) / n_sites

        eye = torch.eye(n_sites, device=u_mat.device, dtype=u_mat.dtype)
        ortho_u = torch.mean((torch.bmm(u_mat.transpose(1, 2), u_mat) - eye) ** 2)

        total_loss = loss_svd
        if self.gauge_weight is not None:
            u_next, _sigma_next, v_next = model(mu + 1e-2)
            loss_gauge = torch.mean((u_next - u_mat) ** 2) + torch.mean(
                (v_next - v_mat) ** 2
            )
            total_loss = loss_svd + self.gauge_weight * loss_gauge
        else:
            loss_gauge = mu.new_zeros(())

        return total_loss, {
            "svd": loss_resid.detach(),
            "svd_weighted": loss_svd.detach(),
            "sigma_min_mean": magnitudes.min(dim=1).values.mean().detach(),
            "sigma_max_mean": magnitudes.max(dim=1).values.mean().detach(),
            "ortho_u": ortho_u.detach(),
            "gauge": loss_gauge.detach(),
            "curriculum_wt": curriculum_frac,
        }


if __name__ == "__main__":
    from kitaev.analytical import chiral_block_batched

    problem = Problem(n_sites=6)

    class ExactSVD(torch.nn.Module):
        """The exact full SVD of ``h(mu)``, by ``torch.linalg.svd``."""

        def forward(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Return the exact ``(U, sigma, V)`` of ``h(mu)``.

            Args:
                x: Chemical-potential values, shape ``(B, 1)``.

            Returns:
                The decomposition ``h = U diag(sigma) V^T``, shapes ``(B, N, N)``,
                ``(B, N)`` and ``(B, N, N)``.
            """
            u, s, vh = torch.linalg.svd(chiral_block_batched(x, 6, 1.0, 0.5))
            return u, s, vh.transpose(1, 2)

    mu = torch.linspace(0.05, 4.0, 16, dtype=torch.float64).unsqueeze(-1)
    loss, metrics = ChiralSVDLoss(problem)(ExactSVD(), (mu,), epoch=1)
    print(
        f"loss at the exact SVD {loss.item():.1e}; svd term {float(metrics['svd']):.1e}"
    )
    assert loss.item() < 1e-20  # no folded-spectrum floor: zero at the exact frames
