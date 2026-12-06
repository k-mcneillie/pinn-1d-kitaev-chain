"""The full-SVD model's training loss."""

from __future__ import annotations

import torch

from kitaev import Problem
from kitaev.analytical import chiral_block_batched
from trainkit import Loss


class ChiralSVDLoss(Loss):
    """Single Frobenius residual for the full SVD of the chiral block.

    See README.md, Design notes: ChiralSVDLoss.

    Attributes:
        problem: The chain ``h(mu)`` is built for.
        gauge_weight: Weight of the optional frame-smoothness term.
        gauge_delta: Finite-difference step in ``mu`` for that term.
        reweight_eps: Floor for the per-column ``1 / sigma_k^2``
            reweighting, or ``None`` to disable it.
        curriculum_triples: Number of smallest triples under the curriculum
            weight, or ``0`` to disable the curriculum.
        curriculum_hold: Epochs the curriculum weight is held at
            ``curriculum_start``.
        curriculum_ramp: Epochs over which the curriculum weight rises to
            ``1.0``.
        curriculum_start: The held (initial) curriculum weight, in
            ``[0, 1]``.
    """

    def __init__(
        self,
        problem: Problem = Problem(),
        *,
        gauge_weight: float = 0.0,
        gauge_delta: float = 1e-2,
        reweight_eps: float | None = None,
        curriculum_triples: int = 0,
        curriculum_hold: int = 500,
        curriculum_ramp: int = 1000,
        curriculum_start: float = 0.0,
    ) -> None:
        """Initialise the loss with its chain and its optional terms.

        Args:
            problem: The chain ``h(mu)`` is built for.
            gauge_weight: Weight of the finite-difference frame-smoothness
                term. ``0.0`` (the default) disables it entirely.
            gauge_delta: Step in ``mu`` used by the smoothness term.
            reweight_eps: Positive floor for the per-column
                ``1 / (sigma_k^2 + reweight_eps^2)`` reweighting.
                ``None`` (the default) disables the reweighting.
            curriculum_triples: Number of smallest predicted triples placed
                under the epoch-keyed curriculum weight. ``0`` (the
                default) disables the curriculum.
            curriculum_hold: Epochs to hold the curriculum weight at
                ``curriculum_start`` before ramping.
            curriculum_ramp: Epochs over which the curriculum weight rises
                linearly from ``curriculum_start`` to ``1.0``.
            curriculum_start: The held (initial) curriculum weight, in
                ``[0, 1]``.

        Raises:
            ValueError: If ``reweight_eps`` is not positive, if
                ``curriculum_triples`` is outside ``[0, n_sites]``, if
                ``curriculum_hold`` is negative, if ``curriculum_ramp`` is
                below ``1``, or if ``curriculum_start`` is outside
                ``[0, 1]``.
        """
        if reweight_eps is not None and reweight_eps <= 0.0:
            raise ValueError("reweight_eps must be positive when set.")
        if not 0 <= curriculum_triples <= problem.n_sites:
            raise ValueError("curriculum_triples must lie in [0, n_sites].")
        if curriculum_hold < 0:
            raise ValueError("curriculum_hold must be non-negative.")
        if curriculum_ramp < 1:
            raise ValueError("curriculum_ramp must be at least 1.")
        if not 0.0 <= curriculum_start <= 1.0:
            raise ValueError("curriculum_start must lie in [0, 1].")

        self.problem = problem
        self.gauge_weight = gauge_weight
        self.gauge_delta = gauge_delta
        self.reweight_eps = reweight_eps
        self.curriculum_triples = curriculum_triples
        self.curriculum_hold = curriculum_hold
        self.curriculum_ramp = curriculum_ramp
        self.curriculum_start = curriculum_start

    def _curriculum_fraction(self, epoch: int) -> float:
        """Return the curriculum weight on the smallest triples at ``epoch``.

        Args:
            epoch: The 1-based epoch.

        Returns:
            ``1.0`` when the curriculum is disabled; otherwise
            ``curriculum_start`` through the hold, then linear to ``1.0``
            over ``curriculum_ramp`` epochs, then ``1.0``.
        """
        if self.curriculum_triples == 0:
            return 1.0
        if epoch <= self.curriculum_hold:
            return self.curriculum_start
        progress = (epoch - self.curriculum_hold) / self.curriculum_ramp
        if progress >= 1.0:
            return 1.0
        return self.curriculum_start + (1.0 - self.curriculum_start) * progress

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
                on ``mu``.
            batch: ``(mu, ...)`` with ``mu`` of shape ``(batch_size, 1)``;
                anything after ``mu`` is ignored.
            epoch: Drives the optional curriculum weight; ignored when
                ``curriculum_triples == 0``.

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics`` holds the
            raw Frobenius residual (``svd``), the actually-minimised
            residual after any reweighting/curriculum (``svd_weighted``),
            the mean smallest and largest singular values, an orthogonality
            tripwire for ``U``, the optional gauge term with its weight,
            the reweighting floor and the current curriculum weight.
        """
        mu = batch[0]
        n_sites = self.problem.n_sites
        u_mat, sigma, v_mat = model(mu)
        h_batch = chiral_block_batched(
            mu, n_sites, self.problem.hopping, self.problem.pairing
        )

        resid = torch.bmm(h_batch, v_mat) - u_mat * sigma.unsqueeze(1)
        loss_resid = torch.mean(resid**2)

        curriculum_frac = self._curriculum_fraction(epoch)
        if self.reweight_eps is None and self.curriculum_triples == 0:
            loss_svd = loss_resid
        else:
            col_sq = (resid**2).sum(dim=1)  # (batch, N): per-column residual
            col_weight = torch.ones_like(col_sq)
            if self.reweight_eps is not None:
                col_weight = col_weight / (sigma**2 + self.reweight_eps**2)
            if self.curriculum_triples > 0:
                smallest = torch.topk(
                    sigma, self.curriculum_triples, dim=1, largest=False
                ).indices
                ramp = torch.ones_like(col_sq)
                ramp.scatter_(1, smallest, curriculum_frac)
                col_weight = col_weight * ramp
            loss_svd = torch.mean(col_sq * col_weight.detach()) / n_sites

        eye = torch.eye(n_sites, device=u_mat.device, dtype=u_mat.dtype)
        ortho_u = torch.mean((torch.bmm(u_mat.transpose(1, 2), u_mat) - eye) ** 2)

        if self.gauge_weight > 0.0:
            u_next, _sigma_next, v_next = model(mu + self.gauge_delta)
            loss_gauge = torch.mean((u_next - u_mat) ** 2) + torch.mean(
                (v_next - v_mat) ** 2
            )
        else:
            loss_gauge = mu.new_zeros(())

        total_loss = loss_svd + self.gauge_weight * loss_gauge

        return total_loss, {
            "svd": loss_resid.detach(),
            "svd_weighted": loss_svd.detach(),
            "sigma_min_mean": sigma.min(dim=1).values.mean().detach(),
            "sigma_max_mean": sigma.max(dim=1).values.mean().detach(),
            "ortho_u": ortho_u.detach(),
            "gauge": loss_gauge.detach(),
            "gauge_wt": self.gauge_weight,
            "reweight_eps": self.reweight_eps if self.reweight_eps is not None else 0.0,
            "curriculum_wt": curriculum_frac,
        }


if __name__ == "__main__":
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
