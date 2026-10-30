"""Losses for the chiral neural operators.

Three training signals for the same models:

- :class:`ChiralOperatorFSMLoss`, label-free: the folded-spectrum and
  eigenvector-consistency functional of
  :class:`kitaev.training.loss.ChiralFSMLoss`, with ``h`` rebuilt per row
  from that row's ``(mu, delta)`` at the batch's ``N``.
- :class:`ChiralOperatorRefinementLoss`, label-free: the same functional
  plus a regression onto the model's own output after one Rayleigh-quotient
  step, a Newton-type preconditioner of the functional.
- :class:`ChiralOperatorSupervisedLoss`, the supervised baseline: the
  distance to the exact singular pair, minimised over the two chiral sign
  gauges.

Training both on one architecture separates two questions: whether the
architecture can represent the map at all (the supervised fit), and whether
the physics functional can train it without labels.

Both follow the :class:`kitaev.training.loss.BaseLoss` contract, so both
train through :class:`kitaev.training.UnifiedTrainer`. The batch argument
is a parameter batch (:mod:`kitaev.operators.params`); ``H_base``,
``H_mu_diag``, ``Xi`` and ``epoch`` are unused, as in ``ChiralFSMLoss``.
"""

from __future__ import annotations

import torch

from kitaev.analytical import chiral_block_matvec
from kitaev.training.loss import BaseLoss

from .params import split_params
from .refinement import refine_operator_output


def _rayleigh_terms(
    model: torch.nn.Module, params: torch.Tensor, hopping: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(u, v, h v, h^T u, lambda_R)`` for a parameter batch."""
    mu, delta, _n_sites = split_params(params)
    u, v = model(params)
    h_v = chiral_block_matvec(mu, v, hopping=hopping, pairing=delta)
    ht_u = chiral_block_matvec(mu, u, hopping=hopping, pairing=delta, adjoint=True)
    lam = torch.sum(u * h_v, dim=1, keepdim=True)
    return u, v, h_v, ht_u, lam


def _per_row_sq_norm(x: torch.Tensor) -> torch.Tensor:
    """Batch mean of the per-row squared Euclidean norm."""
    return (x**2).sum(dim=1).mean()


class ChiralOperatorFSMLoss(BaseLoss):
    """Label-free chiral folded-spectrum loss over a family of chains.

    The functional of :class:`kitaev.training.loss.ChiralFSMLoss`,

        loss_fsm = <||h v||^2> + <||h^T u||^2>,
        loss_var = <||h v - lambda_R u||^2> + <||h^T u - lambda_R v||^2>,

    with ``lambda_R = u^T h v``, summed with equal weight and no schedule.
    One difference in normalisation: each squared norm is summed over the
    sites and then averaged over the batch, where ``ChiralFSMLoss`` averages
    over sites as well. At a fixed ``N`` the two differ by the constant
    factor ``N``; across a family of chains the per-row norm keeps the
    minimum of ``||h v||^2`` equal to ``sigma_1^2``, independent of ``N``,
    so batches of different length carry the same weight.

    Attributes:
        hopping: Nearest-neighbour hopping amplitude, ``t``.
    """

    def __init__(self, *, hopping: float = 1.0) -> None:
        """Initialise the loss.

        Args:
            hopping: Nearest-neighbour hopping amplitude, ``t``. ``mu`` and
                ``delta`` come from each batch.
        """
        self.hopping = hopping

    def __call__(
        self,
        model: torch.nn.Module,
        mu_batch: torch.Tensor,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the loss for a parameter batch.

        Args:
            model: A chiral operator returning unit-norm ``(u, v)``.
            mu_batch: The ``(batch_size, 3)`` parameter batch
                ``(mu, delta, N)``.
            H_base: Unused (kept for the :class:`BaseLoss` contract).
            H_mu_diag: Unused.
            Xi: Unused.
            epoch: Unused (no schedule).

        Returns:
            ``(loss, metrics)`` with the two components and the batch mean
            of ``|lambda_R|``.
        """
        del H_base, H_mu_diag, Xi, epoch
        u, v, h_v, ht_u, lam = _rayleigh_terms(model, mu_batch, self.hopping)
        loss_fsm = _per_row_sq_norm(h_v) + _per_row_sq_norm(ht_u)
        loss_var = _per_row_sq_norm(h_v - lam * u) + _per_row_sq_norm(ht_u - lam * v)
        total = loss_fsm + loss_var
        return total, {
            "fsm": loss_fsm.item(),
            "var": loss_var.item(),
            "lam_mean": lam.abs().mean().item(),
        }


def _sign_free_sq(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-row ``min_s ||x - s target||^2`` over ``s in {+1, -1}``."""
    return torch.minimum(((x - target) ** 2).sum(dim=1), ((x + target) ** 2).sum(dim=1))


class ChiralOperatorRefinementLoss(BaseLoss):
    """Label-free functional plus a Rayleigh-quotient refinement target.

        loss = loss_fsm + loss_var + weight * loss_ref,
        loss_ref = < min_s ||u - s u~||^2 + min_s ||v - s v~||^2 >,

    with ``loss_fsm`` and ``loss_var`` as in :class:`ChiralOperatorFSMLoss`
    and ``(u~, v~)`` the model's own prediction after ``steps``
    Rayleigh-quotient iterations (:func:`kitaev.operators.rqi_refine`),
    held fixed (no gradient flows through the refinement).

    Why. The functional is a variational problem whose Hessian condition
    number is about ``sigma_max^2 / (sigma_2^2 - sigma_1^2)``. In the
    trivial phase ``sigma_1`` and ``sigma_2`` are neighbouring standing
    waves, so the condition number grows as ``N^2``; in the topological
    phase it is fixed by the bulk gap. The refined pair is far closer to the
    exact pair than the prediction (RQI converges cubically), so regressing
    onto it gives a gradient whose conditioning does not depend on ``N``.
    The target uses only ``h``, as the functional does: no labels enter.
    This is the Newton-step loss of the Newton-informed neural operator
    (Hao, Liu & Yang, NeurIPS 2024) applied to the singular-pair problem.

    Guards. RQI converges to the pair nearest the current Rayleigh quotient,
    which is the smallest only once the prediction is close to it. The
    refinement term is therefore off for the first ``warmup_epochs`` epochs,
    and afterwards a row contributes only if refinement does not raise its
    folded energy ``||h v||^2 + ||h^T u||^2``. For unit vectors that energy
    is at least ``2 sigma_1^2`` and attains it only at the smallest pair, so
    a refinement onto that pair is always accepted, while one onto a larger
    pair from a prediction already nearer the smallest is rejected and left
    to the functional. The Rayleigh quotient would not serve as the test: it
    can lie below ``sigma_1`` for a vector that is not a singular pair.

    The refinement runs in float64 on the CPU (see
    :mod:`kitaev.operators.refinement`).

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
        warmup_epochs: int = 0,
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
        mu_batch: torch.Tensor,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the loss for a parameter batch.

        Args:
            model: A chiral operator returning unit-norm ``(u, v)``.
            mu_batch: The ``(batch_size, 3)`` parameter batch
                ``(mu, delta, N)``.
            H_base: Unused.
            H_mu_diag: Unused.
            Xi: Unused.
            epoch: The trainer's epoch number, which starts at one; sets the
                warm-up.

        Returns:
            ``(loss, metrics)``: the functional's components, the
            refinement term and the fraction of rows it was applied to.
        """
        del H_base, H_mu_diag, Xi
        u, v, h_v, ht_u, lam = _rayleigh_terms(model, mu_batch, self.hopping)
        loss_fsm = _per_row_sq_norm(h_v) + _per_row_sq_norm(ht_u)
        loss_var = _per_row_sq_norm(h_v - lam * u) + _per_row_sq_norm(ht_u - lam * v)
        total = loss_fsm + loss_var
        metrics = {
            "fsm": loss_fsm.item(),
            "var": loss_var.item(),
            "lam_mean": lam.abs().mean().item(),
            "ref": 0.0,
            "ref_accepted": 0.0,
        }
        if epoch <= self.warmup_epochs:
            return total, metrics
        u_ref, v_ref, energy_ref = refine_operator_output(
            mu_batch, u, v, hopping=self.hopping, steps=self.steps
        )
        energy = ((h_v**2).sum(dim=1) + (ht_u**2).sum(dim=1)).detach().cpu().double()
        # Relative and absolute slack absorb the float32 rounding of `energy`.
        accept = energy_ref <= energy * (1.0 + 1e-6) + 1e-12
        accept = accept.to(device=u.device, dtype=u.dtype)
        u_ref = u_ref.to(device=u.device, dtype=u.dtype)
        v_ref = v_ref.to(device=u.device, dtype=u.dtype)
        per_row = _sign_free_sq(u, u_ref) + _sign_free_sq(v, v_ref)
        loss_ref = (accept * per_row).mean()
        metrics["ref"] = loss_ref.item()
        metrics["ref_accepted"] = accept.mean().item()
        return total + self.weight * loss_ref, metrics


class ChiralOperatorSupervisedLoss(BaseLoss):
    """Supervised baseline: distance to the exact singular pair.

        loss = < min_s ||u - s u*||^2 > + < min_s ||v - s v*||^2 >,
        s in {+1, -1},

    with ``(u*, v*)`` the exact smallest singular pair. Minimising over the
    sign of each vector separately makes the loss invariant to both gauges
    the chiral problem leaves open, the global sign ``(u, v) -> (-u, -v)``
    and the branch ``(u, v) -> (u, -v)``. For unit vectors each term is the
    squared relative L2 error, the standard neural-operator training loss.
    The physics components are also reported, without gradient, so the
    supervised and label-free runs can be read on the same axes.

    The labels arrive as ``psi_batch`` (the concatenated ``(u*, v*)``) and
    ``energy_batch`` (``sigma_1``) through
    :class:`kitaev.training.UnifiedTrainer`, from an
    :class:`kitaev.operators.OperatorParamSampler` built with
    ``labels=True``.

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
        mu_batch: torch.Tensor,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        epoch: int,
        *,
        energy_batch: torch.Tensor | None = None,
        psi_batch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the loss for a labelled parameter batch.

        Args:
            model: A chiral operator returning unit-norm ``(u, v)``.
            mu_batch: The ``(batch_size, 3)`` parameter batch.
            H_base: Unused.
            H_mu_diag: Unused.
            Xi: Unused.
            epoch: Unused.
            energy_batch: Exact ``sigma_1``, shape ``(batch_size, 1)``;
                reported, not trained on.
            psi_batch: Exact ``(u*, v*)``, shape ``(batch_size, 2N)``.

        Returns:
            ``(loss, metrics)``.

        Raises:
            ValueError: If ``psi_batch`` is missing.
        """
        del H_base, H_mu_diag, Xi, epoch
        if psi_batch is None:
            raise ValueError("ChiralOperatorSupervisedLoss needs labelled batches.")
        u, v, h_v, ht_u, lam = _rayleigh_terms(model, mu_batch, self.hopping)
        n_sites = u.shape[1]
        u_star, v_star = psi_batch[:, :n_sites], psi_batch[:, n_sites:]
        loss = _sign_free_sq(u, u_star).mean() + _sign_free_sq(v, v_star).mean()
        metrics = {
            "data": loss.item(),
            "fsm": (_per_row_sq_norm(h_v) + _per_row_sq_norm(ht_u)).item(),
            "var": (
                _per_row_sq_norm(h_v - lam * u) + _per_row_sq_norm(ht_u - lam * v)
            ).item(),
            "lam_mean": lam.abs().mean().item(),
        }
        if energy_batch is not None:
            metrics["sigma_mae"] = (lam.abs() - energy_batch).abs().mean().item()
        return loss, metrics
