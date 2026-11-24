from __future__ import annotations

from functools import cache

import torch

from kitaev import Problem
from kitaev.analytical import (
    bdg_operator_split,
    chiral_block_matvec,
)
from trainkit import Loss


def batched_hamiltonian(
    H_base: torch.Tensor, H_mu_diag: torch.Tensor, mu: torch.Tensor
) -> torch.Tensor:
    """``H(mu) = H_base + mu * H_mu_diag`` for a ``(B, 1)`` batch: ``(B, 2N, 2N)``."""
    return H_base.unsqueeze(0) + mu.unsqueeze(-1) * H_mu_diag.unsqueeze(0)


def bdg_operators(
    problem: Problem, like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``problem``'s ``(H_base, H_mu_diag, Xi)`` on ``like``'s device and dtype.

    Built by :func:`kitaev.analytical.bdg_operator_split` once per problem,
    device and dtype, then reused. See siren_lowest/README.md, Design
    notes: The Nambu losses' operators.

    Args:
        problem: The chain.
        like: Any tensor on the target device, in the target dtype.

    Returns:
        ``(H_base, H_mu_diag, Xi)``, each of shape ``(2N, 2N)``.
    """
    return _bdg_operators(problem, like.device, like.dtype)


@cache
def _bdg_operators(
    problem: Problem, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build and cache :func:`bdg_operators` for one key."""
    H_base, H_mu_diag, Xi = bdg_operator_split(
        problem.n_sites, problem.hopping, problem.pairing, dtype=dtype
    )
    return H_base.to(device), H_mu_diag.to(device), Xi.to(device)


def align_sign(psi_pred: torch.Tensor, psi_target: torch.Tensor) -> torch.Tensor:
    """``psi_target`` with each row's overall sign matched to ``psi_pred``.

    An eigenvector is defined only up to an overall sign, and the physics
    residuals are invariant under ``psi -> -psi``, so nothing else breaks
    that ambiguity. Without this alignment an MSE against the "wrong" sign
    reports a large, misleading error (4x the mean squared amplitude of a
    unit vector) for a prediction that is in fact the correct eigenstate.
    The sign is chosen without gradient; a zero overlap keeps ``+1``.
    """
    with torch.no_grad():
        sign = torch.sign(torch.sum(psi_pred * psi_target, dim=1, keepdim=True))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return sign * psi_target


class PinnedFSMLoss(Loss):
    """Physics loss combining an FSM residual with a pinned-eigenstate term.

    Penalises deviation from a zero-energy eigenstate of the batched
    Hamiltonian (the FSM residual), while pinning the solution towards a
    non-negative Rayleigh quotient via a softplus penalty whose weight
    anneals from ``1.0`` down to ``0.01`` over ``anneal_duration``
    epochs. A Rayleigh-variance term and a particle-hole symmetry
    residual term are also included.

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


class NambuFSMLoss(Loss):
    """Minimal folded-spectrum loss on the Nambu-basis BdG Hamiltonian.

    The two-term, schedule-free physics loss for a single-head model that
    returns a ``2N`` Nambu eigenvector (:class:`siren_lowest.models.SirenPINN` or
    :class:`siren_lowest.models.SirenPINNNambuFolded`). It is
    :class:`PinnedFSMLoss` with ``loss_ph`` and ``loss_pin`` removed -- the
    Nambu-basis counterpart of :class:`ChiralFSMLoss`, which is already
    exactly this shape on the ``N x N`` chiral block::

        loss = loss_fsm + loss_var

    with no relative weight and no annealing schedule:

        loss_fsm:
            ``mean(||H(mu) psi||^2)``. The folded-spectrum residual: its
            minimiser over the unit sphere is the eigenvector of the
            eigenvalue nearest zero. Identical to :class:`PinnedFSMLoss`'s
            ``loss_fsm``.
        loss_var:
            ``mean(||H(mu) psi - E_R psi||^2)`` with
            ``E_R = psi^T H(mu) psi`` the Rayleigh quotient. Forces ``psi``
            to be a genuine eigenvector, so ``E_R`` is a meaningful energy.
            Identical to :class:`PinnedFSMLoss`'s ``loss_var``.

    Dropped relative to :class:`PinnedFSMLoss`:

    - ``loss_ph``: ``Xi H Xi = -H`` with ``Xi`` orthogonal makes the
      particle-hole residual numerically equal to ``loss_var`` term by
      term, so it carries no independent gradient (see
      ``docs/markdown/derivations/particle-hole-redundancy.md``).
    - ``loss_pin``: ``loss_fsm + loss_var`` is exactly invariant under
      ``psi -> Xi psi`` (which sends ``E_R -> -E_R``), so the ``+-E`` branch
      is an unbroken global gauge. It is resolved at *evaluation* time by
      sign-alignment to the reference, not by a training penalty. The
      reported ``lam_mean`` is therefore ``mean(|E_R|)``.

    ``epoch`` is accepted for the :class:`Loss` contract but unused: this
    loss has no schedule.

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


class SemiSupervisedFSMLoss(Loss):
    """Label-anchored folded-spectrum loss for a single-head Nambu model.

    The label-free, single-head, Rayleigh-quotient counterpart of
    :class:`~siren_lowest.explorations.SemiSupervisedLoss`. Where that loss drives
    a dual-head model (a softplus energy head plus an eigenvector head), this
    loss drives a bare :class:`siren_lowest.models.SirenPINN`: the model returns
    only a ``(batch_size, 2N)`` unit-norm Nambu eigenvector ``psi_pred``,
    and the energy is the Rayleigh quotient
    ``E_R = psi_pred^T H(mu) psi_pred`` -- exactly the energy mechanism of
    :class:`NambuFSMLoss`, :class:`PinnedFSMLoss` and :class:`ChiralFSMLoss`.

    ``mu`` is expected to be the concatenation of a labelled block
    followed by a label-free block: the first ``energy.shape[0]``
    rows carry exact ``(E, psi)`` targets, the rest do not. The two physics
    residual terms are evaluated over the *whole* batch; the two data terms
    are restricted to the labelled rows::

        loss = loss_e + loss_psi + w_phys(epoch) * (loss_fsm + loss_var)

    loss_fsm:
        ``mean(||H(mu) psi_pred||^2)`` over all rows -- the folded-spectrum
        residual. Identical to :class:`NambuFSMLoss`'s ``loss_fsm``.
    loss_var:
        ``mean(||H(mu) psi_pred - E_R psi_pred||^2)`` over all rows, with
        ``E_R`` the Rayleigh quotient. Forces ``psi_pred`` to be a genuine
        eigenvector, so ``E_R`` is a meaningful energy. Identical to
        :class:`NambuFSMLoss`'s ``loss_var``.
    loss_e:
        ``mse(E_R, E_exact)`` on the labelled rows. Anchors ``E_R`` to the
        exact lowest non-negative eigenvalue, so on those rows it also pins
        the ``+E`` branch exactly -- the job :class:`PinnedFSMLoss` does
        softly with its annealed ``loss_pin`` term.
    loss_psi:
        ``mse(psi_pred, sign-aligned psi_exact)`` on the labelled rows,
        with ``psi_exact``'s sign matched to ``psi_pred`` per row before
        the comparison. Identical to the ``loss_psi`` of
        :class:`~siren_lowest.explorations.SemiSupervisedLoss`: an eigenvector is
        defined only up to an overall sign and nothing else here breaks
        that, so this term must. It breaks the
        *global* ``psi`` sign only; it does not resolve the 2D near-zero
        Majorana manifold in the topological phase, which is
        under-determined with or without labels.

    Early in training ``psi_pred`` is close to random, so the physics
    residual terms (computed *from that prediction*, not from ground truth)
    are an unreliable signal. ``w_phys`` therefore anneals from ``0.01`` up
    to ``1.0`` over ``anneal_duration`` epochs -- the mirror image of
    :class:`PinnedFSMLoss`'s ``pin_weight`` schedule and identical to that
    of :class:`~siren_lowest.explorations.SemiSupervisedLoss` -- so the model
    first locks onto the labelled data before the physics constraints reach
    full strength.
    ``loss_e``/``loss_psi`` are left unweighted throughout, being exact
    ground truth wherever they are available at all.

    A batch without labels, ``(mu,)``, drops the two data terms, leaving a
    pure label-free ``w_phys * (loss_fsm + loss_var)`` physics loss usable on
    an unsupervised-only batch.

    Dropped relative to :class:`~siren_lowest.explorations.SemiSupervisedLoss`:

    - the energy head and its softplus: the energy is the Rayleigh
      quotient, and its non-negativity is a branch gauge fixed at
      evaluation, not a structural head output.
    - ``loss_ph``: with ``Xi`` orthogonal and ``Xi H Xi = -H`` the
      particle-hole residual is numerically equal to ``loss_var`` term by
      term, so it carries no independent gradient (see
      ``docs/markdown/derivations/particle-hole-redundancy.md``).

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


class ChiralFSMLoss(Loss):
    """Folded-spectrum loss on the Majorana-basis chiral block ``h(mu)``.

    Intended for :class:`siren_lowest.models.SirenPINNChiral`, which returns the
    left/right singular vectors ``(u, v)`` of the smallest singular value of
    the real ``N x N`` bidiagonal operator ``h(mu)`` (see
    :func:`kitaev.analytical.chiral_block`). Because the singular values of
    ``h(mu)`` are exactly the non-negative BdG eigenvalues, and the model
    normalises ``u`` and ``v`` by construction, this loss needs neither a
    normalisation term, an energy-non-negativity term, nor a particle-hole
    residual: those are all structural. What remains is the pair

        loss = loss_fsm + loss_var

    with no relative weight and no annealing schedule:

        loss_fsm:
            ``mean(||h v||^2) + mean(||h^T u||^2)``. The folded-spectrum
            residual: driving both to zero pushes ``(u, v)`` onto the
            directions of the *smallest* singular value of ``h(mu)`` -- the
            near-null space in the topological phase, the smallest bulk gap
            otherwise. Directly analogous to
            :class:`PinnedFSMLoss`'s ``mean(||H psi||^2)``.
        loss_var:
            ``mean(||h v - lambda_R u||^2) + mean(||h^T u - lambda_R v||^2)``
            with ``lambda_R = u^T h v`` the Rayleigh-quotient singular value.
            Forces ``(u, v)`` to be a genuine matched singular pair, so that
            ``lambda_R`` is a meaningful energy. Analogous to
            :class:`PinnedFSMLoss`'s ``loss_var``.

    The reported ``lam_mean`` metric is the batch mean of ``|lambda_R|`` --
    the model's energy estimate. The absolute value is taken because the
    loss is invariant under ``(u, v) -> (u, -v)``, which negates
    ``lambda_R``; the sign carries no information and
    :func:`kitaev.analytical.resolve_singular_branch` fixes the branch at
    reconstruction time.

    ``epoch`` is accepted for the :class:`Loss` contract but unused: this
    loss has no schedule.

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
