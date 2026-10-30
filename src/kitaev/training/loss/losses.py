from __future__ import annotations

import torch

from kitaev.analytical import (
    chiral_block_batched,
    chiral_block_matvec,
)

from .base import BaseLoss


def batched_hamiltonian(
    H_base: torch.Tensor, H_mu_diag: torch.Tensor, mu_batch: torch.Tensor
) -> torch.Tensor:
    """``H(mu) = H_base + mu * H_mu_diag`` for a ``(B, 1)`` batch: ``(B, 2N, 2N)``."""
    return H_base.unsqueeze(0) + mu_batch.unsqueeze(-1) * H_mu_diag.unsqueeze(0)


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


class PinnedFSMLoss(BaseLoss):
    """Physics loss combining an FSM residual with a pinned-eigenstate term.

    Penalises deviation from a zero-energy eigenstate of the batched
    Hamiltonian (the FSM residual), while pinning the solution towards a
    non-negative Rayleigh quotient via a softplus penalty whose weight
    anneals from ``1.0`` down to ``0.01`` over ``anneal_duration``
    epochs. A Rayleigh-variance term and a particle-hole symmetry
    residual term are also included.

    Attributes:
        anneal_duration: Number of epochs over which ``pin_weight``
            decays from ``1.0`` to ``0.01``.
    """

    def __init__(
        self,
        anneal_duration: int = 2000,
    ) -> None:
        """Initialises the loss with its annealing schedule.

        Args:
            anneal_duration: Number of epochs over which ``pin_weight``
                decays from ``1.0`` to ``0.01``.
        """
        self.anneal_duration = anneal_duration

    def __call__(
        self,
        model: torch.nn.Module,
        mu_batch: torch.Tensor,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes the pinned-FSM loss and its component metrics for a batch.

        Args:
            model: The model being trained.
            mu_batch: Batch of mu values.
            H_base: Mu-independent part of the batched Hamiltonian.
            H_mu_diag: Diagonal matrix such that
                ``H_base + mu * H_mu_diag`` gives the full Hamiltonian
                at a given mu.
            Xi: Particle-hole symmetry operator.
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

        psi_pred = model(mu_batch)
        H_batch = batched_hamiltonian(H_base, H_mu_diag, mu_batch)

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
            "fsm": loss_fsm.item(),
            "var": loss_var.item(),
            "pin": loss_pin.item(),
            "ph": loss_ph.item(),
            "pin_wt": pin_weight,
        }


class NambuFSMLoss(BaseLoss):
    """Minimal folded-spectrum loss on the Nambu-basis BdG Hamiltonian.

    The two-term, schedule-free physics loss for a single-head model that
    returns a ``2N`` Nambu eigenvector (:class:`kitaev.models.SirenPINN` or
    :class:`kitaev.models.SirenPINNNambuFolded`). It is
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

    ``Xi`` and ``epoch`` are accepted to match the :class:`BaseLoss` call
    contract but are unused: this loss has no ``Xi`` term and no schedule.
    """

    def __init__(self) -> None:
        """Initialise the loss. Takes no arguments: no schedule, no weights."""

    def __call__(
        self,
        model: torch.nn.Module,
        mu_batch: torch.Tensor,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the folded-spectrum loss and its components for a batch.

        Args:
            model: The model being trained. Must return a
                ``(batch_size, 2N)`` unit-norm Nambu eigenvector when
                called on ``mu_batch``.
            mu_batch: Batch of mu values, shape ``(batch_size, 1)``.
            H_base: Mu-independent part of the batched Hamiltonian.
            H_mu_diag: Diagonal matrix such that
                ``H_base + mu * H_mu_diag`` gives ``H(mu)``.
            Xi: Unused (kept for the :class:`BaseLoss` contract).
            epoch: Unused (this loss has no annealing schedule).

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics`` holds the
            two loss components and the mean absolute Rayleigh-quotient
            energy.
        """
        del Xi, epoch

        psi_pred = model(mu_batch)
        H_batch = batched_hamiltonian(H_base, H_mu_diag, mu_batch)

        H_psi = torch.bmm(H_batch, psi_pred.unsqueeze(-1)).squeeze(-1)
        loss_fsm = torch.mean(H_psi**2)

        E_rayleigh = torch.sum(psi_pred * H_psi, dim=1, keepdim=True)
        loss_var = torch.mean((H_psi - E_rayleigh * psi_pred) ** 2)

        total_loss = loss_fsm + loss_var

        return total_loss, {
            "fsm": loss_fsm.item(),
            "var": loss_var.item(),
            "lam_mean": E_rayleigh.abs().mean().item(),
        }


class SemiSupervisedFSMLoss(BaseLoss):
    """Label-anchored folded-spectrum loss for a single-head Nambu model.

    The label-free, single-head, Rayleigh-quotient counterpart of
    :class:`~kitaev.explorations.SemiSupervisedLoss`. Where that loss drives
    a dual-head model (a softplus energy head plus an eigenvector head), this
    loss drives a bare :class:`kitaev.models.SirenPINN`: the model returns
    only a ``(batch_size, 2N)`` unit-norm Nambu eigenvector ``psi_pred``,
    and the energy is the Rayleigh quotient
    ``E_R = psi_pred^T H(mu) psi_pred`` -- exactly the energy mechanism of
    :class:`NambuFSMLoss`, :class:`PinnedFSMLoss` and :class:`ChiralFSMLoss`.

    ``mu_batch`` is expected to be the concatenation of a labelled block
    followed by a label-free block: the first ``energy_batch.shape[0]``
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
        :class:`~kitaev.explorations.SemiSupervisedLoss`: an eigenvector is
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
    of :class:`~kitaev.explorations.SemiSupervisedLoss` -- so the model
    first locks onto the labelled data before the physics constraints reach
    full strength.
    ``loss_e``/``loss_psi`` are left unweighted throughout, being exact
    ground truth wherever they are available at all.

    Passing ``energy_batch=None``/``psi_batch=None`` drops the two data
    terms, leaving a pure label-free ``w_phys * (loss_fsm + loss_var)``
    physics loss usable on an unsupervised-only batch.

    Dropped relative to :class:`~kitaev.explorations.SemiSupervisedLoss`:

    - the energy head and its softplus: the energy is the Rayleigh
      quotient, and its non-negativity is a branch gauge fixed at
      evaluation, not a structural head output.
    - ``loss_ph``: with ``Xi`` orthogonal and ``Xi H Xi = -H`` the
      particle-hole residual is numerically equal to ``loss_var`` term by
      term, so it carries no independent gradient (see
      ``docs/markdown/derivations/particle-hole-redundancy.md``).

    ``Xi`` is accepted only for the :class:`BaseLoss` call contract and is
    unused: this loss has no ``Xi`` term.

    Attributes:
        anneal_duration: Number of epochs over which ``w_phys`` rises from
            ``0.01`` to ``1.0``.
    """

    def __init__(
        self,
        anneal_duration: int = 2000,
    ) -> None:
        """Initialises the loss with its annealing schedule.

        Args:
            anneal_duration: Number of epochs over which ``w_phys`` rises
                from ``0.01`` to ``1.0``.
        """
        self.anneal_duration = anneal_duration

    def __call__(
        self,
        model: torch.nn.Module,
        mu_batch: torch.Tensor,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        epoch: int,
        energy_batch: torch.Tensor | None = None,
        psi_batch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes the label-anchored folded-spectrum loss for a batch.

        Args:
            model: The single-head model being trained. Must return a
                ``(batch_size, 2N)`` unit-norm Nambu eigenvector when
                called on ``mu_batch`` (e.g.
                :class:`kitaev.models.SirenPINN`).
            mu_batch: Batch of mu values, shape ``(batch_size, 1)``. Rows
                ``[:n_labeled]`` must correspond, in order, to
                ``energy_batch``/``psi_batch`` when those are given.
            H_base: Mu-independent part of the batched Hamiltonian.
            H_mu_diag: Diagonal matrix such that
                ``H_base + mu * H_mu_diag`` gives ``H(mu)``.
            Xi: Unused (kept for the :class:`BaseLoss` contract).
            epoch: Current epoch number, used to anneal ``w_phys``.
            energy_batch: Exact energies for the labelled rows of
                ``mu_batch``, shape ``(n_labeled, 1)``. ``None`` disables
                ``loss_e``.
            psi_batch: Exact eigenvectors for the labelled rows of
                ``mu_batch``, shape ``(n_labeled, 2 * n_sites)``. ``None``
                disables ``loss_psi``.

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics`` holds the
            four unweighted loss components, the mean absolute
            Rayleigh-quotient energy (``lam_mean``) and the current
            ``physics_wt``.
        """
        del Xi

        if epoch < self.anneal_duration:
            physics_weight = 0.01 + 0.99 * (epoch / self.anneal_duration)
        else:
            physics_weight = 1.0

        psi_pred = model(mu_batch)
        H_batch = batched_hamiltonian(H_base, H_mu_diag, mu_batch)

        H_psi = torch.bmm(H_batch, psi_pred.unsqueeze(-1)).squeeze(-1)
        loss_fsm = torch.mean(H_psi**2)

        E_rayleigh = torch.sum(psi_pred * H_psi, dim=1, keepdim=True)
        loss_var = torch.mean((H_psi - E_rayleigh * psi_pred) ** 2)

        if energy_batch is not None and psi_batch is not None:
            n_labeled = energy_batch.shape[0]
            loss_e = torch.nn.functional.mse_loss(E_rayleigh[:n_labeled], energy_batch)
            loss_psi = torch.nn.functional.mse_loss(
                psi_pred[:n_labeled], align_sign(psi_pred[:n_labeled], psi_batch)
            )
        else:
            loss_e = torch.zeros((), device=mu_batch.device)
            loss_psi = torch.zeros((), device=mu_batch.device)

        total_loss = loss_e + loss_psi + physics_weight * (loss_fsm + loss_var)

        return total_loss, {
            "e": loss_e.item(),
            "psi": loss_psi.item(),
            "fsm": loss_fsm.item(),
            "var": loss_var.item(),
            "lam_mean": E_rayleigh.abs().mean().item(),
            "physics_wt": physics_weight,
        }


class ChiralFSMLoss(BaseLoss):
    """Folded-spectrum loss on the Majorana-basis chiral block ``h(mu)``.

    Intended for :class:`kitaev.models.SirenPINNChiral`, which returns the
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

    ``H_base``, ``H_mu_diag``, ``Xi`` and ``epoch`` are accepted to match the
    :class:`BaseLoss` call contract but are unused: this loss builds its own
    ``h(mu)`` from ``mu_batch``.

    Attributes:
        n_sites: Number of physical lattice sites, ``N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``.
    """

    def __init__(
        self,
        n_sites: int,
        *,
        hopping: float = 1.0,
        pairing: float = 0.5,
    ) -> None:
        """Initialise the loss with the chain's physical parameters.

        Args:
            n_sites: Number of physical lattice sites, ``N``.
            hopping: Nearest-neighbour hopping amplitude, ``t``.
            pairing: P-wave pairing amplitude, ``delta``. Both ``hopping``
                and ``pairing`` are in the same energy units as ``mu``.
        """
        self.n_sites = n_sites
        self.hopping = hopping
        self.pairing = pairing

    def __call__(
        self,
        model: torch.nn.Module,
        mu_batch: torch.Tensor,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the chiral folded-spectrum loss for a batch.

        Args:
            model: The model being trained. Must return a ``(u, v)`` tuple
                of unit-norm ``(batch_size, n_sites)`` tensors when called
                on ``mu_batch``.
            mu_batch: Batch of mu values, shape ``(batch_size, 1)``.
            H_base: Unused (kept for the :class:`BaseLoss` contract).
            H_mu_diag: Unused.
            Xi: Unused.
            epoch: Unused (this loss has no annealing schedule).

        Returns:
            Tuple of ``(total_loss, metrics)``, where ``metrics`` holds the
            two loss components and the mean Rayleigh-quotient energy.
        """
        del H_base, H_mu_diag, Xi, epoch

        u, v = model(mu_batch)
        h_v = chiral_block_matvec(
            mu_batch, v, hopping=self.hopping, pairing=self.pairing
        )
        ht_u = chiral_block_matvec(
            mu_batch, u, hopping=self.hopping, pairing=self.pairing, adjoint=True
        )

        loss_fsm = torch.mean(h_v**2) + torch.mean(ht_u**2)

        lam_rayleigh = torch.sum(u * h_v, dim=1, keepdim=True)

        loss_var = torch.mean((h_v - lam_rayleigh * u) ** 2) + torch.mean(
            (ht_u - lam_rayleigh * v) ** 2
        )

        total_loss = loss_fsm + loss_var

        return total_loss, {
            "fsm": loss_fsm.item(),
            "var": loss_var.item(),
            "lam_mean": lam_rayleigh.abs().mean().item(),
        }


class ChiralSVDLoss(BaseLoss):
    """Single Frobenius residual for the full SVD of the chiral block.

    Intended for :class:`kitaev.models.SirenPINNChiralFull`, which returns
    the whole decomposition ``(U, sigma, V)`` of the real ``N x N``
    bidiagonal operator ``h(mu)`` with ``U`` in ``SO(N)``, ``V`` in
    ``O(N)`` and ``sigma >= 0`` all structural. Nothing then has to be
    enforced except that the frames actually diagonalise ``h(mu)``:

        loss = mean( || h(mu) V - U diag(sigma) ||_F^2 )

    Column ``k`` of the residual is ``h(mu) v_k - sigma_k u_k``, so driving
    it to zero fits every singular triple at once. Unlike
    :class:`ChiralFSMLoss` there is no folded-spectrum shift (the model is
    not hunting the smallest singular value) and no eigenvector-consistency
    term (a matched orthonormal frame is structural), so the residual has
    no ``<lambda_1^2>`` floor -- it goes to zero when the frames are exact.

    An optional gauge term (default off, ``gauge_weight = 0.0``) adds a
    finite-difference smoothness penalty
    ``mean(||U(mu + delta) - U(mu)||^2) + mean(||V(mu + delta) - V(mu)||^2)``
    that makes the frame reproducible across seeds. Every physical
    observable (energies, densities, spectrum, subspace fidelity,
    ``sign(det h)``) is gauge-invariant, so ``gauge_weight = 0`` is the
    right default for a single run; a small positive value
    (e.g. ``1e-3``) is used only when cross-seed frame agreement is being
    measured.

    **Conditioning the smallest triple.** The bare residual weights column
    ``k`` by ``sigma_k`` -- the term for a near-zero singular value
    contributes ``~ sigma_k^2`` to the Frobenius norm and is swamped by the
    ``O(t)`` bulk columns, so the exponentially small topological triple is
    gradient-starved and ``sigma_min(mu)`` plateaus well above its true
    value. Two default-off options address this and compose:

    - ``reweight_eps``: divide each column's squared residual by
      ``sigma_k^2 + reweight_eps^2`` (the weight is detached, so it cannot
      be gamed by inflating ``sigma_k``). This is ``~ sigma_k^-2`` for
      ``sigma_k >> reweight_eps`` and saturates at ``~ reweight_eps^-2``
      for ``sigma_k << reweight_eps``, so every triple contributes
      comparably with the near-zero column's up-weighting bounded. The
      smooth ``sigma^2 + eps^2`` form (rather than
      ``max(sigma, eps)^2``) has no kink, so it does not break the
      L-BFGS phase's quasi-Newton curvature estimate. A mild
      folded-spectrum flavour, far gentler than the ``ChiralFSMLoss``
      shift.
    - ``curriculum_triples``: for the first ``curriculum_hold`` epochs the
      ``curriculum_triples`` smallest predicted triples carry weight
      ``curriculum_start`` (``0`` excludes them), so the network fits the
      well-conditioned bulk frame first; the weight then rises linearly to
      ``1.0`` over ``curriculum_ramp`` epochs. Keyed off ``epoch`` exactly
      as the annealing schedules of the other losses.

    ``H_base``, ``H_mu_diag`` and ``Xi`` are accepted for the
    :class:`BaseLoss` call contract but unused; the loss builds its own
    ``h(mu)`` from ``mu_batch``. ``epoch`` is used only by the optional
    curriculum.

    Attributes:
        n_sites: Number of physical lattice sites, ``N``.
        hopping: Nearest-neighbour hopping amplitude, ``t``.
        pairing: P-wave pairing amplitude, ``delta``.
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
        n_sites: int,
        *,
        hopping: float = 1.0,
        pairing: float = 0.5,
        gauge_weight: float = 0.0,
        gauge_delta: float = 1e-2,
        reweight_eps: float | None = None,
        curriculum_triples: int = 0,
        curriculum_hold: int = 500,
        curriculum_ramp: int = 1000,
        curriculum_start: float = 0.0,
    ) -> None:
        """Initialise the loss with the chain's physical parameters.

        Args:
            n_sites: Number of physical lattice sites, ``N``.
            hopping: Nearest-neighbour hopping amplitude, ``t``.
            pairing: P-wave pairing amplitude, ``delta``.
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
        if not 0 <= curriculum_triples <= n_sites:
            raise ValueError("curriculum_triples must lie in [0, n_sites].")
        if curriculum_hold < 0:
            raise ValueError("curriculum_hold must be non-negative.")
        if curriculum_ramp < 1:
            raise ValueError("curriculum_ramp must be at least 1.")
        if not 0.0 <= curriculum_start <= 1.0:
            raise ValueError("curriculum_start must lie in [0, 1].")

        self.n_sites = n_sites
        self.hopping = hopping
        self.pairing = pairing
        self.gauge_weight = gauge_weight
        self.gauge_delta = gauge_delta
        self.reweight_eps = reweight_eps
        self.curriculum_triples = curriculum_triples
        self.curriculum_hold = curriculum_hold
        self.curriculum_ramp = curriculum_ramp
        self.curriculum_start = curriculum_start

    def _curriculum_fraction(self, epoch: int) -> float:
        """The curriculum weight on the smallest triples at ``epoch``.

        ``1.0`` when the curriculum is disabled; otherwise
        ``curriculum_start`` through the hold, then linear to ``1.0`` over
        ``curriculum_ramp`` epochs, then ``1.0``.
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
        mu_batch: torch.Tensor,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the full-SVD Frobenius residual for a batch.

        Args:
            model: The model being trained. Must return an
                ``(U, sigma, V)`` triple of shapes ``(batch_size, N, N)``,
                ``(batch_size, N)`` and ``(batch_size, N, N)`` when called
                on ``mu_batch``.
            mu_batch: Batch of mu values, shape ``(batch_size, 1)``.
            H_base: Unused (kept for the :class:`BaseLoss` contract).
            H_mu_diag: Unused.
            Xi: Unused.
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
        del H_base, H_mu_diag, Xi

        u_mat, sigma, v_mat = model(mu_batch)
        h_batch = chiral_block_batched(
            mu_batch, self.n_sites, self.hopping, self.pairing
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
            loss_svd = torch.mean(col_sq * col_weight.detach()) / self.n_sites

        eye = torch.eye(self.n_sites, device=u_mat.device, dtype=u_mat.dtype)
        ortho_u = torch.mean((torch.bmm(u_mat.transpose(1, 2), u_mat) - eye) ** 2)

        if self.gauge_weight > 0.0:
            u_next, _sigma_next, v_next = model(mu_batch + self.gauge_delta)
            loss_gauge = torch.mean((u_next - u_mat) ** 2) + torch.mean(
                (v_next - v_mat) ** 2
            )
        else:
            loss_gauge = mu_batch.new_zeros(())

        total_loss = loss_svd + self.gauge_weight * loss_gauge

        return total_loss, {
            "svd": loss_resid.item(),
            "svd_weighted": loss_svd.item(),
            "sigma_min_mean": sigma.min(dim=1).values.mean().item(),
            "sigma_max_mean": sigma.max(dim=1).values.mean().item(),
            "ortho_u": ortho_u.item(),
            "gauge": loss_gauge.item(),
            "gauge_wt": self.gauge_weight,
            "reweight_eps": self.reweight_eps if self.reweight_eps is not None else 0.0,
            "curriculum_wt": curriculum_frac,
        }
