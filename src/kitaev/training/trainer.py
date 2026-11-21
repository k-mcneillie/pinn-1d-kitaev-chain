from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from functools import partial

import torch
import torch.nn as nn
import torch.optim as optim
from accelerate import Accelerator
from sesh import Session
from torch.utils.data import DataLoader

from .callbacks import TrainingCallback
from .config import TrainerConfig, TwoPhaseConfig
from .loss import BaseLoss
from .utils import EarlyStopping, EpochAccumulator, TrainingHistory


class UnifiedTrainer:
    """Trains a PINN model against a physics loss with one optimiser.

    The one training loop for every loss in the study, so that runs across
    losses stay comparable: a label-free loss trains from ``train_loader``
    alone, and a semi-supervised loss from a labelled ``train_loader`` plus
    a label-free ``unlabeled_loader`` (see :meth:`fit`). Device placement
    belongs to the caller's ``Accelerator``, which prepares the model,
    optimiser and scheduler here and the dataloaders in :meth:`fit`.

    Attributes:
        history: Per-epoch metric history for the run.
        model: The (accelerate-wrapped) model being trained.
    """

    def __init__(
        self,
        session: Session,
        accelerator: Accelerator,
        model: nn.Module,
        loss_fn: BaseLoss,
        optimiser: optim.Optimizer,
        scheduler: optim.lr_scheduler.LRScheduler | None = None,
        config: TrainerConfig | None = None,
        callbacks: Sequence[TrainingCallback] = (),
        start_epoch: int = 1,
    ) -> None:
        """Prepares the model, optimiser and scheduler through accelerate.

        Args:
            session: The run's :class:`sesh.Session`, used for logging.
            accelerator: The process's one shared ``Accelerator``.
            model: The model to train, already used to build ``optimiser``.
            loss_fn: The physics loss to optimise.
            optimiser: An optimiser over ``model.parameters()``.
            scheduler: An optional learning-rate scheduler on ``optimiser``.
            config: Training hyperparameters; ``TrainerConfig()`` if omitted.
            callbacks: :class:`~kitaev.training.callbacks.TrainingCallback`
                objects run, in order, at the start and end of each epoch.
            start_epoch: The first epoch number. :func:`run_two_phase` starts
                the L-BFGS phase at ``adam_epochs + 1``, so an epoch-keyed
                loss schedule carries on across the hand-over.
        """
        self.session = session
        self.accelerator = accelerator
        self.loss_fn = loss_fn
        self.config = config or TrainerConfig()
        self.callbacks = tuple(callbacks)
        self.start_epoch = start_epoch
        self.history = TrainingHistory()
        self._early_stopping = EarlyStopping(
            self.config.patience, track_state=self.config.restore_best
        )

        # Recorded before accelerator.prepare() wraps ``optimiser`` in an
        # AcceleratedOptimizer, since isinstance checks against the wrapped
        # object would no longer see the underlying LBFGS type.
        self._is_lbfgs = isinstance(optimiser, optim.LBFGS)

        if scheduler is not None:
            self.model, self.optimiser, self.scheduler = self.accelerator.prepare(
                model, optimiser, scheduler
            )
        else:
            self.model, self.optimiser = self.accelerator.prepare(model, optimiser)
            self.scheduler = None

    def fit(
        self,
        train_loader: DataLoader,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        val_loader: DataLoader | None = None,
        unlabeled_loader: DataLoader | None = None,
    ) -> nn.Module:
        """Runs the training loop and returns the trained model.

        Args:
            train_loader: Batches of ``mu``, optionally followed by exact
                ``energy`` and ``psi`` labels, which reach ``loss_fn`` as
                ``energy_batch``/``psi_batch``. Prepared here, so pass it
                unprepared.
            H_base: Mu-independent part of the Hamiltonian, on device.
            H_mu_diag: Diagonal operator, ``H = H_base + mu * H_mu_diag``,
                on device.
            Xi: Particle-hole operator, on device.
            val_loader: Optional validation loader, batched like
                ``train_loader``. It enables best-state tracking and, if
                configured, early stopping.
            unlabeled_loader: Optional label-free ``mu`` loader for
                semi-supervised training. Each step appends one of its
                batches, cycling as needed, to the train batch's ``mu``
                (and, through a separate cycle, the validation batch's).

        Returns:
            The unwrapped model: the best validation state when
            ``config.restore_best`` is set and validation ran, otherwise
            the final-epoch state.
        """

        self.session.info(
            f"--- Starting training ({self.loss_fn.__class__.__name__}) ---"
        )
        start_time = time.time()

        train_loader = self.accelerator.prepare(train_loader)
        if val_loader is not None:
            val_loader = self.accelerator.prepare(val_loader)
        if unlabeled_loader is not None:
            unlabeled_loader = self.accelerator.prepare(unlabeled_loader)

        # Independent cycles so draining one during training doesn't
        # advance the other's position through val_loader's epochs.
        train_unlabeled_cycle = (
            self._cycle(unlabeled_loader) if unlabeled_loader is not None else None
        )
        val_unlabeled_cycle = (
            self._cycle(unlabeled_loader) if unlabeled_loader is not None else None
        )

        final_epoch = self.start_epoch + self.config.epochs - 1
        for epoch in range(self.start_epoch, final_epoch + 1):
            self._run_callbacks("on_epoch_start", epoch)

            train_metrics = self._run_epoch(
                train_loader,
                H_base,
                H_mu_diag,
                Xi,
                train=True,
                epoch=epoch,
                unlabeled_cycle=train_unlabeled_cycle,
            )
            self._record("train", train_metrics)

            if self.scheduler is not None:
                self.scheduler.step()

            val_metrics = None
            should_stop = False
            if val_loader is not None:
                val_metrics = self._run_epoch(
                    val_loader,
                    H_base,
                    H_mu_diag,
                    Xi,
                    train=False,
                    epoch=epoch,
                    unlabeled_cycle=val_unlabeled_cycle,
                )
                self._record("val", val_metrics)
                unwrapped_model = self.accelerator.unwrap_model(self.model)
                should_stop = self._early_stopping.step(
                    val_metrics["loss"], epoch, unwrapped_model
                )

            self._run_callbacks("on_epoch_end", epoch)

            if epoch % self.config.print_freq == 0 or epoch == final_epoch:
                self._log_epoch(epoch, train_metrics, val_metrics)

            if should_stop:
                self.session.info(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no improvement for {self.config.patience} epochs)."
                )
                break

        self.session.info(f"Training complete in {time.time() - start_time:.2f}s.")
        return self._finalise_model()

    def _run_epoch(
        self,
        data_loader: DataLoader,
        H_base: torch.Tensor,
        H_mu_diag: torch.Tensor,
        Xi: torch.Tensor,
        *,
        train: bool,
        epoch: int,
        unlabeled_cycle: Iterator[tuple[torch.Tensor, ...]] | None = None,
    ) -> dict[str, float]:
        """Runs one pass over ``data_loader``, training or evaluating.

        Args:
            data_loader: Prepared dataloader, batched as in :meth:`fit`.
            H_base: See :meth:`fit`.
            H_mu_diag: See :meth:`fit`.
            Xi: See :meth:`fit`.
            train: Whether to take optimiser steps in train mode, or only
                evaluate in eval mode under ``torch.no_grad()``.
            epoch: Current epoch number.
            unlabeled_cycle: Optional endless label-free batch iterator;
                one batch's ``mu`` is appended to each step's batch.

        Returns:
            The epoch's averaged metrics, including ``"loss"``.
        """
        self.model.train(train)
        accumulator = EpochAccumulator()

        with torch.enable_grad() if train else torch.no_grad():
            for batch in data_loader:
                # Already on the correct device via accelerate.
                mu_batch = batch[0]
                if unlabeled_cycle is not None:
                    unlabeled_mu = next(unlabeled_cycle)[0]
                    mu_batch = torch.cat([mu_batch, unlabeled_mu], dim=0)

                # Exact labels reach the loss by keyword, and only when the
                # batch carries them, so a label-free loss never sees them.
                labels = dict(
                    zip(("energy_batch", "psi_batch"), batch[1:3], strict=False)
                )
                evaluate = partial(
                    self.loss_fn,
                    self.model,
                    mu_batch,
                    H_base,
                    H_mu_diag,
                    Xi,
                    epoch=epoch,
                    **labels,
                )

                if train:
                    loss_value, metrics = self._train_step(evaluate)
                else:
                    loss, metrics = evaluate()
                    loss_value = loss.item()
                accumulator.update({**metrics, "loss": loss_value})

        return accumulator.averages()

    def _train_step(
        self, evaluate: Callable[[], tuple[torch.Tensor, dict[str, float]]]
    ) -> tuple[float, dict[str, float]]:
        """Takes one optimiser step on the loss ``evaluate`` computes.

        L-BFGS may run the zero-grad/loss/backward closure several times
        per step, on the one batch ``evaluate`` is bound to; any other
        optimiser runs it once, then clips and steps. The loss and metrics
        come back through the closure, because accelerate's
        ``AcceleratedOptimizer.step`` discards its return value.

        Returns:
            ``(loss_value, metrics)`` for this batch.
        """
        loss_value = float("nan")
        metrics: dict[str, float] = {}

        def closure() -> torch.Tensor:
            nonlocal loss_value, metrics
            self.optimiser.zero_grad()
            loss, metrics = evaluate()
            self.accelerator.backward(loss)
            loss_value = loss.item()
            return loss

        if self._is_lbfgs:
            self.optimiser.step(closure)
        else:
            closure()
            if self.config.grad_clip_norm is not None:
                self.accelerator.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip_norm
                )
            self.optimiser.step()
        return loss_value, metrics

    @staticmethod
    def _cycle(
        loader: DataLoader,
    ) -> Iterator[tuple[torch.Tensor, ...]]:
        """Yields ``loader``'s batches forever, re-iterating it each pass.

        Unlike ``itertools.cycle`` it caches nothing, so a shuffling loader
        reshuffles every pass.
        """
        while True:
            yield from loader

    def _run_callbacks(self, hook: str, epoch: int) -> None:
        """Calls ``hook`` (``"on_epoch_start"``/``"on_epoch_end"``) on each callback."""
        if not self.callbacks:
            return
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        for callback in self.callbacks:
            getattr(callback, hook)(epoch, unwrapped_model, self.history)

    def _record(self, split: str, metrics: dict[str, float]) -> None:
        """Appends a split's epoch metrics to the history as ``{split}_{key}``."""
        for key, value in metrics.items():
            self.history.record(f"{split}_{key}", value)

    def _log_epoch(
        self,
        epoch: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float] | None,
    ) -> None:
        """Logs one progress line for ``epoch``.

        Keys ending in ``_wt`` (``pin_wt``, ``physics_wt``) are schedule
        weights, not loss components, so they go last, at three decimals.
        """

        def is_weight_key(key: str) -> bool:
            return key.endswith("_wt")

        train_parts = [
            f"{k}: {v:.6f}" for k, v in train_metrics.items() if not is_weight_key(k)
        ]
        message = f"Epoch {epoch:04d} | " + " | ".join(train_parts)

        if val_metrics is not None:
            val_parts = [
                f"val_{k}: {v:.6f}"
                for k, v in val_metrics.items()
                if not is_weight_key(k)
            ]
            message += " || " + " | ".join(val_parts)

        weight_parts = [
            f"{k}: {v:.3f}" for k, v in train_metrics.items() if is_weight_key(k)
        ]
        if weight_parts:
            message += " | " + " | ".join(weight_parts)

        self.session.info(message)

    def _finalise_model(self) -> nn.Module:
        """Restores the best validation state, if one was kept, and unwraps.

        With ``restore_best=False`` the best validation epoch is only
        logged, for provenance.
        """
        unwrapped_model: nn.Module = self.accelerator.unwrap_model(self.model)
        if self._early_stopping.best_state is not None:
            unwrapped_model.load_state_dict(self._early_stopping.best_state)
            self.session.info(
                f"Loaded best model state from validation "
                f"(epoch {self._early_stopping.best_epoch}, "
                f"val loss: {self._early_stopping.best_loss:.6f})."
            )
        elif self._early_stopping.best_epoch is not None:
            self.session.info(
                f"Keeping final-epoch state (restore_best=False); best "
                f"validation loss was {self._early_stopping.best_loss:.6f} "
                f"at epoch {self._early_stopping.best_epoch}."
            )
        return unwrapped_model


def _concat_histories(*histories: TrainingHistory) -> TrainingHistory:
    """Concatenates several run histories end to end into one.

    Args:
        *histories: Populated :class:`TrainingHistory` objects, in the
            order they ran.

    Returns:
        A new :class:`TrainingHistory` whose every series is the
        corresponding series from each input appended in turn.
    """
    merged = TrainingHistory()
    for history in histories:
        for key, series in history.as_dict().items():
            for value in series:
                merged.record(key, value)
    return merged


def run_two_phase(
    session: Session,
    accelerator: Accelerator,
    model: nn.Module,
    loss_fn: BaseLoss,
    train_loader: DataLoader,
    H_base: torch.Tensor,
    H_mu_diag: torch.Tensor,
    Xi: torch.Tensor,
    *,
    two_phase: TwoPhaseConfig | None = None,
    base_config: TrainerConfig | None = None,
    callbacks: Sequence[TrainingCallback] = (),
    val_loader: DataLoader | None = None,
    unlabeled_loader: DataLoader | None = None,
    lbfgs_train_loader: DataLoader | None = None,
    lbfgs_unlabeled_loader: DataLoader | None = None,
    lbfgs_callbacks: Sequence[TrainingCallback] | None = None,
) -> tuple[nn.Module, TrainingHistory]:
    """Runs an AdamW warm-up then an L-BFGS fine-tuning phase on one model.

    Builds and runs two :class:`UnifiedTrainer` instances back to back over
    the *same* model: first AdamW (with a cosine schedule) for
    ``two_phase.adam_epochs``, then L-BFGS for ``two_phase.lbfgs_epochs``
    starting from the AdamW result. This is the standard PINN optimiser
    recipe — see :class:`~kitaev.training.config.TwoPhaseConfig`.

    The two phases share one continuous epoch axis: the L-BFGS phase counts
    from ``adam_epochs + 1`` (via ``UnifiedTrainer(start_epoch=...)``), not
    from ``1``, so an epoch-keyed loss schedule such as
    ``SemiSupervisedFSMLoss``'s ``physics_weight`` anneal keeps the value it
    had reached at the AdamW hand-over instead of resetting.

    Args:
        session: The run's :class:`sesh.Session`.
        accelerator: The shared :class:`accelerate.Accelerator`.
        model: The model to train. Must not have been passed to
            ``accelerator.prepare`` yet.
        loss_fn: The physics loss.
        train_loader: The label-free training loader (frozen or streaming).
        H_base: Mu-independent part of the batched Hamiltonian, on device.
        H_mu_diag: Diagonal mu operator, on device.
        Xi: Particle-hole operator, on device.
        two_phase: The two-phase schedule. Defaults to
            :class:`TwoPhaseConfig`.
        base_config: Template :class:`TrainerConfig` for both phases; each
            phase overrides ``epochs`` (and the L-BFGS phase disables
            gradient clipping). Defaults to :class:`TrainerConfig`.
        callbacks: Trainer callbacks forwarded to the AdamW phase (e.g. a
            curriculum or adaptive sampler). They are forwarded to the L-BFGS
            phase too *unless* ``lbfgs_train_loader`` is given (a fixed
            objective is the whole point of passing a dedicated loader) or
            ``lbfgs_callbacks`` is set, either of which replaces them for that
            phase.
        val_loader: Optional validation loader, used in both phases.
        unlabeled_loader: Optional label-free loader concatenated onto the
            train batch, for semi-supervised losses.
        lbfgs_train_loader: Optional loader for the L-BFGS phase only.
            L-BFGS builds its inverse-Hessian estimate from gradient
            differences across steps and is destabilised when each step sees
            a freshly drawn batch (as :func:`trainkit.sampling.stream`
            produces). Pass a fixed, large-batch
            :func:`trainkit.sampling.frozen` loader here so the second phase
            optimises a stationary objective. Defaults to ``train_loader``. For a
            semi-supervised run this is the labelled loader; pass it as a
            single full-size batch (``batch_size=len(dataset)``,
            ``shuffle=False``) so the labelled contribution is fixed too.
        lbfgs_unlabeled_loader: Optional label-free loader for the L-BFGS
            phase only, the ``unlabeled_loader`` counterpart of
            ``lbfgs_train_loader``. When a semi-supervised run streams
            label-free collocation points through ``unlabeled_loader``,
            each L-BFGS step would otherwise see a different label-free
            batch and break the stationarity the quasi-Newton update
            relies on. Pass a single fixed
            :func:`~trainkit.sampling.frozen` batch here. Defaults to
            ``unlabeled_loader``.
        lbfgs_callbacks: Explicit callback list for the L-BFGS phase. Use it
            to keep a diagnostic callback (e.g.
            :class:`~kitaev.training.probes.BdGEvaluationProbe`) running in
            the second phase while dropping the streaming sampler that came
            with ``callbacks``. When ``None`` (the default) the L-BFGS phase
            uses ``callbacks``, or ``()`` if ``lbfgs_train_loader`` is set.

    Returns:
        ``(model, history)`` — the fine-tuned model and the two phases'
        histories concatenated end to end.
    """
    two_phase = two_phase or TwoPhaseConfig()
    base_config = base_config or TrainerConfig()

    adam = optim.AdamW(
        model.parameters(),
        lr=two_phase.adam_lr,
        weight_decay=two_phase.adam_weight_decay,
    )
    adam_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        adam, T_max=max(1, two_phase.adam_epochs)
    )
    adam_config = replace(base_config, epochs=two_phase.adam_epochs)
    phase_one = UnifiedTrainer(
        session=session,
        accelerator=accelerator,
        model=model,
        loss_fn=loss_fn,
        optimiser=adam,
        scheduler=adam_scheduler,
        config=adam_config,
        callbacks=callbacks,
    )
    session.info("--- Two-phase: AdamW warm-up ---")
    model = phase_one.fit(
        train_loader,
        H_base,
        H_mu_diag,
        Xi,
        val_loader=val_loader,
        unlabeled_loader=unlabeled_loader,
    )

    if two_phase.lbfgs_epochs <= 0:
        return model, phase_one.history

    lbfgs = optim.LBFGS(
        model.parameters(),
        lr=two_phase.lbfgs_lr,
        max_iter=two_phase.lbfgs_max_iter,
        history_size=two_phase.lbfgs_history_size,
        line_search_fn=two_phase.lbfgs_line_search_fn,
    )
    lbfgs_config = replace(
        base_config, epochs=two_phase.lbfgs_epochs, grad_clip_norm=None
    )
    lbfgs_loader = (
        lbfgs_train_loader if lbfgs_train_loader is not None else train_loader
    )
    lbfgs_unlabeled = (
        lbfgs_unlabeled_loader
        if lbfgs_unlabeled_loader is not None
        else unlabeled_loader
    )
    if lbfgs_callbacks is not None:
        phase_two_callbacks: Sequence[TrainingCallback] = lbfgs_callbacks
    elif lbfgs_train_loader is not None:
        phase_two_callbacks = ()
    else:
        phase_two_callbacks = callbacks
    phase_two = UnifiedTrainer(
        session=session,
        accelerator=accelerator,
        model=model,
        loss_fn=loss_fn,
        optimiser=lbfgs,
        scheduler=None,
        config=lbfgs_config,
        callbacks=phase_two_callbacks,
        start_epoch=two_phase.adam_epochs + 1,
    )
    session.info("--- Two-phase: L-BFGS fine-tuning ---")
    model = phase_two.fit(
        lbfgs_loader,
        H_base,
        H_mu_diag,
        Xi,
        val_loader=val_loader,
        unlabeled_loader=lbfgs_unlabeled,
    )

    return model, _concat_histories(phase_one.history, phase_two.history)
