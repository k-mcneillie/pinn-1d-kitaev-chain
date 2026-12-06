"""The training loop: one optimiser over one model and one loss."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from functools import partial

import torch
import torch.nn as nn
import torch.optim as optim
from accelerate import Accelerator
from sesh import Session
from torch.utils.data import DataLoader

from .callbacks import Callback
from .config import TrainerConfig
from .history import EarlyStopping, EpochAccumulator, TrainingHistory, format_epoch_line
from .loss import Loss

#: The named loss components a loss returns: detached 0-dim tensors or floats.
Metrics = dict[str, torch.Tensor | float]


class UnifiedTrainer:
    """Train a model against a loss with one optimiser.

    See README.md, Design notes: UnifiedTrainer.

    Attributes:
        history: Per-epoch history: ``epoch`` and the ``train_*``, ``val_*`` means.
        model: The (accelerate-wrapped) model being trained.
    """

    def __init__(
        self,
        session: Session,
        accelerator: Accelerator,
        model: nn.Module,
        loss_fn: Loss,
        optimiser: optim.Optimizer,
        scheduler: optim.lr_scheduler.LRScheduler | None = None,
        config: TrainerConfig | None = None,
        callbacks: Sequence[Callback] = (),
        start_epoch: int = 1,
    ) -> None:
        """Prepare the model, optimiser and scheduler through accelerate.

        Args:
            session: The run's :class:`sesh.Session`, used for logging.
            accelerator: The process's one shared ``Accelerator``.
            model: The model to train, already used to build ``optimiser``.
            loss_fn: The loss to optimise.
            optimiser: An optimiser over ``model.parameters()``.
            scheduler: An optional learning-rate scheduler on ``optimiser``.
            config: Training hyperparameters; ``TrainerConfig()`` if omitted.
            callbacks: Callbacks run, in order, at each epoch's start and end.
            start_epoch: The first epoch number: ``adam_epochs + 1`` for the
                L-BFGS phase of ``run_two_phase``.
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
        val_loader: DataLoader | None = None,
        unlabeled_loader: DataLoader | None = None,
    ) -> nn.Module:
        """Run the training loop and return the trained model.

        Args:
            train_loader: Unprepared loader of tuples, the model input first
                and any labels after; each batch reaches ``loss_fn`` as is.
            val_loader: Optional validation loader, batched the same way.
            unlabeled_loader: Optional label-free loader; each step appends
                one of its batches' inputs to the train or validation input.

        Returns:
            The unwrapped model: the best validation state when
            ``config.restore_best`` is set and validation ran, otherwise
            the final-epoch state.
        """
        self.session.info(f"--- Starting training ({type(self.loss_fn).__name__}) ---")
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
                train=True,
                epoch=epoch,
                unlabeled_cycle=train_unlabeled_cycle,
            )
            self.history.record("epoch", float(epoch))
            self._record("train", train_metrics)

            if self.scheduler is not None:
                self.scheduler.step()

            val_metrics = None
            should_stop = False
            if val_loader is not None:
                val_metrics = self._run_epoch(
                    val_loader,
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
        *,
        train: bool,
        epoch: int,
        unlabeled_cycle: Iterator[tuple[torch.Tensor, ...]] | None = None,
    ) -> dict[str, float]:
        """Run one pass over ``data_loader``, training or evaluating.

        Args:
            data_loader: Prepared dataloader, batched as in :meth:`fit`.
            train: Whether to take optimiser steps in train mode, or only
                evaluate in eval mode under ``torch.no_grad()``.
            epoch: Current epoch number.
            unlabeled_cycle: Optional endless label-free batch iterator;
                one batch's first tensor is appended to each step's.

        Returns:
            The epoch's averaged metrics, including ``"loss"``.
        """
        self.model.train(train)
        accumulator = EpochAccumulator()

        with torch.enable_grad() if train else torch.no_grad():
            for loaded in data_loader:
                # Already on the correct device via accelerate.
                batch = tuple(loaded)
                if unlabeled_cycle is not None:
                    unlabeled = next(unlabeled_cycle)[0]
                    batch = (torch.cat([batch[0], unlabeled], dim=0), *batch[1:])
                evaluate = partial(self.loss_fn, self.model, batch, epoch)

                if train:
                    loss_value, metrics = self._train_step(evaluate)
                else:
                    loss_value, metrics = evaluate()
                accumulator.update({**metrics, "loss": loss_value})

        return accumulator.averages()

    def _train_step(
        self, evaluate: Callable[[], tuple[torch.Tensor, Metrics]]
    ) -> tuple[torch.Tensor, Metrics]:
        """Take one optimiser step on the loss ``evaluate`` computes.

        See README.md, Design notes: UnifiedTrainer.

        Args:
            evaluate: Computes ``(loss, metrics)`` for the current batch.

        Returns:
            ``(loss_value, metrics)`` for this batch, the loss detached and
            left on the device.
        """
        loss_value = torch.tensor(float("nan"))
        metrics: Metrics = {}

        def closure() -> torch.Tensor:
            nonlocal loss_value, metrics
            self.optimiser.zero_grad()
            loss, metrics = evaluate()
            self.accelerator.backward(loss)
            loss_value = loss.detach()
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
        """Yield ``loader``'s batches forever, reshuffling each pass if it shuffles."""
        while True:
            yield from loader

    def _run_callbacks(self, hook: str, epoch: int) -> None:
        """Call ``hook`` (``on_epoch_start`` or ``on_epoch_end``) on each callback."""
        if not self.callbacks:
            return
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        for callback in self.callbacks:
            getattr(callback, hook)(epoch, unwrapped_model, self.history)

    def _record(self, split: str, metrics: dict[str, float]) -> None:
        """Append a split's epoch metrics to the history as ``{split}_{key}``."""
        for key, value in metrics.items():
            self.history.record(f"{split}_{key}", value)

    def _log_epoch(
        self,
        epoch: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float] | None,
    ) -> None:
        """Log one progress line for ``epoch``; see :func:`format_epoch_line`."""
        self.session.info(format_epoch_line(epoch, train_metrics, val_metrics))

    def _finalise_model(self) -> nn.Module:
        """Restore the best validation state, if one was kept, and unwrap.

        With ``restore_best=False`` the best validation epoch is only
        logged, for provenance.

        Returns:
            The unwrapped model.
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
