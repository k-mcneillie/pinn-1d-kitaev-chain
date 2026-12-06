"""The two-phase optimiser schedule: AdamW, then L-BFGS, on one model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch.nn as nn
import torch.optim as optim
from accelerate import Accelerator
from sesh import Session
from torch.utils.data import DataLoader

from .callbacks import Callback
from .config import TrainerConfig, TwoPhaseConfig
from .history import TrainingHistory
from .loss import Loss
from .trainer import UnifiedTrainer


def _concat_histories(*histories: TrainingHistory) -> TrainingHistory:
    """Concatenate several run histories end to end into one.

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
    loss_fn: Loss,
    train_loader: DataLoader,
    *,
    two_phase: TwoPhaseConfig | None = None,
    base_config: TrainerConfig | None = None,
    callbacks: Sequence[Callback] = (),
    val_loader: DataLoader | None = None,
    unlabeled_loader: DataLoader | None = None,
    lbfgs_train_loader: DataLoader | None = None,
    lbfgs_unlabeled_loader: DataLoader | None = None,
    lbfgs_callbacks: Sequence[Callback] | None = None,
) -> tuple[nn.Module, TrainingHistory]:
    """Run an AdamW warm-up, then an L-BFGS fine-tuning phase, on one model.

    Two :class:`UnifiedTrainer` runs over the same model, on one continuous
    epoch axis. See README.md, Design notes: The two-phase schedule.

    Args:
        session: The run's :class:`sesh.Session`.
        accelerator: The shared :class:`accelerate.Accelerator`.
        model: The model to train. Must not have been passed to
            ``accelerator.prepare`` yet.
        loss_fn: The loss, holding its own physics.
        train_loader: The training loader (frozen, streaming or labelled).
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
        lbfgs_train_loader: Optional loader for the L-BFGS phase only, so
            that phase optimises a stationary objective; pass a fixed,
            large-batch :func:`trainkit.sampling.frozen` loader (for a
            semi-supervised run, the labelled loader as one full batch).
            Defaults to ``train_loader``.
        lbfgs_unlabeled_loader: Optional label-free loader for the L-BFGS
            phase only, the ``unlabeled_loader`` counterpart of
            ``lbfgs_train_loader``; pass a single fixed
            :func:`~trainkit.sampling.frozen` batch. Defaults to
            ``unlabeled_loader``.
        lbfgs_callbacks: Explicit callback list for the L-BFGS phase. Use it
            to keep a diagnostic callback (e.g. an evaluation probe) running
            in the second phase while dropping the streaming sampler that
            came with ``callbacks``. When ``None`` (the default) the L-BFGS phase
            uses ``callbacks``, or ``()`` if ``lbfgs_train_loader`` is set.

    Returns:
        ``(model, history)``: the fine-tuned model and the two phases'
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
        phase_two_callbacks: Sequence[Callback] = lbfgs_callbacks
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
        val_loader=val_loader,
        unlabeled_loader=lbfgs_unlabeled,
    )

    return model, _concat_histories(phase_one.history, phase_two.history)


if __name__ == "__main__":
    import torch

    from .trainer import Metrics

    class Log:
        """Prints log lines in place of a ``sesh.Session``."""

        def info(self, message: str) -> None:
            """Print one line.

            Args:
                message: The line.
            """
            print(message)

    class FitSquare(Loss):
        """Fit ``y = x^2`` at the batch inputs."""

        def __call__(
            self, model: nn.Module, batch: tuple[torch.Tensor, ...], epoch: int
        ) -> tuple[torch.Tensor, Metrics]:
            """Return the mean squared error and its metric."""
            del epoch
            x = batch[0]
            loss = (model(x) - x**2).pow(2).mean()
            return loss, {"mse": loss.detach()}

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))
    loader = DataLoader(torch.utils.data.TensorDataset(torch.rand(256, 1)), 256)
    _, history = run_two_phase(
        Log(),
        Accelerator(),
        model,
        FitSquare(),
        loader,
        two_phase=TwoPhaseConfig(adam_epochs=30, lbfgs_epochs=5),
        base_config=TrainerConfig(print_freq=10),
    )
    losses = history["train_loss"]
    print(f"loss after AdamW {losses[29]:.2e}, after L-BFGS {losses[-1]:.2e}")
    assert len(losses) == 35 and losses[-1] < losses[29]
