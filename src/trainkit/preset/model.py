"""The loaders a preset builds and the result of one training run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader

from ..config import TrainerConfig, TwoPhaseConfig
from ..history import TrainingHistory
from ..sampling import Sampler, frozen, stream
from .config import LoaderConfig

if TYPE_CHECKING:
    from sesh import Session

    from .interface import Preset


@dataclass
class Loaders:
    """Every loader one run hands to :func:`~trainkit.run_two_phase`.

    Attributes:
        train: The AdamW phase's training loader (streaming or labelled).
        val: The validation loader, used in both phases, or ``None``.
        lbfgs_train: A fixed loader for the L-BFGS phase, or ``None`` to
            reuse ``train``.
    """

    train: DataLoader
    val: DataLoader | None = None
    lbfgs_train: DataLoader | None = None


def collocation_loaders(sampler: Sampler, config: LoaderConfig) -> Loaders:
    """Build the streaming and frozen loaders over one sampler.

    Args:
        sampler: Where every loader's rows come from.
        config: Batch sizes, the number of streaming steps per epoch and the
            pool sizes; a pool of size 0 is not built.

    Returns:
        Fresh training batches, and one fixed pool each for validation and
        L-BFGS, or ``None`` for a size of 0.

    Raises:
        ValueError: If ``val_size`` or ``lbfgs_size`` is negative.
    """
    return Loaders(
        train=stream(
            sampler,
            batch_size=config.batch_size,
            steps_per_epoch=config.steps_per_epoch,
        ),
        val=_pool(sampler, config.val_size),
        lbfgs_train=_pool(sampler, config.lbfgs_size),
    )


def _pool(sampler: Sampler, size: int) -> DataLoader | None:
    """Return a frozen pool of ``size`` rows served as one batch, or ``None`` if 0.

    Raises:
        ValueError: If ``size`` is negative.
    """
    if size < 0:
        raise ValueError(f"A pool size must not be negative, got {size}.")
    if size == 0:
        return None
    return frozen(sampler, total_samples=size, batch_size=size)


@dataclass
class Run[P: Preset]:
    """One trained (preset, seed), with everything needed to score or plot it.

    Attributes:
        model: The trained model, on ``device``: the final-epoch state of the
            last phase, or with ``trainer.restore_best`` and a validation
            loader its best-validation state.
        history: Both phases' metrics, concatenated on one epoch axis.
        preset: The preset the run was built from.
        session: The session the run logged to (a ``sesh.Session``, or the
            caller's stand-in).
        device: The device the model trained on.
        seed: The seed torch and numpy were seeded with.
        trainer: The trainer settings after overrides.
        two_phase: The two-phase schedule after overrides.
        loaders: The loader settings after overrides.
        wall_seconds: Wall time of the two training phases, in seconds.
    """

    model: torch.nn.Module
    history: TrainingHistory
    preset: P
    session: Session
    device: torch.device
    seed: int
    trainer: TrainerConfig
    two_phase: TwoPhaseConfig
    loaders: LoaderConfig
    wall_seconds: float

    @property
    def split_epoch(self) -> int:
        """The number of AdamW epochs that ran: the hand-over on the history's axis.

        Below ``two_phase.adam_epochs`` when early stopping cut the AdamW phase
        short.
        """
        planned = self.two_phase.adam_epochs
        return sum(epoch <= planned for epoch in self.history["epoch"])
