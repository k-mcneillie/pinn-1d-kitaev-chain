"""The loaders a preset builds and the result of one training run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader

from ..config import TrainerConfig, TwoPhaseConfig
from ..history import TrainingHistory
from .config import LoaderConfig

if TYPE_CHECKING:
    from sesh import Session

    from .interface import Preset


@dataclass
class Loaders:
    """Every loader one run hands to :func:`~trainkit.run_two_phase`.

    See README.md, Design notes: Loaders.

    Attributes:
        train: The AdamW phase's training loader (streaming or labelled).
        val: The validation loader, used in both phases, or ``None``.
        lbfgs_train: A fixed loader for the L-BFGS phase, or ``None`` to
            reuse ``train``.
        unlabeled: A label-free loader whose inputs are appended to each
            training batch, for a semi-supervised loss, or ``None``.
        lbfgs_unlabeled: The L-BFGS phase's counterpart of ``unlabeled``, or
            ``None`` to reuse it.
    """

    train: DataLoader
    val: DataLoader | None = None
    lbfgs_train: DataLoader | None = None
    unlabeled: DataLoader | None = None
    lbfgs_unlabeled: DataLoader | None = None


@dataclass
class Run[P: Preset]:
    """One trained (preset, seed), with everything needed to score or plot it.

    Attributes:
        model: The trained model, in its final-epoch state, on ``device``.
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
        short. See README.md, Design notes: Run.
        """
        planned = self.two_phase.adam_epochs
        return sum(epoch <= planned for epoch in self.history["epoch"])
