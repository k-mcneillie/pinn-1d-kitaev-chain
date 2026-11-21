"""Epoch-boundary hooks for :class:`kitaev.training.trainer.UnifiedTrainer`."""

from __future__ import annotations

from abc import ABC

import torch

from .utils import TrainingHistory


class Callback(ABC):  # noqa: B024 (both hooks are optional, so neither is abstract)
    """An object the trainer calls at the start and end of every epoch.

    Both hooks default to no-ops, so a subclass overrides only the one it
    needs. The trainer calls the callbacks in the order it was given them.
    See README.md, Design notes: Callback.
    """

    def on_epoch_start(  # noqa: B027 (an optional hook, empty by design)
        self,
        epoch: int,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Run immediately before an epoch's training pass.

        Args:
            epoch: The 1-based epoch about to run.
            model: The model being trained, with any accelerate wrapping
                removed.
            history: Per-epoch metric history for the run so far.
        """

    def on_epoch_end(  # noqa: B027 (an optional hook, empty by design)
        self,
        epoch: int,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Run after an epoch's training and validation passes.

        Args:
            epoch: The 1-based epoch that just finished.
            model: The model being trained, with any accelerate wrapping
                removed.
            history: Per-epoch metric history including the epoch just
                recorded.
        """
