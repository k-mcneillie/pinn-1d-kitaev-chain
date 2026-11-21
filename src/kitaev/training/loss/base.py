"""The contract every training loss follows."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Loss(ABC):
    """A training objective the trainer calls once per batch.

    A loss holds everything it needs besides the batch (its physics, its
    weights and schedule), so the trainer passes only the model, the batch
    and the epoch. See kitaev/training/README.md, Design notes: Loss.
    """

    @abstractmethod
    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the loss and its logged components for one batch.

        Args:
            model: The model being trained.
            batch: The loader's batch: the model inputs first, shape
                ``(batch_size, in_features)``, followed by any labels the
                loader carries.
            epoch: The 1-based epoch, for losses whose weighting follows a
                schedule.

        Returns:
            ``(loss, metrics)``: the scalar loss to minimise and the named
            scalar components to log, as detached 0-dim tensors (left on the
            device, so the trainer reads them back once per epoch) or Python
            floats.
        """
