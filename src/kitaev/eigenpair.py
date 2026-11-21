"""The interface every model scored as a BdG eigenpair presents."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class EigenpairModel(nn.Module, ABC):
    """A model that returns the lowest non-negative BdG eigenpair of its input.

    Probes and figures depend on this interface only, so every architecture
    is scored the same way. See README.md, Design notes: EigenpairModel.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the eigenpair for a batch of inputs.

        Args:
            x: Model inputs, shape ``(batch_size, in_features)``: ``mu`` for
                a SIREN, the parameter rows ``(mu, pairing, N)`` for an
                operator.

        Returns:
            ``(energy, psi)``: the energy, shape ``(batch_size, 1)``, and the
            unit-norm Nambu-basis eigenvector ``[particle | hole]``, shape
            ``(batch_size, 2 * n_sites)``.
        """
