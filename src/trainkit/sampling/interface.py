"""The contract every sampler follows."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor


class Sampler(ABC):
    """A source of training inputs, drawn afresh on every call.

    See README.md, Design notes: Sampler.
    """

    @abstractmethod
    def sample(self, n: int) -> Tensor | tuple[Tensor, ...]:
        """Draw a batch of ``n`` rows.

        Args:
            n: Number of rows to draw.

        Returns:
            A tensor whose first dimension is ``n``, or a tuple of such
            tensors when each row carries several fields (inputs and labels,
            for example).
        """
