"""Loaders that turn a sampler into the batches a trainer iterates over."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from .interface import Sampler


def frozen(
    sampler: Sampler, *, total_samples: int = 8192, batch_size: int = 1024
) -> DataLoader:
    """Build a loader over a pool drawn once and reshuffled every epoch.

    Args:
        sampler: The sampler the pool is drawn from, once, here.
        total_samples: Number of rows in the pool.
        batch_size: Rows per batch; the last batch of an epoch is smaller
            when ``batch_size`` does not divide ``total_samples``.

    Returns:
        A ``DataLoader`` yielding tuples with one CPU tensor per field of
        ``sampler.sample``, each with ``batch_size`` rows.
    """
    pool = _as_tuple(sampler.sample(total_samples))
    dataset = TensorDataset(*(field.cpu() for field in pool))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def stream(
    sampler: Sampler, *, batch_size: int = 1024, steps_per_epoch: int = 8
) -> DataLoader:
    """Build a loader that draws a fresh batch at every step.

    Args:
        sampler: The sampler every batch is drawn from.
        batch_size: Rows per batch.
        steps_per_epoch: Batches per epoch, so one trainer epoch is this many
            optimiser steps.

    Returns:
        A ``DataLoader`` yielding ``steps_per_epoch`` tuples per epoch, with
        one tensor per field of ``sampler.sample``, each with ``batch_size``
        rows.
    """
    dataset = _Stream(sampler, batch_size=batch_size, steps_per_epoch=steps_per_epoch)
    return DataLoader(dataset, batch_size=None)


class _Stream(IterableDataset[tuple[Tensor, ...]]):
    """Yield ``steps_per_epoch`` freshly drawn batches per pass."""

    def __init__(self, sampler: Sampler, *, batch_size: int, steps_per_epoch: int):
        super().__init__()
        self.sampler = sampler
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        for _ in range(self.steps_per_epoch):
            yield _as_tuple(self.sampler.sample(self.batch_size))


def _as_tuple(batch: Tensor | tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    """Return a single tensor wrapped in a one-element tuple, or a tuple unchanged."""
    return batch if isinstance(batch, tuple) else (batch,)


if __name__ == "__main__":
    from .fixed import MuSampler
    from .model import SamplingRegion

    torch.manual_seed(0)
    sampler = MuSampler([SamplingRegion(-4.0, 4.0, 1.0)])
    pool = frozen(sampler, total_samples=100, batch_size=32)
    fresh = stream(sampler, batch_size=32, steps_per_epoch=3)
    print(f"frozen batch sizes: {[batch[0].shape[0] for batch in pool]}")
    print(f"stream batch sizes: {[batch[0].shape[0] for batch in fresh]}")
    assert [batch[0].shape[0] for batch in pool] == [32, 32, 32, 4]
    assert [batch[0].shape[0] for batch in fresh] == [32, 32, 32]
    epoch_one, epoch_two = (torch.cat([b[0] for b in pool]) for _ in range(2))
    assert torch.equal(epoch_one.sort(0).values, epoch_two.sort(0).values)  # one pool
    assert not torch.equal(epoch_one, epoch_two)  # reshuffled
