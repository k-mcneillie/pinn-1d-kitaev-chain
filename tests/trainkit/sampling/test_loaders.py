"""Tests for trainkit.sampling.loaders."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from trainkit.sampling import MuSampler, Sampler, SamplingRegion, frozen, stream

REGIONS = (SamplingRegion(low=-4.0, high=4.0, weight=1.0),)


class _PairSampler(Sampler):
    """Two fields per row, as a labelled sampler returns."""

    def sample(self, n: int) -> tuple[Tensor, Tensor]:
        x = torch.rand(n, 1)
        return x, 2.0 * x


def test_frozen_batches_a_pool_of_total_samples():
    loader = frozen(MuSampler(REGIONS), total_samples=100, batch_size=32)
    assert isinstance(loader, DataLoader)
    assert loader.batch_size == 32
    batches = list(loader)
    assert all(len(batch) == 1 for batch in batches)
    assert batches[0][0].shape == (32, 1)
    assert batches[-1][0].shape == (4, 1)
    assert sum(b[0].shape[0] for b in batches) == 100


def test_frozen_reshuffles_one_pool_every_epoch():
    loader = frozen(MuSampler(REGIONS), total_samples=64, batch_size=16)
    epoch_one = torch.cat([batch[0] for batch in loader])
    epoch_two = torch.cat([batch[0] for batch in loader])
    assert torch.equal(epoch_one.sort(0).values, epoch_two.sort(0).values)
    assert not torch.equal(epoch_one, epoch_two)


def test_frozen_keeps_every_field_of_a_tuple_sampler():
    (x, y) = next(iter(frozen(_PairSampler(), total_samples=8, batch_size=8)))
    assert x.shape == y.shape == (8, 1)
    assert torch.equal(y, 2.0 * x)


def test_stream_yields_steps_per_epoch_fresh_batches():
    loader = stream(MuSampler(REGIONS), batch_size=16, steps_per_epoch=5)
    epoch_one = list(loader)
    epoch_two = list(loader)
    assert len(epoch_one) == 5
    assert all(len(batch) == 1 for batch in epoch_one)
    assert all(batch[0].shape == (16, 1) for batch in epoch_one)
    # Fresh draws: no batch repeats across epochs.
    assert not torch.equal(epoch_one[0][0], epoch_two[0][0])


def test_stream_keeps_every_field_of_a_tuple_sampler():
    batches = list(stream(_PairSampler(), batch_size=4, steps_per_epoch=2))
    assert len(batches) == 2
    x, y = batches[0]
    assert x.shape == (4, 1)
    assert torch.equal(y, 2.0 * x)
