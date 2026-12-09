"""Tests for trainkit.preset.collocation_loaders."""

from __future__ import annotations

import pytest
import torch

from trainkit import LoaderConfig
from trainkit.preset import collocation_loaders
from trainkit.sampling import MuSampler, SamplingRegion

REGIONS = (SamplingRegion(low=-1.0, high=1.0, weight=1.0),)


def test_the_loaders_follow_the_config() -> None:
    config = LoaderConfig(batch_size=8, steps_per_epoch=3, val_size=6, lbfgs_size=10)
    loaders = collocation_loaders(MuSampler(REGIONS), config)
    assert loaders.val is not None and loaders.lbfgs_train is not None
    assert [b[0].shape[0] for b in loaders.train] == [8, 8, 8]
    assert [b[0].shape[0] for b in loaders.val] == [6]
    assert [b[0].shape[0] for b in loaders.lbfgs_train] == [10]


def test_the_pools_are_one_draw_reshuffled_each_epoch() -> None:
    config = LoaderConfig(batch_size=4, steps_per_epoch=1, val_size=5, lbfgs_size=64)
    loaders = collocation_loaders(MuSampler(REGIONS), config)
    assert loaders.lbfgs_train is not None
    first, again = next(iter(loaders.lbfgs_train)), next(iter(loaders.lbfgs_train))
    assert torch.equal(first[0].sort(0).values, again[0].sort(0).values)
    assert not torch.equal(first[0], again[0])


def test_a_pool_of_size_zero_is_not_built() -> None:
    config = LoaderConfig(batch_size=4, steps_per_epoch=1, val_size=0, lbfgs_size=0)
    loaders = collocation_loaders(MuSampler(REGIONS), config)
    assert loaders.val is None and loaders.lbfgs_train is None
    assert len(list(loaders.train)) == 1


def test_a_negative_pool_size_is_refused() -> None:
    config = LoaderConfig(batch_size=4, steps_per_epoch=1, val_size=-1, lbfgs_size=8)
    with pytest.raises(ValueError, match="negative"):
        collocation_loaders(MuSampler(REGIONS), config)
