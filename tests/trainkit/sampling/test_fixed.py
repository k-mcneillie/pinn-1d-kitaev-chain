"""Tests for trainkit.sampling.fixed."""

from __future__ import annotations

import pytest

from trainkit.sampling import MuSampler, Sampler, SamplingRegion


@pytest.fixture
def valid_regions():
    return [
        SamplingRegion(low=-3.0, high=3.0, weight=1.0),
    ]


@pytest.fixture
def mu_sampler(valid_regions):
    return MuSampler(regions=valid_regions)


def test_is_a_sampler(mu_sampler):
    assert isinstance(mu_sampler, Sampler)


def test_invalid_regions():
    with pytest.raises(ValueError):
        MuSampler(regions=[])
    with pytest.raises(ValueError):
        MuSampler(regions=[SamplingRegion(low=-3.0, high=3.0, weight=0.0)])
    with pytest.raises(ValueError):
        MuSampler(regions=[SamplingRegion(low=-3.0, high=3.0, weight=-1.0)])


def test_weights_need_not_sum_to_one():
    # A single region need not have weight 1.0: it always gets 100% of the
    # batch regardless of its own weight's absolute value, since weights are
    # relative to the scheme's total, not fractions of it.
    sampler = MuSampler(regions=[SamplingRegion(low=-3.0, high=3.0, weight=0.5)])
    counts = sampler._allocate_counts(10)
    assert counts == [10]


def test_relative_weights_allocate_proportionally():
    # Weights (2, 6) are relative, so they allocate the same proportions
    # (1:3) as (0.25, 0.75) would -- adding a new region's weight does not
    # require rescaling any existing region's weight to compensate.
    regions = [
        SamplingRegion(low=-3.0, high=0.0, weight=2.0),
        SamplingRegion(low=0.0, high=3.0, weight=6.0),
    ]
    sampler = MuSampler(regions=regions)
    counts = sampler._allocate_counts(80)
    assert counts == [20, 60]


def test_allocate_counts(mu_sampler):
    batch_size = 10
    counts = mu_sampler._allocate_counts(batch_size)
    assert sum(counts) == batch_size
    batch_size = 7
    counts = mu_sampler._allocate_counts(batch_size)
    assert sum(counts) == batch_size


def test_sample_region(mu_sampler):
    region = SamplingRegion(low=-4.0, high=4.0, weight=1.0)
    count = 100
    samples = mu_sampler._sample_region(region, count)
    assert samples.shape == (count, 1)
    assert (samples >= region.low).all()
    assert (samples < region.high).all()


def test_sample(mu_sampler):
    batch_size = 50
    samples = mu_sampler.sample(batch_size)
    assert samples.shape == (batch_size, 1)
    assert (samples >= -3.0).all()
    assert (samples < 3.0).all()


def test_sample_stays_within_overlapping_regions():
    sampler = MuSampler(
        [
            SamplingRegion(low=0.05, high=4.0, weight=1.0),
            SamplingRegion(low=1.8, high=2.2, weight=1.0),
        ]
    )
    batch = sampler.sample(2000)
    assert batch.shape == (2000, 1)
    assert batch.min() >= 0.05
    assert batch.max() < 4.0


def test_span_is_the_least_low_and_the_greatest_high() -> None:
    sampler = MuSampler(
        [
            SamplingRegion(low=1.7, high=2.6, weight=1.5),
            SamplingRegion(low=0.01, high=4.0, weight=1.0),
            SamplingRegion(low=-2.6, high=-1.7, weight=1.5),
        ]
    )
    assert sampler.span == (-2.6, 4.0)
