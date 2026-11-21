"""Tests for trainkit.sampling.curriculum."""

from __future__ import annotations

import pytest
import torch

from kitaev.training.callbacks import TrainingCallback
from trainkit.sampling import CurriculumSampler, Sampler, SamplingRegion

REGIONS = (
    SamplingRegion(low=0.05, high=4.0, weight=1.0),
    SamplingRegion(low=1.8, high=2.2, weight=1.0),
)


def test_is_a_sampler_and_a_callback():
    sampler = CurriculumSampler([(1, REGIONS)])
    assert isinstance(sampler, Sampler)
    assert isinstance(sampler, TrainingCallback)


def test_curriculum_switches_active_stage_on_epoch_start() -> None:
    model = torch.nn.Linear(1, 1)
    sampler = CurriculumSampler(
        [
            (1, (SamplingRegion(low=0.0, high=1.0, weight=1.0),)),
            (5, REGIONS),
        ]
    )

    sampler.on_epoch_start(1, model, None)
    early = sampler.sample(3000)
    assert early.max() <= 1.0

    sampler.on_epoch_start(5, model, None)
    late = sampler.sample(3000)
    assert late.max() > 2.0


def test_curriculum_orders_unsorted_stages() -> None:
    sampler = CurriculumSampler(
        [
            (10, (SamplingRegion(low=0.0, high=4.0, weight=1.0),)),
            (1, (SamplingRegion(low=0.0, high=0.5, weight=1.0),)),
        ]
    )
    assert [start for start, _ in sampler.stages] == [1, 10]


def test_curriculum_rejects_empty_schedule() -> None:
    with pytest.raises(ValueError, match="at least one stage"):
        CurriculumSampler([])
