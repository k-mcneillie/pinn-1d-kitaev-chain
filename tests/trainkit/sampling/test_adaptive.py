"""Tests for trainkit.sampling.adaptive."""

from __future__ import annotations

import torch

from kitaev import Problem, pointwise_residual
from siren_lowest import ChiralToBdGAdapter, SirenPINNChiral
from trainkit import Callback
from trainkit.sampling import AdaptiveConfig, AdaptiveSampler, Sampler, SamplingRegion

REGIONS = (
    SamplingRegion(low=0.05, high=4.0, weight=1.0),
    SamplingRegion(low=1.8, high=2.2, weight=1.0),
)
PROBLEM = Problem(n_sites=6)


def chiral_residual(model: SirenPINNChiral, mu: torch.Tensor) -> torch.Tensor:
    return pointwise_residual(ChiralToBdGAdapter(model, PROBLEM), mu, PROBLEM)


def test_is_a_sampler_and_a_callback() -> None:
    sampler = AdaptiveSampler(REGIONS, chiral_residual)
    assert isinstance(sampler, Sampler)
    assert isinstance(sampler, Callback)
    assert sampler.config == AdaptiveConfig()


def test_adaptive_is_base_only_before_first_refinement() -> None:
    sampler = AdaptiveSampler(REGIONS, chiral_residual)
    assert sampler._hot is None
    batch = sampler.sample(64)
    assert batch.shape == (64, 1)


def test_adaptive_refines_on_schedule_only() -> None:
    model = SirenPINNChiral(n_sites=6)
    sampler = AdaptiveSampler(
        REGIONS,
        chiral_residual,
        AdaptiveConfig(refine_every=3, candidate_pool=200, keep_fraction=0.25),
    )

    sampler.on_epoch_end(2, model, None)
    assert sampler._hot is None  # not a multiple of refine_every

    sampler.on_epoch_end(3, model, None)
    assert sampler._hot is not None
    assert sampler._hot.shape == (50,)  # 200 * 0.25

    hot = sampler._hot.unsqueeze(-1)
    residual = chiral_residual(model, hot)
    assert residual.min() > 0.0


def test_adaptive_keeps_the_largest_residual_candidates() -> None:
    torch.manual_seed(0)
    sampler = AdaptiveSampler(
        (SamplingRegion(low=0.0, high=4.0, weight=1.0),),
        lambda _model, mu: mu.squeeze(-1),
        AdaptiveConfig(refine_every=1, candidate_pool=400, keep_fraction=0.25),
    )
    sampler.on_epoch_end(1, torch.nn.Linear(1, 1), None)
    assert sampler._hot is not None
    assert sampler._hot.min() > 2.5  # the top quarter of U(0, 4) lies above 3


def test_adaptive_draw_mixes_and_clamps_after_refinement() -> None:
    model = SirenPINNChiral(n_sites=6)
    sampler = AdaptiveSampler(
        REGIONS,
        chiral_residual,
        AdaptiveConfig(
            refine_every=1,
            candidate_pool=128,
            adaptive_fraction=0.5,
            jitter=0.1,
            domain=(0.0, 4.0),
        ),
    )
    sampler.on_epoch_end(1, model, None)
    batch = sampler.sample(80)
    assert batch.shape == (80, 1)
    assert batch.min() >= 0.0
    assert batch.max() <= 4.0


def test_the_default_clamp_is_the_span_of_the_regions() -> None:
    """A two-sided mixture keeps its negative hot points: no clamp at mu = 0.05."""
    torch.manual_seed(0)
    sampler = AdaptiveSampler(
        (SamplingRegion(-4.0, 4.0, 1.0), SamplingRegion(-2.6, -1.7, 1.5)),
        lambda _model, mu: -mu.squeeze(-1),  # largest at the negative end
        AdaptiveConfig(refine_every=1, candidate_pool=400, adaptive_fraction=1.0),
    )
    assert sampler.domain == (-4.0, 4.0)
    sampler.on_epoch_end(1, torch.nn.Linear(1, 1), None)
    batch = sampler.sample(200)
    assert batch.max() < 0.0 and batch.min() >= -4.0


def test_an_explicit_domain_overrides_the_span() -> None:
    torch.manual_seed(0)
    sampler = AdaptiveSampler(
        (SamplingRegion(-4.0, 4.0, 1.0),),
        lambda _model, mu: -mu.squeeze(-1),
        AdaptiveConfig(
            refine_every=1,
            candidate_pool=400,
            adaptive_fraction=1.0,
            domain=(0.05, 4.0),
        ),
    )
    sampler.on_epoch_end(1, torch.nn.Linear(1, 1), None)
    assert torch.all(sampler.sample(200) == 0.05)
