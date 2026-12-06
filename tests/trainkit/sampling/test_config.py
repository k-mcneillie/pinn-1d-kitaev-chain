"""Tests for trainkit.sampling.config."""

from __future__ import annotations

import pytest

from trainkit.sampling import AdaptiveConfig


def test_adaptive_config_defaults() -> None:
    config = AdaptiveConfig()
    assert config.refine_every == 200
    assert config.candidate_pool == 4096
    assert config.keep_fraction == 0.25
    assert config.adaptive_fraction == 0.5
    assert config.jitter == 0.05
    assert config.domain is None  # the sampler's regions' span


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"keep_fraction": 0.0}, "keep_fraction"),
        ({"keep_fraction": 1.5}, "keep_fraction"),
        ({"adaptive_fraction": -0.1}, "adaptive_fraction"),
        ({"adaptive_fraction": 1.1}, "adaptive_fraction"),
    ],
)
def test_adaptive_config_validates_fractions(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        AdaptiveConfig(**kwargs)
