"""Tests for the operator parameter batches and their samplers."""

from __future__ import annotations

import runpy
import warnings

import numpy as np
import pytest
import torch

from kitaev.analytical import chiral_block
from kitaev.operators import (
    OperatorParamSampler,
    exact_singular_pair,
    make_params,
    split_params,
)
from trainkit.sampling import Sampler, SamplingRegion, stream

REGIONS = (SamplingRegion(low=0.05, high=4.0, weight=1.0),)


def test_make_and_split_round_trip():
    """make_params builds (mu, pairing, N) rows that split_params recovers."""
    mu = torch.linspace(0.0, 4.0, 5)
    params = make_params(mu, 0.3, 12)
    assert params.shape == (5, 3)
    mu_out, pairing_out, n_sites = split_params(params)
    assert torch.allclose(mu_out.squeeze(1), mu)
    assert torch.allclose(pairing_out, torch.full((5, 1), 0.3))
    assert n_sites == 12


def test_sampler_draws_one_n_per_batch_within_ranges():
    """Every batch has one N from n_values, pairing in range, mu in the regions."""
    torch.manual_seed(0)
    sampler = OperatorParamSampler(REGIONS, [6, 9, 14], (0.2, 0.8))
    assert isinstance(sampler, Sampler)
    seen = set()
    for _ in range(30):
        (params,) = sampler.sample(64)
        mu, pairing, n_sites = split_params(params)
        assert torch.all(params[:, 2] == n_sites)
        assert n_sites in (6, 9, 14)
        assert torch.all((pairing >= 0.2) & (pairing <= 0.8))
        assert torch.all((mu >= 0.05) & (mu <= 4.0))
        seen.add(n_sites)
    assert seen == {6, 9, 14}


def test_sampler_rejects_bad_configuration():
    """Empty or too-short n_values and a decreasing pairing range are rejected."""
    with pytest.raises(ValueError):
        OperatorParamSampler(REGIONS, [], (0.2, 0.8))
    with pytest.raises(ValueError):
        OperatorParamSampler(REGIONS, [1, 4], (0.2, 0.8))
    with pytest.raises(ValueError):
        OperatorParamSampler(REGIONS, [4], (0.8, 0.2))


def test_exact_singular_pair_matches_numpy_svd():
    """The labels are the smallest singular triple of h(mu; pairing, N)."""
    params = make_params(torch.tensor([0.5, 2.7]), torch.tensor([0.3, 0.7]), 7)
    sigma, uv = exact_singular_pair(params)
    for row, (mu, pairing) in enumerate(((0.5, 0.3), (2.7, 0.7))):
        h = chiral_block(mu, 7, 1.0, pairing)
        u, v = uv[row, :7].double().numpy(), uv[row, 7:].double().numpy()
        expected = np.linalg.svd(h, compute_uv=False)[-1]
        assert sigma[row, 0].item() == pytest.approx(expected, abs=1e-6)
        assert np.allclose(h @ v, expected * u, atol=1e-5)


def test_labelled_dataloader_yields_steps_per_epoch_batches():
    """The loader yields (params, sigma, uv) batches, steps_per_epoch per pass."""
    sampler = OperatorParamSampler(
        REGIONS, [5], (0.2, 0.8), labels=True, label_pool_size=32
    )
    loader = stream(sampler, batch_size=8, steps_per_epoch=3)
    batches = list(loader)
    assert len(batches) == 3
    params, sigma, uv = batches[0]
    assert params.shape == (8, 3)
    assert sigma.shape == (8, 1)
    assert uv.shape == (8, 10)


def test_labelled_rows_come_from_the_pool_and_match_their_labels():
    """Labelled batches are pool rows whose labels belong to their params."""
    torch.manual_seed(2)
    sampler = OperatorParamSampler(
        REGIONS, [6, 8], (0.2, 0.8), labels=True, label_pool_size=50
    )
    params, sigma, uv = sampler.sample(20)
    n_sites = split_params(params)[2]
    pool_params = sampler._pools[n_sites][0]
    assert all(torch.any(torch.all(pool_params == row, dim=1)) for row in params)
    sigma_check, uv_check = exact_singular_pair(params)
    assert torch.allclose(sigma, sigma_check)
    assert torch.allclose(uv.abs(), uv_check.abs(), atol=1e-5)


def test_demo_runs():
    """The module's __main__ demo runs and passes its own assertions."""
    with warnings.catch_warnings():
        # The package __init__ has already imported the module; harmless here.
        warnings.filterwarnings("ignore", "'.*' found in sys.modules", RuntimeWarning)
        runpy.run_module("kitaev.operators.sampling", run_name="__main__")
