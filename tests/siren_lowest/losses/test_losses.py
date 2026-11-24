"""Tests for siren_lowest.losses.pinned and the shared operators in bdg."""

from __future__ import annotations

import math

import pytest
import torch

from kitaev import Problem
from kitaev.analytical import bdg_operator_split
from siren_lowest import PinnedFSMLoss, SirenPINN
from siren_lowest.losses.bdg import bdg_operators

N_SITES = 2
HIDDEN_FEATURES = 4
PROBLEM = Problem(n_sites=N_SITES)
METRIC_KEYS = {"fsm", "var", "pin", "ph", "pin_wt"}


@pytest.fixture
def tiny_model() -> SirenPINN:
    return SirenPINN(
        n_sites=2 * N_SITES, hidden_features=HIDDEN_FEATURES, hidden_layers=1
    )


@pytest.fixture
def mu_batch() -> torch.Tensor:
    return torch.rand(6, 1) * 6.0 - 3.0


def test_pin_weight_before_anneal_duration(tiny_model, mu_batch) -> None:
    loss_fn = PinnedFSMLoss(PROBLEM, anneal_duration=10)

    _, metrics = loss_fn(tiny_model, (mu_batch,), 0)

    assert metrics["pin_wt"] == pytest.approx(1.0)


def test_pin_weight_midway_through_anneal(tiny_model, mu_batch) -> None:
    loss_fn = PinnedFSMLoss(PROBLEM, anneal_duration=10)

    _, metrics = loss_fn(tiny_model, (mu_batch,), 5)

    assert metrics["pin_wt"] == pytest.approx(1.0 - 0.99 * 0.5)


@pytest.mark.parametrize("epoch", [10, 50])
def test_pin_weight_at_and_after_anneal_duration(
    tiny_model, mu_batch, epoch: int
) -> None:
    loss_fn = PinnedFSMLoss(PROBLEM, anneal_duration=10)

    _, metrics = loss_fn(tiny_model, (mu_batch,), epoch)

    assert metrics["pin_wt"] == pytest.approx(0.01)


def test_returns_finite_total_loss_and_all_metric_keys(tiny_model, mu_batch) -> None:
    loss_fn = PinnedFSMLoss(PROBLEM, anneal_duration=10)

    total_loss, metrics = loss_fn(tiny_model, (mu_batch,), 3)

    assert isinstance(total_loss, torch.Tensor)
    assert total_loss.shape == ()
    assert torch.isfinite(total_loss)
    assert set(metrics) == METRIC_KEYS
    assert all(math.isfinite(value) for value in metrics.values())


def test_gradients_flow_to_model_parameters(tiny_model, mu_batch) -> None:
    loss_fn = PinnedFSMLoss(PROBLEM, anneal_duration=10)

    total_loss, _ = loss_fn(tiny_model, (mu_batch,), 3)
    total_loss.backward()

    grads = [p.grad for p in tiny_model.parameters() if p.grad is not None]
    assert grads
    assert any(torch.any(grad != 0) for grad in grads)


def test_bdg_operators_match_the_split_and_follow_the_input_dtype() -> None:
    problem = Problem(n_sites=3, hopping=0.9, pairing=0.4)
    like32 = torch.zeros(1)
    like64 = torch.zeros(1, dtype=torch.float64)

    ops32 = bdg_operators(problem, like32)
    ops64 = bdg_operators(problem, like64)

    for built, direct in zip(ops32, bdg_operator_split(3, 0.9, 0.4), strict=True):
        assert torch.equal(built, direct)
    assert all(op.dtype == torch.float64 for op in ops64)
    assert ops64[0][0, 1].item() == -0.9  # built in float64, not cast from float32


def test_bdg_operators_are_built_once_per_problem_device_and_dtype() -> None:
    problem = Problem(n_sites=3)
    first = bdg_operators(problem, torch.zeros(2))
    again = bdg_operators(Problem(n_sites=3), torch.ones(5))
    assert all(a is b for a, b in zip(first, again, strict=True))
