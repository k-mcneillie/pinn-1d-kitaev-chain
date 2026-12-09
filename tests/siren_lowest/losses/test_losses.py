"""Tests for siren_lowest.losses.pinned."""

from __future__ import annotations

import math

import pytest
import torch

from kitaev import Problem
from siren_lowest import PinnedFSMLoss, SirenPINN

N_SITES = 2
HIDDEN_FEATURES = 4
PROBLEM = Problem(n_sites=N_SITES)
METRIC_KEYS = {"fsm", "var", "pin", "lam_mean", "pin_wt"}


@pytest.fixture
def tiny_model() -> SirenPINN:
    return SirenPINN(n_sites=N_SITES, hidden_features=HIDDEN_FEATURES, hidden_layers=1)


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


def test_anneal_duration_must_be_positive() -> None:
    with pytest.raises(ValueError, match="anneal_duration"):
        PinnedFSMLoss(PROBLEM, anneal_duration=0)
