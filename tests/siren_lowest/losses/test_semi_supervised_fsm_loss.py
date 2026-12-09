"""Tests for siren_lowest.SemiSupervisedFSMLoss."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from kitaev import Problem
from kitaev.analytical import KitaevChainHamiltonian
from siren_lowest import SemiSupervisedFSMLoss, SirenPINN

from .test_nambu_fsm_loss import _ExactLowestEigenvector

N_SITES = 4
HOPPING = 1.0
PAIRING = 0.5
PROBLEM = Problem(N_SITES, HOPPING, PAIRING)
METRIC_KEYS = {"e", "psi", "fsm", "var", "lam_mean", "physics_wt"}


@pytest.fixture
def model() -> SirenPINN:
    torch.manual_seed(0)
    return SirenPINN(n_sites=N_SITES, hidden_features=8, hidden_layers=1)


@pytest.fixture
def loss_fn() -> SemiSupervisedFSMLoss:
    return SemiSupervisedFSMLoss(PROBLEM, anneal_duration=10)


@pytest.fixture
def mu_batch() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.rand(8, 1) * 8.0 - 4.0


def _exact_labels(
    mu_values: torch.Tensor, n_sites: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact lowest non-negative ``(E, psi)`` for each mu, matching the helper."""
    ham = KitaevChainHamiltonian(n_sites, HOPPING, PAIRING)
    energies = []
    vectors = []
    for mu in mu_values.reshape(-1).tolist():
        h = ham.build(mu)
        eigvals, eigvecs = np.linalg.eigh(h)
        energies.append([eigvals[n_sites]])
        vectors.append(eigvecs[:, n_sites])
    dtype = mu_values.dtype
    return (
        torch.tensor(np.array(energies), dtype=dtype),
        torch.tensor(np.array(vectors), dtype=dtype),
    )


def test_returns_scalar_loss_and_all_metric_keys(model, loss_fn, mu_batch) -> None:
    total_loss, metrics = loss_fn(model, (mu_batch,), 0)

    assert isinstance(total_loss, torch.Tensor)
    assert total_loss.shape == ()
    assert torch.isfinite(total_loss)
    assert set(metrics) == METRIC_KEYS
    assert all(math.isfinite(value) for value in metrics.values())


def test_label_free_path_drops_the_data_terms(model, loss_fn, mu_batch) -> None:
    """With no labels, e == psi == 0 and total == physics_wt * (fsm + var)."""
    total_loss, metrics = loss_fn(model, (mu_batch,), 3)

    assert metrics["e"] == 0.0
    assert metrics["psi"] == 0.0
    expected = metrics["physics_wt"] * (metrics["fsm"] + metrics["var"])
    assert total_loss.item() == pytest.approx(expected)


def test_data_terms_depend_only_on_the_labelled_rows(model, loss_fn) -> None:
    """Perturbing the label-free tail leaves loss_e / loss_psi unchanged."""
    torch.manual_seed(2)
    mu_batch = torch.rand(8, 1) * 8.0 - 4.0
    n_labeled = 3
    energy_batch, psi_batch = _exact_labels(mu_batch[:n_labeled], N_SITES)

    _, m_a = loss_fn(model, (mu_batch, energy_batch, psi_batch), 0)

    perturbed = mu_batch.clone()
    perturbed[n_labeled:] += 0.5
    _, m_b = loss_fn(model, (perturbed, energy_batch, psi_batch), 0)

    assert m_a["e"] == pytest.approx(m_b["e"])
    assert m_a["psi"] == pytest.approx(m_b["psi"])
    # the physics terms, evaluated on all rows, must react to the change
    assert m_a["fsm"] != pytest.approx(m_b["fsm"])


def test_exact_labels_drive_the_data_terms_to_zero(loss_fn) -> None:
    """Feeding exact (E, psi) from eigh sends loss_e and loss_psi to ~0."""
    exact = _ExactLowestEigenvector(N_SITES)
    mu_batch = torch.tensor([[0.4], [1.6], [2.7], [3.3], [-1.2], [-3.1]])
    n_labeled = 4
    energy_batch, psi_batch = _exact_labels(mu_batch[:n_labeled], N_SITES)

    _, metrics = loss_fn(exact, (mu_batch, energy_batch, psi_batch), 0)

    assert metrics["e"] == pytest.approx(0.0, abs=1e-10)
    assert metrics["psi"] == pytest.approx(0.0, abs=1e-10)


def test_loss_psi_is_invariant_to_the_label_sign(model) -> None:
    """Flipping psi_batch -> -psi_batch leaves loss_psi unchanged (detached align)."""
    loss_fn = SemiSupervisedFSMLoss(PROBLEM, anneal_duration=10)
    torch.manual_seed(3)
    mu_batch = torch.rand(6, 1) * 8.0 - 4.0
    n_labeled = 4
    energy_batch, psi_batch = _exact_labels(mu_batch[:n_labeled], N_SITES)

    _, m_pos = loss_fn(model, (mu_batch, energy_batch, psi_batch), 0)
    _, m_neg = loss_fn(model, (mu_batch, energy_batch, -psi_batch), 0)

    assert m_pos["psi"] == pytest.approx(m_neg["psi"])


def test_physics_weight_anneal_schedule(model, mu_batch) -> None:
    loss_fn = SemiSupervisedFSMLoss(PROBLEM, anneal_duration=10)

    _, m0 = loss_fn(model, (mu_batch,), 0)
    _, m_mid = loss_fn(model, (mu_batch,), 5)
    _, m_end = loss_fn(model, (mu_batch,), 10)
    _, m_past = loss_fn(model, (mu_batch,), 9999)

    assert m0["physics_wt"] == pytest.approx(0.01)
    assert m_mid["physics_wt"] == pytest.approx(0.01 + 0.99 * 0.5)
    assert m_end["physics_wt"] == pytest.approx(1.0)
    assert m_past["physics_wt"] == pytest.approx(1.0)


def test_exact_lowest_eigenvector_drives_loss_to_gap_scale(loss_fn) -> None:
    """Label-free: the exact lowest eigenvector leaves fsm ~ lambda_1^2, var ~ 0."""
    ham = KitaevChainHamiltonian(N_SITES, HOPPING, PAIRING)
    exact = _ExactLowestEigenvector(N_SITES)
    mu_batch = torch.tensor([[0.5], [1.5], [2.5], [3.5]], dtype=torch.float64)

    _, metrics = loss_fn(exact, (mu_batch,), 0)

    lambda1_sq = np.mean(
        [
            np.linalg.eigvalsh(ham.build(mu))[N_SITES] ** 2
            for mu in mu_batch.reshape(-1).tolist()
        ]
    )
    expected_fsm = lambda1_sq / (2 * N_SITES)

    assert metrics["var"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["fsm"] == pytest.approx(expected_fsm, rel=1e-6)
    assert metrics["lam_mean"] > 0.0


def test_gradients_flow_to_every_model_parameter(model, loss_fn) -> None:
    torch.manual_seed(5)
    mu_batch = torch.rand(6, 1) * 8.0 - 4.0
    n_labeled = 4
    energy_batch, psi_batch = _exact_labels(mu_batch[:n_labeled], N_SITES)

    total_loss, _ = loss_fn(model, (mu_batch, energy_batch, psi_batch), 0)
    total_loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"no grad for {name}"
        assert torch.any(param.grad != 0), f"zero grad for {name}"


if __name__ == "__main__":
    pytest.main()


def test_anneal_duration_must_be_positive() -> None:
    with pytest.raises(ValueError, match="anneal_duration"):
        SemiSupervisedFSMLoss(Problem(N_SITES, HOPPING, PAIRING), anneal_duration=0)
