# tests/explorations/test_dual_head.py
from __future__ import annotations

import math
from unittest import TestCase

import numpy as np
import pytest
import torch

from kitaev.analytical import bdg_operator_split
from kitaev.explorations import SemiSupervisedLoss, SirenPINNDualHead

N_SITES = 2
HIDDEN_FEATURES = 4
SEMI_SUPERVISED_METRIC_KEYS = {"e", "psi", "res", "ph", "physics_wt"}


class TestSirenPINNDualHead(TestCase):
    """Comprehensive test suite for the SirenPINNDualHead class."""

    def test_construction(self):
        """Test instance initialization and basic properties."""
        model = SirenPINNDualHead(n_sites=2)
        self.assertEqual(model.n_sites, 2)
        self.assertEqual(len(model.net), 3)  # 1 input layer + 2 hidden
        self.assertEqual(model.net[0].omega_0, 30.0)
        self.assertEqual(model.net[1].omega_0, 2.0)
        self.assertEqual(model.net[2].omega_0, 2.0)
        self.assertEqual(model.energy_head.out_features, 1)
        self.assertEqual(model.psi_head.out_features, 2)

    def test_head_weight_initialisation(self):
        """Test head weight initializations."""
        model = SirenPINNDualHead(n_sites=2)
        hidden_features = model.hidden_features
        bound = np.sqrt(6.0 / hidden_features) / model.hidden_omega_0
        with torch.no_grad():
            self.assertTrue(
                torch.all(torch.abs(model.energy_head.weight) <= bound * 1.0001)
            )
            self.assertTrue(
                torch.all(torch.abs(model.psi_head.weight) <= bound * 1.0001)
            )

    def test_forward_shapes_and_norm(self):
        """Test forward pass shapes and output normalisation."""
        model = SirenPINNDualHead(n_sites=2)
        x = torch.randn(3, 1)
        energy_pred, psi_pred = model(x)
        self.assertEqual(energy_pred.shape, (3, 1))
        self.assertEqual(psi_pred.shape, (3, 2))
        norms = torch.norm(psi_pred, p=2, dim=1)
        self.assertTrue(
            torch.allclose(norms, torch.ones_like(norms), rtol=1e-3, atol=1e-3)
        )

    def test_custom_hidden_omega_0_is_used_by_hidden_layers_and_heads(self):
        """hidden_omega_0 must be a real, swept-able constructor argument."""
        model = SirenPINNDualHead(n_sites=2, hidden_omega_0=5.0)
        self.assertEqual(model.net[0].omega_0, 30.0)  # first layer unaffected
        self.assertEqual(model.net[1].omega_0, 5.0)
        self.assertEqual(model.net[2].omega_0, 5.0)

        bound = np.sqrt(6.0 / model.hidden_features) / 5.0
        with torch.no_grad():
            self.assertTrue(
                torch.all(torch.abs(model.energy_head.weight) <= bound * 1.0001)
            )

    def test_input_scale_divides_input_before_backbone(self):
        """The raw input must be divided by input_scale before the SIREN net."""
        model = SirenPINNDualHead(n_sites=2, input_scale=5.0)
        x = torch.tensor([[10.0], [-7.5]])

        with torch.no_grad():
            expected_features = model.net(x / 5.0)
            expected_energy = torch.nn.functional.softplus(
                model.energy_head(expected_features),
                beta=model.energy_softplus_beta,
            )

        energy_pred, _ = model(x)
        self.assertTrue(torch.allclose(energy_pred, expected_energy))

    def test_energy_head_output_is_always_non_negative(self):
        """E_pred must stay non-negative even from a strongly negative raw output."""
        model = SirenPINNDualHead(n_sites=2)
        with torch.no_grad():
            model.energy_head.weight.fill_(-100.0)
            model.energy_head.bias.fill_(-100.0)

        x = torch.randn(20, 1) * 5.0
        energy_pred, _ = model(x)

        self.assertTrue(torch.all(energy_pred >= 0.0))


# ---------------------------------------------------------------------------
# SemiSupervisedLoss
# ---------------------------------------------------------------------------


@pytest.fixture
def kitaev_operators_cpu() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return bdg_operator_split(N_SITES, hopping=1.0, pairing=0.5)


@pytest.fixture
def mu_batch() -> torch.Tensor:
    return torch.rand(6, 1) * 6.0 - 3.0


@pytest.fixture
def dual_head_model() -> SirenPINNDualHead:
    return SirenPINNDualHead(
        n_sites=2 * N_SITES, hidden_features=HIDDEN_FEATURES, hidden_layers=1
    )


@pytest.fixture
def labeled_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mu = torch.rand(3, 1) * 6.0 - 3.0
    energy = torch.rand(3, 1)
    psi = torch.nn.functional.normalize(torch.rand(3, 2 * N_SITES), dim=1)
    return mu, energy, psi


def test_physics_weight_before_anneal_duration(
    kitaev_operators_cpu, dual_head_model, mu_batch
) -> None:
    H_base, H_mu_diag, Xi = kitaev_operators_cpu
    loss_fn = SemiSupervisedLoss(anneal_duration=10)

    _, metrics = loss_fn(dual_head_model, mu_batch, H_base, H_mu_diag, Xi, epoch=0)

    assert metrics["physics_wt"] == pytest.approx(0.01)


def test_physics_weight_midway_through_anneal(
    kitaev_operators_cpu, dual_head_model, mu_batch
) -> None:
    H_base, H_mu_diag, Xi = kitaev_operators_cpu
    loss_fn = SemiSupervisedLoss(anneal_duration=10)

    _, metrics = loss_fn(dual_head_model, mu_batch, H_base, H_mu_diag, Xi, epoch=5)

    assert metrics["physics_wt"] == pytest.approx(0.01 + 0.99 * 0.5)


@pytest.mark.parametrize("epoch", [10, 50])
def test_physics_weight_at_and_after_anneal_duration(
    kitaev_operators_cpu, dual_head_model, mu_batch, epoch: int
) -> None:
    H_base, H_mu_diag, Xi = kitaev_operators_cpu
    loss_fn = SemiSupervisedLoss(anneal_duration=10)

    _, metrics = loss_fn(dual_head_model, mu_batch, H_base, H_mu_diag, Xi, epoch=epoch)

    assert metrics["physics_wt"] == pytest.approx(1.0)


def test_physics_weight_scales_res_and_ph_in_total_loss(
    kitaev_operators_cpu, dual_head_model, mu_batch
) -> None:
    H_base, H_mu_diag, Xi = kitaev_operators_cpu
    loss_fn = SemiSupervisedLoss(anneal_duration=10)

    total_loss, metrics = loss_fn(
        dual_head_model, mu_batch, H_base, H_mu_diag, Xi, epoch=0
    )

    # No labels given, so total_loss should be exactly physics_wt * (res + ph).
    expected = metrics["physics_wt"] * (metrics["res"] + metrics["ph"])
    assert total_loss.item() == pytest.approx(expected, rel=1e-5)


def test_returns_finite_total_loss_and_all_metric_keys_when_labelled(
    kitaev_operators_cpu, dual_head_model, mu_batch, labeled_batch
) -> None:
    H_base, H_mu_diag, Xi = kitaev_operators_cpu
    mu_labeled, energy, psi = labeled_batch
    loss_fn = SemiSupervisedLoss()

    total_loss, metrics = loss_fn(
        dual_head_model,
        torch.cat([mu_labeled, mu_batch], dim=0),
        H_base,
        H_mu_diag,
        Xi,
        epoch=0,
        energy_batch=energy,
        psi_batch=psi,
    )

    assert isinstance(total_loss, torch.Tensor)
    assert total_loss.shape == ()
    assert torch.isfinite(total_loss)
    assert set(metrics) == SEMI_SUPERVISED_METRIC_KEYS
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["e"] > 0.0
    assert metrics["psi"] > 0.0


def test_loss_psi_is_invariant_to_psi_batch_sign(
    kitaev_operators_cpu, dual_head_model, mu_batch, labeled_batch
) -> None:
    # An eigenvector's overall sign is arbitrary. loss_psi must therefore
    # report the same value whichever sign convention psi_batch happens to
    # use, since a psi_pred that is the correct eigenstate up to sign is not
    # actually wrong.
    H_base, H_mu_diag, Xi = kitaev_operators_cpu
    mu_labeled, energy, psi = labeled_batch
    mu_full = torch.cat([mu_labeled, mu_batch], dim=0)
    loss_fn = SemiSupervisedLoss()

    _, metrics_pos = loss_fn(
        dual_head_model,
        mu_full,
        H_base,
        H_mu_diag,
        Xi,
        epoch=0,
        energy_batch=energy,
        psi_batch=psi,
    )
    _, metrics_neg = loss_fn(
        dual_head_model,
        mu_full,
        H_base,
        H_mu_diag,
        Xi,
        epoch=0,
        energy_batch=energy,
        psi_batch=-psi,
    )

    assert metrics_pos["psi"] == pytest.approx(metrics_neg["psi"])


def test_data_terms_are_zero_without_labels(
    kitaev_operators_cpu, dual_head_model, mu_batch
) -> None:
    H_base, H_mu_diag, Xi = kitaev_operators_cpu
    loss_fn = SemiSupervisedLoss()

    total_loss, metrics = loss_fn(
        dual_head_model, mu_batch, H_base, H_mu_diag, Xi, epoch=0
    )

    assert torch.isfinite(total_loss)
    assert metrics["e"] == 0.0
    assert metrics["psi"] == 0.0
    assert metrics["res"] > 0.0


def test_semi_supervised_gradients_flow_to_model_parameters(
    kitaev_operators_cpu, dual_head_model, mu_batch, labeled_batch
) -> None:
    H_base, H_mu_diag, Xi = kitaev_operators_cpu
    mu_labeled, energy, psi = labeled_batch
    loss_fn = SemiSupervisedLoss()

    total_loss, _ = loss_fn(
        dual_head_model,
        torch.cat([mu_labeled, mu_batch], dim=0),
        H_base,
        H_mu_diag,
        Xi,
        epoch=0,
        energy_batch=energy,
        psi_batch=psi,
    )
    total_loss.backward()

    grads = [p.grad for p in dual_head_model.parameters() if p.grad is not None]
    assert grads
    assert any(torch.any(grad != 0) for grad in grads)


if __name__ == "__main__":
    pytest.main()
