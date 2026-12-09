from __future__ import annotations

from unittest import TestCase

import pytest
import torch

from kitaev import Problem
from kitaev.analytical import (
    bdg_block_batched,
    chiral_block_batched,
    chiral_pair_to_bdg,
)
from siren_lowest import ChiralToBdGAdapter, SirenPINNChiral
from siren_lowest.models import ChiralToBdGAdapter as ModelAdapter


class TestChiralToBdGAdapter(TestCase):
    """The adapter exposes SirenPINNChiral as an (E, psi) model."""

    def test_forward_shapes(self):
        model = SirenPINNChiral(n_sites=7)
        adapter = ChiralToBdGAdapter(model, Problem(n_sites=model.n_sites))
        x = torch.randn(4, 1)

        energy_pred, psi_pred = adapter(x)

        self.assertEqual(energy_pred.shape, (4, 1))
        self.assertEqual(psi_pred.shape, (4, 14))

    def test_psi_is_unit_norm_and_reconstruction_consistent(self):
        model = SirenPINNChiral(n_sites=7)
        adapter = ChiralToBdGAdapter(model, Problem(n_sites=model.n_sites))
        x = torch.tensor([[0.4], [1.6], [3.2]])

        u, v = model(x)
        h_batch = chiral_block_batched(x, 7, 1.0, 0.5)
        _, expected = chiral_pair_to_bdg(u, v, h_batch)
        _, psi_pred = adapter(x)

        norms = psi_pred.norm(p=2, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones(3), atol=1e-5))

        # psi_pred is reconstructed from the branch-resolved pair.
        self.assertTrue(torch.allclose(psi_pred, expected, atol=1e-6))

    def test_energy_is_branch_resolved_rayleigh_quotient(self):
        model = SirenPINNChiral(n_sites=9)
        adapter = ChiralToBdGAdapter(model, Problem(n_sites=model.n_sites))
        x = torch.tensor([[0.7], [2.4]])

        u, v = model(x)
        h_batch = chiral_block_batched(x, 9, 1.0, 0.5)
        expected, _ = chiral_pair_to_bdg(u, v, h_batch)

        energy_pred, _ = adapter(x)
        self.assertTrue(torch.allclose(energy_pred, expected, atol=1e-6))

    def test_energy_is_non_negative_across_a_sweep(self):
        """The branch fix leaves E_pred >= 0 wherever lambda_R is resolved."""
        torch.manual_seed(0)
        model = SirenPINNChiral(n_sites=12)
        adapter = ChiralToBdGAdapter(model, Problem(n_sites=model.n_sites))
        x = torch.linspace(0.05, 4.0, 200).unsqueeze(-1)

        energy_pred, _ = adapter(x)

        self.assertGreaterEqual(energy_pred.min().item(), -1e-3)


def test_adapter_uses_the_same_public_export_and_validates_problem_size() -> None:
    assert ModelAdapter is ChiralToBdGAdapter
    with pytest.raises(ValueError, match="Problem has 6 sites, model has 4"):
        ChiralToBdGAdapter(SirenPINNChiral(4), Problem(n_sites=6))


def test_exact_singular_pair_reconstructs_a_bdg_eigenvector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = Problem(n_sites=6)
    mu = torch.tensor([[3.0]], dtype=torch.float64)
    h = chiral_block_batched(mu, problem.n_sites, problem.hopping, problem.pairing)
    u, singular_values, vt = torch.linalg.svd(h)
    assert singular_values[0, -2] > singular_values[0, -1] > 0
    pair = u[:, :, -1], -vt[:, -1, :]
    model = SirenPINNChiral(problem.n_sites)
    monkeypatch.setattr(model, "forward", lambda _mu: pair)
    energy, psi = ChiralToBdGAdapter(model, problem)(mu)
    bdg = bdg_block_batched(mu, problem.n_sites, problem.hopping, problem.pairing)
    torch.testing.assert_close(energy[:, 0], singular_values[:, -1])
    torch.testing.assert_close((bdg @ psi.unsqueeze(-1)).squeeze(-1), energy * psi)


def test_gradients_reach_the_model_from_the_adapter() -> None:
    torch.manual_seed(0)
    model = SirenPINNChiral(6).double()
    mu = torch.tensor([[-0.7], [2.4]], dtype=torch.float64, requires_grad=True)
    energy, psi = ChiralToBdGAdapter(model, Problem(n_sites=6))(mu)
    (energy.sum() + psi.sum()).backward()
    assert mu.grad is not None and torch.isfinite(mu.grad).all()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
