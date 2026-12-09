from __future__ import annotations

from unittest import TestCase

import numpy as np
import torch

from siren_lowest import SirenPINNChiral


class TestSirenPINNChiral(TestCase):
    """Comprehensive test suite for the SirenPINNChiral class."""

    def test_construction(self):
        """n_sites is N; the single head has width 2N."""
        model = SirenPINNChiral(n_sites=5)
        self.assertEqual(model.n_sites, 5)
        self.assertEqual(len(model.net), 3)  # 1 input layer + 2 hidden
        self.assertEqual(model.net[0].omega_0, 30.0)
        self.assertEqual(model.net[1].omega_0, 1.0)
        self.assertEqual(model.psi_head.out_features, 10)

    def test_head_weight_initialisation(self):
        """psi_head weights use the SIREN hidden-frequency scaling."""
        model = SirenPINNChiral(n_sites=4)
        bound = np.sqrt(6.0 / model.psi_head.in_features) / model.net[1].omega_0
        with torch.no_grad():
            self.assertTrue(
                torch.all(torch.abs(model.psi_head.weight) <= bound * 1.0001)
            )

    def test_forward_shapes(self):
        """forward returns (u, v), each (batch, n_sites)."""
        model = SirenPINNChiral(n_sites=6)
        x = torch.randn(4, 1)
        u, v = model(x)
        self.assertEqual(u.shape, (4, 6))
        self.assertEqual(v.shape, (4, 6))

    def test_outputs_unit_norm(self):
        """u and v are L2-normalised along dim=1."""
        model = SirenPINNChiral(n_sites=6)
        x = torch.randn(5, 1) * 4.0
        u, v = model(x)
        ones = torch.ones(5)
        self.assertTrue(torch.allclose(u.norm(p=2, dim=1), ones, atol=1e-5))
        self.assertTrue(torch.allclose(v.norm(p=2, dim=1), ones, atol=1e-5))

    def test_chemical_potential_reflection_equivariance(self):
        """model(-mu) == (-D u, D v) evaluated at |mu|, away from mu = 0."""
        model = SirenPINNChiral(n_sites=8)
        mu = torch.tensor([[0.2], [1.1], [2.0], [3.7]])

        u_pos, v_pos = model(mu)
        u_neg, v_neg = model(-mu)

        self.assertTrue(torch.allclose(u_neg, -model.D * u_pos, atol=1e-6))
        self.assertTrue(torch.allclose(v_neg, model.D * v_pos, atol=1e-6))

    def test_fold_fixes_the_exact_u_at_mu_zero_for_even_n(self):
        """The model's D maps the exact u(0) to itself at N = 20."""
        from kitaev.analytical import chiral_block

        model = SirenPINNChiral(n_sites=20)
        left, _, _ = np.linalg.svd(chiral_block(0.0, 20, 1.0, 0.5))
        u_exact = left[:, -1]
        signs = model.D.double().numpy()

        self.assertEqual(signs.shape, (20,))
        self.assertLess(np.abs(-signs * u_exact - u_exact).max(), 1e-10)

    def test_spectrum_even_in_mu_via_reflection(self):
        """The reflection keeps the Rayleigh quotient u^T h v even in mu."""
        from kitaev.analytical import chiral_block_batched

        model = SirenPINNChiral(n_sites=10)
        mu = torch.tensor([[0.6], [1.8], [3.1]])

        u_pos, v_pos = model(mu)
        u_neg, v_neg = model(-mu)
        h_pos = chiral_block_batched(mu, 10, 1.0, 0.5)
        h_neg = chiral_block_batched(-mu, 10, 1.0, 0.5)

        lam_pos = torch.einsum("bi,bij,bj->b", u_pos, h_pos, v_pos)
        lam_neg = torch.einsum("bi,bij,bj->b", u_neg, h_neg, v_neg)
        self.assertTrue(torch.allclose(lam_pos, lam_neg, atol=1e-5))

    def test_differentiability(self):
        """Gradients reach the input and every parameter, without NaNs."""
        model = SirenPINNChiral(n_sites=4)
        x = torch.randn(2, 1, requires_grad=True)

        u, v = model(x)
        self.assertTrue(u.requires_grad)

        (u.sum() + v.sum()).backward()

        self.assertIsNotNone(x.grad)
        assert x.grad is not None
        self.assertFalse(torch.isnan(x.grad).any())
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertFalse(torch.isnan(parameter.grad).any())

    def test_input_scale_divides_absolute_input(self):
        """|mu| / input_scale reaches the backbone; sign drives the fold."""
        model = SirenPINNChiral(n_sites=3, input_scale=5.0)
        x = torch.tensor([[10.0], [7.5]])

        with torch.no_grad():
            features = model.net(x.abs() / 5.0)
            raw = model.psi_head(features)
            expected_u = torch.nn.functional.normalize(
                raw[:, :3], p=2, dim=1, eps=1e-12
            )

        u, _ = model(x)
        self.assertTrue(torch.allclose(u, expected_u))


if __name__ == "__main__":
    import pytest

    pytest.main()
