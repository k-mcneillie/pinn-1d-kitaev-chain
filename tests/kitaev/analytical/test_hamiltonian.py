from __future__ import annotations

from unittest import TestCase

import numpy as np
import torch
from numpy.linalg import eigvalsh

from kitaev.analytical import (
    KitaevChainHamiltonian,
    bdg_block_batched,
    edge_sites,
    edge_weight,
)


class TestKitaevChainHamiltonian(TestCase):  # noqa: N806
    """
    Comprehensive test suite for the KitaevChainHamiltonian class.
    """

    def test_construction(self):
        """
        Test instance initialisation and basic properties.
        """
        # Test defaults
        h = KitaevChainHamiltonian()
        self.assertEqual(h.n_sites, 20)
        self.assertEqual(h.hopping, 1.0)
        self.assertEqual(h.pairing, 0.5)
        self.assertEqual(h.dim, 40)

        # Test custom parameters
        h = KitaevChainHamiltonian(n_sites=10, hopping=0.5, pairing=0.2)
        self.assertEqual(h.n_sites, 10)
        self.assertEqual(h.hopping, 0.5)
        self.assertEqual(h.pairing, 0.2)
        self.assertEqual(h.dim, 20)

    def test_matrix_shape(self):
        """
        Test matrix dimensions and symmetry.
        """
        h = KitaevChainHamiltonian()
        H = h.build(0.5)
        self.assertEqual(H.shape, (40, 40))
        self.assertTrue(np.isrealobj(H))
        self.assertTrue(np.allclose(H, H.T))

    def test_explicit_entries(self):
        """
        Test specific matrix entries for correctness.
        """
        h = KitaevChainHamiltonian(n_sites=2)
        H = h.build(0.5)
        N = 2

        # Test diagonal entries (particle and hole sectors)
        self.assertEqual(H[0, 0], -0.5)
        self.assertEqual(H[N + 0, N + 0], 0.5)
        self.assertEqual(H[1, 1], -0.5)
        self.assertEqual(H[N + 1, N + 1], 0.5)

        # Test hopping entries
        self.assertEqual(H[0, 1], -1.0)
        self.assertEqual(H[1, 0], -1.0)
        self.assertEqual(H[N, N + 1], 1.0)
        self.assertEqual(H[N + 1, N], 1.0)

        # Test pairing entries
        self.assertEqual(H[0, N + 1], 0.5)
        self.assertEqual(H[N + 1, 0], 0.5)
        self.assertEqual(H[1, N], -0.5)
        self.assertEqual(H[N, 1], -0.5)

    def test_block_structure(self):
        """
        Test matrix block structure (H = [[A, B], [B^T, -A]]).
        """
        h = KitaevChainHamiltonian(n_sites=2)
        H = h.build(0.5)
        N = 2

        A = H[:N, :N]
        B = H[:N, N:]
        B_t = B.T

        # Test block relations
        self.assertTrue(np.allclose(H[N:, :N], B_t))
        self.assertTrue(np.allclose(H[N:, N:], -A))

    def test_particle_hole_symmetry(self):
        """
        Test particle-hole symmetry in eigenvalues.
        """
        h = KitaevChainHamiltonian()
        H = h.build(0.5)
        w = eigvalsh(H)
        w_sorted = np.sort(w)

        # Check symmetry
        self.assertTrue(np.allclose(w_sorted, -w_sorted[::-1]))

    def test_edge_cases(self):
        """
        Test edge cases for n_sites and parameters.
        """
        # Test n_sites=1
        h = KitaevChainHamiltonian(n_sites=1)
        H = h.build(0.5)
        self.assertEqual(H.shape, (2, 2))
        self.assertTrue(np.allclose(H.diagonal(), [-0.5, 0.5]))

        # Test n_sites=0
        h = KitaevChainHamiltonian(n_sites=0)
        H = h.build(0.5)
        self.assertEqual(H.shape, (0, 0))

        # Test hopping=0.0: particle-sector hopping should vanish,
        # but pairing (delta) and on-site mu terms remain untouched.
        h = KitaevChainHamiltonian(hopping=0.0)
        H = h.build(0.5)
        N = h.n_sites

        # on-site terms: particle sector is -mu, hole sector is +mu
        self.assertTrue(np.isclose(H[0, 0], -0.5))
        self.assertTrue(np.isclose(H[N, N], 0.5))

        # hopping off-diagonals should be exactly zero
        self.assertTrue(np.isclose(H[0, 1], 0.0))
        self.assertTrue(np.isclose(H[N, N + 1], 0.0))

        # pairing terms should be unaffected by hopping=0
        self.assertTrue(np.isclose(H[0, N + 1], h.pairing))

    def test_topological_phase(self):
        """
        Test topological phase transition.
        """
        h = KitaevChainHamiltonian(n_sites=20, hopping=1.0)

        # Topological phase (mu well inside |mu| < 2t, away from the
        # transition where finite-size splitting grows) — near mu=0,
        # the splitting is smallest and most robust to N.
        w = eigvalsh(h.build(0.5))
        self.assertLess(np.min(np.abs(w)), 1e-4)

        # Trivial phase (mu > 2t)
        w = eigvalsh(h.build(3.0))
        self.assertGreater(np.min(np.abs(w)), 1.0)


class TestBdgBlockBatched(TestCase):  # noqa: N806
    """Test suite for the batched Torch BdG builder ``bdg_block_batched``."""

    def test_matches_the_independent_bond_loop(self):
        """Each slice reproduces the independent bond-by-bond matrix exactly."""
        n_sites, t, d = 6, 1.0, 0.5
        mu = torch.linspace(-4.0, 4.0, 17, dtype=torch.float64)

        batched = bdg_block_batched(mu, n_sites, hopping=t, pairing=d)

        self.assertEqual(batched.shape, (17, 2 * n_sites, 2 * n_sites))
        for k, mu_k in enumerate(mu.tolist()):
            expected = _loop_build(n_sites, t, d, mu_k)
            self.assertTrue(np.array_equal(batched[k].numpy(), expected))

    def test_each_slice_is_real_symmetric(self):
        """Every batch element is a real symmetric matrix."""
        mu = torch.tensor([[-2.7], [0.0], [3.1]])
        batched = bdg_block_batched(mu, 5, hopping=1.0, pairing=0.3)
        for slab in batched:
            self.assertTrue(torch.allclose(slab, slab.T, atol=1e-6))

    def test_linear_in_mu(self):
        """Only the diagonal moves with mu; the off-diagonal blocks are fixed."""
        n_sites = 5
        mu = torch.tensor([-1.5, 0.4, 2.9])
        batched = bdg_block_batched(mu, n_sites, hopping=1.0, pairing=0.5)

        off_diag_mask = ~torch.eye(2 * n_sites, dtype=torch.bool)
        first_off = batched[0][off_diag_mask]
        for slab in batched[1:]:
            self.assertTrue(torch.allclose(slab[off_diag_mask], first_off))

        # Diagonal: -mu on the particle sector, +mu on the hole sector.
        for k, mu_k in enumerate(mu.tolist()):
            diag = torch.diagonal(batched[k])
            particle = torch.full((n_sites,), -mu_k)
            hole = torch.full((n_sites,), mu_k)
            self.assertTrue(torch.allclose(diag[:n_sites], particle))
            self.assertTrue(torch.allclose(diag[n_sites:], hole))

    def test_accepts_1d_and_2d_mu_identically(self):
        """``(B,)`` and ``(B, 1)`` inputs give the same result."""
        flat = torch.tensor([-3.0, 1.0, 2.5])
        column = flat.unsqueeze(-1)
        self.assertTrue(
            torch.allclose(
                bdg_block_batched(flat, 4),
                bdg_block_batched(column, 4),
            )
        )

    def test_dtype_follows_input(self):
        """The output dtype and device track ``mu_batch``."""
        mu = torch.tensor([0.5, -0.5], dtype=torch.float64)
        out = bdg_block_batched(mu, 3)
        self.assertEqual(out.dtype, torch.float64)
        self.assertEqual(out.device, mu.device)


class TestEdgeWeight(TestCase):
    """Tests for the end-site probability of a [particle | hole] vector."""

    def test_counts_both_sectors_at_both_ends_only(self):
        n_sites, dim = 6, 12
        psi = np.zeros((4, dim))
        psi[0, 0] = 1.0  # particle, left end
        psi[1, n_sites + n_sites - 1] = 1.0  # hole, right end
        psi[2, 3] = 1.0  # particle, bulk
        psi[3] = 1.0 / np.sqrt(dim)  # uniform: 8 of 12 entries are edge
        np.testing.assert_allclose(edge_weight(psi, 2), [1.0, 1.0, 0.0, 8 / 12])

    def test_matches_edge_sites_and_broadcasts(self):
        np.testing.assert_array_equal(edge_sites(6, 2), [0, 1, 4, 5])
        psi = np.random.default_rng(0).normal(size=(3, 5, 12))
        self.assertEqual(edge_weight(psi).shape, (3, 5))


def _loop_build(n_sites: int, hopping: float, pairing: float, mu: float) -> np.ndarray:
    """The bond-by-bond BdG matrix, written independently of the builders."""
    h = np.zeros((2 * n_sites, 2 * n_sites))
    for site in range(n_sites):
        h[site, site] = -mu
        h[n_sites + site, n_sites + site] = mu
    for site in range(n_sites - 1):
        nxt = site + 1
        h[site, nxt] = h[nxt, site] = -hopping
        h[n_sites + site, n_sites + nxt] = h[n_sites + nxt, n_sites + site] = hopping
        h[site, n_sites + nxt] = h[n_sites + nxt, site] = pairing
        h[nxt, n_sites + site] = h[n_sites + site, nxt] = -pairing
    return h


class TestBdgBuildersAgree(TestCase):  # noqa: N806
    """``build`` is the float64 row of the batched builder, bit for bit.

    Distinct t and delta (and delta not exact in binary) so a swapped or
    rescaled term cannot hide.
    """

    N_SITES = 6
    HOPPING = 1.3
    PAIRING = 0.3
    MUS = (-3.5, -2.0, -0.7, 0.0, 1.1, 2.0, 3.9)

    def test_build_matches_the_bond_loop_and_the_batch_bitwise(self):
        reference = KitaevChainHamiltonian(self.N_SITES, self.HOPPING, self.PAIRING)
        batched = bdg_block_batched(
            torch.tensor(self.MUS, dtype=torch.float64),
            self.N_SITES,
            self.HOPPING,
            self.PAIRING,
        ).numpy()
        for n_sites in (1, 2, self.N_SITES, 20):
            ham = KitaevChainHamiltonian(n_sites, self.HOPPING, self.PAIRING)
            for mu in self.MUS:
                loop = _loop_build(n_sites, self.HOPPING, self.PAIRING, mu)
                self.assertTrue(np.array_equal(ham.build(mu), loop))
        for i, mu in enumerate(self.MUS):
            self.assertTrue(np.array_equal(batched[i], reference.build(mu)))

    def test_numpy_scalar_couplings_are_accepted(self):
        want = KitaevChainHamiltonian(4, 1.25, 0.5).build(0.75)
        got = KitaevChainHamiltonian(4, np.float32(1.25), np.float32(0.5)).build(0.75)
        self.assertTrue(np.array_equal(got, want))

    def test_xi_is_an_orthogonal_particle_hole_symmetry(self):
        # Xi H Xi = -H with Xi orthogonal: why the particle-hole residual
        # equals the variance term and carries no independent gradient.
        n_sites = self.N_SITES
        xi = np.zeros((2 * n_sites, 2 * n_sites))
        xi[:n_sites, n_sites:] = xi[n_sites:, :n_sites] = np.eye(n_sites)
        np.testing.assert_allclose(xi @ xi.T, np.eye(2 * n_sites))
        reference = KitaevChainHamiltonian(n_sites, self.HOPPING, self.PAIRING)
        for mu in self.MUS:
            h = reference.build(mu)
            np.testing.assert_allclose(xi @ h @ xi, -h, atol=1e-15)
