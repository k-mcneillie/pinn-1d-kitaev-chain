"""Tests for the Rayleigh-quotient refinement of singular pairs."""

from __future__ import annotations

import pytest
import torch

from kitaev.analytical import chiral_block_batched
from kitaev.operators import (
    augmented_block,
    exact_singular_pair,
    folded_energy,
    make_params,
    refine_operator_output,
    rqi_refine,
)


def _exact(mu: float, pairing: float, n_sites: int):
    params = make_params(torch.tensor([mu], dtype=torch.float64), pairing, n_sites)
    sigma, uv = exact_singular_pair(params)
    h_batch = chiral_block_batched(params[:, :1], n_sites, 1.0, params[:, 1:2])
    return params, sigma, uv[:, :n_sites], uv[:, n_sites:], h_batch


def _sign_free_error(x: torch.Tensor, target: torch.Tensor) -> float:
    return min((x - target).norm().item(), (x + target).norm().item())


def test_augmented_block_has_eigenvalues_plus_minus_sigma():
    """[[0, h], [h^T, 0]] is symmetric with spectrum +-sigma_k."""
    _, _, _, _, h_batch = _exact(1.3, 0.4, 7)
    augmented = augmented_block(h_batch)[0]
    assert torch.equal(augmented, augmented.T)
    sigma = torch.linalg.svdvals(h_batch[0])
    expected = torch.sort(torch.cat([sigma, -sigma])).values
    assert torch.allclose(torch.linalg.eigvalsh(augmented), expected, atol=1e-12)


@pytest.mark.parametrize("mu", [0.5, 1.9, 2.5, 3.5])
def test_exact_pair_is_a_fixed_point(mu):
    """Refining the exact pair returns it, up to the chiral signs."""
    _, _, u, v, h_batch = _exact(mu, 0.5, 16)
    u_ref, v_ref = rqi_refine(u, v, h_batch, steps=2)
    assert _sign_free_error(u_ref[0], u[0]) < 1e-10
    assert _sign_free_error(v_ref[0], v[0]) < 1e-10


@pytest.mark.parametrize("mu", [0.5, 2.5, 3.5])
def test_two_steps_recover_the_pair_from_a_perturbed_guess(mu):
    """Cubic convergence: a 1e-2 perturbation is gone after two steps."""
    torch.manual_seed(0)
    _, _, u, v, h_batch = _exact(mu, 0.5, 16)
    u_guess = u + 1e-2 * torch.randn_like(u)
    v_guess = v + 1e-2 * torch.randn_like(v)
    u_ref, v_ref = rqi_refine(u_guess, v_guess, h_batch, steps=2)
    assert u_ref.norm().item() == pytest.approx(1.0)
    assert _sign_free_error(u_ref[0], u[0]) < 1e-9
    assert _sign_free_error(v_ref[0], v[0]) < 1e-9


def test_singular_shift_keeps_the_last_iterate():
    """An exactly singular shifted system leaves the row unchanged."""
    h_batch = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64))[None]
    e1 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    u_ref, v_ref = rqi_refine(e1, e1, h_batch, steps=1)
    assert torch.equal(u_ref, e1) and torch.equal(v_ref, e1)


def test_folded_energy_is_minimal_at_the_smallest_pair():
    """||h v||^2 + ||h^T u||^2 is 2 sigma_1^2 at the pair and larger elsewhere."""
    torch.manual_seed(0)
    _, sigma, u, v, h_batch = _exact(2.7, 0.5, 10)
    at_pair = folded_energy(u, v, h_batch)
    assert at_pair.item() == pytest.approx(2.0 * sigma.item() ** 2, rel=1e-10)
    for _ in range(5):
        x = torch.nn.functional.normalize(torch.randn(1, 10, dtype=torch.float64))
        y = torch.nn.functional.normalize(torch.randn(1, 10, dtype=torch.float64))
        assert folded_energy(x, y, h_batch).item() > at_pair.item()


def test_refine_operator_output_runs_in_float64_on_the_cpu():
    """Float32 predictions come back refined in float64 with their energy."""
    params, sigma, u, v, _ = _exact(3.0, 0.5, 12)
    u_ref, v_ref, energy = refine_operator_output(
        params.float(), u.float(), v.float(), steps=2
    )
    assert u_ref.dtype == v_ref.dtype == energy.dtype == torch.float64
    assert energy.item() == pytest.approx(2.0 * sigma.item() ** 2, rel=1e-8)
