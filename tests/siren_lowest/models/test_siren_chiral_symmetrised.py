"""Tests for SirenPINNChiralSymmetrised, the fold-matched chiral control."""

from __future__ import annotations

import pytest
import torch

from kitaev import Problem
from kitaev.analytical import chiral_block_batched
from siren_lowest import (
    ChiralToBdGAdapter,
    SirenPINNChiral,
    SirenPINNChiralSymmetrised,
    SirenPINNNambuFolded,
)


def _model(n_sites: int = 8, seed: int = 0) -> SirenPINNChiralSymmetrised:
    torch.manual_seed(seed)
    return SirenPINNChiralSymmetrised(n_sites=n_sites)


def test_it_is_a_chiral_model_with_the_same_parts() -> None:
    model = _model(6)
    assert isinstance(model, SirenPINNChiral)
    assert len(model.net) == 3 and model.psi_head.out_features == 12
    assert model.D.tolist() == [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]


def test_forward_returns_two_n_vectors() -> None:
    u, v = _model(6)(torch.randn(4, 1))
    assert u.shape == v.shape == (4, 6)


def test_outputs_are_unit_norm_on_both_halves() -> None:
    u, v = _model(6)(torch.randn(7, 1) * 4.0)
    assert torch.allclose(u.norm(dim=1), torch.ones(7), atol=1e-6)
    assert torch.allclose(v.norm(dim=1), torch.ones(7), atol=1e-6)


@pytest.mark.parametrize(("n_sites", "u_sign"), [(6, -1.0), (7, 1.0)])
def test_the_reflection_sign_on_u_is_minus_one_to_the_n_plus_one(
    n_sites: int, u_sign: float
) -> None:
    assert _model(n_sites).u_sign == u_sign


@pytest.mark.parametrize("n_sites", [9, 10])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_reflection_holds_exactly_at_plus_and_minus_mu(
    n_sites: int, seed: int
) -> None:
    model = _model(n_sites, seed)
    torch.manual_seed(100 + seed)
    mu = (torch.rand(16, 1) * 2.0 - 1.0) * 4.0
    with torch.no_grad():
        u_pos, v_pos = model(mu)
        u_neg, v_neg = model(-mu)
    sign = (-1.0) ** (n_sites + 1)
    assert torch.allclose(u_neg, sign * model.D * u_pos, rtol=0.0, atol=1e-7)
    assert torch.allclose(v_neg, model.D * v_pos, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("n_sites", [6, 7])
def test_the_reflection_is_the_structural_one_in_the_nambu_basis(
    n_sites: int,
) -> None:
    model = _model(n_sites)
    mu = torch.tensor([[0.3], [1.7], [3.2]])
    with torch.no_grad():
        (u_pos, v_pos), (u_neg, v_neg) = model(mu), model(-mu)
    psi_pos = torch.cat([(u_pos + v_pos) / 2, (u_pos - v_pos) / 2], dim=1)
    psi_neg = torch.cat([(u_neg + v_neg) / 2, (u_neg - v_neg) / 2], dim=1)
    structural = SirenPINNNambuFolded(n_sites)
    assert torch.allclose(psi_neg, structural._reflect(psi_pos), atol=1e-7)


@pytest.mark.parametrize(
    ("n_sites", "u_zero_sites"), [(8, slice(0, None, 2)), (9, slice(1, None, 2))]
)
def test_mu_zero_is_projected_onto_the_plus_one_eigenspace(
    n_sites: int, u_zero_sites: slice
) -> None:
    model = _model(n_sites)
    with torch.no_grad():
        u, v = model(torch.zeros(1, 1))
    # Even N: u(0) on the odd sites. Odd N: u(0) on the even sites. Both: v(0)
    # on the even sites, as the exact zero-mode pair (test_mu_zero_parity.py).
    assert u[0, u_zero_sites].abs().max() < 1e-7
    assert v[0, 1::2].abs().max() < 1e-7


@pytest.mark.parametrize("n_sites", [8, 9])
def test_the_output_is_continuous_through_mu_zero(n_sites: int) -> None:
    model = _model(n_sites)
    eps = torch.tensor([[-1e-4], [0.0], [1e-4]])
    with torch.no_grad():
        u, v = model(eps)
    assert (u[0] - u[2]).abs().max() < 1e-2 and (v[0] - v[2]).abs().max() < 1e-2


@pytest.mark.parametrize("n_sites", [9, 10])
def test_the_rayleigh_quotient_has_the_parity_of_n_in_mu(n_sites: int) -> None:
    model = _model(n_sites)
    mu = torch.tensor([[0.6], [1.8], [3.1]])
    with torch.no_grad():
        (u_pos, v_pos), (u_neg, v_neg) = model(mu), model(-mu)
    h_pos = chiral_block_batched(mu, n_sites, 1.0, 0.5)
    h_neg = chiral_block_batched(-mu, n_sites, 1.0, 0.5)
    lam_pos = torch.einsum("bi,bij,bj->b", u_pos, h_pos, v_pos)
    lam_neg = torch.einsum("bi,bij,bj->b", u_neg, h_neg, v_neg)
    # lambda(-mu) = (-1)^N lambda(mu), as det h(-mu) = (-1)^N det h(mu).
    assert torch.allclose(lam_neg, (-1.0) ** n_sites * lam_pos, atol=1e-6)


def test_gradients_reach_the_input_and_every_parameter() -> None:
    model = _model(4)
    x = torch.randn(3, 1, requires_grad=True)
    u, v = model(x)
    (u.sum() + v.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


@pytest.mark.parametrize("n_sites", [6, 7])
def test_the_chiral_adapter_presents_it_as_an_eigenpair_model(n_sites: int) -> None:
    problem = Problem(n_sites=n_sites)
    adapter = ChiralToBdGAdapter(_model(n_sites), problem)
    energy, psi = adapter(torch.linspace(-3.0, 3.0, 5)[:, None])
    assert energy.shape == (5, 1) and psi.shape == (5, 2 * n_sites)
    assert torch.allclose(psi.norm(dim=1), torch.ones(5), atol=1e-6)
    assert torch.all(energy >= 0)
