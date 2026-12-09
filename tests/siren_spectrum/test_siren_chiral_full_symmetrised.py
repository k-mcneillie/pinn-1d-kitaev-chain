from __future__ import annotations

import pytest
import torch

from kitaev import Problem
from kitaev.analytical import chiral_block_batched
from siren_spectrum import (
    ChiralFullToBdGAdapter,
    SigmaSource,
    SirenPINNChiralFull,
    SirenPINNChiralFullSymmetrised,
)

SOURCES = tuple(SigmaSource)


def _build(
    n_sites: int, sigma_source: SigmaSource = SigmaSource.HEAD
) -> SirenPINNChiralFullSymmetrised:
    torch.manual_seed(5)
    return SirenPINNChiralFullSymmetrised(
        Problem(n_sites=n_sites),
        hidden_features=16,
        sigma_source=sigma_source,
    ).double()


def _h_pred(model: SirenPINNChiralFullSymmetrised, mu: torch.Tensor) -> torch.Tensor:
    u, sigma, v = model(mu)
    return u @ torch.diag_embed(sigma) @ v.transpose(1, 2)


@pytest.mark.parametrize("sigma_source", SOURCES)
@pytest.mark.parametrize("n_sites", [2, 3, 5, 6, 7, 8, 25])
def test_the_fold_identity_holds_exactly(
    n_sites: int, sigma_source: SigmaSource
) -> None:
    model = _build(n_sites, sigma_source)
    mu = torch.linspace(-3.5, 3.5, 15, dtype=torch.float64).unsqueeze(1)
    assert bool((mu == 0).any())
    d = model.D.double()
    with torch.no_grad():
        h_pos, h_neg = _h_pred(model, mu), _h_pred(model, -mu)
    expected = -d[:, None] * h_pos * d[None, :]
    assert (h_neg - expected).abs().max().item() < 1e-12


@pytest.mark.parametrize("sigma_source", SOURCES)
@pytest.mark.parametrize("n_sites", [5, 6])
def test_the_output_is_continuous_through_zero(
    n_sites: int, sigma_source: SigmaSource
) -> None:
    model = _build(n_sites, sigma_source)
    eps = torch.tensor([[1e-12], [0.0], [-1e-12]], dtype=torch.float64)
    with torch.no_grad():
        h = _h_pred(model, eps)
    torch.testing.assert_close(h, h[1:2].expand_as(h), rtol=0, atol=1e-8)


@pytest.mark.parametrize("sigma_source", SOURCES)
@pytest.mark.parametrize("n_sites", [5, 6])
def test_the_frames_are_orthogonal_with_the_analytic_determinant(
    n_sites: int, sigma_source: SigmaSource
) -> None:
    model = _build(n_sites, sigma_source)
    mu = torch.tensor([[-2.8], [-0.7], [0.3], [1.5], [3.1]], dtype=torch.float64)
    with torch.no_grad():
        u, sigma, v = model(mu)
    eye = torch.eye(n_sites, dtype=torch.float64).expand_as(u)
    torch.testing.assert_close(u.transpose(1, 2) @ u, eye)
    torch.testing.assert_close(v.transpose(1, 2) @ v, eye)
    frame_sign = u.det() * v.det()
    if sigma_source is SigmaSource.SIGNED_RAYLEIGH:
        torch.testing.assert_close(frame_sign, torch.ones_like(frame_sign))
        return
    assert bool((sigma >= 0).all())
    exact = chiral_block_batched(mu, n_sites, 1.0, 0.5)
    torch.testing.assert_close(frame_sign, torch.linalg.slogdet(exact).sign)


@pytest.mark.parametrize("sigma_source", SOURCES)
def test_the_fold_at_exact_determinant_zeros(sigma_source: SigmaSource) -> None:
    torch.manual_seed(5)
    problem = Problem(n_sites=3, hopping=1.5, pairing=0.5)
    model = SirenPINNChiralFullSymmetrised(problem, sigma_source=sigma_source).double()
    # det h = -mu * (mu**2 - 4) at these couplings.
    mu = torch.tensor([[-2.0], [0.0], [2.0]], dtype=torch.float64)
    d = model.D
    with torch.no_grad():
        u, sigma, v = model(mu)
    h = u @ torch.diag_embed(sigma) @ v.mT
    torch.testing.assert_close(h.flip(0), -d[:, None] * h * d[None, :])
    if sigma_source is not SigmaSource.SIGNED_RAYLEIGH:
        torch.testing.assert_close(sigma[:, -1], torch.zeros_like(sigma[:, -1]))
        frame_sign = u.det() * v.det()
        torch.testing.assert_close(frame_sign, torch.ones_like(frame_sign))


def test_the_adapter_wraps_the_symmetrised_model() -> None:
    problem = Problem(n_sites=5)
    model = SirenPINNChiralFullSymmetrised(problem, hidden_features=8)
    assert isinstance(model, SirenPINNChiralFull)
    adapter = ChiralFullToBdGAdapter(model, problem)
    energy, psi = adapter(torch.linspace(-3.0, 3.0, 4)[:, None])
    assert energy.shape == (4, 1) and psi.shape == (4, 10)
