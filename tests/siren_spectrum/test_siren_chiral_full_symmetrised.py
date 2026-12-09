from __future__ import annotations

import pytest
import torch

from kitaev import Problem
from kitaev.analytical import chiral_block_det_sign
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
@pytest.mark.parametrize("n_sites", [6, 8])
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


def test_the_output_is_continuous_through_zero() -> None:
    model = _build(6)
    eps = torch.tensor([[1e-12], [-1e-12]], dtype=torch.float64)
    with torch.no_grad():
        h = _h_pred(model, eps)
    # The gap is the slope times 2e-12; a hard fold would jump by O(1).
    assert (h[0] - h[1]).abs().max().item() < 1e-8


@pytest.mark.parametrize("sigma_source", (SigmaSource.HEAD, SigmaSource.RAYLEIGH))
def test_the_frames_are_orthogonal_with_the_analytic_determinant(
    sigma_source: SigmaSource,
) -> None:
    model = _build(6, sigma_source)
    mu = torch.tensor([[-2.8], [-0.7], [0.3], [1.5], [3.1]], dtype=torch.float64)
    with torch.no_grad():
        u, _sigma, v = model(mu)
    eye = torch.eye(6, dtype=torch.float64).expand(5, 6, 6)
    torch.testing.assert_close(u.transpose(1, 2) @ u, eye)
    torch.testing.assert_close(v.transpose(1, 2) @ v, eye)
    torch.testing.assert_close(u.det() * v.det(), chiral_block_det_sign(mu, 6))


def test_odd_site_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="even"):
        SirenPINNChiralFullSymmetrised(Problem(n_sites=5))


def test_the_adapter_wraps_the_symmetrised_model() -> None:
    problem = Problem(n_sites=6)
    model = SirenPINNChiralFullSymmetrised(problem, hidden_features=8)
    assert isinstance(model, SirenPINNChiralFull)
    adapter = ChiralFullToBdGAdapter(model, problem)
    energy, psi = adapter(torch.linspace(-3.0, 3.0, 4)[:, None])
    assert energy.shape == (4, 1) and psi.shape == (4, 12)
