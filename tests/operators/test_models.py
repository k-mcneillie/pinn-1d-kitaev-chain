"""Tests for the chiral neural operators and their (E, psi) adapter."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kitaev.analytical import chiral_block
from kitaev.operators import (
    ChiralDeepONet,
    ChiralFNO1d,
    ModifiedMLP,
    OperatorToBdGAdapter,
    TwoScaleFNO1d,
    apply_mu_fold,
    make_params,
)

MODELS = (
    lambda: ChiralDeepONet(n_basis=8, branch_hidden=16, trunk_hidden=16),
    lambda: ChiralFNO1d(width=8, n_modes=4, n_layers=2),
    lambda: ChiralFNO1d(width=8, n_modes=4, n_layers=2, grid_embedding=False),
    lambda: ChiralFNO1d(
        width=8, n_modes=9, n_layers=2, grid_embedding=False, mode_basis="wavenumber"
    ),
    lambda: ChiralFNO1d(width=8, n_modes=4, n_layers=2, tie_reflection=True),
    lambda: TwoScaleFNO1d(width=8, n_layers=2, chain_n_modes=4, edge_n_modes=5),
    lambda: TwoScaleFNO1d(
        width=8, n_layers=2, chain_n_modes=4, edge_n_modes=5, tie_reflection=False
    ),
    lambda: TwoScaleFNO1d(width=8, n_layers=2, chain_n_modes=4, edge=False),
    lambda: TwoScaleFNO1d(width=8, n_layers=2, edge_n_modes=5, chain=False),
)


def _small_two_scale(**kwargs) -> TwoScaleFNO1d:
    return TwoScaleFNO1d(
        width=8, n_layers=2, chain_n_modes=4, edge_n_modes=5, edge_padding=8, **kwargs
    )


@pytest.mark.parametrize("make_model", MODELS)
@pytest.mark.parametrize("n_sites", [4, 11, 40])
def test_shapes_and_unit_norm_at_any_length(make_model, n_sites):
    """One model returns unit-norm (u, v) of length N for every N."""
    torch.manual_seed(0)
    model = make_model()
    params = make_params(torch.linspace(0.1, 3.9, 6), 0.4, n_sites)
    u, v = model(params)
    assert u.shape == v.shape == (6, n_sites)
    ones = torch.ones(6)
    assert torch.allclose(u.norm(dim=1), ones, atol=1e-5)
    assert torch.allclose(v.norm(dim=1), ones, atol=1e-5)


@pytest.mark.parametrize("make_model", MODELS)
@pytest.mark.parametrize("represent", ["positive", "negative"])
@pytest.mark.parametrize("n_sites", [9, 10])
def test_mu_reflection_is_exact(make_model, represent, n_sites):
    """u(-mu) = -D u(mu) and v(-mu) = D v(mu) in both representations."""
    torch.manual_seed(0)
    model = make_model()
    model.represent = represent
    mu = torch.tensor([0.3, 1.4, 2.6])
    u, v = model(make_params(mu, 0.5, n_sites))
    u_neg, v_neg = model(make_params(-mu, 0.5, n_sites))
    signs = torch.tensor([(-1.0) ** n for n in range(n_sites)])
    assert torch.allclose(u_neg, -signs * u, atol=1e-6)
    assert torch.allclose(v_neg, signs * v, atol=1e-6)


def test_representations_differ_by_the_reflection():
    """The negative representation is the positive one reflected in mu."""
    torch.manual_seed(0)
    model = ChiralFNO1d(width=8, n_modes=4, n_layers=2)
    mu = torch.tensor([0.4, 2.8])
    u_pos, v_pos = model(make_params(mu, 0.5, 7))
    model.represent = "negative"
    u_neg, v_neg = model(make_params(-mu, 0.5, 7))
    assert torch.allclose(u_neg, u_pos) and torch.allclose(v_neg, v_pos)


def test_reflected_target_is_smooth_where_the_direct_one_alternates():
    """Deep in mu > 2t the exact pair alternates; D times it is smooth (k = 0)."""
    n_sites = 32
    left, _, right_t = np.linalg.svd(chiral_block(3.0, n_sites, 1.0, 0.5))
    signs = np.array([(-1.0) ** n for n in range(n_sites)])
    for vec in (left[:, -1], right_t[-1]):
        direct = np.abs(np.fft.rfft(vec, n=256))
        reflected = np.abs(np.fft.rfft(signs * vec, n=256))
        assert np.argmax(direct) == 128  # k = pi
        assert np.argmax(reflected) == 0  # k = 0


def test_apply_mu_fold_leaves_non_negative_rows():
    """Rows with mu >= 0 pass through the fold unchanged."""
    u, v = torch.randn(2, 5), torch.randn(2, 5)
    u_out, v_out = apply_mu_fold(torch.tensor([[0.0], [1.0]]), u, v)
    assert torch.equal(u_out, u) and torch.equal(v_out, v)


def test_fno_padding_rule():
    """Padding per side is max(ceil(fraction * N), min_padding)."""
    model = ChiralFNO1d(width=4, n_modes=2, n_layers=1)
    assert model.padding(8) == 8
    assert model.padding(64) == 16
    assert model.padding(33) == 9


def test_modified_mlp_shapes():
    """The gated MLP maps (..., in) to (..., out)."""
    net = ModifiedMLP(3, 10, 7, hidden_layers=2)
    assert net(torch.randn(5, 3)).shape == (5, 7)


def test_adapter_returns_non_negative_energy_and_unit_psi():
    """The adapter gives E >= -tol and a unit-norm 2N eigenvector."""
    torch.manual_seed(0)
    adapter = OperatorToBdGAdapter(ChiralDeepONet(n_basis=8))
    energy, psi = adapter(make_params(torch.linspace(0.1, 3.9, 7), 0.6, 10))
    assert energy.shape == (7, 1)
    assert psi.shape == (7, 20)
    assert torch.all(energy >= -1e-3)
    assert torch.allclose(psi.norm(dim=1), torch.ones(7), atol=1e-5)


@pytest.mark.parametrize("n_sites", [8, 9])
def test_tied_reflection_is_exact(n_sites):
    """With tie_reflection, u = R v on the represented half, u = +-R v on both."""
    torch.manual_seed(0)
    model = _small_two_scale()
    u, v = model(make_params(torch.tensor([-2.5, -0.7, 0.7, 2.5]), 0.5, n_sites))
    assert torch.equal(u[:2], v[:2].flip(1))
    for row in range(2, 4):
        mirrored = v[row].flip(0)
        assert min((u[row] - mirrored).norm(), (u[row] + mirrored).norm()) < 1e-6


def test_tied_fno_has_one_output_channel():
    """Tying the reflection halves the projection head."""
    free = ChiralFNO1d(width=8, n_modes=4, n_layers=1)
    tied = ChiralFNO1d(width=8, n_modes=4, n_layers=1, tie_reflection=True)
    assert free.stack.projection.layers[-1].out_channels == 2
    assert tied.stack.projection.layers[-1].out_channels == 1


def test_legacy_fno_checkpoint_loads():
    """A state dict saved before FNOStack1d (no "stack." prefix) loads unchanged."""
    torch.manual_seed(0)
    model = ChiralFNO1d(width=8, n_modes=4, n_layers=2)
    legacy = {
        key.removeprefix("stack."): value for key, value in model.state_dict().items()
    }
    assert all(not key.startswith("stack.") for key in legacy)
    restored = ChiralFNO1d(width=8, n_modes=4, n_layers=2)
    restored.load_state_dict(legacy)
    params = make_params(torch.linspace(0.1, 3.9, 5), 0.5, 12)
    for a, b in zip(model(params), restored(params), strict=True):
        assert torch.equal(a, b)


def test_two_scale_output_is_the_normalised_sum_of_the_branches():
    """v is the normalised sum of the branch fields (represented half)."""
    torch.manual_seed(0)
    model = _small_two_scale()
    params = make_params(torch.tensor([-3.0, -1.0]), 0.4, 11)
    outputs = model.branch_outputs(params)
    assert set(outputs) == {"chain", "edge"}
    expected = torch.nn.functional.normalize(
        outputs["chain"][:, 0] + outputs["edge"][:, 0], dim=1
    )
    _, v = model(params)
    assert torch.allclose(v, expected, atol=1e-6)


def test_two_scale_paddings():
    """The chain branch pads a fraction of N, the site branch a fixed width."""
    model = TwoScaleFNO1d(chain_padding_fraction=0.25, edge_padding=24)
    assert [model.chain_padding(n) for n in (8, 9, 64)] == [2, 3, 16]
    assert model.edge_padding == 24


def test_two_scale_needs_a_branch():
    """Switching off both branches is an error."""
    with pytest.raises(ValueError, match="at least one branch"):
        TwoScaleFNO1d(chain=False, edge=False)


def test_single_branch_models_omit_the_other_branch():
    """An ablated branch is absent, not merely unused."""
    assert _small_two_scale(edge=False).edge is None
    assert _small_two_scale(chain=False).chain is None
