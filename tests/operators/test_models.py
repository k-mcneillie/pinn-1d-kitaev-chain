"""Tests for the chiral neural operators and their (E, psi) adapter."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kitaev.analytical import chiral_block
from operators import (
    ChainBranch,
    ChiralDeepONet,
    ChiralFNO1d,
    EdgeBranch,
    IndexBasis,
    ModifiedMLP,
    OperatorToBdGAdapter,
    Padding,
    TwoScaleFNO1d,
    WavenumberBasis,
    fold_from_negative,
    fold_from_positive,
    make_params,
)

SMALL_EDGE = EdgeBranch(n_modes=5, padding=Padding(0.0, 8))


def _fno(**kwargs) -> ChiralFNO1d:
    settings = {
        "basis": IndexBasis(4),
        "padding": Padding(0.25, 8),
        "fold": fold_from_positive,
        "tie_reflection": False,
        "width": 8,
        "n_layers": 2,
    }
    return ChiralFNO1d(**{**settings, **kwargs})


def _small_two_scale(**kwargs) -> TwoScaleFNO1d:
    settings = {
        "chain": ChainBranch(n_modes=4),
        "edge": SMALL_EDGE,
        "fold": fold_from_negative,
        "tie_reflection": True,
        "width": 8,
        "n_layers": 2,
    }
    return TwoScaleFNO1d(**{**settings, **kwargs})


MODELS = (
    lambda: ChiralDeepONet(
        fold=fold_from_positive, n_basis=8, branch_hidden=16, trunk_hidden=16
    ),
    lambda: _fno(),
    lambda: _fno(grid_embedding=False),
    lambda: _fno(basis=WavenumberBasis(9), grid_embedding=False),
    lambda: _fno(tie_reflection=True),
    lambda: _small_two_scale(),
    lambda: _small_two_scale(tie_reflection=False),
    lambda: _small_two_scale(edge=None),
    lambda: _small_two_scale(chain=None),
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
@pytest.mark.parametrize("fold", [fold_from_positive, fold_from_negative])
@pytest.mark.parametrize("n_sites", [9, 10])
def test_mu_reflection_is_exact(make_model, fold, n_sites):
    """u(-mu) = -D u(mu) and v(-mu) = D v(mu) in both representations."""
    torch.manual_seed(0)
    model = make_model()
    model.fold = fold
    mu = torch.tensor([0.3, 1.4, 2.6])
    u, v = model(make_params(mu, 0.5, n_sites))
    u_neg, v_neg = model(make_params(-mu, 0.5, n_sites))
    signs = torch.tensor([(-1.0) ** n for n in range(n_sites)])
    assert torch.allclose(u_neg, -signs * u, atol=1e-6)
    assert torch.allclose(v_neg, signs * v, atol=1e-6)


def test_representations_differ_by_the_reflection():
    """The negative representation is the positive one reflected in mu."""
    torch.manual_seed(0)
    model = _fno()
    mu = torch.tensor([0.4, 2.8])
    u_pos, v_pos = model(make_params(mu, 0.5, 7))
    model.fold = fold_from_negative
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


def test_folds_leave_the_represented_rows():
    """Each fold passes through the rows of the half its network represents."""
    u, v = torch.randn(2, 5), torch.randn(2, 5)
    mu = torch.tensor([[0.0], [1.0]])
    u_out, v_out = fold_from_positive(mu, u, v)
    assert torch.equal(u_out, u) and torch.equal(v_out, v)
    u_out, v_out = fold_from_negative(-mu, u, v)
    assert torch.equal(u_out, u) and torch.equal(v_out, v)


def test_padding_rule_reproduces_each_models_default():
    """Padding per side is max(ceil(fraction * N), minimum), per model."""
    fno = Padding(0.25, 8)
    assert [fno(n) for n in (8, 64, 33)] == [8, 16, 9]
    chain = ChainBranch().padding
    assert [chain(n) for n in (8, 9, 64)] == [2, 3, 16]
    edge = EdgeBranch().padding
    assert [edge(n) for n in (8, 64, 128)] == [24, 24, 24]
    assert _fno(padding=fno).stack.padding is fno


def test_modified_mlp_shapes():
    """The gated MLP maps (..., in) to (..., out)."""
    net = ModifiedMLP(3, 10, 7, hidden_layers=2)
    assert net(torch.randn(5, 3)).shape == (5, 7)


def test_adapter_returns_non_negative_energy_and_unit_psi():
    """The adapter gives E >= -tol and a unit-norm 2N eigenvector."""
    torch.manual_seed(0)
    adapter = OperatorToBdGAdapter(ChiralDeepONet(fold=fold_from_positive, n_basis=8))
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
    free = _fno(n_layers=1)
    tied = _fno(n_layers=1, tie_reflection=True)
    assert free.stack.projection.layers[-1].out_channels == 2
    assert tied.stack.projection.layers[-1].out_channels == 1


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


def test_each_two_scale_branch_gets_its_own_padding():
    """The branch configs' paddings reach their stacks, not each other's."""
    chain = ChainBranch(n_modes=4, padding=Padding(0.5, 1))
    edge = EdgeBranch(n_modes=5, padding=Padding(0.0, 9))
    model = _small_two_scale(chain=chain, edge=edge)
    assert model.chain.padding is chain.padding
    assert model.edge.padding is edge.padding


def test_two_scale_needs_a_branch():
    """Leaving out both branches is an error."""
    with pytest.raises(ValueError, match="at least one branch"):
        _small_two_scale(chain=None, edge=None)


def test_single_branch_models_omit_the_other_branch():
    """An ablated branch is absent, not merely unused."""
    assert _small_two_scale(edge=None).edge is None
    assert _small_two_scale(chain=None).chain is None
