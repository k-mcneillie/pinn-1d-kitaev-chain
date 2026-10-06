"""Tests for the four-model comparison script's recipes and scoring helpers."""

from __future__ import annotations

import _harness
import four_model_comparison as fmc
import numpy as np
import pytest
import torch

from kitaev.analytical import KitaevChainHamiltonian, bdg_operator_split


class _ExactAdapter(torch.nn.Module):
    """Returns the exact lowest non-negative eigenpair at the study's N."""

    def __init__(self) -> None:
        super().__init__()
        self.register_parameter("_dummy", torch.nn.Parameter(torch.zeros(1)))
        self._hamiltonian = KitaevChainHamiltonian(
            n_sites=fmc.N, hopping=fmc.T, pairing=fmc.DELTA
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        energies, states = [], []
        for mu in x.reshape(-1).tolist():
            eigenvalues, eigenvectors = np.linalg.eigh(self._hamiltonian.build(mu))
            energies.append(eigenvalues[fmc.N])
            states.append(eigenvectors[:, fmc.N])
        energy = torch.tensor(energies, dtype=x.dtype, device=x.device)
        psi = torch.tensor(np.array(states), dtype=x.dtype, device=x.device)
        return energy, psi


class _ShiftedEnergy(torch.nn.Module):
    """``E(mu) = mu + 1``: not even in mu, so its reflection residual is known."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x.reshape(-1) + 1.0, torch.zeros(x.shape[0], 2 * fmc.N)


def _row(model: str, e_mae: float, infidelity: float, **extra: object) -> dict:
    row = {
        "model": model,
        "e_mae_full": e_mae,
        "e_mae_topological": e_mae,
        "subspace_infidelity_max": infidelity,
        "subspace_infidelity_mean": infidelity,
        "pair_density_mae_topo": 1e-3,
        "raw_density_mae_topo": 2e-3,
        "completed": True,
        "converged": True,
        "infidelity_tail_decades": 0.1,
        "var_tail_decades": 0.1,
    }
    row.update(extra)
    return row


def test_model_order_lists_every_recipe_once() -> None:
    assert sorted(fmc.MODEL_ORDER) == sorted(fmc.RECIPES)


@pytest.mark.parametrize("name", fmc.MODEL_ORDER)
def test_recipe_builds_a_model_whose_adapter_returns_e_and_psi(name: str) -> None:
    recipe = fmc.RECIPES[name]
    torch.manual_seed(0)
    adapter = recipe.build_adapt(recipe.build_model())

    energy, psi = adapter(torch.linspace(-4.0, 4.0, 5)[:, None])

    assert energy.reshape(-1).shape == (5,)
    assert psi.shape == (5, 2 * fmc.N)
    assert torch.allclose(psi.norm(dim=1), torch.ones(5), atol=1e-5)


@pytest.mark.parametrize("name", fmc.MODEL_ORDER)
def test_recipe_loss_gives_a_finite_scalar_on_its_model(name: str) -> None:
    recipe = fmc.RECIPES[name]
    torch.manual_seed(0)
    model = recipe.build_model()
    loss_fn = recipe.build_loss(_harness.SMOKE_TWO_PHASE)
    H_base, H_mu_diag, Xi = bdg_operator_split(fmc.N, hopping=fmc.T, pairing=fmc.DELTA)

    total, metrics = loss_fn(model, torch.rand(8, 1) * 4.0, H_base, H_mu_diag, Xi, 0)

    assert total.shape == ()
    assert torch.isfinite(total)
    assert set(recipe.component_keys) <= set(metrics)


def test_tail_decades_is_zero_for_short_flat_or_non_positive_series() -> None:
    assert fmc._tail_decades([1.0] * 7) == 0.0
    assert fmc._tail_decades([1.0] * 100) == pytest.approx(0.0)
    assert fmc._tail_decades([0.0] * 100) == 0.0


def test_tail_decades_measures_descent_over_the_final_quarter() -> None:
    # Four decades over 100 points: the tail's two averaging windows are
    # centred 19 points apart, i.e. 0.76 decades.
    falling = [10.0 ** (-k / 25) for k in range(100)]

    assert fmc._tail_decades(falling) == pytest.approx(0.76, abs=0.02)
    assert fmc._tail_decades(falling[::-1]) == pytest.approx(-0.76, abs=0.02)


def test_reflection_residual_is_zero_for_an_even_energy() -> None:
    assert fmc._reflection_residual(_ExactAdapter(), "cpu") < 1e-6


def test_reflection_residual_is_the_largest_parity_violation_on_0_to_4t() -> None:
    # ||mu + 1| - |1 - mu|| on [0, 4] peaks at mu = 4: |5 - 3| = 2.
    assert fmc._reflection_residual(_ShiftedEnergy(), "cpu") == pytest.approx(2.0)


def test_topo_density_maes_vanish_for_the_exact_eigenvector() -> None:
    pair_mae, raw_mae = _harness.topo_density_maes(_ExactAdapter(), device="cpu")

    assert pair_mae < 1e-6
    assert raw_mae < 1e-6


def test_state_dict_sha256_tracks_the_weights() -> None:
    torch.manual_seed(0)
    model = fmc.RECIPES["chiral"].build_model()
    digest = fmc._state_dict_sha256(model)

    assert fmc._state_dict_sha256(model) == digest
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    assert fmc._state_dict_sha256(model) != digest


def test_summarise_reports_seed_spread_and_pass_rate() -> None:
    rows = [
        _row("chiral", 1e-6, 1e-4),
        _row("chiral", 2e-6, 1e-4),
        _row("chiral", 1e-3, 1e-4),  # fails the energy bar
        _row("structural_nambu", 1e-5, 0.5),  # fails the infidelity bar
    ]

    table = fmc.summarise(rows)

    assert "median [q25, q75] max" in table
    chiral_line = next(
        line for line in table.splitlines() if line.startswith("chiral") and "/" in line
    )
    assert chiral_line.split()[1:4] == ["3/3", "3/3", "2/3"]
    nambu_line = next(
        line
        for line in table.splitlines()
        if line.startswith("structural_nambu") and "/" in line
    )
    assert nambu_line.split()[3] == "0/1"


def test_summarise_budget_sweep_has_one_line_per_model_and_budget() -> None:
    rows = [
        _row("chiral", 1e-6, 1e-4, adam_epochs=1000),
        _row("chiral", 1e-6, 1e-4, adam_epochs=2000, converged=False),
        _row("chiral", 1e-6, 1e-4, adam_epochs=2000),
    ]

    lines = fmc.summarise_budget_sweep(rows).splitlines()

    assert len(lines) == 3
    assert lines[1].split()[:2] == ["chiral", "1000"]
    assert lines[2].split()[:2] == ["chiral", "2000"]
    assert lines[2].endswith("1/2")
