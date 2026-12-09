"""Tests for analysis.xai.residual_field."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from analysis.xai.residual_field import sweep_residual_field
from kitaev import RESIDUAL_TERMS, Problem, pointwise_residual
from siren_lowest import (
    ChiralToBdGAdapter,
    RayleighEnergyAdapter,
    SirenPINN,
    SirenPINNChiral,
)

N_SITES = 6
MU_GRID = np.linspace(-3.0, 3.0, 15)


def _chiral_models(count: int) -> list[ChiralToBdGAdapter]:
    models = []
    for seed in range(count):
        torch.manual_seed(seed)
        chiral = SirenPINNChiral(n_sites=N_SITES, hidden_features=8, hidden_layers=1)
        models.append(ChiralToBdGAdapter(chiral, Problem(n_sites=N_SITES)))
    return models


def test_chiral_basis_residual_over_seeds() -> None:
    field = sweep_residual_field(
        _chiral_models(3),
        basis="chiral",
        label="chiral",
        problem=Problem(n_sites=N_SITES),
        mu_grid=MU_GRID,
    )

    assert field.residual_median.shape == (15,)
    assert field.n_seeds == 3
    assert np.all(field.residual_min >= 0.0)
    assert np.all(field.residual_min <= field.residual_median)
    assert np.all(field.residual_median <= field.residual_max)
    assert field.basis == "chiral"


def test_single_model_has_a_zero_width_band() -> None:
    field = sweep_residual_field(
        _chiral_models(1),
        basis="chiral",
        label="chiral",
        problem=Problem(n_sites=N_SITES),
        mu_grid=MU_GRID,
    )

    assert field.n_seeds == 1
    assert field.residual_min == pytest.approx(field.residual_max)
    assert field.residual_min == pytest.approx(field.residual_median)


def test_nambu_basis_takes_adapted_e_psi_models() -> None:
    models = []
    for seed in range(2):
        torch.manual_seed(seed)
        nambu = SirenPINN(n_sites=N_SITES, hidden_features=8, hidden_layers=1)
        adapted = RayleighEnergyAdapter(nambu, Problem(n_sites=N_SITES))
        models.append(adapted)

    field = sweep_residual_field(
        models,
        basis="nambu",
        label="nambu",
        problem=Problem(n_sites=N_SITES),
        mu_grid=MU_GRID,
    )

    assert field.residual_median.shape == (15,)
    assert field.n_seeds == 2


def test_chiral_basis_scales_the_nambu_residual_by_its_terms() -> None:
    (adapter,) = _chiral_models(1)
    problem = Problem(n_sites=N_SITES)
    mu = torch.tensor(MU_GRID[:, None], dtype=torch.float32)

    field = sweep_residual_field(
        [adapter], basis="chiral", label="", problem=problem, mu_grid=MU_GRID
    )
    with torch.no_grad():
        nambu = pointwise_residual(adapter, mu, problem).numpy()

    assert field.residual_median == pytest.approx(RESIDUAL_TERMS["chiral"] * nambu)


def test_rejects_empty_models() -> None:
    with pytest.raises(ValueError, match="at least one model"):
        sweep_residual_field(
            [],
            basis="nambu",
            label="",
            problem=Problem(n_sites=N_SITES),
            mu_grid=MU_GRID,
        )


def test_float64_models_are_fed_a_float64_grid() -> None:
    field = sweep_residual_field(
        [model.double() for model in _chiral_models(2)],
        basis="chiral",
        label="chiral",
        problem=Problem(n_sites=N_SITES),
        mu_grid=MU_GRID,
    )

    assert np.all(np.isfinite(field.residual_median))
