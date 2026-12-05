"""Tests for the energy MAE per topological band and its E = 0 baseline."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import _energy_bands
import numpy as np
import pytest
from _harness import MU_GRID, PROBLEM

from kitaev import Problem


def _sweep(problem: Problem, mu: np.ndarray, energy_pred: np.ndarray) -> Any:
    """Return a sweep-like record against an independent ``eigvalsh`` reference."""
    hamiltonian = problem.hamiltonian()
    exact = np.array(
        [np.linalg.eigvalsh(hamiltonian.build(float(m)))[problem.n_sites] for m in mu]
    )
    return SimpleNamespace(
        mu=mu, energy_exact=exact, abs_error=np.abs(energy_pred - exact)
    )


@pytest.mark.parametrize("problem", [PROBLEM, Problem(8, 0.5, 0.3), Problem(8, -1.5)])
def test_band_masks_partition_the_topological_phase(problem: Problem) -> None:
    mu = MU_GRID * abs(problem.hopping)

    masks = _energy_bands.band_masks(problem, mu)

    assert list(masks) == list(_energy_bands.ENERGY_BANDS)
    assert masks["full"].all()
    deep, shoulder = masks["topo_deep"], masks["topo_shoulder"]
    assert not (deep & shoulder).any()
    np.testing.assert_array_equal(deep | shoulder, masks["topological"])
    assert deep.any() and shoulder.any()


def test_band_edges_scale_with_the_hopping() -> None:
    problem = Problem(8, hopping=-0.5)  # deep below 0.9, topological below 1.0
    mu = np.array([0.0, -0.89, 0.9, -0.95, 1.0, 1.5])

    masks = _energy_bands.band_masks(problem, mu)

    np.testing.assert_array_equal(masks["topo_deep"], [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(masks["topo_shoulder"], [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(masks["topological"], [1, 1, 1, 1, 0, 0])


def test_zero_baseline_is_the_mean_exact_energy_per_band() -> None:
    problem = Problem(6, 1.0, 0.5)
    mu = np.linspace(-3.0, 3.0, 31)
    sweep = _sweep(problem, mu, np.zeros_like(mu))
    energy = np.abs(sweep.energy_exact)
    magnitude = np.abs(mu)

    columns = _energy_bands.energy_band_columns(sweep, problem)

    assert columns["e_zero_mae_full"] == pytest.approx(energy.mean())
    expected = {
        "topological": energy[magnitude < 2.0].mean(),
        "topo_deep": energy[magnitude < 1.8].mean(),
        "topo_shoulder": energy[(magnitude >= 1.8) & (magnitude < 2.0)].mean(),
    }
    for band, value in expected.items():
        assert columns[f"e_zero_mae_{band}"] == pytest.approx(value)
    # a model predicting E = 0 scores exactly the baseline
    for band in ("topo_deep", "topo_shoulder"):
        assert columns[f"e_mae_{band}"] == columns[f"e_zero_mae_{band}"]


def test_energy_band_columns_are_in_order_and_split_the_topological_mae() -> None:
    rng = np.random.default_rng(0)
    sweep = _sweep(PROBLEM, MU_GRID, rng.uniform(0.0, 1e-2, MU_GRID.size))
    topo = np.abs(MU_GRID) < PROBLEM.transition

    columns = _energy_bands.energy_band_columns(sweep, PROBLEM)

    assert list(columns) == [
        "e_mae_topo_deep",
        "e_mae_topo_shoulder",
        "e_zero_mae_full",
        "e_zero_mae_topological",
        "e_zero_mae_topo_deep",
        "e_zero_mae_topo_shoulder",
    ]
    n_deep = int((np.abs(MU_GRID) < 1.8).sum())
    n_shoulder = int(topo.sum()) - n_deep
    pooled = (
        n_deep * columns["e_mae_topo_deep"]
        + n_shoulder * columns["e_mae_topo_shoulder"]
    ) / topo.sum()
    assert pooled == pytest.approx(sweep.abs_error[topo].mean(), rel=1e-12)


def test_study_grid_baseline_matches_the_review() -> None:
    """The deep-phase E = 0 baseline on the evaluation grid is 6.1e-5."""
    sweep = _sweep(PROBLEM, MU_GRID, np.zeros_like(MU_GRID))

    columns = _energy_bands.energy_band_columns(sweep, PROBLEM)

    assert columns["e_zero_mae_topo_deep"] == pytest.approx(6.08e-5, rel=1e-3)
    assert columns["e_zero_mae_topo_shoulder"] > 100 * columns["e_zero_mae_topo_deep"]


def test_empty_band_is_nan() -> None:
    mu = np.array([2.5, 3.0])  # trivial phase only
    sweep = _sweep(PROBLEM, mu, np.zeros_like(mu))

    columns = _energy_bands.energy_band_columns(sweep, PROBLEM)

    assert np.isnan(columns["e_mae_topo_deep"])
    assert np.isnan(columns["e_zero_mae_topological"])
    assert columns["e_zero_mae_full"] > 0.0


def test_baseline_key_maps_energy_columns_only() -> None:
    assert _energy_bands.baseline_key("e_mae_topo_deep") == "e_zero_mae_topo_deep"
    with pytest.raises(ValueError, match="not an energy MAE column"):
        _energy_bands.baseline_key("edge_mae")
