"""Tests for the cross-model figures of a multi-seed comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
import torch

from analysis.visualisation import comparison_report, save_comparison_figures
from kitaev import Problem
from siren_lowest import RayleighEnergyAdapter, SirenPINN

matplotlib.use("Agg")  # headless backend, must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

PROBLEM = Problem(n_sites=6)
MU = np.linspace(-4.0, 4.0, 21)


def _seeds(*seeds: int) -> dict[int, RayleighEnergyAdapter]:
    models = {}
    for seed in seeds:
        torch.manual_seed(seed)
        nambu = SirenPINN(
            n_sites=2 * PROBLEM.n_sites, hidden_features=8, hidden_layers=1
        )
        models[seed] = RayleighEnergyAdapter(nambu, PROBLEM)
    return models


def _save(adapters: dict[str, dict], out_dir: Path, **kwargs: Any) -> dict[str, Path]:
    return save_comparison_figures(
        adapters,
        labels={name: name.capitalize() for name in adapters},
        hamiltonian=PROBLEM.hamiltonian(),
        mu_grid=MU,
        out_dir=out_dir,
        **kwargs,
    )


def test_writes_every_figure_in_plot_order(tmp_path: Path) -> None:
    open_before = plt.get_fignums()

    paths = save_comparison_figures(
        {"empty": {}, "solo": _seeds(0), "pair": _seeds(0, 1)},
        labels={"solo": "Solo model", "pair": "Pair/model"},
        hamiltonian=PROBLEM.hamiltonian(),
        mu_grid=MU,
        out_dir=tmp_path / "comparison",
        fan_model="pair",
    )

    assert list(paths) == [
        "comparison",
        "spectral_fan",
        "waterfall_solo",
        "pair_density_solo",
        "waterfall_pair",
        "pair_density_pair",
        "seed_density_maps_pair",
        "seed_density_slices_pair",
        "seed_edge_weight_envelope",
    ]
    assert all(path.stat().st_size > 0 for path in paths.values())
    assert paths["comparison"] == tmp_path / "comparison" / "energy_error.png"
    assert plt.get_fignums() == open_before  # every figure it opened is closed


def test_seed_density_files_are_named_by_model_key(tmp_path: Path) -> None:
    # Both labels lower-case to "chiral_pinn": a label-derived stem collided.
    paths = save_comparison_figures(
        {"chiral": _seeds(0, 1), "chiral_sym": _seeds(2, 3)},
        labels={"chiral": "Chiral PINN", "chiral_sym": "chiral pinn"},
        hamiltonian=PROBLEM.hamiltonian(),
        mu_grid=MU,
        out_dir=tmp_path,
    )

    seed_files = sorted(p.name for p in tmp_path.glob("seed_density_*.png"))
    assert seed_files == [
        "seed_density_maps_chiral.png",
        "seed_density_maps_chiral_sym.png",
        "seed_density_slices_chiral.png",
        "seed_density_slices_chiral_sym.png",
    ]
    assert paths["seed_density_maps_chiral_sym"].exists()


def test_the_waterfall_legend_names_the_seed_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels: list[str] = []
    real = comparison_report.plot_wavefunction_waterfall

    def spy(*args: Any, model_label: str, **kwargs: Any) -> Any:
        labels.append(model_label)
        return real(*args, model_label=model_label, **kwargs)

    monkeypatch.setattr(comparison_report, "plot_wavefunction_waterfall", spy)

    _save({"solo": _seeds(7)}, tmp_path)

    assert labels == ["Solo (seed 7)"]


def test_no_models_writes_nothing_but_the_directory(tmp_path: Path) -> None:
    out_dir = tmp_path / "comparison"

    assert _save({"empty": {}}, out_dir) == {}
    assert out_dir.is_dir()


@pytest.mark.parametrize("fan_model", [None, "missing"])
def test_the_fan_falls_back_to_the_first_model(
    tmp_path: Path, fan_model: str | None
) -> None:
    paths = _save({"solo": _seeds(0)}, tmp_path, fan_model=fan_model)

    assert "spectral_fan" in paths
    assert "seed_edge_weight_envelope" not in paths
