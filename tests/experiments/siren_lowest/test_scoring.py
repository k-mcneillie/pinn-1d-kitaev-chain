"""Tests for the metric columns both scripts score a run on."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import _scoring
import numpy as np
import pytest
import torch
from _harness import PRESETS, PROBLEM

from kitaev import Problem

_BAND_COLUMNS = [
    "e_mae_topo_deep",
    "e_mae_topo_shoulder",
    "e_zero_mae_full",
    "e_zero_mae_topological",
    "e_zero_mae_topo_deep",
    "e_zero_mae_topo_shoulder",
]


class _ExactAdapter(torch.nn.Module):
    """Return the exact lowest non-negative eigenpair of a chain."""

    def __init__(self, problem: Problem = PROBLEM) -> None:
        super().__init__()
        self.register_parameter("_dummy", torch.nn.Parameter(torch.zeros(1)))
        self.n_sites = problem.n_sites
        self._hamiltonian = problem.hamiltonian()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        energies, states = [], []
        for mu in x.reshape(-1).tolist():
            eigenvalues, eigenvectors = np.linalg.eigh(self._hamiltonian.build(mu))
            energies.append(abs(float(eigenvalues[self.n_sites])))
            states.append(eigenvectors[:, self.n_sites])
        energy = torch.tensor(energies, dtype=x.dtype, device=x.device)
        psi = torch.tensor(np.array(states), dtype=x.dtype, device=x.device)
        return energy, psi


def _history(n: int, **series: list[float]) -> dict[str, list[float]]:
    history = {
        "train_loss": [1.0] * n,
        "val_loss": [3.0, 1.0] + [2.0] * (n - 2),
        "probe_subspace_infidelity": [1.0] * n,
    }
    history.update(series)
    return history


def _run(history: dict[str, list[float]], adam: int, lbfgs: int) -> Any:
    torch.manual_seed(0)
    return SimpleNamespace(
        history=history,
        two_phase=SimpleNamespace(adam_epochs=adam, lbfgs_epochs=lbfgs),
        trainer=SimpleNamespace(restore_best=False),
        model=PRESETS["chiral"].build_model(),
        preset=PRESETS["chiral"],
    )


def test_topo_density_maes_vanish_for_the_exact_eigenvector() -> None:
    pair_mae, raw_mae = _scoring.topo_density_maes(_ExactAdapter(), device="cpu")

    assert pair_mae < 1e-6
    assert raw_mae < 1e-6


def test_ladder_float64_resolves_below_the_fp32_floor() -> None:
    """A float64 adapter gets a float64 grid, matching well below the fp32 floor."""
    problem = Problem(8, 1.0, 0.5)
    cols32 = _scoring.ladder_columns(_ExactAdapter(problem), problem, "cpu")
    cols64 = _scoring.ladder_columns(_ExactAdapter(problem).double(), problem, "cpu")

    assert cols64["gauge_gap"] == pytest.approx(0.0, abs=1e-10)
    assert abs(cols64["gauge_gap"]) < abs(cols32["gauge_gap"])
    assert cols64["e_mae_topological"] < 1e-12
    assert cols64["subspace_infidelity_max"] < 1e-12


def test_ladder_columns_are_in_csv_order() -> None:
    problem = Problem(6, 1.0, 0.5)
    columns = _scoring.ladder_columns(_ExactAdapter(problem), problem, "cpu")

    assert list(columns) == [
        "e_mae_topological",
        "subspace_infidelity_mean",
        "subspace_infidelity_max",
        "pair_density_mae_topo",
        "raw_density_mae_topo",
        "gauge_gap",
        *_BAND_COLUMNS,
    ]
    assert columns["gauge_gap"] == (
        columns["raw_density_mae_topo"] - columns["pair_density_mae_topo"]
    )


def test_ladder_columns_keep_their_values_beside_the_band_columns() -> None:
    """A seeded model's pre-existing columns are pinned; the bands are appended."""
    torch.manual_seed(0)
    adapter = PRESETS["chiral"].adapt(PRESETS["chiral"].build_model())

    columns = _scoring.ladder_columns(adapter, PROBLEM, "cpu")

    pinned = {
        "e_mae_topological": 0.3065266396954199,
        "subspace_infidelity_mean": 0.837718963622613,
        "subspace_infidelity_max": 0.9806736334243511,
        "pair_density_mae_topo": 0.06963803861193156,
        "raw_density_mae_topo": 0.07502699053726139,
        "gauge_gap": 0.00538895192532983,
    }
    for key, value in pinned.items():
        assert columns[key] == pytest.approx(value, rel=1e-4), key
    assert columns["e_zero_mae_topo_deep"] == pytest.approx(6.08e-5, rel=1e-3)
    pooled = (
        108 * columns["e_mae_topo_deep"] + 12 * columns["e_mae_topo_shoulder"]
    ) / 120
    assert pooled == pytest.approx(columns["e_mae_topological"], rel=1e-12)


def test_tail_decades_is_zero_for_short_flat_or_non_positive_series() -> None:
    assert _scoring.tail_decades([1.0] * 7) == 0.0
    assert _scoring.tail_decades([1.0] * 100) == pytest.approx(0.0)
    assert _scoring.tail_decades([0.0] * 100) == 0.0


def test_tail_decades_measures_descent_over_the_final_quarter() -> None:
    # Four decades over 100 points: the tail's two averaging windows are
    # centred 19 points apart, i.e. 0.76 decades.
    falling = [10.0 ** (-k / 25) for k in range(100)]

    assert _scoring.tail_decades(falling) == pytest.approx(0.76, abs=0.02)
    assert _scoring.tail_decades(falling[::-1]) == pytest.approx(-0.76, abs=0.02)


def test_state_dict_sha256_tracks_the_weights() -> None:
    torch.manual_seed(0)
    model = PRESETS["chiral"].build_model()
    digest = _scoring.state_dict_sha256(model)

    assert _scoring.state_dict_sha256(model) == digest
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    assert _scoring.state_dict_sha256(model) != digest


def test_provenance_of_a_flat_completed_run() -> None:
    run = _run(_history(20, train_fsm=[1e-3] * 20), adam=15, lbfgs=5)

    columns = _scoring.provenance(run, "fsm")

    assert list(columns) == [
        "restore_best",
        "completed",
        "final_epoch",
        "best_val_epoch",
        "best_val_loss",
        "state_dict_sha256",
        "var_tail_decades",
        "infidelity_tail_decades",
        "converged",
    ]
    assert columns["completed"] is True
    assert columns["final_epoch"] == 20
    assert (columns["best_val_epoch"], columns["best_val_loss"]) == (2, 1.0)
    assert columns["state_dict_sha256"] == _scoring.state_dict_sha256(run.model)
    assert columns["converged"] is True


def test_provenance_flags_a_short_or_still_falling_run() -> None:
    falling = [10.0 ** (-k / 5) for k in range(20)]
    run = _run(_history(20, probe_subspace_infidelity=falling), adam=30, lbfgs=-1)

    # No ``train_<residual>`` series: the total loss stands in for it.
    columns = _scoring.provenance(run, "missing")

    assert columns["completed"] is False
    assert columns["var_tail_decades"] == 0.0
    assert columns["infidelity_tail_decades"] > _scoring.CONVERGENCE_DECADE_TOL
    assert columns["converged"] is False


def test_comparison_columns_are_in_csv_order_and_read_the_final_probe() -> None:
    probe = {
        f"probe_{key}": [1.0, 0.5]
        for key in (
            "e_mae",
            "e_mae_topological",
            "e_mae_trivial",
            "subspace_infidelity",
            "subspace_infidelity_max",
            "edge_mae",
            "psi_norm",
        )
    }
    run = _run({**_history(2), **probe}, adam=1, lbfgs=1)
    run.device, run.wall_seconds = "cpu", 12.345

    columns = _scoring.comparison_columns(run, _ExactAdapter(), "fsm")

    assert list(columns)[:13] == [
        "e_mae_full",
        "e_mae_topological",
        "e_mae_trivial",
        "subspace_infidelity_mean",
        "subspace_infidelity_max",
        "edge_mae",
        "pair_density_mae_topo",
        "raw_density_mae_topo",
        "psi_norm",
        "reflection_residual",
        "train_loss_final",
        "epochs",
        "wall_seconds",
    ]
    provenance = list(_scoring.provenance(run, "fsm"))
    assert list(columns)[13:-6] == provenance
    assert list(columns)[-6:] == _BAND_COLUMNS
    assert columns["e_mae_full"] == 0.5
    assert columns["e_mae_topological"] == 0.5  # still the probe's, not the sweep's
    assert columns["e_mae_topo_deep"] < 1e-6  # the exact adapter, in float32
    assert columns["e_zero_mae_topo_deep"] == pytest.approx(6.08e-5, rel=1e-3)
    assert (columns["epochs"], columns["wall_seconds"]) == (2, 12.3)
    assert columns["reflection_residual"] < 1e-5
    assert columns["raw_density_mae_topo"] < 1e-6


def test_provenance_without_a_validation_series() -> None:
    history = _history(10)
    del history["val_loss"]

    columns = _scoring.provenance(_run(history, adam=10, lbfgs=0), "fsm")

    assert columns["best_val_epoch"] is None
    assert columns["best_val_loss"] is None
