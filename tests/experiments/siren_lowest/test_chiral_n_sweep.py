"""Tests for the N-scaling sweep script's dtype threading and fit helper.

``experiments/siren_lowest/chiral_n_sweep.py`` is a standalone script, not part of the
installed ``kitaev`` package, so it is loaded here directly from its file
path rather than added to ``pythonpath``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "siren_lowest"
    / "chiral_n_sweep.py"
)
_spec = importlib.util.spec_from_file_location("chiral_n_sweep", _SCRIPT)
assert _spec is not None and _spec.loader is not None
chiral_n_sweep: Any = importlib.util.module_from_spec(_spec)
sys.modules["chiral_n_sweep"] = chiral_n_sweep
_spec.loader.exec_module(chiral_n_sweep)

from kitaev import Problem  # noqa: E402 (after the script import above)

N_SITES = 8
HOPPING = 1.0
PAIRING = 0.5
PROBLEM = Problem(N_SITES, HOPPING, PAIRING)


class _ExactAdapter(torch.nn.Module):
    """Returns the analytically exact near-zero eigenvector.

    Unlike a trained model this has zero approximation error by
    construction, so any ``gauge_gap`` measured by ``evaluate`` on it is
    purely the floating-point precision of whatever dtype it was run at,
    which is exactly what the dtype-threading fix is meant to change.
    """

    def __init__(self, n_sites: int, hopping: float, pairing: float) -> None:
        super().__init__()
        self.n_sites = n_sites
        self.register_parameter("_dummy", torch.nn.Parameter(torch.zeros(1)))
        self._hamiltonian = Problem(n_sites, hopping, pairing).hamiltonian()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e_list, psi_list = [], []
        for mu in x.reshape(-1).tolist():
            w, vecs = np.linalg.eigh(self._hamiltonian.build(float(mu)))
            e_list.append(abs(float(w[self.n_sites])))
            psi_list.append(vecs[:, self.n_sites])
        e = torch.tensor(e_list, dtype=x.dtype, device=x.device)
        psi = torch.tensor(np.array(psi_list), dtype=x.dtype, device=x.device)
        return e, psi


def test_evaluate_float64_resolves_below_the_fp32_floor() -> None:
    """A float64 adapter gets a float64 grid, matching well below the fp32 floor."""
    adapter32 = _ExactAdapter(N_SITES, HOPPING, PAIRING)
    _, _, _, pair32, raw32 = chiral_n_sweep.evaluate(adapter32, PROBLEM, "cpu")
    gap32 = raw32 - pair32

    adapter64 = _ExactAdapter(N_SITES, HOPPING, PAIRING).double()
    _, _, _, pair64, raw64 = chiral_n_sweep.evaluate(adapter64, PROBLEM, "cpu")
    gap64 = raw64 - pair64

    assert gap64 == pytest.approx(0.0, abs=1e-10)
    assert abs(gap64) < abs(gap32)


def test_fit_decay_constant_recovers_a_synthetic_exponential() -> None:
    """Per-seed log-linear fits recover a known decay constant."""
    b_true = 2.0 * np.log((HOPPING + PAIRING) / (HOPPING - PAIRING))
    n_values = [8, 12, 16, 20, 28, 40, 56]
    per_n = {
        n: {seed: 0.5 * float(np.exp(-b_true * n)) for seed in (0, 1, 2)}
        for n in n_values
    }

    b_median, b_min, b_max = chiral_n_sweep.fit_decay_constant(per_n, floor=1e-300)

    assert b_median == pytest.approx(b_true, rel=1e-6)
    assert b_min == pytest.approx(b_true, rel=1e-6)
    assert b_max == pytest.approx(b_true, rel=1e-6)


def test_fit_decay_constant_masks_points_below_the_noise_floor() -> None:
    """Points at or below the noise floor are excluded, not treated as a plateau."""
    per_n = {
        8: {0: 1e-2},
        12: {0: 1e-4},
        16: {0: 1e-14},  # below a float64 floor -- round-off, not signal
        20: {0: 1e-14},
    }

    b_median, _, _ = chiral_n_sweep.fit_decay_constant(per_n, floor=1e-12)

    # Only the (8, 12) pair is usable; the fitted slope matches that pair
    # exactly rather than being dragged toward the flat, sub-floor tail.
    expected = -(np.log(1e-4) - np.log(1e-2)) / (12 - 8)
    assert b_median == pytest.approx(expected, rel=1e-6)


def test_iqr_degenerates_for_a_single_value() -> None:
    assert chiral_n_sweep._iqr([0.5]) == (0.5, 0.5)


def test_summarise_reports_the_seed_spread_per_model_and_n() -> None:
    keys = (
        "e_mae_topological",
        "subspace_infidelity_max",
        "pair_density_mae_topo",
        "raw_density_mae_topo",
        "gauge_gap",
    )
    rows = [
        {"model": "chiral", "n_sites": 8, **dict.fromkeys(keys, value)}
        for value in (1e-3, 2e-3, 4e-3)
    ]

    lines = chiral_n_sweep.summarise(rows).splitlines()

    assert "median [q25, q75] max" in lines[1]
    assert lines[2].split()[:2] == ["chiral", "8"]
    assert "2.00e-03 [1.50e-03, 3.00e-03] 4.00e-03" in lines[2]


def test_runs_are_scored_at_the_final_epoch_not_the_best_validation_one() -> None:
    # The study's fixed-budget protocol. TrainerConfig defaults to
    # restore_best=True, which this script once inherited silently.
    assert chiral_n_sweep.TRAINER_CONFIG.restore_best is False
    assert chiral_n_sweep.TRAINER_CONFIG.patience is None
