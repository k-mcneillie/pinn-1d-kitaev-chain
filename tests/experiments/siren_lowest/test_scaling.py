"""Tests for the size ladder's decay fit and the figures built from its CSVs."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import _scaling
import matplotlib
import numpy as np
import pytest

from trainkit import write_csv

matplotlib.use("Agg")

HOPPING, PAIRING = 1.0, 0.5
RATE = 2.0 * math.log((HOPPING + PAIRING) / (HOPPING - PAIRING))


def _ladder_rows(dtype: str = "float64") -> list[dict]:
    return [
        {
            "n_sites": n,
            "model": model,
            "seed": seed,
            "delta": PAIRING,
            "eval_dtype": dtype,
            "gauge_gap": scale * math.exp(-RATE * n) * (1 + seed),
        }
        for n in (4, 6, 8)
        for model, scale in (("structural_nambu", 1.0), ("chiral", 1e-15))
        for seed in (0, 1)
    ]


def test_fit_decay_constant_recovers_a_synthetic_exponential() -> None:
    """Per-seed log-linear fits recover a known decay constant."""
    n_values = [8, 12, 16, 20, 28, 40, 56]
    per_n = {
        n: {seed: 0.5 * float(np.exp(-RATE * n)) for seed in (0, 1, 2)}
        for n in n_values
    }

    b_median, b_min, b_max = _scaling.fit_decay_constant(per_n, floor=1e-300)

    assert b_median == pytest.approx(RATE, rel=1e-6)
    assert b_min == pytest.approx(RATE, rel=1e-6)
    assert b_max == pytest.approx(RATE, rel=1e-6)


def test_fit_decay_constant_masks_points_below_the_noise_floor() -> None:
    """Points at or below the noise floor are excluded, not treated as a plateau."""
    per_n = {
        8: {0: 1e-2},
        12: {0: 1e-4},
        16: {0: 1e-14},  # below a float64 floor -- round-off, not signal
        20: {0: 1e-14},
    }

    b_median, _, _ = _scaling.fit_decay_constant(per_n, floor=1e-12)

    # Only the (8, 12) pair is usable; the fitted slope matches that pair
    # exactly rather than being dragged toward the flat, sub-floor tail.
    expected = -(np.log(1e-4) - np.log(1e-2)) / (12 - 8)
    assert b_median == pytest.approx(expected, rel=1e-6)


def test_fit_decay_constant_needs_two_points_above_the_floor() -> None:
    assert _scaling.fit_decay_constant({8: {0: 1e-2}}, floor=0.0) == (None,) * 3


def test_render_scaling_figure_writes_the_figure_and_the_fit_table(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "chiral_n_sweep.csv"
    write_csv(_ladder_rows(), csv_path)

    fig_path = _scaling.render_scaling_figure(csv_path, tmp_path / "figures")

    assert fig_path == tmp_path / "figures" / "scaling_gauge_gap.png"
    assert fig_path.stat().st_size > 0
    with (tmp_path / "figures" / "scaling_fit.csv").open() as fh:
        fits = {row["model"]: row for row in csv.DictReader(fh)}
    assert list(fits) == ["chiral", "structural_nambu"]
    assert float(fits["structural_nambu"]["b_fit_median"]) == pytest.approx(RATE)
    assert float(fits["structural_nambu"]["predicted_2_over_xi"]) == pytest.approx(RATE)
    # Every chiral rung is below the float64 noise floor: nothing to fit.
    assert fits["chiral"]["b_fit_median"] == ""


def test_render_budget_plateau_figure_writes_the_figure(tmp_path: Path) -> None:
    rows = [
        {"n_sites": 8, "model": m, "adam_epochs": b, "gauge_gap": 1e-3 * (1 + s)}
        for m in ("chiral", "structural_nambu")
        for b in (3, 5)
        for s in (0, 1)
    ]
    csv_path = tmp_path / "chiral_n_sweep_budget.csv"
    write_csv(rows, csv_path)

    fig_path = _scaling.render_budget_plateau_figure(csv_path, tmp_path / "out")

    assert fig_path == tmp_path / "out" / "budget_plateau.png"
    assert fig_path.stat().st_size > 0


@pytest.mark.parametrize(
    "render",
    [_scaling.render_scaling_figure, _scaling.render_budget_plateau_figure],
)
def test_an_empty_csv_is_an_error(tmp_path: Path, render: object) -> None:
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("n_sites,model,seed,gauge_gap\n")

    with pytest.raises(ValueError, match="has no rows"):
        render(csv_path, tmp_path)  # type: ignore[operator]
