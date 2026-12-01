"""Tests for the system-size figures: the gauge gap against N and against budget."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib.figure import Figure

from analysis.visualisation import plot_budget_plateau, plot_gauge_gap_scaling
from analysis.visualisation.figures.scaling import _iqr

matplotlib.use("Agg")  # headless backend, must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

RATE = 2.0 * math.log(1.5 / 0.5)


@pytest.fixture(autouse=True)
def _close_figures_after_test():
    yield
    plt.close("all")


def _ladder() -> dict[str, dict[int, dict[int, float]]]:
    return {
        "nambu": {
            n: {s: math.exp(-RATE * n) * (1 + s) for s in range(3)} for n in (4, 6, 8)
        },
        "chiral": {n: dict.fromkeys(range(3), 1e-14) for n in (4, 6, 8)},
    }


def test_iqr_degenerates_for_a_single_value() -> None:
    assert _iqr([0.5]) == (0.5, 0.5)
    assert _iqr([1.0, 2.0, 3.0, 4.0, 5.0]) == (2.0, 4.0)


def test_scaling_figure_draws_medians_fits_and_the_prediction(tmp_path: Path) -> None:
    path = tmp_path / "scaling.png"
    fig = plot_gauge_gap_scaling(
        _ladder(),
        predicted_slope=RATE,
        pairing=0.5,
        noise_floor=5e-13,
        anchor_model="nambu",
        colours={"nambu": "#000000"},
        save_path=path,
    )

    assert isinstance(fig, Figure)
    assert path.stat().st_size > 0
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"
    assert ax.get_title() == "Selecting-signal decay vs system size (Delta = 0.5)"
    # Medians of both models, a fit for "nambu" only (chiral is below the
    # floor), and the prediction.
    lines = {line.get_label(): line for line in ax.get_lines()}
    assert set(lines) >= {
        "chiral (median)",
        "nambu (median)",
        f"parameter-free 2/xi = {RATE:.3f}",
    }
    assert len(ax.get_lines()) == 4
    assert lines["nambu (median)"].get_color() == "#000000"
    # The prediction is anchored at the median of the smallest N and decays at RATE.
    prediction = lines[f"parameter-free 2/xi = {RATE:.3f}"]
    x, y = prediction.get_xdata(), prediction.get_ydata()
    assert y[0] == pytest.approx(2.0 * math.exp(-RATE * 4))
    assert np.log(y[-1] / y[0]) == pytest.approx(-RATE * (x[-1] - x[0]))


def test_budget_plateau_draws_one_median_per_model() -> None:
    fig = plot_budget_plateau(
        {"chiral": {3: [1e-3, 3e-3], 5: [1e-3]}, "nambu": {3: [2e-3], 5: [2e-3]}},
        n_sites=40,
    )

    ax = fig.axes[0]
    assert ax.get_title() == "Budget-plateau control at N=40"
    assert [line.get_label() for line in ax.get_lines()] == ["chiral", "nambu"]
    assert list(ax.get_lines()[0].get_ydata()) == [2e-3, 1e-3]
