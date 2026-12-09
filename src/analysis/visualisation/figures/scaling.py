"""System-size figures: a seed ensemble's gauge gap against ``N`` and against budget."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..style import SLATE, TEAL, figure_size, finish_figure, font_size, use_style


def _iqr(values: Sequence[float]) -> tuple[float, float]:
    """Return ``(Q1, Q3)`` of ``values``, or ``(v, v)`` for a single value."""
    if len(values) < 2:
        return values[0], values[0]
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q3


def _positive(values: npt.ArrayLike) -> tuple[npt.NDArray[np.float64], int]:
    """Return ``values`` with non-positive entries as NaN, and how many there were.

    Args:
        values: The values a log axis is to draw.

    Returns:
        ``(masked, count)``: the values as an array, NaN where not positive,
        and the number of entries masked.
    """
    array = np.asarray(values, dtype=float)
    keep = array > 0
    return np.where(keep, array, np.nan), int(np.count_nonzero(~keep))


def _band(
    q1: npt.ArrayLike, q3: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    """Return an IQR band's edges for a log axis, and how many points were dropped.

    Args:
        q1: The lower quartile at each x.
        q3: The upper quartile at each x.

    Returns:
        ``(lower, upper, count)``: both edges NaN where ``q3`` is not
        positive, ``q1`` and ``q3`` elsewhere, and the number of x dropped.
    """
    lower, upper = np.asarray(q1, dtype=float), np.asarray(q3, dtype=float)
    drop = ~(upper > 0)
    masked = (np.where(drop, np.nan, lower), np.where(drop, np.nan, upper))
    return masked[0], masked[1], int(np.count_nonzero(drop))


def _note_omitted(ax: Axes, count: int) -> None:
    """Add a legend entry stating ``count`` omitted non-positive points, if any."""
    if count:
        noun = "point" if count == 1 else "points"
        ax.plot([], [], " ", label=f"{count} non-positive {noun} omitted")


def plot_gauge_gap_scaling(
    gaps: Mapping[str, Mapping[int, Mapping[int, float]]],
    *,
    predicted_slope: float,
    pairing: float,
    noise_floor: float,
    anchor_model: str,
    colours: Mapping[str, str] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot each model's seed-median gauge gap against ``N`` beside a predicted decay.

    Args:
        gaps: ``gaps[model][n_sites][seed]``, the gauge gap of one run.
        predicted_slope: The predicted decay rate ``2/xi`` of the gap in ``N``.
        pairing: The pairing amplitude ``Delta``, for the title.
        noise_floor: Medians at or below this are left out of each model's fit.
        anchor_model: The model whose smallest-``N`` median anchors the prediction.
        colours: Line colour per model; a model not listed is drawn in slate.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        One log-scale panel: per model the median line, the IQR band, the
        worst-seed markers and a dashed log-linear fit, plus the prediction.
        Non-positive medians and worst seeds, and the band where its upper
        quartile is not positive, are left out, and a legend entry counts
        them; the prediction is left out if its anchor median is not positive.
        The measured summaries and fits set the visible y-range.
    """
    colours = colours or {}
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((7, 5), columns=1))
    omitted = 0
    for model, per_n in sorted(gaps.items()):
        ns = sorted(per_n)
        values = [list(per_n[n].values()) for n in ns]
        medians, n_medians = _positive([statistics.median(v) for v in values])
        worst, n_worst = _positive([max(v) for v in values])
        q1, q3 = zip(*(_iqr(v) for v in values), strict=True)
        lo, hi, n_band = _band(q1, q3)
        omitted += n_medians + n_worst + n_band

        colour = colours.get(model, SLATE)
        ax.plot(ns, medians, "o-", color=colour, label=f"{model} (median)")
        ax.fill_between(ns, lo, hi, color=colour, alpha=0.15, label=f"{model} IQR")
        ax.scatter(
            ns,
            worst,
            marker="x",
            color=colour,
            alpha=0.7,
            label=f"{model} (worst seed)",
        )

        fitted_ns = [n for n, v in zip(ns, medians, strict=True) if v > noise_floor]
        if len(fitted_ns) >= 2:
            fitted_medians = [v for v in medians if v > noise_floor]
            slope, intercept = np.polyfit(fitted_ns, np.log(fitted_medians), 1)
            fitted_vals = [math.exp(intercept + slope * n) for n in fitted_ns]
            ax.plot(fitted_ns, fitted_vals, "--", color=colour, alpha=0.8)

    ax.set_yscale("log")
    anchor_ns = sorted(gaps[anchor_model])
    anchor_n0 = anchor_ns[0]
    anchor_val = statistics.median(gaps[anchor_model][anchor_n0].values())
    if anchor_val > 0:
        # Clip the theoretical tail to the range established by the data.
        ax.set_ylim(ax.get_ylim())
        pred_ns = np.linspace(anchor_ns[0], anchor_ns[-1], 100)
        pred_vals = anchor_val * np.exp(-predicted_slope * (pred_ns - anchor_n0))
        ax.plot(
            pred_ns,
            pred_vals,
            ":",
            color=TEAL,
            linewidth=2,
            label=f"parameter-free 2/xi = {predicted_slope:.3f}",
        )

    ax.set_xlabel("N (chain length)")
    ax.set_ylabel("gauge_gap = raw - pair density MAE")
    ax.set_title(f"Selecting-signal decay vs system size (Delta = {pairing})")
    _note_omitted(ax, omitted)
    ax.legend(fontsize=font_size(7), loc="best")
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_budget_plateau(
    gaps: Mapping[str, Mapping[int, Sequence[float]]],
    *,
    n_sites: int,
    colours: Mapping[str, str] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot each model's seed-median gauge gap against the AdamW budget at one ``N``.

    Args:
        gaps: ``gaps[model][adam_epochs]``, the gauge gap of every seed.
        n_sites: The chain length the budgets were swept at, for the title.
        colours: Line colour per model; a model not listed is drawn in slate.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        One log-scale panel: per model the median line and the IQR band.
        Non-positive medians, and the band where its upper quartile is not
        positive, are left out, and a legend entry counts them.
    """
    colours = colours or {}
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((7, 5), columns=1))
    omitted = 0
    for model, per_budget in sorted(gaps.items()):
        budgets = sorted(per_budget)
        medians, n_medians = _positive(
            [statistics.median(per_budget[b]) for b in budgets]
        )
        q1, q3 = zip(*(_iqr(per_budget[b]) for b in budgets), strict=True)
        lo, hi, n_band = _band(q1, q3)
        omitted += n_medians + n_band
        colour = colours.get(model, SLATE)
        ax.plot(budgets, medians, "o-", color=colour, label=model)
        ax.fill_between(budgets, lo, hi, color=colour, alpha=0.15)

    ax.set_yscale("log")
    ax.set_xlabel("AdamW epochs")
    ax.set_ylabel("gauge_gap")
    ax.set_title(f"Budget-plateau control at N={n_sites}")
    _note_omitted(ax, omitted)
    ax.legend(fontsize=font_size(8))
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


if __name__ == "__main__":
    rate = 2.0 * math.log(1.5 / 0.5)
    ladder = {
        "decaying": {
            n: {s: math.exp(-rate * n) * (1 + s) for s in range(3)} for n in (4, 6, 8)
        },
        "flat": {n: dict.fromkeys(range(3), 0.001) for n in (4, 6, 8)},
    }
    fig = plot_gauge_gap_scaling(
        ladder,
        predicted_slope=rate,
        pairing=0.5,
        noise_floor=1e-12,
        anchor_model="decaying",
    )
    lines = fig.axes[0].get_lines()
    print(f"scaling panel: {len(lines)} lines")
    assert len(lines) == 5  # two medians, two fits, one prediction
    plateau = plot_budget_plateau({"flat": {10: [1e-3, 2e-3], 20: [-1e-3]}}, n_sites=8)
    assert plateau.axes[0].get_title() == "Budget-plateau control at N=8"
    labels = plateau.axes[0].get_legend_handles_labels()[1]
    print(f"plateau legend: {labels}")
    assert labels[-1] == "2 non-positive points omitted"  # the median and band at 20
    plt.close("all")
