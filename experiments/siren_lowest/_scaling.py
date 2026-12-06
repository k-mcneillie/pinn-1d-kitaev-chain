"""The size ladder's decay fit and its two figures, built from the sweep's CSVs.

See README.md, Design notes: The scaling fit.
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from _harness import T, write_csv

from analysis.visualisation import PALETTE, plot_budget_plateau, plot_gauge_gap_scaling

__all__ = [
    "COLOURS",
    "NOISE_FLOOR",
    "fit_decay_constant",
    "render_budget_plateau_figure",
    "render_scaling_figure",
]

#: Below this, a measured ``gauge_gap`` is round-off, not signal (see §4 of the
#: derivation *under-determination and N scaling*, local note, not published).
NOISE_FLOOR = {"float64": 5e-13, "float32": 5e-7}
#: Line colour per model on both figures.
COLOURS = {"chiral": PALETTE["coral"], "structural_nambu": PALETTE["ink"]}


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    """Return the rows of a sweep CSV.

    Args:
        csv_path: The CSV to read.

    Returns:
        One mapping per row, keyed by column name.

    Raises:
        ValueError: If the CSV has no rows.
    """
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{csv_path} has no rows")
    return rows


def fit_decay_constant(
    per_n: dict[int, dict[int, float]], floor: float
) -> tuple[float | None, float | None, float | None]:
    """Fit ``ln(gauge_gap) = a - b*N`` per seed and summarise ``b`` over seeds.

    Only ``(N, value)`` pairs above ``floor`` are used, and only seeds with
    at least two such points contribute a slope.

    Args:
        per_n: ``per_n[n_sites][seed]``, the gauge gap of one run.
        floor: The noise floor; values at or below it are left out.

    Returns:
        ``(median, min, max)`` of ``b`` over seeds, or ``(None, None, None)``
        when no seed has two usable points.
    """
    seeds: set[int] = set()
    for per_seed in per_n.values():
        seeds.update(per_seed)

    slopes: list[float] = []
    for seed in sorted(seeds):
        points = [
            (n, per_seed[seed])
            for n, per_seed in per_n.items()
            if seed in per_seed and per_seed[seed] > floor
        ]
        if len(points) < 2:
            continue
        ns, gaps = zip(*sorted(points), strict=True)
        slope, _intercept = np.polyfit(ns, np.log(gaps), 1)
        slopes.append(float(-slope))

    if not slopes:
        return None, None, None
    return statistics.median(slopes), min(slopes), max(slopes)


def render_scaling_figure(csv_path: Path, out_dir: Path) -> Path:
    """Draw ``scaling_gauge_gap.png`` and write ``scaling_fit.csv`` from a ladder CSV.

    See README.md, Design notes: The scaling fit.

    Args:
        csv_path: A ``chiral_n_sweep.csv``; its ``delta`` and ``eval_dtype``
            set the prediction and the noise floor.
        out_dir: Directory for both outputs; created if absent.

    Returns:
        The path of the figure.

    Raises:
        ValueError: If the CSV has no rows.
    """
    rows = _read_rows(csv_path)
    delta = float(rows[0]["delta"])
    floor = NOISE_FLOOR[rows[0].get("eval_dtype", "float32")]
    predicted_slope = 2.0 * math.log((T + delta) / (T - delta))

    by_model: dict[str, dict[int, dict[int, float]]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {}).setdefault(int(r["n_sites"]), {})[
            int(r["seed"])
        ] = float(r["gauge_gap"])

    fig_path = out_dir / "scaling_gauge_gap.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plot_gauge_gap_scaling(
        by_model,
        predicted_slope=predicted_slope,
        pairing=delta,
        noise_floor=floor,
        anchor_model=(
            "structural_nambu"
            if "structural_nambu" in by_model
            else next(iter(by_model))
        ),
        colours=COLOURS,
        save_path=fig_path,
    )
    plt.close(fig)

    fit_rows: list[dict[str, Any]] = []
    for model, per_n in sorted(by_model.items()):
        b_median, b_min, b_max = fit_decay_constant(per_n, floor)
        fit_rows.append(
            {
                "model": model,
                "b_fit_median": b_median,
                "b_fit_min": b_min,
                "b_fit_max": b_max,
                "predicted_2_over_xi": predicted_slope,
                "delta": delta,
            }
        )
    write_csv(fit_rows, out_dir / "scaling_fit.csv")
    return fig_path


def render_budget_plateau_figure(csv_path: Path, out_dir: Path) -> Path:
    """Draw ``budget_plateau.png`` from a ladder budget-sweep CSV.

    Args:
        csv_path: A ``chiral_n_sweep_budget.csv``.
        out_dir: Directory for the figure; created if absent.

    Returns:
        The path of the figure.

    Raises:
        ValueError: If the CSV has no rows.
    """
    rows = _read_rows(csv_path)
    by_model: dict[str, dict[int, list[float]]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {}).setdefault(
            int(r["adam_epochs"]), []
        ).append(float(r["gauge_gap"]))

    fig_path = out_dir / "budget_plateau.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plot_budget_plateau(
        by_model, n_sites=int(rows[0]["n_sites"]), colours=COLOURS, save_path=fig_path
    )
    plt.close(fig)
    return fig_path
