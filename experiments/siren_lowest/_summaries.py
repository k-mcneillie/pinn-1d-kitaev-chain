"""The printed seed summaries of both scripts: median, IQR and worst seed per group.

See README.md, Design notes: Seed summaries.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from _energy_bands import ENERGY_BANDS, baseline_key

__all__ = [
    "BASELINE_LABEL",
    "PASS_E_MAE_MAX",
    "PASS_INFIDELITY_MAX",
    "SUMMARY_COL",
    "baseline_line",
    "energy_band_table",
    "group_by",
    "seed_agg",
    "seed_table",
    "summarise_comparison",
    "summarise_comparison_budgets",
    "summarise_ladder",
    "summarise_ladder_budgets",
]

#: Column width for one ``seed_agg`` cell in the printed summaries.
SUMMARY_COL = 40
#: A comparison seed passes when its full-domain energy MAE is below this...
PASS_E_MAE_MAX = 1e-4
#: ...and its worst-``mu`` subspace infidelity is below this.
PASS_INFIDELITY_MAX = 1e-2
#: Row label of the E = 0 baseline under an energy table.
BASELINE_LABEL = "E = 0 baseline"

_SUB = "median [q25, q75] max"


def group_by(rows: list[dict], *keys: str) -> dict[tuple[Any, ...], list[dict]]:
    """Group metric rows by the values of ``keys``, in first-seen order.

    Args:
        rows: Metric rows, one per run.
        *keys: Row keys to group on.

    Returns:
        A mapping from each tuple of key values to its rows.
    """
    groups: dict[tuple[Any, ...], list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def seed_agg(rows: list[dict], key: str) -> str:
    """Format ``median [q25, q75] max`` of ``key`` over ``rows``.

    Args:
        rows: Metric rows; a row without ``key`` (an older CSV, a budget-sweep
            row) counts as ``nan``.
        key: The metric to aggregate.

    Returns:
        The formatted cell.
    """
    a = np.asarray([r.get(key, float("nan")) for r in rows], dtype=float)
    lo, hi = (float(x) for x in np.percentile(a, [25, 75]))
    return f"{float(np.median(a)):.2e} [{lo:.2e}, {hi:.2e}] {a.max():.2e}"


def seed_table(
    rows: list[dict],
    keys: tuple[str, ...],
    *,
    column: str | None = None,
    label: str = "",
    width: int = 0,
) -> str:
    """Tabulate ``median [q25, q75] max`` over seeds of ``keys``, one line per group.

    Args:
        rows: Metric rows, one per run.
        keys: The metrics to aggregate, one table column each.
        column: A second grouping key after ``model``, whose groups are
            sorted; with ``None`` the models keep their first-seen order.
        label: Header of the ``column`` column.
        width: Width of the ``column`` column.

    Returns:
        Two header lines, then one line per group.
    """
    sep = "  " if column else " "
    by = ("model", column) if column else ("model",)
    groups = group_by(rows, *by)
    lines = [
        f"{'model':<18}{label:>{width}}{sep}"
        + "  ".join(f"{k:>{SUMMARY_COL}}" for k in keys),
        f"{'':<{18 + width}}{sep}" + "  ".join(f"{_SUB:>{SUMMARY_COL}}" for _ in keys),
    ]
    for key, grp in sorted(groups.items()) if column else groups.items():
        value = key[1] if column else ""
        cells = [seed_agg(grp, k) for k in keys]
        lines.append(
            f"{key[0]:<18}{value:>{width}}{sep}"
            + "  ".join(f"{c:>{SUMMARY_COL}}" for c in cells)
        )
    return "\n".join(lines)


def baseline_line(rows: list[dict], keys: tuple[str, ...]) -> str:
    """Format the E = 0 baseline of each energy column, aligned under a seed table.

    Args:
        rows: Metric rows carrying the ``e_zero_mae_<band>`` columns; a row
            without one, or with ``nan``, is skipped.
        keys: The energy MAE columns of the table above, ``e_mae_<band>``.

    Returns:
        One line: the label, then the median baseline over ``rows`` per key,
        ``nan`` where no row carries it.
    """
    cells = []
    for key in keys:
        values = np.asarray([r.get(baseline_key(key), np.nan) for r in rows], float)
        values = values[~np.isnan(values)]
        cells.append(f"{float(np.median(values)) if values.size else np.nan:.2e}")
    return f"{BASELINE_LABEL:<18} " + "  ".join(f"{c:>{SUMMARY_COL}}" for c in cells)


def energy_band_table(rows: list[dict]) -> str:
    """Tabulate the energy MAE per band over seeds, with its E = 0 baseline.

    See README.md, Design notes: The energy baseline.

    Args:
        rows: Comparison metric rows.

    Returns:
        The seed table of ``e_mae_<band>`` for each band of ``ENERGY_BANDS``,
        then the :func:`baseline_line`.
    """
    keys = tuple(f"e_mae_{band}" for band in ENERGY_BANDS)
    return seed_table(rows, keys) + "\n" + baseline_line(rows, keys)


def summarise_comparison(rows: list[dict]) -> str:
    """Summarise a comparison per model, with its pass and convergence counts.

    See README.md, Design notes: Seed summaries.

    Args:
        rows: The comparison's metric rows.

    Returns:
        The seed table, a blank line, the completed, converged and pass
        counts and the worst infidelity tail per model, a blank line, then
        the :func:`energy_band_table`.
    """
    keys = (
        "e_mae_full",
        "e_mae_topological",
        "subspace_infidelity_max",
        "pair_density_mae_topo",
        "raw_density_mae_topo",
    )
    lines = [seed_table(rows, keys), ""]
    lines.append(
        f"{'model':<18} {'completed':>10} {'converged':>10} {'pass':>8}   "
        "worst infidelity-tail"
    )
    for (model,), model_rows in group_by(rows, "model").items():
        n = len(model_rows)
        done = sum(bool(r["completed"]) for r in model_rows)
        conv = sum(bool(r["converged"]) for r in model_rows)
        passed = sum(
            r["e_mae_full"] < PASS_E_MAE_MAX
            and r["subspace_infidelity_max"] < PASS_INFIDELITY_MAX
            for r in model_rows
        )
        worst = max(r["infidelity_tail_decades"] for r in model_rows)
        lines.append(
            f"{model:<18} {f'{done}/{n}':>10} {f'{conv}/{n}':>10} "
            f"{f'{passed}/{n}':>8}   {worst:+.2f} decades"
        )
    lines += ["", energy_band_table(rows)]
    return "\n".join(lines)


def summarise_comparison_budgets(rows: list[dict]) -> str:
    """Summarise a comparison budget sweep per (model, AdamW budget).

    Args:
        rows: The sweep's metric rows, each with ``adam_epochs``.

    Returns:
        One header line, then one line per (model, budget) ending in its
        converged count.
    """
    keys = (
        "e_mae_topological",
        "subspace_infidelity_mean",
        "raw_density_mae_topo",
        "var_tail_decades",
    )
    cols = "  ".join(f"{k:>{SUMMARY_COL}}" for k in keys)
    lines = [f"{'model':<18} {'adam_epochs':>11} {cols}   converged"]
    for (model, budget), group in sorted(
        group_by(rows, "model", "adam_epochs").items()
    ):
        cells = "  ".join(f"{seed_agg(group, k):>{SUMMARY_COL}}" for k in keys)
        conv = sum(bool(r["converged"]) for r in group)
        lines.append(f"{model:<18} {budget:>11} {cells}   {conv}/{len(group)}")
    return "\n".join(lines)


def summarise_ladder(rows: list[dict]) -> str:
    """Summarise a system-size ladder per (model, N).

    Args:
        rows: The ladder's metric rows, each with ``n_sites``.

    Returns:
        The seed table of the headline columns, the topological energy MAE
        beside its E = 0 baseline at each N.
    """
    keys = (
        "e_mae_topological",
        baseline_key("e_mae_topological"),
        "subspace_infidelity_max",
        "pair_density_mae_topo",
        "raw_density_mae_topo",
        "gauge_gap",
    )
    return seed_table(rows, keys, column="n_sites", label="N", width=5)


def summarise_ladder_budgets(rows: list[dict]) -> str:
    """Summarise a ladder budget sweep per (model, AdamW budget).

    Args:
        rows: The sweep's metric rows, each with ``adam_epochs``.

    Returns:
        The seed table of the energy, infidelity and gauge-gap columns.
    """
    keys = ("e_mae_topological", "subspace_infidelity_max", "gauge_gap")
    return seed_table(rows, keys, column="adam_epochs", label="adam_epochs", width=12)
