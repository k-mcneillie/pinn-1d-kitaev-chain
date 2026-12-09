"""Tests for the printed seed summaries of both scripts."""

from __future__ import annotations

import _summaries
from _energy_bands import ENERGY_BANDS


def _row(model: str, e_mae: float, infidelity: float, **extra: object) -> dict:
    row = {
        "model": model,
        "e_mae_full": e_mae,
        "e_mae_topological": e_mae,
        "subspace_infidelity_max": infidelity,
        "subspace_infidelity_mean": infidelity,
        "pair_density_mae_topo": 1e-3,
        "raw_density_mae_topo": 2e-3,
        "completed": True,
        "converged": True,
        "infidelity_tail_decades": 0.1,
        "var_tail_decades": 0.1,
    }
    row.update(extra)
    return row


def test_seed_agg_formats_median_iqr_and_worst() -> None:
    rows = [{"x": v} for v in (1e-3, 2e-3, 4e-3)]

    assert _summaries.seed_agg(rows, "x") == "2.00e-03 [1.50e-03, 3.00e-03] 4.00e-03"
    assert _summaries.seed_agg([{}], "x") == "nan [nan, nan] nan"


def test_group_by_keeps_first_seen_order() -> None:
    rows = [{"m": "b", "k": 1}, {"m": "a", "k": 1}, {"m": "b", "k": 2}]

    groups = _summaries.group_by(rows, "m")

    assert list(groups) == [("b",), ("a",)]
    assert [r["k"] for r in groups[("b",)]] == [1, 2]


def test_seed_table_without_a_column_keeps_model_order() -> None:
    rows = [_row("structural_nambu", 1e-5, 0.5), _row("chiral", 1e-6, 1e-4)]

    lines = _summaries.seed_table(rows, ("e_mae_full",)).splitlines()

    assert lines[0].startswith(f"{'model':<18} ")
    assert [line.split()[0] for line in lines[2:]] == ["structural_nambu", "chiral"]


def test_summarise_comparison_reports_seed_spread_and_pass_rate() -> None:
    rows = [
        _row("chiral", 1e-6, 1e-4),
        _row("chiral", 2e-6, 1e-4),
        _row("chiral", 1e-3, 1e-4),  # fails the energy bar
        _row("structural_nambu", 1e-5, 0.5),  # fails the infidelity bar
    ]

    table = _summaries.summarise_comparison(rows)

    assert "median [q25, q75] max" in table
    chiral_line = next(
        line for line in table.splitlines() if line.startswith("chiral") and "/" in line
    )
    assert chiral_line.split()[1:4] == ["3/3", "3/3", "2/3"]
    nambu_line = next(
        line
        for line in table.splitlines()
        if line.startswith("structural_nambu") and "/" in line
    )
    assert nambu_line.split()[3] == "0/1"


def test_summarise_comparison_budgets_has_one_line_per_model_and_budget() -> None:
    rows = [
        _row("chiral", 1e-6, 1e-4, adam_epochs=1000),
        _row("chiral", 1e-6, 1e-4, adam_epochs=2000, converged=False),
        _row("chiral", 1e-6, 1e-4, adam_epochs=2000),
    ]

    lines = _summaries.summarise_comparison_budgets(rows).splitlines()

    assert len(lines) == 4
    assert lines[0].endswith("converged")
    assert lines[2].split()[:2] == ["chiral", "1000"]
    assert lines[3].split()[:2] == ["chiral", "2000"]
    assert lines[3].endswith("1/2")


def test_summarise_ladder_reports_the_seed_spread_per_model_and_n() -> None:
    keys = (
        "e_mae_topological",
        "subspace_infidelity_max",
        "pair_density_mae_topo",
        "raw_density_mae_topo",
        "gauge_gap",
    )
    rows = [
        {"model": "chiral", "n_sites": n, **dict.fromkeys(keys, value)}
        for n, value in ((12, 1.0), (8, 1e-3), (8, 2e-3), (8, 4e-3))
    ]

    lines = _summaries.summarise_ladder(rows).splitlines()

    assert "median [q25, q75] max" in lines[1]
    assert lines[2].split()[:2] == ["chiral", "8"]  # sorted by N
    assert lines[2].startswith(f"{'chiral':<18}{8:>5}  ")
    assert "2.00e-03 [1.50e-03, 3.00e-03] 4.00e-03" in lines[2]
    assert lines[3].split()[:2] == ["chiral", "12"]


def test_summarise_ladder_budgets_groups_by_budget() -> None:
    keys = ("e_mae_topological", "subspace_infidelity_max", "gauge_gap")
    rows = [
        {"model": m, "adam_epochs": b, **dict.fromkeys(keys, 1e-3)}
        for m, b in (("structural_nambu", 5), ("chiral", 5), ("chiral", 3))
    ]

    lines = _summaries.summarise_ladder_budgets(rows).splitlines()

    assert lines[0].startswith(f"{'model':<18}{'adam_epochs':>12}  ")
    assert [line.split()[:2] for line in lines[2:]] == [
        ["chiral", "3"],
        ["chiral", "5"],
        ["structural_nambu", "5"],
    ]


def test_summarise_comparison_ends_with_the_energy_bands_and_their_baseline() -> None:
    bands = {
        "e_mae_topo_deep": 1e-5,
        "e_mae_topo_shoulder": 2e-4,
        "e_zero_mae_full": 0.5,
        "e_zero_mae_topological": 3.5e-3,
        "e_zero_mae_topo_deep": 6.1e-5,
        "e_zero_mae_topo_shoulder": 3.4e-2,
    }
    rows = [_row("chiral", 1e-6, 1e-4, **bands), _row("nambu", 1e-5, 0.5, **bands)]

    lines = _summaries.summarise_comparison(rows).splitlines()

    assert lines[-1].startswith(_summaries.BASELINE_LABEL)
    assert lines[-1].split()[-4:] == ["5.00e-01", "3.50e-03", "6.10e-05", "3.40e-02"]
    assert lines[-5].split()[1:] == [f"e_mae_{b}" for b in ENERGY_BANDS]
    assert [line.split()[0] for line in lines[-3:-1]] == ["chiral", "nambu"]
    assert len(lines[-1]) == len(lines[-2])  # baseline cells sit under the table's


def test_baseline_line_skips_rows_without_a_baseline() -> None:
    rows = [{"model": "chiral"}, {"e_zero_mae_full": 0.5}, {"e_zero_mae_full": 0.5}]

    assert _summaries.baseline_line(rows, ("e_mae_full",)).split()[-1] == "5.00e-01"
    assert _summaries.baseline_line(rows[:1], ("e_mae_full",)).split()[-1] == "nan"


def test_summarise_ladder_shows_the_baseline_beside_the_topological_mae() -> None:
    rows = [
        {"model": "chiral", "n_sites": 8, "e_mae_topological": 1e-3},
        {"model": "chiral", "n_sites": 8, "e_zero_mae_topological": 4e-2},
    ]

    header = _summaries.summarise_ladder(rows).splitlines()[0].split()

    assert header[2:4] == ["e_mae_topological", "e_zero_mae_topological"]
