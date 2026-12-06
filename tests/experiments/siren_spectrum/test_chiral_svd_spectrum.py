"""Tests for the full-SVD script's metric columns, CSV writer and re-rendering."""

from __future__ import annotations

import csv
from pathlib import Path

import _figures
import _metrics
import chiral_svd_spectrum as script
import numpy as np
import pytest
import torch

from analysis.visualisation import PHYS_REV_B, near_zero_criteria, style_context
from siren_spectrum import ChiralSVD
from trainkit import TrainingHistory

PRESET = ChiralSVD()

PROBE_KEYS = (
    "probe_e_mae",
    "probe_e_mae_topological",
    "probe_e_mae_trivial",
    "probe_subspace_infidelity",
    "probe_subspace_infidelity_max",
    "probe_edge_mae",
    "probe_psi_norm",
)

SUMMARY_KEYS = (
    "infidelity_topological",
    "sigma_gap_ratio",
    "majorana_localisation",
    "det_sign_agreement",
    "spectrum_mae_bulk",
    "spectrum_mae",
    "spectrum_mae_nearzero",
    "e_mae_full",
)


@pytest.fixture(scope="module")
def model() -> torch.nn.Module:
    torch.manual_seed(0)
    return PRESET.build_model().eval()


def _reflection_residual_before_phase_7(adapter: torch.nn.Module) -> float:
    """The script's own reflection sweep, as it was before it used ``analysis``."""
    adapter.eval()
    half = np.linspace(0.0, 4.0, 200)[:, None]
    with torch.no_grad():
        pos = torch.tensor(half, dtype=torch.get_default_dtype())
        e_pos = np.abs(adapter(pos)[0].detach().cpu().numpy().ravel())
        e_neg = np.abs(adapter(-pos)[0].detach().cpu().numpy().ravel())
    return float(np.abs(e_pos - e_neg).max())


def test_lowest_pair_metrics_keeps_the_shared_columns(model: torch.nn.Module) -> None:
    history = TrainingHistory()
    for i, key in enumerate(PROBE_KEYS):
        history.record(key, 99.0)
        history.record(key, float(i))
    adapter = PRESET.adapt(model)
    row = _metrics.lowest_pair_metrics(history, adapter, "cpu")
    assert list(row) == [
        "e_mae_full",
        "e_mae_topological",
        "e_mae_trivial",
        "subspace_infidelity_mean",
        "subspace_infidelity_max",
        "edge_mae",
        "reflection_residual",
        "psi_norm",
    ]
    assert row["e_mae_full"] == 0.0 and row["psi_norm"] == 6.0
    assert row["reflection_residual"] == _reflection_residual_before_phase_7(adapter)


def test_physical_criteria_scores_the_topological_points(
    model: torch.nn.Module,
) -> None:
    adapter = PRESET.adapt(model)
    row = _metrics.physical_criteria(adapter, PRESET.mu_grid, "cpu")
    mus = PRESET.mu_grid[np.abs(PRESET.mu_grid) < PRESET.problem.transition]
    expected = near_zero_criteria(adapter, model, PRESET.problem.hamiltonian(), mus)
    assert row == expected
    assert 0.5 <= row["majorana_localisation"] <= 1.0


def test_write_rows_and_summarise(tmp_path: Path) -> None:
    rows = [{key: float(seed) for key in SUMMARY_KEYS} for seed in range(3)]
    rows = [{"model": "chiral_svd", "seed": i} | row for i, row in enumerate(rows)]
    out = tmp_path / "rows.csv"
    _metrics.write_rows(rows, out)
    with open(out, newline="") as fh:
        read = list(csv.DictReader(fh))
    assert list(read[0]) == list(rows[0]) and len(read) == 3
    head, cells = script.summarise(rows).splitlines()
    assert head.split() == list(SUMMARY_KEYS)
    assert cells.split() == ["1.000e+00"] * len(SUMMARY_KEYS)


def test_render_figures_only_redraws_every_seed(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    ckpt_dir = tmp_path / "checkpoints" / "chiral_svd"
    ckpt_dir.mkdir(parents=True)
    for seed in (0, 1):
        torch.save(model.state_dict(), ckpt_dir / f"seed_{seed}.pt")
        (tmp_path / "figures" / "chiral_svd" / f"seed_{seed}").mkdir(parents=True)
    written = _figures.render_figures_only(tmp_path)
    assert [p.name for p in written] == [
        "full_spectrum_vs_eigh.png",
        "majorana_left_right_densities.png",
        "det_sign_invariant.png",
    ] * 2 + ["frame_reproducibility.png"]
    assert all(p.exists() for p in written)
    assert (tmp_path / "figures" / "chiral_svd" / "frame_reproducibility.csv").exists()


def test_render_figures_only_under_a_journal_writes_to_its_directory(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    ckpt_dir = tmp_path / "checkpoints" / "chiral_svd"
    ckpt_dir.mkdir(parents=True)
    torch.save(model.state_dict(), ckpt_dir / "seed_0.pt")

    with style_context(PHYS_REV_B):
        written = _figures.render_figures_only(tmp_path)

    journal_dir = tmp_path / "figures" / "prb" / "chiral_svd" / "seed_0"
    assert [p.parent for p in written] == [journal_dir] * 3
    assert not (tmp_path / "figures" / "chiral_svd").exists()
