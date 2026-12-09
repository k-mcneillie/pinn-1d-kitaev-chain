"""Tests for the full-SVD script's metric columns, CSV writer and re-rendering."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import _figures
import _metrics
import _spectrum_history
import chiral_svd_spectrum as script
import numpy as np
import pytest
import torch

from analysis.visualisation import (
    PHYS_REV_B,
    near_zero_criteria,
    style_context,
    sweep_svd_spectrum,
)
from siren_spectrum import (
    ChiralSVD,
    ChiralSVDSymmetrised,
    SigmaSource,
    SirenPINNChiralFullSymmetrised,
)

PRESET = ChiralSVD()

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


def test_physical_criteria_scores_the_topological_points(
    model: torch.nn.Module,
) -> None:
    adapter = PRESET.adapt(model)
    row = _metrics.physical_criteria(adapter, PRESET.mu_grid, "cpu")
    mus = PRESET.mu_grid[np.abs(PRESET.mu_grid) < PRESET.problem.transition]
    expected = near_zero_criteria(adapter, model, PRESET.problem.hamiltonian(), mus)
    assert row == expected
    assert 0.5 <= row["majorana_localisation"] <= 1.0


def test_summarise_takes_the_median_over_seeds() -> None:
    rows = [{key: float(seed) for key in SUMMARY_KEYS} for seed in range(3)]
    head, cells = script.summarise(rows).splitlines()
    assert head.split() == list(SUMMARY_KEYS)
    assert cells.split() == ["1.000e+00"] * len(SUMMARY_KEYS)


def test_spectrum_metrics_scores_checkpoint_without_probe_history(
    model: torch.nn.Module,
) -> None:
    run = SimpleNamespace(preset=PRESET, model=model, device="cpu")
    sweep = sweep_svd_spectrum(model, PRESET.problem.hamiltonian(), PRESET.mu_grid)
    expected = np.abs(sweep.spectrum_pred - sweep.spectrum_exact).mean()
    assert _metrics.spectrum_metrics(run)["spectrum_mae"] == pytest.approx(expected)


def test_render_figures_only_redraws_every_seed(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    ckpt_dir = tmp_path / "checkpoints" / "chiral_svd"
    ckpt_dir.mkdir(parents=True)
    for seed in (0, 1):
        torch.save(model.state_dict(), ckpt_dir / f"seed_{seed}.pt")
        (tmp_path / "figures" / "chiral_svd" / f"seed_{seed}").mkdir(parents=True)
    written = _figures.render_figures_only(tmp_path)
    names = [p.name for p in written]
    assert names[-1] == "frame_reproducibility.png"
    for seed in (0, 1):
        seed_names = {p.name for p in written if p.parent.name == f"seed_{seed}"}
        assert seed_names >= {
            "energy_sweep.png",
            "full_spectrum_vs_eigh.png",
            "majorana_left_right_densities.png",
            "det_sign_invariant.png",
        }
        assert len(seed_names) == 7
    assert all(p.exists() for p in written)
    assert (tmp_path / "figures" / "chiral_svd" / "frame_reproducibility.csv").exists()


def test_render_figures_only_under_a_journal_writes_to_its_directory(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    ckpt_dir = tmp_path / "checkpoints" / "chiral_svd"
    ckpt_dir.mkdir(parents=True)
    torch.save(model.state_dict(), ckpt_dir / "seed_0.pt")
    run_log = tmp_path / "run.log"
    run_log.write_text(
        "INFO | --- chiral_svd seed=0 epochs=15 gauge=None ---\n"
        "INFO | spectrum probe | step  1 | MAE 1e-1 (near-zero 2e-1, bulk 1e-1) "
        "| max 3e-1\n"
        "INFO | --- Two-phase: L-BFGS fine-tuning ---\n"
        "INFO | spectrum probe | step 20 | MAE 1e-2 (near-zero 2e-2, bulk 1e-2) "
        "| max 3e-2\n"
        "INFO | --- chiral_svd seed=1 epochs=15 gauge=None ---\n"
        "INFO | spectrum probe | step  1 | MAE 9e-1 (near-zero 9e-1, bulk 9e-1) "
        "| max 9e-1\n"
    )
    history, split_epoch = _spectrum_history.read_spectrum_histories(run_log)[
        "chiral_svd", "seed_0"
    ]
    assert split_epoch == 15
    assert history["probe_spectrum_epoch"] == [1.0, 20.0]
    assert history["probe_spectrum_mae_nearzero"] == [0.2, 0.02]

    with style_context(PHYS_REV_B):
        written = _figures.render_figures_only(tmp_path)

    journal_dir = tmp_path / "figures" / "prb" / "chiral_svd" / "seed_0"
    assert {p.parent for p in written} == {journal_dir}
    assert len(written) == 8
    assert (journal_dir / "spectrum_convergence.pdf").is_file()
    assert all(p.with_suffix(".pdf").is_file() for p in written)
    assert not (tmp_path / "figures" / "chiral_svd").exists()


@pytest.mark.parametrize("sigma_source", list(SigmaSource))
def test_checkpoint_restores_readout_and_dtype(
    tmp_path: Path, sigma_source: SigmaSource
) -> None:
    preset = ChiralSVD(sigma_source=sigma_source)
    model = preset.build_model().double()
    checkpoint = tmp_path / "checkpoints" / "chiral_svd" / "seed_0.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(model.state_dict(), checkpoint)
    if sigma_source is SigmaSource.SIGNED_RAYLEIGH:
        sidecar = checkpoint.with_name(_figures.SIGMA_SOURCE_FILE)
        sidecar.write_text(f"{sigma_source.value}\n")

    restored = _figures.load_model(checkpoint)
    assert restored.sigma_source is sigma_source
    mu = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    with torch.no_grad():
        torch.testing.assert_close(model(mu), restored(mu), rtol=0, atol=0)


def test_symmetrised_checkpoint_round_trips_through_figures_only(
    tmp_path: Path,
) -> None:
    preset = ChiralSVDSymmetrised(sigma_source=SigmaSource.RAYLEIGH)
    model = preset.build_model().double()
    ckpt_dir = tmp_path / "checkpoints" / preset.name
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / _figures.SIGMA_SOURCE_FILE).write_text("rayleigh\n")
    for seed in (0, 1):
        torch.save(model.state_dict(), ckpt_dir / f"seed_{seed}.pt")

    restored = _figures.load_model(ckpt_dir / "seed_0.pt")
    assert isinstance(restored, SirenPINNChiralFullSymmetrised)
    assert restored.sigma_source is SigmaSource.RAYLEIGH
    mu = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    with torch.no_grad():
        torch.testing.assert_close(model(mu), restored(mu), rtol=0, atol=0)

    written = _figures.render_figures_only(tmp_path)
    assert len(written) == 15 and all(p.exists() for p in written)
    assert (tmp_path / "figures" / preset.name / "seed_1").is_dir()


def test_unknown_checkpoint_directory_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "other" / "seed_0.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save({}, checkpoint)
    with pytest.raises(ValueError, match="Unknown preset"):
        _figures.load_model(checkpoint)
