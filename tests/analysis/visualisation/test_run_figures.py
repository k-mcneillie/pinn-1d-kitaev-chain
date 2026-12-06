"""Tests for analysis.save_figures on a run built from a preset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
import torch

import analysis.visualisation.run_figures as run_figures
from analysis import save_figures
from analysis.visualisation import (
    IEEE,
    fsm_convergence_floor,
    style_context,
)
from kitaev import FigureSpec, Problem
from siren_lowest import Chiral, SemiSupervised
from trainkit import TrainingHistory, TwoPhaseConfig
from trainkit.sampling import SamplingRegion

matplotlib.use("Agg")

SIX = {
    "loss_history",
    "probe_history",
    "energy_sweep",
    "eigenvector_agreement",
    "wavefunctions",
    "mu_reflection",
}


@dataclass
class _Session:
    root: Path

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)


def _history() -> TrainingHistory:
    history = TrainingHistory()
    for epoch in range(1, 7):
        for key in ("train_loss", "val_loss", "train_fsm", "train_var"):
            history.record(key, 1.0 / epoch)
    for call in (1, 2):
        history.record("probe_epoch", float(call))
        for key in (
            "probe_e_mae_topological",
            "probe_e_mae_trivial",
            "probe_edge_mae",
            "probe_subspace_infidelity",
            "probe_subspace_infidelity_max",
        ):
            history.record(key, 0.1 / call)
    return history


def _run(preset, tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        preset=preset,
        model=preset.build_model(),
        history=_history(),
        session=_Session(tmp_path),
        device=torch.device("cpu"),
        seed=3,
        split_epoch=TwoPhaseConfig(adam_epochs=4).adam_epochs,
    )


def test_save_figures_writes_the_six_figures_into_the_session(tmp_path: Path) -> None:
    preset = Chiral(Problem(n_sites=4), mu_grid=np.linspace(-4.0, 4.0, 12))
    paths = save_figures(_run(preset, tmp_path))
    assert set(paths) == SIX
    for path in paths.values():
        assert path.parent == tmp_path / "figures" / "chiral" / "seed_3"
        assert path.is_file()


def test_save_figures_passes_the_spec_and_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        run_figures, "save_run_figures", lambda **kwargs: calls.append(kwargs) or {}
    )
    chiral = Chiral(Problem(n_sites=4), mu_grid=np.linspace(0.1, 4.0, 6))
    semi = SemiSupervised(
        Problem(n_sites=4),
        mu_grid=np.linspace(-4.0, 4.0, 6),
        figures=FigureSpec("no floor", ("e",), fsm_floor_factor=None),
    )
    save_figures(_run(chiral, tmp_path), tmp_path / "out", model_label="custom")
    save_figures(_run(semi, tmp_path))

    first, second = calls
    assert first["out_dir"] == tmp_path / "out" and first["model_label"] == "custom"
    assert first["component_keys"] == ("fsm", "var", "lam_mean")
    assert first["structural_fold"] and first["split_epoch"] == 4
    assert first["floor_value"] > 0
    assert second["floor_value"] is None and second["model_label"] == "no floor"
    assert second["weight_key"] is None
    assert second["out_dir"] == tmp_path / "figures" / "semi_supervised" / "seed_3"


def test_save_figures_under_a_journal_defaults_to_its_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        run_figures, "save_run_figures", lambda **kwargs: calls.append(kwargs) or {}
    )
    chiral = Chiral(Problem(n_sites=4), mu_grid=np.linspace(0.1, 4.0, 6))

    with style_context(IEEE):
        save_figures(_run(chiral, tmp_path))

    assert calls[0]["out_dir"] == tmp_path / "figures" / "ieee" / "chiral" / "seed_3"


def test_save_figures_floor_is_per_component_over_the_training_mixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        run_figures, "save_run_figures", lambda **kwargs: calls.append(kwargs) or {}
    )
    problem = Problem(n_sites=4)
    chiral = Chiral(problem, mu_grid=np.linspace(-4.0, 4.0, 6))
    nambu = SemiSupervised(problem, mu_grid=np.linspace(-4.0, 4.0, 6))
    save_figures(_run(chiral, tmp_path))
    save_figures(_run(nambu, tmp_path))

    hamiltonian = problem.hamiltonian()
    for call, preset, factor, components in (
        (calls[0], chiral, 2.0, 4),
        (calls[1], nambu, 1.0, 8),
    ):
        mu, weights = run_figures._mixture_quadrature(preset.regions)
        mean_e1_sq = fsm_convergence_floor(hamiltonian, mu, weights=weights)
        assert call["floor_value"] == pytest.approx(factor * mean_e1_sq / components)


def test_mixture_quadrature_weights_each_region_by_its_share() -> None:
    regions = (SamplingRegion(0.0, 1.0, 1.0), SamplingRegion(2.0, 4.0, 3.0))
    mu, weights = run_figures._mixture_quadrature(regions)
    assert weights.sum() == pytest.approx(1.0)
    assert np.average(mu < 1.0, weights=weights) == pytest.approx(0.25)
    assert mu.min() > 0.0 and mu.max() < 4.0
