"""Tests for re-rendering figures from a finished run's checkpoints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import _rerender
import matplotlib
import pytest
import torch
from _harness import PRESETS

from analysis.visualisation import (
    PHYS_REV_B,
    save_comparison_figures,
    style_context,
)
from kitaev import Problem
from trainkit import write_csv

matplotlib.use("Agg")


def _save(
    preset_name: str, path: Path, seed: int, problem: Problem | None = None
) -> None:
    preset = PRESETS[preset_name]
    if problem is not None:
        preset = replace(preset, problem=problem)
    torch.manual_seed(seed)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(preset.build_model().state_dict(), path / f"seed_{seed}.pt")


def test_comparison_checkpoints_pair_checkpoints_with_their_figure_dirs(
    tmp_path: Path,
) -> None:
    for rel in ("chiral", "chiral/adam_5"):
        _save("chiral", tmp_path / "checkpoints" / rel, 0)
        (tmp_path / "figures" / rel / "seed_0").mkdir(parents=True)
    (tmp_path / "figures" / "chiral" / "seed_1").mkdir()  # no checkpoint: skipped

    runs = list(
        _rerender.comparison_checkpoints(tmp_path, ["chiral", "nambu_baseline"])
    )

    found = [(p.name, str(c.relative_to(tmp_path)), d) for p, c, d in runs]
    assert found == [
        ("chiral", "checkpoints/chiral/adam_5/seed_0.pt", runs[0][2]),
        ("chiral", "checkpoints/chiral/seed_0.pt", runs[1][2]),
    ]
    assert [d.relative_to(tmp_path / "figures") for _, _, d in runs] == [
        Path("chiral/adam_5/seed_0"),
        Path("chiral/seed_0"),
    ]
    written = _rerender.rerender_run_figures(runs)
    assert [p for p in written if p.name == "wavefunctions.png"] == [
        d / "wavefunctions.png" for _, _, d in runs
    ]
    assert all(path.stat().st_size > 0 for path in written)


def test_ladder_checkpoints_rebuild_the_preset_at_each_n(tmp_path: Path) -> None:
    for n in (6, 8):
        problem = Problem(n, 1.0, 0.4)
        _save(
            "structural_nambu",
            tmp_path / "checkpoints/structural_nambu" / f"N{n}",
            0,
            problem,
        )
        (tmp_path / "figures/structural_nambu" / f"N{n}" / "seed_0").mkdir(parents=True)
    # A budget-sweep run sits one level deeper, under adam_<budget>.
    sweep = Path("structural_nambu/N6/adam_5")
    _save("structural_nambu", tmp_path / "checkpoints" / sweep, 1, Problem(6, 1.0, 0.4))
    (tmp_path / "figures" / sweep / "seed_1").mkdir(parents=True)
    # A checkpoint without a figure directory is still redrawn, into a new one.
    _save("structural_nambu", tmp_path / "checkpoints/structural_nambu/N8", 2, problem)

    runs = list(
        _rerender.ladder_checkpoints(tmp_path, ("chiral", "structural_nambu"), 0.4)
    )

    assert [(p.problem.n_sites, d.relative_to(tmp_path)) for p, _, d in runs] == [
        (6, Path("figures") / sweep / "seed_1"),
        (6, Path("figures/structural_nambu/N6/seed_0")),
        (8, Path("figures/structural_nambu/N8/seed_0")),
        (8, Path("figures/structural_nambu/N8/seed_2")),
    ]
    assert all(p.problem == Problem(p.problem.n_sites, 1.0, 0.4) for p, _, _ in runs)
    assert len(_rerender.rerender_run_figures(runs)) == 4 * 4


def _named(paths: list[Path], name: str) -> Path:
    return next(p for p in paths if p.name == name)


def test_a_journal_rerender_writes_beside_the_house_figures(tmp_path: Path) -> None:
    _save("chiral", tmp_path / "checkpoints" / "chiral", 0)
    house = _named(
        _rerender.rerender_run_figures(
            _rerender.comparison_checkpoints(tmp_path, ["chiral"])
        ),
        "wavefunctions.png",
    )
    house_bytes = house.read_bytes()

    with style_context(PHYS_REV_B):
        runs = list(_rerender.comparison_checkpoints(tmp_path, ["chiral"]))
        journal = _named(_rerender.rerender_run_figures(runs), "wavefunctions.png")

    assert house == tmp_path / "figures/chiral/seed_0/wavefunctions.png"
    assert journal == tmp_path / "figures/prb/chiral/seed_0/wavefunctions.png"
    assert journal.with_suffix(".pdf").exists()
    assert house.read_bytes() == house_bytes


def test_rerender_run_figures_restyles_every_checkpoint_derived_figure(
    tmp_path: Path,
) -> None:
    _save("chiral", tmp_path / "checkpoints" / "chiral", 0)

    with style_context(PHYS_REV_B):
        runs = list(_rerender.comparison_checkpoints(tmp_path, ["chiral"]))
        written = _rerender.rerender_run_figures(runs)

    out = tmp_path / "figures/prb/chiral/seed_0"
    assert written == [
        out / f"{name}.png"
        for name in (
            "energy_sweep",
            "eigenvector_agreement",
            "wavefunctions",
            "mu_reflection",
        )
    ]
    assert all(path.stat().st_size > 0 for path in written)
    assert all(path.with_suffix(".pdf").exists() for path in written)


def test_render_comparison_figures_skips_a_model_without_checkpoints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for seed in (10, 2):
        _save("chiral", tmp_path / "checkpoints" / "chiral", seed)
    _save("structural_nambu", tmp_path / "checkpoints" / "structural_nambu", 0)
    seen: dict[str, list[int]] = {}

    def record(adapters: dict, **kwargs: object) -> dict:
        seen.update({name: list(seeds) for name, seeds in adapters.items()})
        return save_comparison_figures(adapters, **kwargs)  # type: ignore[arg-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_rerender, "save_comparison_figures", record)
        paths = _rerender.render_comparison_figures(
            tmp_path, models=["nambu_baseline", "structural_nambu", "chiral"]
        )

    assert "skip nambu_baseline" in capsys.readouterr().out
    assert seen == {"structural_nambu": [0], "chiral": [2, 10]}  # numeric order
    assert list(paths) == [
        "comparison",
        "spectral_fan",
        "waterfall_structural_nambu",
        "pair_density_structural_nambu",
        "waterfall_chiral",
        "pair_density_chiral",
        "seed_density_maps_chiral",
        "seed_density_slices_chiral",
        "seed_edge_weight_envelope",
    ]
    assert all(p.parent == tmp_path / "figures" / "comparison" for p in paths.values())
    assert all(p.stat().st_size > 0 for p in paths.values())


def test_render_comparison_figures_under_a_journal_go_to_its_directory(
    tmp_path: Path,
) -> None:
    _save("chiral", tmp_path / "checkpoints" / "chiral", 0)

    with style_context(PHYS_REV_B):
        paths = _rerender.render_comparison_figures(tmp_path, models=["chiral"])

    expected = tmp_path / "figures" / "prb" / "comparison"
    assert all(p.parent == expected for p in paths.values())
    assert not (tmp_path / "figures" / "comparison").exists()


def test_run_models_reads_the_run_not_the_study_default(tmp_path: Path) -> None:
    for name in ("structural_nambu", "chiral", "not_a_preset"):
        (tmp_path / "checkpoints" / name).mkdir(parents=True)

    assert _rerender.run_models(tmp_path) == ["structural_nambu", "chiral"]
    assert _rerender.run_models(tmp_path / "empty") == []


def test_the_fan_is_drawn_for_whichever_chiral_model_the_run_holds(
    tmp_path: Path,
) -> None:
    for name in ("chiral", "chiral_symmetrised"):
        _save(name, tmp_path / "checkpoints" / name, 0)

    for names in (["chiral"], ["chiral_symmetrised"], ["chiral", "chiral_symmetrised"]):
        paths = _rerender.render_comparison_figures(tmp_path, models=names)
        assert paths["spectral_fan"].stat().st_size > 0


def test_rerender_comparison_defaults_to_the_models_the_run_holds(
    tmp_path: Path,
) -> None:
    _save("chiral", tmp_path / "checkpoints" / "chiral", 0)

    written = _rerender.rerender_comparison(tmp_path)

    assert tmp_path / "figures/chiral/seed_0/energy_sweep.png" in written
    assert tmp_path / "figures/comparison/energy_error.png" in written
    assert not (tmp_path / "figures/chiral_symmetrised").exists()


def test_rerender_comparison_refuses_a_session_without_the_requested_checkpoints(
    tmp_path: Path,
) -> None:
    session = tmp_path / "comparison"
    _save("chiral", session / "checkpoints" / "chiral", 0)

    with pytest.raises(ValueError, match="comparison.*no matching checkpoints"):
        _rerender.rerender_comparison(session, models=["chiral_symmetrised"])

    assert not (session / "figures").exists()


def test_rerender_ladder_walks_the_models_the_run_holds(tmp_path: Path) -> None:
    problem = Problem(6, 1.0, 0.4)
    _save("chiral", tmp_path / "checkpoints/chiral/N6", 0, problem)

    written = _rerender.rerender_ladder(tmp_path, delta=0.4)

    assert len(written) == 4
    assert all("figures/chiral/N6/seed_0" in str(p) for p in written)


def test_ladder_delta_prefers_the_csv_then_the_log_then_the_flag(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="--delta"):
        _rerender.ladder_delta(tmp_path)
    assert _rerender.ladder_delta(tmp_path, 0.2) == 0.2
    (tmp_path / "run.log").write_text(
        "x | Parameters registered: {'t': 1.0, 'delta': 0.45, 'seeds': [0]}\n"
    )
    assert _rerender.ladder_delta(tmp_path, 0.2) == 0.45
    write_csv([{"delta": 0.4, "n_sites": 6}], tmp_path / "chiral_n_sweep_budget.csv")
    assert _rerender.ladder_delta(tmp_path) == 0.4
    write_csv([{"delta": 0.3, "n_sites": 6}], tmp_path / "chiral_n_sweep.csv")
    assert _rerender.ladder_delta(tmp_path) == 0.3
    # A CSV from before the column existed falls through to the log.
    write_csv([{"n_sites": 6}], tmp_path / "chiral_n_sweep.csv")
    (tmp_path / "chiral_n_sweep_budget.csv").unlink()
    assert _rerender.ladder_delta(tmp_path) == 0.45


def test_rerender_ladder_handles_a_csv_without_delta_or_dtype(tmp_path: Path) -> None:
    rows = [
        {"n_sites": n, "model": "chiral", "seed": 0, "gauge_gap": 1e-3 * 0.5**n}
        for n in (4, 6, 8)
    ]
    write_csv(rows, tmp_path / "chiral_n_sweep.csv")
    (tmp_path / "checkpoints" / "structural_nambu").mkdir(parents=True)
    (tmp_path / "run.log").write_text("Parameters registered: {'delta': 0.5}\n")

    written = _rerender.rerender_ladder(tmp_path)

    assert written == [tmp_path / "figures" / "scaling_gauge_gap.png"]


def test_rerender_ladder_rebuilds_the_scaling_figure_and_the_plateau(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "n_sites": n,
            "model": "structural_nambu",
            "seed": 0,
            "adam_epochs": 100,
            "delta": 0.5,
            "eval_dtype": "float64",
            "gauge_gap": 1e-3 * 0.5**n,
        }
        for n in (4, 6, 8)
    ]
    write_csv(rows, tmp_path / "chiral_n_sweep.csv")
    write_csv(rows, tmp_path / "chiral_n_sweep_budget.csv")
    (tmp_path / "checkpoints" / "structural_nambu").mkdir(parents=True)

    written = _rerender.rerender_ladder(tmp_path)

    assert written == [
        tmp_path / "figures" / "scaling_gauge_gap.png",
        tmp_path / "figures" / "budget_plateau.png",
    ]
    assert all(p.stat().st_size > 0 for p in written)
    assert (tmp_path / "figures" / "scaling_fit.csv").exists()


def test_a_budget_sweep_session_gets_no_cross_model_step(tmp_path: Path) -> None:
    _save("chiral", tmp_path / "checkpoints" / "chiral" / "adam_5", 0)

    written = _rerender.rerender_comparison(tmp_path)

    assert tmp_path / "figures/chiral/adam_5/seed_0/energy_sweep.png" in written
    assert not (tmp_path / "figures" / "comparison").exists()


def test_a_header_only_csv_is_refused_with_its_name(tmp_path: Path) -> None:
    (tmp_path / _rerender.LADDER_CSV).write_text("n_sites,delta\n")

    with pytest.raises(ValueError, match=_rerender.LADDER_CSV):
        _rerender.ladder_delta(tmp_path)


@pytest.mark.parametrize("entry", ["rerender_comparison", "rerender_ladder"])
def test_a_session_with_no_models_is_refused_before_anything_is_made(
    entry: str, tmp_path: Path
) -> None:
    session = tmp_path / "mistyped"

    with pytest.raises(ValueError, match="mistyped"):
        getattr(_rerender, entry)(session)

    assert not session.exists()
