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
    written = _rerender.rerender_density_figures(runs)
    assert written == [d / "wavefunctions.png" for _, _, d in runs]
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
    assert len(_rerender.rerender_density_figures(runs)) == 4


def test_a_journal_rerender_writes_beside_the_house_figures(tmp_path: Path) -> None:
    _save("chiral", tmp_path / "checkpoints" / "chiral", 0)
    house = _rerender.rerender_density_figures(
        _rerender.comparison_checkpoints(tmp_path, ["chiral"])
    )
    house_bytes = house[0].read_bytes()

    with style_context(PHYS_REV_B):
        runs = list(_rerender.comparison_checkpoints(tmp_path, ["chiral"]))
        journal = _rerender.rerender_density_figures(runs)

    assert house == [tmp_path / "figures/chiral/seed_0/wavefunctions.png"]
    assert journal == [tmp_path / "figures/prb/chiral/seed_0/wavefunctions.png"]
    assert journal[0].with_suffix(".pdf").exists()
    assert house[0].read_bytes() == house_bytes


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
