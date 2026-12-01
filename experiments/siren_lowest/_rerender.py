"""Re-render figures from a finished run's checkpoints, without retraining.

See README.md, Design notes: Re-rendering from checkpoints.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path

from _harness import MU_GRID, PRESETS, PROBLEM, T, load_adapter

from analysis.visualisation import rerender_wavefunctions, save_comparison_figures
from kitaev import Problem
from siren_lowest import EigenpairPreset

__all__ = [
    "comparison_checkpoints",
    "ladder_checkpoints",
    "render_comparison_figures",
    "rerender_density_figures",
]


def rerender_density_figures(
    runs: Iterable[tuple[EigenpairPreset, Path, Path]], *, device: str = "cpu"
) -> list[Path]:
    """Rewrite ``wavefunctions.png`` of each run from its checkpoint, in place.

    Args:
        runs: ``(preset, checkpoint, figure directory)`` per run; the preset
            carries the problem the checkpoint was trained on.
        device: Device for the model forward passes.

    Returns:
        The paths written, in the order of ``runs``.
    """
    two_sided = bool(MU_GRID.min() < 0)
    return [
        rerender_wavefunctions(
            adapter=load_adapter(preset, checkpoint, device=device),
            hamiltonian=preset.problem.hamiltonian(),
            out_dir=out_dir,
            two_sided=two_sided,
            device=device,
        )
        for preset, checkpoint, out_dir in runs
    ]


def comparison_checkpoints(
    session_dir: Path, models: list[str]
) -> Iterator[tuple[EigenpairPreset, Path, Path]]:
    """Yield every per-seed figure directory of a comparison run that has a checkpoint.

    Args:
        session_dir: A ``four_model_comparison.py`` session directory.
        models: The model names to walk, in order.

    Yields:
        ``(preset, checkpoint, figure directory)`` for each
        ``figures/<model>/**/seed_*`` directory, the budget sweep's included.
    """
    for name in models:
        model_figs = session_dir / "figures" / name
        if not model_figs.is_dir():
            continue
        for seed_dir in sorted(p for p in model_figs.glob("**/seed_*") if p.is_dir()):
            rel = seed_dir.relative_to(session_dir / "figures")
            checkpoint = (session_dir / "checkpoints" / rel).with_suffix(".pt")
            if checkpoint.exists():
                yield PRESETS[name], checkpoint, seed_dir


def ladder_checkpoints(
    session_dir: Path, models: tuple[str, ...], delta: float
) -> Iterator[tuple[EigenpairPreset, Path, Path]]:
    """Yield every checkpoint of a ladder run that has a figure directory.

    Args:
        session_dir: A ``chiral_n_sweep.py`` session directory.
        models: The model names to walk, in order.
        delta: The pairing the run was trained with; the checkpoint does not
            record it.

    Yields:
        ``(preset at that N and delta, checkpoint, figure directory)`` for each
        ``checkpoints/<model>/N<n>/**/seed_*.pt``, the budget sweep's included.
    """
    for kind in models:
        root = session_dir / "checkpoints" / kind
        for ckpt in sorted(root.glob("N*/**/seed_*.pt")):
            rel = ckpt.relative_to(root).with_suffix("")
            out_dir = session_dir / "figures" / kind / rel
            if out_dir.is_dir():
                problem = Problem(int(rel.parts[0][1:]), T, delta)
                yield replace(PRESETS[kind], problem=problem), ckpt, out_dir


def _seed_of(checkpoint: Path) -> int:
    """Return the seed of a ``seed_<s>.pt`` checkpoint."""
    return int(checkpoint.stem.removeprefix("seed_"))


def render_comparison_figures(
    session_dir: Path, *, models: list[str], device: str = "cpu"
) -> dict[str, Path]:
    """Write the cross-model figures of a comparison run from its checkpoints.

    Args:
        session_dir: A ``four_model_comparison.py`` session directory.
        models: Model names to include, in plot order; every
            ``checkpoints/<model>/seed_*.pt`` found is used, in seed order.
        device: Device for the model forward passes.

    Returns:
        A mapping from figure name to the path written under
        ``figures/comparison/``.
    """
    adapters = {}
    for name in models:
        checkpoints = (session_dir / "checkpoints" / name).glob("seed_*.pt")
        if not (by_seed := sorted(checkpoints, key=_seed_of)):
            print(f"skip {name}: no checkpoints under {session_dir}")
            continue
        adapters[name] = {
            _seed_of(ckpt): load_adapter(PRESETS[name], ckpt, device=device)
            for ckpt in by_seed
        }
    return save_comparison_figures(
        adapters,
        labels={name: PRESETS[name].figures.plot_label for name in adapters},
        hamiltonian=PROBLEM.hamiltonian(),
        mu_grid=MU_GRID,
        out_dir=session_dir / "figures" / "comparison",
        fan_model="chiral",
        device=device,
    )
