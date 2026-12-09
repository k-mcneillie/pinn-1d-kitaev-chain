"""Re-render figures from a finished run's checkpoints, without retraining."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path

from _harness import PRESETS, load_adapter
from _scaling import (
    BUDGET_CSV,
    LADDER_CSV,
    read_rows,
    render_budget_plateau_figure,
    render_scaling_figure,
)

from analysis.visualisation import save_comparison_figures, save_run_figures, style_dir
from kitaev import MU_GRID, Problem
from siren_lowest import EigenpairPreset

__all__ = [
    "FAN_MODELS",
    "comparison_checkpoints",
    "ladder_checkpoints",
    "ladder_delta",
    "render_comparison_figures",
    "rerender_comparison",
    "rerender_ladder",
    "rerender_run_figures",
    "run_models",
]

#: The models drawn over the spectral fan, in order of preference: the first
#: one a run holds. An archived run predating ``chiral_symmetrised`` holds
#: ``chiral``.
FAN_MODELS = ("chiral_symmetrised", "chiral")


def run_models(session_dir: Path) -> list[str]:
    """Return the models a finished run holds checkpoints for.

    Re-renders read the models from the run, not from the study's current
    default list, so an archived run still re-renders after the default moves.

    Args:
        session_dir: A ``four_model_comparison.py`` or ``chiral_n_sweep.py``
            session directory.

    Returns:
        The names of the ``checkpoints/<model>/`` subdirectories that name a
        known preset, in the order of ``PRESETS``.
    """
    root = session_dir / "checkpoints"
    return [name for name in PRESETS if (root / name).is_dir()]


def comparison_checkpoints(
    session_dir: Path, models: Iterable[str]
) -> Iterator[tuple[EigenpairPreset, Path, Path]]:
    """Yield every checkpoint of a comparison run with its figure directory.

    Args:
        session_dir: A ``four_model_comparison.py`` session directory.
        models: The model names to walk, in order, such as :func:`run_models`.

    Yields:
        ``(preset, checkpoint, figure directory)`` for each
        ``checkpoints/<model>/**/seed_*.pt``, the budget sweep's included; the
        figure directory is the same path, without ``.pt``, under the active
        style's ``figures/`` directory (``style_dir``).
    """
    root = session_dir / "checkpoints"
    figures = style_dir(session_dir / "figures")
    for name in models:
        for checkpoint in sorted((root / name).glob("**/seed_*.pt")):
            rel = checkpoint.relative_to(root).with_suffix("")
            yield PRESETS[name], checkpoint, figures / rel


def ladder_delta(session_dir: Path, explicit: float | None = None) -> float:
    """Return the pairing a ladder run was trained with.

    Args:
        session_dir: A ``chiral_n_sweep.py`` session directory.
        explicit: A pairing from the caller, used only if the run recorded none.

    Returns:
        The first of: the ``delta`` column of the run's CSV (the ladder's, else
        the budget sweep's); the ``delta`` of the parameters in its ``run.log``;
        ``explicit``.

    Raises:
        ValueError: If the run recorded no pairing and none was given.
    """
    for name in (LADDER_CSV, BUDGET_CSV):
        csv_path = session_dir / name
        if csv_path.exists() and "delta" in (first := read_rows(csv_path)[0]):
            return float(first["delta"])
    log = session_dir / "run.log"
    if log.exists() and (
        found := re.search(
            r"Parameters registered:.*?'delta': ([-+0-9.eE]+)", log.read_text()
        )
    ):
        return float(found.group(1))
    if explicit is None:
        raise ValueError(
            f"{session_dir} records no pairing (no delta in its CSV or run.log); "
            "pass --delta"
        )
    return explicit


def ladder_checkpoints(
    session_dir: Path, models: Iterable[str], delta: float
) -> Iterator[tuple[EigenpairPreset, Path, Path]]:
    """Yield every checkpoint of a ladder run with its figure directory.

    Args:
        session_dir: A ``chiral_n_sweep.py`` session directory.
        models: The model names to walk, in order, such as :func:`run_models`.
        delta: The pairing the run was trained with, as :func:`ladder_delta`
            reads it; the checkpoint does not record it.

    Yields:
        ``(preset at that N and delta, checkpoint, figure directory)`` for each
        ``checkpoints/<model>/N<n>/**/seed_*.pt``, the budget sweep's included;
        the figure directory is the same path, without ``.pt``, under the
        active style's ``figures/`` directory (``style_dir``).
    """
    figures = style_dir(session_dir / "figures")
    for kind in models:
        root = session_dir / "checkpoints" / kind
        for ckpt in sorted(root.glob("N*/**/seed_*.pt")):
            rel = ckpt.relative_to(root).with_suffix("")
            preset = PRESETS[kind]
            problem = replace(
                preset.problem, n_sites=int(rel.parts[0][1:]), pairing=delta
            )
            yield replace(preset, problem=problem), ckpt, figures / kind / rel


def _held_models(session_dir: Path) -> list[str]:
    """Return :func:`run_models`.

    Args:
        session_dir: A comparison or ladder session directory.

    Returns:
        The models the session holds checkpoints for.

    Raises:
        ValueError: If the session holds none.
    """
    if not (models := run_models(session_dir)):
        raise ValueError(f"{session_dir} holds no model checkpoints")
    return models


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
        ``comparison/`` in the active style's ``figures/`` directory
        (``style_dir``); empty, with no directory made, when no model has
        top-level seeds, as in a budget-sweep session.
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
    if not adapters:
        return {}
    return save_comparison_figures(
        adapters,
        labels={name: PRESETS[name].figures.plot_label for name in adapters},
        hamiltonian=Problem().hamiltonian(),
        mu_grid=MU_GRID,
        out_dir=style_dir(session_dir / "figures") / "comparison",
        fan_model=next((name for name in FAN_MODELS if name in adapters), None),
        device=device,
    )


def rerender_run_figures(
    runs: Iterable[tuple[EigenpairPreset, Path, Path]], *, device: str = "cpu"
) -> list[Path]:
    """Redraw every checkpoint-derived figure of each run, in the active style.

    Args:
        runs: ``(preset, checkpoint, figure directory)`` per run, as for
            :func:`comparison_checkpoints`.
        device: Device for the model forward passes.

    Returns:
        The paths written: ``energy_sweep``, ``eigenvector_agreement``,
        ``wavefunctions`` and ``mu_reflection`` of each run, in the order of
        ``runs``. ``loss_history`` and ``probe_history`` need the training
        history, which a checkpoint does not hold, so they are not redrawn.
    """
    written: list[Path] = []
    for preset, checkpoint, out_dir in runs:
        spec = preset.figures
        paths = save_run_figures(
            adapter=load_adapter(preset, checkpoint, device=device),
            hamiltonian=preset.problem.hamiltonian(),
            mu_grid=MU_GRID,
            out_dir=out_dir,
            model_label=spec.plot_label,
            structural_fold=spec.structural_fold,
            device=device,
        )
        written.extend(paths.values())
    return written


def rerender_comparison(
    session_dir: Path, models: list[str] | None = None, *, device: str = "cpu"
) -> list[Path]:
    """Redraw every figure of a comparison run from its checkpoints.

    Args:
        session_dir: A ``four_model_comparison.py`` session directory.
        models: Model names to include, in plot order; ``None`` takes every
            model the run holds checkpoints for (:func:`run_models`).
        device: Device for the model forward passes.

    Returns:
        The per-seed figures (:func:`rerender_run_figures`), then the
        cross-model ones (:func:`render_comparison_figures`).

    Raises:
        ValueError: If the session holds no matching checkpoints.
    """
    models = models or _held_models(session_dir)
    runs = list(comparison_checkpoints(session_dir, models))
    if not runs:
        names = ", ".join(models)
        raise ValueError(f"{session_dir} has no matching checkpoints for {names}")
    written = rerender_run_figures(runs, device=device)
    cross = render_comparison_figures(session_dir, models=models, device=device)
    return [*written, *cross.values()]


def rerender_ladder(
    session_dir: Path, *, delta: float | None = None, device: str = "cpu"
) -> list[Path]:
    """Redraw every figure of a ladder run from its checkpoints and CSVs.

    Args:
        session_dir: A ``chiral_n_sweep.py`` session directory.
        delta: The pairing, for a run that recorded none (:func:`ladder_delta`).
        device: Device for the model forward passes.

    Returns:
        The per-seed figures (:func:`rerender_run_figures`), over every model
        the run holds checkpoints for, then the scaling figure if the run
        has a ladder CSV and the budget plateau if it has a budget CSV, both
        under the active style's ``figures/`` directory (``style_dir``).

    Raises:
        ValueError: If the session holds no models, or records no pairing.
    """
    models = _held_models(session_dir)
    delta = ladder_delta(session_dir, delta)
    runs = ladder_checkpoints(session_dir, models, delta)
    written = rerender_run_figures(runs, device=device)
    figures = style_dir(session_dir / "figures")
    if (ladder := session_dir / LADDER_CSV).exists():
        written.append(render_scaling_figure(ladder, figures, delta))
    if (budget := session_dir / BUDGET_CSV).exists():
        written.append(render_budget_plateau_figure(budget, figures))
    return written
