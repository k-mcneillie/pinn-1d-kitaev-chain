"""The study's chain, presets and run artefacts, shared by both scripts.

See README.md; the presets are described in ``src/siren_lowest/presets/README.md``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from sesh import Session

from analysis import save_figures
from analysis.visualisation import style_dir
from kitaev import EigenpairModel, Problem
from siren_lowest import (
    Chiral,
    ChiralSymmetrised,
    EigenpairPreset,
    Nambu,
    SemiSupervised,
    Structural,
)
from siren_lowest.presets.defaults import MU_GRID, SMOKE_TWO_PHASE, study_two_phase
from trainkit import Run, TwoPhaseConfig, train

__all__ = [
    "DELTA",
    "MU_GRID",
    "PRESETS",
    "PROBLEM",
    "TRANSITION",
    "N",
    "T",
    "add_float64_flag",
    "base_schedule",
    "load_adapter",
    "open_session",
    "run_dtype",
    "save_checkpoint",
    "study_presets",
    "train_and_save",
    "write_csv",
]

#: The study's chain, the presets' default problem.
PROBLEM = Problem()
N = PROBLEM.n_sites
T = PROBLEM.hopping
DELTA = PROBLEM.pairing
TRANSITION = PROBLEM.transition

#: The four models at the study's defaults, keyed by name in the study's order,
#: then the ablation controls, which ``--models`` accepts but no default runs.
PRESETS: dict[str, EigenpairPreset] = {
    preset.name: preset
    for preset in (
        SemiSupervised(),
        Nambu(),
        Structural(),
        Chiral(),
        ChiralSymmetrised(),
    )
}


def study_presets(smoke: bool) -> dict[str, EigenpairPreset]:
    """Return every preset at its run-of-record budget, or at the smoke budget.

    Args:
        smoke: Whether to apply the smoke budget.

    Returns:
        The presets by name, in the study's order.
    """
    return {name: p.smoke() if smoke else p for name, p in PRESETS.items()}


def base_schedule(smoke: bool) -> TwoPhaseConfig:
    """Return the shared schedule at the study's AdamW budget, or its smoke copy.

    Args:
        smoke: Whether to apply the smoke budget.

    Returns:
        The schedule a budget sweep varies and the ``adam_epochs`` a run logs.
    """
    tp = study_two_phase()
    return replace(tp, **SMOKE_TWO_PHASE) if smoke else tp


def add_float64_flag(parser: argparse.ArgumentParser) -> None:
    """Add the ``--float64`` switch both scripts share; read it with :func:`run_dtype`.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument(
        "--float64",
        action="store_true",
        help=(
            "train and evaluate in double precision, on the CPU; needed once "
            "the selecting signal falls below the fp32 floor (N >~ 20)."
        ),
    )


def run_dtype(float64: bool) -> torch.dtype:
    """Return the training and evaluation dtype the ``--float64`` switch selects.

    Args:
        float64: The parsed ``--float64`` flag.

    Returns:
        ``torch.float64`` if set, else ``torch.float32``.
    """
    return torch.float64 if float64 else torch.float32


def open_session(name: str) -> Session:
    """Open a ``sesh`` session under the repository's ``results/logs``.

    Args:
        name: The session name, the suffix of its timestamped directory.

    Returns:
        The open session, with MLflow disabled.
    """
    root = Path(__file__).resolve().parents[2] / "results" / "logs"
    return Session(name=name, output_root=root, enable_mlflow=False)


def save_checkpoint(run: Run[Any], *path: str) -> Path:
    """Save a run's final weights to ``checkpoints/<path...>/seed_<seed>.pt``.

    Args:
        run: The trained run; its session sets the root directory.
        *path: Path segments under ``checkpoints/``, for example the model name.

    Returns:
        The path of the written state dict.
    """
    checkpoint = run.session.path("checkpoints", *path) / f"seed_{run.seed}.pt"
    torch.save(run.model.state_dict(), checkpoint)
    return checkpoint


def train_and_save(
    preset: EigenpairPreset,
    seed: int,
    *,
    session: Session,
    path: tuple[str, ...],
    model_label: str | None = None,
    **train_kwargs: Any,
) -> tuple[Run[EigenpairPreset], EigenpairModel]:
    """Train one preset, then save its checkpoint and its standard figures.

    Args:
        preset: The model to train.
        seed: Random seed for the run.
        session: The session the run logs to.
        path: Segments under ``checkpoints/`` and the active style's
            ``figures/`` directory (:func:`style_dir`) for this run's
            artefacts; the figures go one level further, into ``seed_<seed>``.
        model_label: Legend label of the figures; the preset's by default.
        **train_kwargs: Passed on to :func:`trainkit.train`.

    Returns:
        ``(run, adapter)``: the trained run and its eigenpair model on ``run.device``.
    """
    run = train(preset, seed=seed, session=session, **train_kwargs)
    save_checkpoint(run, *path)
    out_dir = style_dir(session.path("figures")).joinpath(*path, f"seed_{seed}")
    save_figures(run, out_dir, model_label=model_label)
    return run, preset.adapt(run.model).to(run.device)


def load_adapter(
    preset: EigenpairPreset, checkpoint: Path, *, device: str = "cpu"
) -> EigenpairModel:
    """Rebuild a checkpointed model in its own dtype, as an eigenpair model.

    The model is cast to the dtype of the checkpoint's first tensor before
    loading, since ``load_state_dict`` would otherwise silently downcast a
    float64 checkpoint.

    Args:
        preset: The preset the checkpoint was trained from, at the same problem.
        checkpoint: A state dict written by :func:`save_checkpoint`.
        device: Device for the model and its adapter.

    Returns:
        ``preset.adapt`` of the loaded model, in eval mode, on ``device``.
    """
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    dtype = next(iter(state.values())).dtype
    model = preset.build_model().to(device=device, dtype=dtype)
    model.load_state_dict(state)
    model.eval()
    return preset.adapt(model).to(device)


def write_csv(rows: list[dict], path: Path) -> None:
    """Write ``rows`` as a CSV, creating the parent directory if absent.

    Args:
        rows: Rows sharing the keys of the first, which become the header.
        path: Where to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
