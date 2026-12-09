"""The study's presets and the train-save-score cycle, shared by both scripts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from sesh import Session

from analysis import save_figures
from analysis.visualisation import style_dir
from kitaev import EigenpairModel
from siren_lowest import (
    Chiral,
    ChiralSymmetrised,
    EigenpairPreset,
    Nambu,
    SemiSupervised,
    Structural,
)
from trainkit import Run, load_checkpoint, save_checkpoint, train

__all__ = ["PRESETS", "load_adapter", "train_and_save"]

#: The four models at the study's defaults, keyed by name in the study's order,
#: then the plain ``chiral`` model and the ablation control, which ``--models``
#: accepts but no default runs.
PRESETS: dict[str, EigenpairPreset] = {
    preset.name: preset
    for preset in (
        SemiSupervised(),
        Nambu(),
        Structural(),
        ChiralSymmetrised(),
        Chiral(),
        Chiral(
            name="chiral_fsm_only",
            consistency_weight=0.0,
            figures=replace(Chiral().figures, plot_label="chiral PINN (FSM only)"),
        ),
    )
}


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

    Args:
        preset: The preset the checkpoint was trained from, at the same problem.
        checkpoint: A state dict written by :func:`trainkit.save_checkpoint`.
        device: Device for the model and its adapter.

    Returns:
        ``preset.adapt`` of the loaded model, in eval mode, on ``device``.
    """
    return preset.adapt(load_checkpoint(preset, checkpoint, device=device)).to(device)
