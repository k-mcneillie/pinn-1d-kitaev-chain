"""The files a run leaves behind: its session, checkpoints and CSV rows."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from sesh import Session

from .preset import Preset, Run, default_dtype, default_output_root

__all__ = ["load_checkpoint", "open_session", "save_checkpoint", "write_csv"]


def open_session(name: str, *, output_root: str | Path | None = None) -> Session:
    """Open a ``sesh`` session with MLflow disabled.

    Args:
        name: The session name, the suffix of its timestamped directory.
        output_root: Where the session directory is created. Defaults to
            :func:`~trainkit.preset.default_output_root`.

    Returns:
        The open session.
    """
    return Session(
        name=name,
        output_root=Path(output_root or default_output_root()),
        enable_mlflow=False,
    )


def save_checkpoint(run: Run[Any], *path: str) -> Path:
    """Save a run's final weights to ``checkpoints/<path...>/seed_<seed>.pt``.

    Args:
        run: The trained run; its session sets the root directory.
        *path: Path segments under ``checkpoints/``, for example the model name.

    Returns:
        The path of the written state dict.
    """
    directory: Path = run.session.path("checkpoints", *path)
    checkpoint = directory / f"seed_{run.seed}.pt"
    torch.save(run.model.state_dict(), checkpoint)
    return checkpoint


def load_checkpoint(
    preset: Preset, checkpoint: Path, *, device: str = "cpu"
) -> torch.nn.Module:
    """Rebuild a checkpointed model in its own dtype.

    The model is built in the dtype of the checkpoint's first tensor, since
    ``load_state_dict`` would otherwise silently downcast a float64 checkpoint.

    Args:
        preset: The preset the checkpoint was trained from, at the same problem.
        checkpoint: A state dict written by :func:`save_checkpoint`.
        device: Device for the model.

    Returns:
        ``preset.build_model()`` with the weights loaded, in eval mode, on
        ``device``.
    """
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    with default_dtype(next(iter(state.values())).dtype):
        model = preset.build_model()
    model.to(device)
    model.load_state_dict(state)
    return model.eval()


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Write ``rows`` as a CSV, creating the parent directory if absent.

    Args:
        rows: Rows sharing the keys of the first, which become the header.
        path: Where to write.

    Raises:
        ValueError: If ``rows`` is empty, so there is no header to write.
    """
    if not rows:
        raise ValueError(f"cannot write {path}: no rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
