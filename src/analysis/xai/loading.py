"""Turn a completed comparison run's on-disk artefacts back into objects."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import mean

import torch


def read_comparison_errors(csv_path: str | Path) -> dict[str, dict[str, float]]:
    """Mean topological / trivial energy MAE per model from a comparison CSV.

    Args:
        csv_path: Path to the ``four_model_comparison.csv`` a comparison
            run wrote, or the run's session directory (in which case the
            file of that name inside it is used).

    Returns:
        A mapping from model name to ``{"topological": mae, "trivial":
        mae}``, each averaged over that model's seeds.
    """
    path = Path(csv_path)
    if path.is_dir():
        path = path / "four_model_comparison.csv"

    collected: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"topological": [], "trivial": []}
    )
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            collected[row["model"]]["topological"].append(
                float(row["e_mae_topological"])
            )
            collected[row["model"]]["trivial"].append(float(row["e_mae_trivial"]))
    return {
        model: {phase: mean(values) for phase, values in phases.items()}
        for model, phases in collected.items()
    }


def _seed_of(checkpoint: Path) -> int:
    """Return the seed of a ``seed_<s>.pt`` checkpoint."""
    return int(checkpoint.stem.removeprefix("seed_"))


def load_seed_checkpoints(
    build_model: Callable[[], torch.nn.Module],
    checkpoint_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> list[torch.nn.Module]:
    """Rebuild every ``seed_*.pt`` state dict in a directory.

    Args:
        build_model: Zero-argument factory returning a fresh model of the
            architecture the checkpoints were saved from.
        checkpoint_dir: Directory holding the ``seed_*.pt`` files.
        device: Device to place the rebuilt models on.

    Returns:
        One eval-mode model per checkpoint, in ascending numeric seed order
        (``seed_2`` before ``seed_10``). Empty if the directory holds no
        matching files.

    Raises:
        ValueError: If a ``seed_*.pt`` file's seed is not an integer.
    """
    checkpoints = Path(checkpoint_dir).glob("seed_*.pt")
    models: list[torch.nn.Module] = []
    for checkpoint in sorted(checkpoints, key=_seed_of):
        model = build_model()
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )
        model.to(device).eval()
        models.append(model)
    return models
