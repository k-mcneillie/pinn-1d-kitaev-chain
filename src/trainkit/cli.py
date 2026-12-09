"""The command-line flags every training script shares."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, Self

import torch

__all__ = ["add_run_flags", "run_dtype", "smoke_scope"]


class _Smokable(Protocol):
    """A preset that can shrink itself to a wiring-check budget."""

    def smoke(self) -> Self:
        """Return a copy at the smoke budget."""
        ...


def add_run_flags(parser: argparse.ArgumentParser) -> None:
    """Add ``--float64``, ``--smoke`` and ``--output-root``.

    Read ``--float64`` with :func:`run_dtype` and ``--smoke`` with
    :func:`smoke_scope`.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument(
        "--float64",
        action="store_true",
        help=(
            "train and evaluate in double precision, on the CPU; needed once "
            "the selecting signal falls below the fp32 floor (N >~ 20)"
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="every preset at its smoke budget and the first seed only",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        metavar="DIR",
        help="directory the session is created in (default: results/logs)",
    )


def run_dtype(float64: bool) -> torch.dtype:
    """Return the training and evaluation dtype the ``--float64`` switch selects.

    Args:
        float64: The parsed ``--float64`` flag.

    Returns:
        ``torch.float64`` if set, else ``torch.float32``.
    """
    return torch.float64 if float64 else torch.float32


def smoke_scope[P: _Smokable](
    presets: Mapping[str, P], seeds: Sequence[int], *, smoke: bool
) -> tuple[dict[str, P], list[int]]:
    """Apply the ``--smoke`` flag to a script's presets and seeds.

    Args:
        presets: The presets by name, at their run-of-record budgets.
        seeds: The requested seeds.
        smoke: The parsed ``--smoke`` flag.

    Returns:
        With ``smoke``, every preset at its smoke budget and the first seed
        only; otherwise the presets and seeds unchanged.
    """
    if not smoke:
        return dict(presets), list(seeds)
    return {name: p.smoke() for name, p in presets.items()}, list(seeds)[:1]
