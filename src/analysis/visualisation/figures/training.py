"""Training-history figures: the loss components and the probe metrics."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from trainkit import TrainingHistory

from ..style import (
    CORAL,
    GOLD,
    INK,
    SLATE,
    TEAL,
    figure_size,
    finish_figure,
    mark_phase_split,
    use_style,
)

_COMPONENT_COLOURS = (INK, TEAL, GOLD, CORAL, SLATE)


def plot_loss_history(
    history: TrainingHistory,
    *,
    component_keys: Sequence[str],
    weight_key: str | None = None,
    split_epoch: int | None = None,
    floor_value: float | None = None,
    total_title: str = "Total loss",
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot total train/val loss and the individual loss components.

    Args:
        history: A populated history containing ``"train_loss"`` (and,
            if validation ran, ``"val_loss"``) plus one ``"train_{key}"``
            series per entry in ``component_keys``.
        component_keys: Loss-component names to draw on the right panel,
            e.g. ``["fsm", "var"]`` or ``["e", "psi", "res", "ph"]``.
            Missing series are skipped rather than raising.
        weight_key: Optional annealing-weight series (without the
            ``"train_"`` prefix), e.g. ``"pin_wt"`` or ``"physics_wt"``,
            drawn on a secondary right-hand axis.
        split_epoch: If given, the AdamW -> L-BFGS hand-over epoch, marked
            on both panels.
        floor_value: If given, a horizontal reference on the components
            panel marking the analytic lower bound the folded-spectrum
            term approaches (see
            :func:`analysis.visualisation.evaluation.fsm_convergence_floor`).
            Makes "flat sits on the line, so it converged rather than
            stalled" legible.
        total_title: Title for the left panel.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The two-panel figure (total loss; components).
    """
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=figure_size((12, 4.2), columns=2))

    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], color=INK, lw=1.8, label="train")
    if "val_loss" in history:
        axes[0].plot(
            epochs,
            history["val_loss"],
            color=CORAL,
            lw=1.4,
            ls=(0, (3, 2)),
            label="val",
        )
    axes[0].set_yscale("log")
    axes[0].set_title(total_title)
    axes[0].set_xlabel("epoch")
    if split_epoch is not None:
        mark_phase_split(axes[0], split_epoch)
    axes[0].legend()

    for key, colour in zip(
        component_keys, itertools.cycle(_COMPONENT_COLOURS), strict=False
    ):
        series_key = f"train_{key}"
        if series_key not in history:
            continue
        series = history[series_key]
        axes[1].plot(range(1, len(series) + 1), series, color=colour, lw=1.6, label=key)
    if floor_value is not None:
        axes[1].axhline(
            floor_value,
            color=SLATE,
            lw=1.2,
            ls=(0, (1, 1)),
            label="analytic floor (fsm)",
        )
    axes[1].set_yscale("log")
    axes[1].set_title("Components")
    axes[1].set_xlabel("epoch")

    if weight_key is not None and f"train_{weight_key}" in history:
        weight_axis = axes[1].twinx()
        series = history[f"train_{weight_key}"]
        weight_axis.plot(
            range(1, len(series) + 1), series, color=SLATE, lw=1.0, ls=(0, (1, 1))
        )
        weight_axis.set_ylabel(weight_key, color=SLATE)
        weight_axis.set_ylim(-0.05, 1.05)
        weight_axis.tick_params(axis="y", colors=SLATE)
        weight_axis.grid(False)

    if split_epoch is not None:
        mark_phase_split(axes[1], split_epoch)
    axes[1].legend(loc="lower left")

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_probe_history(
    history: TrainingHistory,
    *,
    split_epoch: int | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot the probe's physical errors against epoch.

    Args:
        history: A history populated by
            :class:`~siren_lowest.BdGEvaluationProbe`, i.e.
            carrying ``probe_epoch`` and the ``probe_*`` error series.
        split_epoch: If given, the AdamW -> L-BFGS hand-over epoch.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The two-panel figure (energy / edge-weight error; subspace
        infidelity).
    """
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=figure_size((12, 4.2), columns=2))
    probe_epoch = np.asarray(history["probe_epoch"])

    axes[0].plot(
        probe_epoch,
        history["probe_e_mae_topological"],
        color=TEAL,
        lw=1.8,
        marker="o",
        ms=3,
        label="energy MAE, topological",
    )
    axes[0].plot(
        probe_epoch,
        history["probe_e_mae_trivial"],
        color=SLATE,
        lw=1.8,
        marker="o",
        ms=3,
        label="energy MAE, trivial",
    )
    axes[0].plot(
        probe_epoch,
        history["probe_edge_mae"],
        color=CORAL,
        lw=1.8,
        marker="s",
        ms=3,
        label="edge-weight MAE",
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Energy and edge-weight error vs epoch")
    axes[0].set_xlabel("epoch")
    if split_epoch is not None:
        mark_phase_split(axes[0], split_epoch)
    axes[0].legend()

    axes[1].plot(
        probe_epoch,
        history["probe_subspace_infidelity"],
        color=INK,
        lw=1.8,
        marker="o",
        ms=3,
        label="mean",
    )
    axes[1].plot(
        probe_epoch,
        history["probe_subspace_infidelity_max"],
        color=CORAL,
        lw=1.4,
        ls=(0, (3, 2)),
        marker="s",
        ms=3,
        label="max",
    )
    axes[1].set_yscale("log")
    axes[1].set_title(r"Eigenvector subspace infidelity $1 - \|P\,\psi_{\rm pred}\|$")
    axes[1].set_xlabel("epoch")
    if split_epoch is not None:
        mark_phase_split(axes[1], split_epoch)
    axes[1].legend()

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig
