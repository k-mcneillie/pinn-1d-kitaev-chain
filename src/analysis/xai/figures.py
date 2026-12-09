"""Figures for the interpretability pipeline, in the shared house style."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from analysis.visualisation.evaluation import shared_transition
from analysis.visualisation.style import (
    CORAL,
    INK,
    SERIES_COLOURS,
    SLATE,
    TEAL,
    figure_size,
    finish_figure,
    font_size,
    mark_transition,
    use_style,
)

from .conditioning import ConditioningSweep
from .dispersion import SeedDispersion
from .internalisation import InternalisationProfile
from .residual_field import ResidualField


def plot_transparency_axis(
    profiles: Sequence[InternalisationProfile],
    errors: Mapping[str, Mapping[str, float]],
    *,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot accuracy against the amount of structure internalised.

    Args:
        profiles: One :class:`~analysis.xai.internalisation.InternalisationProfile`
            per model.
        errors: A mapping from model name to a mapping with at least the
            keys ``"topological"`` and ``"trivial"``, each an energy MAE.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        A two-panel figure, trivial-phase and topological-phase energy
        error against the number of structural guarantees.
    """
    use_style()
    ordered = sorted(profiles, key=lambda p: p.n_structural)
    x = [p.n_structural for p in ordered]

    fig, axes = plt.subplots(1, 2, figsize=figure_size((12, 4.6), columns=2))
    for ax, phase, title in (
        (axes[0], "trivial", "Trivial-phase energy MAE"),
        (axes[1], "topological", "Topological-phase energy MAE"),
    ):
        y = [errors[p.name][phase] for p in ordered]
        ax.plot(x, y, color=SLATE, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.scatter(x, y, color=CORAL, s=60, zorder=2)
        for profile, xi, yi in zip(ordered, x, y, strict=True):
            ax.annotate(
                profile.name,
                (xi, yi),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=font_size(9),
                color=INK,
            )
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("properties guaranteed by construction")
        ax.set_ylabel("energy MAE")
        ax.set_xticks(sorted(set(x)))

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_conditioning(
    sweeps: Sequence[ConditioningSweep],
    *,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot the residual-operator condition number and gap against ``mu``.

    Args:
        sweeps: One :class:`~analysis.xai.conditioning.ConditioningSweep` per
            basis.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        A two-panel figure, condition number and smallest gap against
        ``mu``.

    Raises:
        ValueError: If the sweeps differ in ``transition``.
    """
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=figure_size((12, 4.4), columns=2))
    mu_max = max(float(np.abs(s.mu).max()) for s in sweeps)
    two_sided = min(float(s.mu.min()) for s in sweeps) < 0
    transition = shared_transition(s.transition for s in sweeps)

    for ax, attr, title in (
        (
            axes[0],
            "condition_number",
            r"Residual condition number $\sigma_{\max}/\sigma_{\min}$",
        ),
        (axes[1], "sigma_min", r"Smallest residual gap $\sigma_{\min}$"),
    ):
        mark_transition(ax, transition=transition, mu_max=mu_max, two_sided=two_sided)
        for sweep, colour in zip(sweeps, SERIES_COLOURS, strict=False):
            ax.plot(
                sweep.mu, getattr(sweep, attr), color=colour, lw=1.8, label=sweep.basis
            )
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel(r"$\mu / t$")
        ax.legend()

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_seed_dispersion(
    dispersion: SeedDispersion,
    *,
    model_label: str,
    ylim: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot how far one model's predictions move across seeds, against ``mu``.

    Args:
        dispersion: The result of
            :func:`analysis.xai.dispersion.sweep_seed_dispersion`.
        model_label: A short name for the model, used in the title.
        ylim: Optional ``(low, high)`` limits for the shared log axis.
            Pass the same tuple to every model's plot so the panels are
            visually comparable; the section's claim is about relative
            magnitude, which auto-scaled axes hide. ``None`` lets
            matplotlib scale to this model's data.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        A single-axis figure with the density, energy and edge-weight
        spreads overlaid on a log scale.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((9, 4.6), columns=1))
    mu_max = float(np.abs(dispersion.mu).max())
    two_sided = bool(dispersion.mu.min() < 0)
    mark_transition(
        ax, transition=dispersion.transition, mu_max=mu_max, two_sided=two_sided
    )

    ax.plot(
        dispersion.mu,
        dispersion.density_std_max,
        color=INK,
        lw=1.8,
        label="site density, max over sites",
    )
    ax.plot(
        dispersion.mu,
        dispersion.density_std_mean,
        color=TEAL,
        lw=1.6,
        label="site density, mean over sites",
    )
    ax.plot(
        dispersion.mu,
        dispersion.edge_weight_std,
        color=CORAL,
        lw=1.6,
        ls=(0, (4, 2)),
        label="edge weight",
    )
    ax.plot(
        dispersion.mu,
        dispersion.energy_std,
        color=SLATE,
        lw=1.4,
        ls=(0, (1, 1)),
        label="energy",
    )
    ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title(
        f"Cross-seed prediction spread, {model_label} ({dispersion.n_seeds} seeds)"
    )
    ax.set_xlabel(r"$\mu / t$")
    ax.set_ylabel("standard deviation across seeds")
    ax.legend()

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_residual_field(
    fields: Sequence[ResidualField],
    *,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Overlay the models' per-``mu`` physics residuals, median and range.

    Each model contributes a median line over its seeds and a shaded band
    spanning the smallest-to-largest residual across seeds. A single-seed
    field has an invisible band.

    Args:
        fields: One :class:`~analysis.xai.residual_field.ResidualField` per
            model.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        A single-axis figure with one residual curve per model on a log
        scale.

    Raises:
        ValueError: If the fields differ in ``transition``.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((9, 4.6), columns=1))
    mu_max = max(float(np.abs(f.mu).max()) for f in fields)
    two_sided = min(float(f.mu.min()) for f in fields) < 0
    transition = shared_transition(f.transition for f in fields)
    mark_transition(ax, transition=transition, mu_max=mu_max, two_sided=two_sided)

    for field, colour in zip(fields, SERIES_COLOURS, strict=False):
        band_label = (
            field.label
            if field.n_seeds == 1
            else f"{field.label} ({field.n_seeds} seeds)"
        )
        ax.fill_between(
            field.mu,
            field.residual_min,
            field.residual_max,
            color=colour,
            alpha=0.15,
            lw=0,
        )
        ax.plot(field.mu, field.residual_median, color=colour, lw=1.8, label=band_label)
    ax.set_yscale("log")
    ax.set_title("Per-collocation-point physics residual, median over seeds")
    ax.set_xlabel(r"$\mu / t$")
    ax.set_ylabel("residual")
    ax.legend()

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig
