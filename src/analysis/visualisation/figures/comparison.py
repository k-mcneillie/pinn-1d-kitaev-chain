"""The headline figure comparing the energy error of several models."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..evaluation import (
    ModelErrorBand,
    shared_transition,
)
from ..style import (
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
from .common import _rolling_median


def plot_model_comparison(
    bands: Sequence[ModelErrorBand],
    *,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Overlay every model's energy error vs ``mu`` plus a trivial/topological bar.

    The headline comparison figure: the left panel makes the
    trivial-phase gap between the models legible at a glance, the right
    panel reduces it to two numbers per model with the per-seed spread
    scattered over the bars.

    Args:
        bands: One
            :class:`~analysis.visualisation.evaluation.ModelErrorBand` per
            model, all on the same ``mu`` grid.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The two-panel figure (error vs ``mu``; MAE bars).

    Raises:
        ValueError: If the bands differ in ``transition``.
    """
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=figure_size((13, 4.6), columns=2))
    colours = list(itertools.islice(itertools.cycle(SERIES_COLOURS), len(bands)))

    mu_max = max(float(np.abs(b.mu).max()) for b in bands)
    two_sided = min(float(b.mu.min()) for b in bands) < 0
    transition = shared_transition(b.transition for b in bands)
    mark_transition(axes[0], transition=transition, mu_max=mu_max, two_sided=two_sided)
    floor = min(float(b.abs_error_lo[b.abs_error_lo > 0].min()) for b in bands)
    for band, colour in zip(bands, colours, strict=True):
        axes[0].fill_between(
            band.mu,
            band.abs_error_lo,
            band.abs_error_hi,
            color=colour,
            alpha=0.15,
            lw=0,
        )
        label = f"{band.label} ({band.n_seeds} seeds)"
        axes[0].plot(
            band.mu,
            _rolling_median(band.abs_error_median),
            color=colour,
            lw=1.7,
            label=label,
        )
    axes[0].set_yscale("log")
    # Follow the data down: the chiral model reaches a few 1e-8 in the
    # trivial phase, well below the old fixed 5e-7 clamp, which cropped its
    # median line and IQR band at the axis edge.
    axes[0].set_ylim(bottom=max(floor * 0.5, 1e-8))
    axes[0].set_title(
        r"$|E_{\rm pred} - E_{\rm exact}|(\mu)$: median, IQR band over seeds"
    )
    axes[0].set_xlabel(r"$\mu / t$")
    axes[0].set_ylabel("absolute energy error")
    axes[0].legend(loc="upper center", fontsize=font_size(9))

    x = np.arange(len(bands))
    width = 0.38
    rng = np.random.default_rng(0)
    for offset, phase, attr in (
        (-width / 2, "trivial", "mae_trivial"),
        (+width / 2, "topological", "mae_topological"),
    ):
        phase_colour = SLATE if phase == "trivial" else TEAL
        medians = [float(np.median(getattr(b, attr))) for b in bands]
        axes[1].bar(
            x + offset,
            medians,
            width,
            color=phase_colour,
            alpha=0.5,
            edgecolor=phase_colour,
            lw=0.8,
            label=f"{phase} (median)",
        )
        for i, band in enumerate(bands):
            seeds = np.asarray(getattr(band, attr))
            jitter = (rng.random(seeds.size) - 0.5) * width * 0.6
            axes[1].scatter(
                np.full(seeds.size, x[i] + offset) + jitter,
                seeds,
                s=16,
                color=INK,
                zorder=3,
            )
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([b.label for b in bands], rotation=20, ha="right")
    axes[1].set_ylabel("energy MAE")
    axes[1].set_title("Energy MAE by phase (points are seeds)")
    axes[1].legend(fontsize=font_size(9))

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig
