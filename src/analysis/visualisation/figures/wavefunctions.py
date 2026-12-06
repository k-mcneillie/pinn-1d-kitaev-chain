"""Wavefunction figures: density grids and waterfalls over ``mu``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..evaluation import (
    WavefunctionSweep,
)
from ..style import (
    CORAL,
    GOLD,
    INK,
    SLATE,
    TEAL,
    figure_size,
    finish_figure,
    font_size,
    use_style,
)
from .common import _density_heatmap


def plot_wavefunction_grid(
    sweep: WavefunctionSweep,
    *,
    hopping: float,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot particle/hole density profiles at each probe ``mu``, model vs exact.

    Two rows (particle, hole) by one column per probe ``mu``. In the
    topological columns (tagged ``rho/2``) both curves are already the
    gauge-invariant pair density -- a single eigenvector of the
    near-degenerate ``+-lambda_1`` pair is an arbitrary, often one-sided,
    member of the doublet -- so no separate overlay is needed.

    Args:
        sweep: A :class:`~analysis.visualisation.evaluation.WavefunctionSweep`,
            typically from
            :func:`analysis.visualisation.evaluation.sweep_wavefunction_grid`.
        hopping: The hopping amplitude ``t``, used to tag each column as
            topological or trivial.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The ``(2, len(probe_mus))``-panel figure.
    """
    use_style()
    n_probes = len(sweep.probe_mus)
    fig, axes = plt.subplots(
        2,
        n_probes,
        figsize=figure_size((3.0 * n_probes, 5.4), columns=min(n_probes, 2)),
        sharex=True,
        sharey="row",
    )
    if n_probes == 1:
        axes = axes[:, None]
    sites = sweep.sites

    rows = (
        ("particle", sweep.particle_exact, sweep.particle_pred),
        ("hole", sweep.hole_exact, sweep.hole_pred),
    )
    for col, mu in enumerate(sweep.probe_mus):
        is_topological = abs(mu) < 2 * hopping
        tag_colour = TEAL if is_topological else SLATE
        for row, (label, exact, pred) in enumerate(rows):
            ax = axes[row, col]
            ax.fill_between(sites, exact[col], color=INK, alpha=0.12, lw=0)
            ax.plot(sites, exact[col], color=INK, lw=1.8, label="exact")
            ax.plot(sites, pred[col], color=CORAL, lw=1.5, ls=(0, (3, 2)), label="PINN")
            for edge in (int(sites[0]), int(sites[-1])):
                ax.axvline(edge, color=GOLD, lw=1.0, alpha=0.6)
            if row == 0:
                title = rf"$\mu = {mu:+.1f}\,t$"
                if is_topological:
                    title += r"  ($\rho/2$)"
                ax.set_title(title, color=tag_colour)
            if col == 0:
                ax.set_ylabel(rf"$|\psi_n|^2$  ({label})")
            if row == 1:
                ax.set_xlabel("site $n$")

    axes[0, -1].legend(loc="upper right", fontsize=font_size(9))
    fig.suptitle(
        "Particle / hole probability density: model vs exact",
        y=1.02,
        fontsize=font_size(13),
        weight="bold",
    )
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_wavefunction_waterfall(
    sweep: WavefunctionSweep,
    *,
    hopping: float,
    model_label: str,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Image the particle and hole densities as model, exact and difference.

    See README.md, Design notes: plot_wavefunction_waterfall.

    Args:
        sweep: A
            :class:`~analysis.visualisation.evaluation.WavefunctionSweep`
            over a dense ``probe_mus`` grid (e.g. from
            :func:`analysis.visualisation.evaluation.sweep_wavefunctions`).
        hopping: The hopping amplitude ``t``, for the transition markers.
        model_label: Column title for the predicted panels.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The ``(2, 3)``-panel figure.
    """
    use_style()
    mu = np.asarray(sweep.probe_mus, dtype=float)

    rows = (
        (r"particle", sweep.particle_pred, sweep.particle_exact),
        (r"hole", sweep.hole_pred, sweep.hole_exact),
    )
    peak = float(
        max(
            sweep.particle_pred.max(),
            sweep.particle_exact.max(),
            sweep.hole_pred.max(),
            sweep.hole_exact.max(),
        )
    )

    # A robust shared ceiling for the two difference panels: a handful of
    # single-seed gauge stripes must not wash the colour scale out.
    diff_peak = float(
        max(
            np.percentile(np.abs(sweep.particle_pred - sweep.particle_exact), 99.0),
            np.percentile(np.abs(sweep.hole_pred - sweep.hole_exact), 99.0),
        )
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=figure_size((14, 7.2), columns=2),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    density_images: list[Any] = []
    diff_images: list[Any] = []
    for r, (sector, pred, exact) in enumerate(rows):
        difference = np.abs(pred - exact)
        panels = (
            (f"{model_label}", pred, "viridis", peak),
            ("exact", exact, "viridis", peak),
            (r"$|\,$model $-$ exact$\,|$", difference, "magma", diff_peak),
        )
        for c, (title, data, cmap, vmax) in enumerate(panels):
            ax = axes[r, c]
            image = _density_heatmap(
                ax, data, mu, hopping=hopping, cmap=cmap, vmax=vmax
            )
            (density_images if c < 2 else diff_images).append(image)
            if r == 0:
                ax.set_title(title)
            if r == 1:
                ax.set_xlabel(r"$\mu / t$")
        axes[r, 0].set_ylabel(f"{sector}\nsite $n$")

    fig.colorbar(
        density_images[-1],
        ax=axes[:, :2].ravel().tolist(),
        location="right",
        shrink=0.85,
        pad=0.015,
        label=r"$|\psi_n|^2$",
    )
    fig.colorbar(
        diff_images[-1],
        ax=axes[:, 2].ravel().tolist(),
        location="right",
        shrink=0.85,
        pad=0.015,
        label=r"absolute density error  $|\Delta\,|\psi_n|^2|$",
    )
    fig.suptitle(
        r"Particle / hole density $|\psi_n(\mu)|^2$",
        fontsize=font_size(13),
        weight="bold",
    )
    finish_figure(fig, save_path, dpi)
    return fig


def plot_pair_density_waterfall(
    sweep: WavefunctionSweep,
    *,
    hopping: float,
    model_label: str = "model",
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    r"""Image the gauge-invariant pair density over ``mu`` and site.

    The density is :math:`\rho_n(\mu) = |\psi^p_n|^2 + |\psi^h_n|^2`.

    See README.md, Design notes: plot_pair_density_waterfall.

    Args:
        sweep: A
            :class:`~analysis.visualisation.evaluation.WavefunctionSweep`
            over a dense ``probe_mus`` grid.
        hopping: The hopping amplitude ``t``, for the transition markers.
        model_label: Column title for the predicted panel.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The ``(1, 3)``-panel figure (model, exact, ``|model - exact|``).
    """
    use_style()
    mu = np.asarray(sweep.probe_mus, dtype=float)

    rho_pred = sweep.particle_pred + sweep.hole_pred
    rho_exact = sweep.particle_exact + sweep.hole_exact
    difference = np.abs(rho_pred - rho_exact)
    peak = float(max(rho_pred.max(), rho_exact.max()))
    diff_peak = float(np.percentile(difference, 99.0)) or float(difference.max() or 1.0)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=figure_size((14, 4.0), columns=2),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    panels = (
        (model_label, rho_pred, "viridis", peak),
        ("exact", rho_exact, "viridis", peak),
        (r"$|\,$model $-$ exact$\,|$", difference, "magma", diff_peak),
    )
    images: list[Any] = []
    for ax, (title, data, cmap, vmax) in zip(axes, panels, strict=True):
        images.append(
            _density_heatmap(ax, data, mu, hopping=hopping, cmap=cmap, vmax=vmax)
        )
        ax.set_title(title)
        ax.set_xlabel(r"$\mu / t$")
    axes[0].set_ylabel("site $n$")

    fig.colorbar(
        images[1],
        ax=list(axes[:2]),
        location="right",
        shrink=0.85,
        pad=0.015,
        label=r"$\rho_n = |\psi^p_n|^2 + |\psi^h_n|^2$",
    )
    fig.colorbar(
        images[2],
        ax=[axes[2]],
        location="right",
        shrink=0.85,
        pad=0.015,
        label=r"absolute error  $|\Delta\rho_n|$",
    )
    fig.suptitle(
        r"Gauge-invariant pair density $\rho_n(\mu)$",
        fontsize=font_size(13),
        weight="bold",
    )
    finish_figure(fig, save_path, dpi)
    return fig
