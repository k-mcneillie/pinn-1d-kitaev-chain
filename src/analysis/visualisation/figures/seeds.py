"""Seed-ensemble figures: density maps, slices and the edge-weight envelope."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..evaluation import (
    SeedDensitySweep,
)
from ..style import (
    CORAL,
    INK,
    TEAL,
    figure_size,
    finish_figure,
    font_size,
    mark_transition,
    seed_colours,
    use_style,
)
from .common import _density_heatmap, _legend_below

_DEFAULT_SLICE_MUS_IN_T = (0.0, 0.6, 1.4, 2.6)


def plot_seed_density_dispersion_maps(
    sweep: SeedDensitySweep,
    *,
    hopping: float,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    r"""Image the inter-seed spread of one model's site density, two ways.

    See README.md, Design notes: plot_seed_density_dispersion_maps.

    Args:
        sweep: A
            :class:`~analysis.visualisation.evaluation.SeedDensitySweep`
            with two or more seeds.
        hopping: The hopping amplitude ``t``, for the transition markers.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The ``(2, 1)``-panel figure.
    """
    use_style()
    mu = np.asarray(sweep.mu, dtype=float)

    raw_std = sweep.raw_density_std()
    pair_std = sweep.pair_density_std()
    vmax = float(np.percentile(np.concatenate([raw_std, pair_std]), 99.0)) or 1.0

    fig, axes = plt.subplots(
        2,
        1,
        figsize=figure_size((11, 6.4), columns=2),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    panels = (
        (r"raw $|\psi^p_n|^2 + |\psi^h_n|^2$", raw_std),
        (r"gauge-invariant $\rho_n/2$", pair_std),
    )
    images: list[Any] = []
    for ax, (title, data) in zip(axes, panels, strict=True):
        images.append(
            _density_heatmap(ax, data, mu, hopping=hopping, cmap="magma", vmax=vmax)
        )
        ax.set_title(title)
        ax.set_ylabel("site $n$")
    axes[1].set_xlabel(r"$\mu / t$")

    fig.colorbar(
        images[0],
        ax=list(axes),
        location="right",
        shrink=0.9,
        pad=0.015,
        label="std across seeds",
    )
    fig.suptitle(
        f"Cross-seed spread of the site density — {sweep.model_label} "
        f"({sweep.n_seeds} seeds)",
        fontsize=font_size(13),
        weight="bold",
    )
    finish_figure(fig, save_path, dpi)
    return fig


def plot_seed_density_slices(
    sweep: SeedDensitySweep,
    *,
    hopping: float,
    mu_values_in_t: Sequence[float] = _DEFAULT_SLICE_MUS_IN_T,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    r"""Per-seed site-density profiles at a few fixed ``mu``, three rows.

    See README.md, Design notes: plot_seed_density_slices.

    Args:
        sweep: A
            :class:`~analysis.visualisation.evaluation.SeedDensitySweep`.
        hopping: The hopping amplitude ``t``.
        mu_values_in_t: Slice positions in units of ``t``; the nearest
            available grid point is used for each.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The ``(3, len(mu_values_in_t))``-panel figure.
    """
    use_style()
    mu = np.asarray(sweep.mu, dtype=float)
    sites = np.asarray(sweep.sites)
    targets = [v * hopping for v in mu_values_in_t]
    idxs = [int(np.argmin(np.abs(mu - t))) for t in targets]
    colours = seed_colours(sweep.n_seeds)

    topological = np.abs(mu) < 2 * hopping
    # Particle/hole rows: reference is rho_n/2 inside the phase (a single
    # representative is arbitrary there) and the lowest eigenvector's own
    # density outside it. The pair-density row is rho_n/2 everywhere.
    particle_ref = np.where(
        topological[:, None], sweep.pair_particle_exact, sweep.raw_particle_exact
    )
    hole_ref = np.where(
        topological[:, None], sweep.pair_hole_exact, sweep.raw_hole_exact
    )
    rows = (
        (
            r"particle $|\psi^p_n|^2$" + "\n(raw, per seed)",
            sweep.raw_particle,
            particle_ref,
        ),
        (r"hole $|\psi^h_n|^2$" + "\n(raw, per seed)", sweep.raw_hole, hole_ref),
        (
            r"pair density $\rho_n/2$" + "\n(gauge-invariant, per seed)",
            sweep.pair_particle + sweep.pair_hole,
            sweep.pair_particle_exact + sweep.pair_hole_exact,
        ),
    )

    fig, axes = plt.subplots(
        3,
        len(idxs),
        figsize=figure_size((3.3 * len(idxs), 8.2), columns=min(len(idxs), 2)),
        sharex=True,
        sharey="row",
        layout="constrained",
        squeeze=False,
    )
    for c, i in enumerate(idxs):
        phase = "topological" if topological[i] else "trivial"
        axes[0, c].set_title(
            f"$\\mu = {mu[i]:+.2f}\\,t$\n({phase})", fontsize=font_size(10)
        )
        for r, (_, per_seed, exact) in enumerate(rows):
            ax = axes[r, c]
            ax.fill_between(
                sites,
                exact[i],
                color=INK,
                alpha=0.14,
                lw=0,
                label="exact" if (r, c) == (0, 0) else None,
            )
            for s in range(sweep.n_seeds):
                ax.plot(
                    sites,
                    per_seed[s, i],
                    color=colours[s],
                    lw=1.2,
                    label=f"seed {s}" if (r, c) == (0, 0) else None,
                )
            ax.grid(True, alpha=0.3)
    for r, (label, _, _) in enumerate(rows):
        axes[r, 0].set_ylabel(label, fontsize=font_size(9))
    for c in range(len(idxs)):
        axes[-1, c].set_xlabel("site $n$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=min(6, sweep.n_seeds + 1),
        fontsize=font_size(8),
        frameon=False,
        **_legend_below(),
    )
    fig.suptitle(
        f"Per-seed site density at fixed $\\mu$ — {sweep.model_label} "
        f"({sweep.n_seeds} seeds)",
        fontsize=font_size(13),
        weight="bold",
    )
    finish_figure(fig, save_path, dpi)
    return fig


def plot_seed_edge_weight_envelope(
    sweeps: Sequence[SeedDensitySweep],
    *,
    hopping: float,
    n_edge_sites: int = 2,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    r"""Cross-seed envelope of the left-end weight, raw vs gauge-invariant.

    See README.md, Design notes: plot_seed_edge_weight_envelope.

    Args:
        sweeps: One
            :class:`~analysis.visualisation.evaluation.SeedDensitySweep`
            per model, in plot order.
        hopping: The hopping amplitude ``t``.
        n_edge_sites: Sites counted at the left end of the chain.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The figure, one panel per model.
    """
    use_style()
    sweeps = list(sweeps)
    n = len(sweeps)
    ncols = min(n, 2)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figure_size((6.6 * ncols, 3.6 * nrows), columns=ncols),
        sharex=True,
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    flat = axes.ravel()
    left = np.arange(n_edge_sites)
    for ax, sweep in zip(flat, sweeps, strict=False):
        mu = np.asarray(sweep.mu, dtype=float)
        mu_max = float(np.abs(mu).max())
        for which, colour, name in (
            ("raw", CORAL, "raw sectors"),
            ("pair", TEAL, r"gauge-invariant $\rho_n/2$"),
        ):
            ew = sweep.edge_weight(which, n_edge_sites=n_edge_sites, end="left")
            ax.fill_between(
                mu,
                ew.min(axis=0),
                ew.max(axis=0),
                color=colour,
                alpha=0.25,
                lw=0,
                label=f"{name} (seed range)",
            )
            ax.plot(mu, np.median(ew, axis=0), color=colour, lw=1.4)
        exact_ew = sweep.pair_particle_exact[:, left].sum(
            axis=1
        ) + sweep.pair_hole_exact[:, left].sum(axis=1)
        ax.plot(mu, exact_ew, color=INK, ls=(0, (4, 3)), lw=1.3, label="exact")
        mark_transition(
            ax, hopping=hopping, mu_max=mu_max, two_sided=bool(mu.min() < 0)
        )
        ax.set_title(sweep.model_label, fontsize=font_size(11))
        ax.set_xlabel(r"$\mu / t$")
        ax.set_ylabel("left-end weight")
    for ax in flat[n:]:
        ax.set_visible(False)
    handles, labels = flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        fontsize=font_size(9),
        frameon=False,
        **_legend_below(),
    )
    fig.suptitle(
        "Cross-seed spread of the left-end weight — "
        "raw sectors vs gauge-invariant $\\rho_n/2$",
        fontsize=font_size(13),
        weight="bold",
    )
    finish_figure(fig, save_path, dpi)
    return fig
