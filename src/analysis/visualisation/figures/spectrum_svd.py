"""Full-SVD figures: the ``2N`` spectrum, the end modes, the ``Z2`` datum, the gauge."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..evaluation import MajoranaDensitySweep, SVDSpectrumSweep
from ..style import (
    CORAL,
    GOLD,
    INK,
    TEAL,
    active_style,
    figure_size,
    finish_figure,
    font_size,
    mark_transition,
    use_style,
)

#: The exact-curve grey drawn under the predicted levels.
_EXACT_GREY = "0.7"


def plot_full_spectrum(
    sweep: SVDSpectrumSweep,
    *,
    save_path: str | Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot every predicted level ``+-sigma_k(mu)`` over exact diagonalisation.

    Args:
        sweep: The result of
            :func:`analysis.visualisation.evaluation.sweep_svd_spectrum`.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        A two-row figure: the levels, and the worst level error per ``mu``.
    """
    use_style()
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=figure_size((7, 6), columns=1), height_ratios=(3, 1), sharex=True
    )
    mu_max = float(np.abs(sweep.mu).max())
    two_sided = bool(sweep.mu.min() < 0)
    for k in range(sweep.spectrum_exact.shape[1]):
        ax_top.plot(sweep.mu, sweep.spectrum_exact[:, k], color=_EXACT_GREY, lw=2.0)
        ax_top.plot(sweep.mu, sweep.spectrum_pred[:, k], color=CORAL, lw=0.9)
    ax_top.set_ylabel(r"BdG eigenvalue $E$")
    ax_top.set_title(
        "Full spectrum: predicted (coral) over exact diagonalisation (grey)"
    )
    mark_transition(
        ax_top, transition=sweep.transition, mu_max=mu_max, two_sided=two_sided
    )

    error = np.abs(sweep.spectrum_pred - sweep.spectrum_exact).max(axis=1)
    ax_bot.plot(sweep.mu, error, color=INK, lw=1.2)
    ax_bot.set_yscale("log")
    ax_bot.set_ylabel("max level error")
    ax_bot.set_xlabel(r"chemical potential $\mu / t$")
    mark_transition(
        ax_bot, transition=sweep.transition, mu_max=mu_max, two_sided=two_sided
    )
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_majorana_densities(
    sweep: MajoranaDensitySweep,
    *,
    save_path: str | Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot the predicted left and right end-mode densities over the exact ones.

    Args:
        sweep: The result of
            :func:`analysis.visualisation.evaluation.sweep_majorana_densities`.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        One panel per probed ``mu``: predicted lines over shaded exact densities.
    """
    use_style()
    n_mu = len(sweep.mu)
    fig, axes = plt.subplots(
        1,
        n_mu,
        figsize=figure_size((3.2 * n_mu, 3.0), columns=min(n_mu, 2)),
        sharey=True,
        squeeze=False,
    )
    sites = np.arange(sweep.left_exact.shape[1])
    for i, ax in enumerate(axes[0]):
        ax.fill_between(sites, sweep.left_exact[i], color=TEAL, alpha=0.25, lw=0)
        ax.fill_between(sites, sweep.right_exact[i], color=GOLD, alpha=0.25, lw=0)
        ax.plot(sites, sweep.left_pred[i], color=TEAL, lw=1.4, label="left end mode")
        ax.plot(sites, sweep.right_pred[i], color=GOLD, lw=1.4, label="right end mode")
        ax.set_title(rf"$\mu = {sweep.mu[i]:.2f}\,t$")
        ax.set_xlabel("site $n$")
    ylabel = "end-mode site density (predicted lines, exact shaded)"
    # A column-width figure is too short for the label on one line.
    split = active_style().fixed_size
    axes[0, 0].set_ylabel(ylabel.replace(" (", "\n(") if split else ylabel)
    axes[0, 0].legend(frameon=False, fontsize=font_size(8))
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_det_sign(
    sweep: SVDSpectrumSweep,
    *,
    save_path: str | Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot ``sign det h`` from the frame against the analytic value, and ``sigma_min``.

    Args:
        sweep: The result of
            :func:`analysis.visualisation.evaluation.sweep_svd_spectrum`.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        A two-row figure: the determinant sign, and ``sigma_min`` on a log axis.
    """
    use_style()
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=figure_size((7, 5), columns=1), sharex=True
    )
    mu, mu_max = sweep.mu, float(np.abs(sweep.mu).max())
    two_sided = bool(mu.min() < 0)
    ax_top.step(
        mu,
        sweep.det_sign_exact,
        color=_EXACT_GREY,
        lw=2.5,
        where="mid",
        label="analytic",
    )
    ax_top.step(
        mu, sweep.det_sign_pred, color=CORAL, lw=1.1, where="mid", label="frame"
    )
    ax_top.set_ylabel(r"$\mathrm{sign}\,\det h(\mu)$")
    ax_top.set_yticks((-1, 1))
    ax_top.legend(frameon=False, fontsize=font_size(8))
    ax_top.set_title(r"$\mathbb{Z}_2$ datum from the learned frame")
    mark_transition(
        ax_top, transition=sweep.transition, mu_max=mu_max, two_sided=two_sided
    )

    ax_bot.plot(mu, sweep.sigma_min_exact, color=_EXACT_GREY, lw=2.5, label="exact")
    ax_bot.plot(mu, sweep.sigma_min_pred, color=INK, lw=1.1, label="predicted")
    ax_bot.set_yscale("log")
    ax_bot.set_ylabel(r"$\sigma_{\min}(\mu)$")
    ax_bot.set_xlabel(r"chemical potential $\mu / t$")
    ax_bot.legend(frameon=False, fontsize=font_size(8))
    mark_transition(
        ax_bot, transition=sweep.transition, mu_max=mu_max, two_sided=two_sided
    )
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_frame_reproducibility(
    density: float,
    frame: float,
    *,
    n_seeds: int,
    raw_frame: float | None = None,
    save_path: str | Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot the inter-seed density dispersion beside the frame dispersion.

    Args:
        density: The gauge-invariant density dispersion, from
            :func:`analysis.visualisation.evaluation.frame_dispersions`.
        frame: Frame dispersion after fixing column signs, from the same call.
        n_seeds: The number of seeds compared, for the title.
        raw_frame: Optional frame dispersion with the learned signs retained.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        A bar figure comparing inter-seed dispersions.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((4.5, 3.2), columns=1))
    labels = ["density", "frame\n(sign-aligned)"]
    values = [density, frame]
    colors = [TEAL, CORAL]
    if raw_frame is not None:
        labels.append("frame\n(raw signs)")
        values.append(raw_frame)
        colors.append(GOLD)
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("inter-seed dispersion")
    ax.set_title(f"Frame reproducibility ({n_seeds} seeds)")
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig
