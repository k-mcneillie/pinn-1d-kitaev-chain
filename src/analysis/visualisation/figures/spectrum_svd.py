"""Full-SVD spectrum, convergence, end-mode and reproducibility figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from trainkit import TrainingHistory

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
    mark_phase_split,
    mark_transition,
    use_style,
)

#: The exact-curve grey drawn under the predicted levels.
_EXACT_GREY = "0.7"


def _error_scale(ax: Axes, *series: npt.ArrayLike) -> None:
    """Use a log axis when possible and keep exact zeros visible."""
    values = np.concatenate([np.ravel(y) for y in series])
    positive = values[values > 0]
    if positive.size == values.size:
        ax.set_yscale("log")
    elif positive.size:
        ax.set_yscale("symlog", linthresh=float(positive.min()))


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
        A two-row figure: the sorted levels and mean and max error per ``mu``.
    """
    use_style()
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=figure_size((7, 5), columns=2), height_ratios=(2, 1), sharex=True
    )
    mu_max = float(np.abs(sweep.mu).max())
    two_sided = bool(sweep.mu.min() < 0)
    exact = ax_top.plot(sweep.mu, sweep.spectrum_exact, color=_EXACT_GREY, lw=1.6)
    predicted = ax_top.plot(sweep.mu, sweep.spectrum_pred, color=CORAL, lw=0.9)
    ax_top.legend([exact[0], predicted[0]], ["Exact", "Predicted"], ncol=2)
    ax_top.set_ylabel(r"BdG eigenvalue $E$")
    ax_top.set_title("Full BdG spectrum")
    mark_transition(
        ax_top, transition=sweep.transition, mu_max=mu_max, two_sided=two_sided
    )

    error = np.abs(sweep.spectrum_pred - sweep.spectrum_exact)
    mean, maximum = error.mean(axis=1), error.max(axis=1)
    ax_bot.plot(sweep.mu, mean, color=TEAL, lw=1.2, label="Mean")
    ax_bot.plot(sweep.mu, maximum, color=INK, ls="--", lw=1.2, label="Maximum")
    _error_scale(ax_bot, mean, maximum)
    ax_bot.set_ylabel("Level error")
    ax_bot.set_xlabel(r"Chemical potential $\mu$")
    ax_bot.legend(ncol=2)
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
    columns = min(n_mu, 2) if active_style().fixed_size else n_mu
    rows = (n_mu + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=figure_size((3.2 * columns, 2.3 * rows), columns=min(n_mu, 2)),
        sharey=True,
        squeeze=False,
    )
    sites = np.arange(sweep.left_exact.shape[1])
    for i, ax in enumerate(axes.flat):
        if i >= n_mu:
            ax.set_visible(False)
            continue
        ax.fill_between(sites, sweep.left_exact[i], color=TEAL, alpha=0.25, lw=0)
        ax.fill_between(sites, sweep.right_exact[i], color=GOLD, alpha=0.25, lw=0)
        ax.plot(sites, sweep.left_pred[i], color=TEAL, lw=1.4, label="Pred. left")
        ax.plot(
            sites, sweep.right_pred[i], color=GOLD, ls="--", lw=1.4, label="Pred. right"
        )
        ax.set_title(rf"$\mu = {sweep.mu[i]:.3g}$")
        ax.set_xlabel("site $n$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Site density")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(
        [*handles, Patch(facecolor=_EXACT_GREY, alpha=0.35)],
        [*labels, "Exact (shaded)"],
        fontsize=font_size(8),
    )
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
        A two-row figure: the determinant sign and the smallest magnitude.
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
        mu,
        sweep.det_sign_pred,
        color=CORAL,
        ls="--",
        lw=1.1,
        where="mid",
        label="Built into model" if sweep.det_sign_imposed else "From model",
    )
    ax_top.set_ylabel(r"$\mathrm{sign}\,\det h(\mu)$")
    has_zero = np.any(sweep.det_sign_pred == 0) or np.any(sweep.det_sign_exact == 0)
    ax_top.set_yticks((-1, 0, 1) if has_zero else (-1, 1))
    ax_top.set_ylim(-2.0, 1.2)
    ax_top.legend(loc="lower center", ncol=2, fontsize=font_size(8))
    ax_top.set_title("Finite-chain determinant sign")
    mark_transition(
        ax_top, transition=sweep.transition, mu_max=mu_max, two_sided=two_sided
    )

    ax_bot.plot(mu, sweep.sigma_min_exact, color=_EXACT_GREY, lw=2.5, label="exact")
    ax_bot.plot(mu, sweep.sigma_min_pred, color=INK, lw=1.1, label="predicted")
    _error_scale(ax_bot, sweep.sigma_min_exact, sweep.sigma_min_pred)
    ax_bot.set_ylabel(r"$\sigma_{\min}(\mu)$")
    ax_bot.set_xlabel(r"Chemical potential $\mu$")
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
    fig, (ax_density, ax_frame) = plt.subplots(
        1, 2, figsize=figure_size((7, 3), columns=2)
    )
    ax_density.bar(["Density"], [density], color=TEAL)
    ax_density.set_ylabel("Mean site-density std. dev.")
    labels = ["Sign-aligned"]
    values = [frame]
    colors = [CORAL]
    if raw_frame is not None:
        labels.append("Before alignment")
        values.append(raw_frame)
        colors.append(GOLD)
    ax_frame.bar(labels, values, color=colors)
    ax_frame.set_ylabel("Joint frame distance")
    fig.suptitle(f"Rank-matched reproducibility ({n_seeds} seeds)")
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_spectrum_convergence(
    history: TrainingHistory,
    *,
    split_epoch: int | None = None,
    save_path: str | Path | None = None,
    dpi: int = 200,
) -> Figure:
    """Plot errors of the full spectrum and its two sectors against epoch.

    Args:
        history: History populated by the full-SVD spectrum probe.
        split_epoch: AdamW to L-BFGS handover, if refinement ran.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The convergence figure, with errors on the shared evaluation grid.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((7, 4)))
    epochs = history["probe_spectrum_epoch"]
    series = (
        (history["probe_spectrum_mae"], "All levels", INK, "-"),
        (history["probe_spectrum_mae_bulk"], "Other levels", CORAL, "--"),
        (history["probe_spectrum_mae_nearzero"], "Closest pair", TEAL, "-."),
    )
    marker = "o" if len(epochs) == 1 else None
    for values, label, color, linestyle in series:
        ax.plot(epochs, values, color=color, ls=linestyle, marker=marker, label=label)
    _error_scale(ax, *(values for values, _, _, _ in series))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Spectrum MAE")
    ax.set_title("BdG spectrum convergence")
    if split_epoch is not None:
        mark_phase_split(ax, split_epoch)
    ax.legend()
    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig
