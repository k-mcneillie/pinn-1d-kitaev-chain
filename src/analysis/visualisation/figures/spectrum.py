"""Spectrum figures: energy, eigenvector agreement, the reflection and the fan."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..evaluation import (
    LowSpectrumSweep,
    MuReflectionSweep,
    SpectralSweep,
)
from ..style import (
    CORAL,
    INK,
    LEVEL_COLOURS,
    SLATE,
    active_style,
    annotate_phases,
    figure_size,
    finish_figure,
    font_size,
    mark_transition,
    use_style,
)
from .common import _rolling_median


def plot_energy_sweep(
    sweep: SpectralSweep,
    *,
    hopping: float,
    model_label: str,
    two_sided: bool = True,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot exact vs model ``E(mu)`` with a log-scale absolute-error inset.

    Args:
        sweep: The result of
            :func:`analysis.visualisation.evaluation.sweep_spectrum`.
        hopping: The hopping amplitude ``t``, for the transition markers.
        model_label: Legend label for the predicted curve, e.g.
            ``"chiral PINN"``.
        two_sided: Passed through to
            :func:`analysis.visualisation.style.mark_transition` /
            :func:`~analysis.visualisation.style.annotate_phases`.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The single-axis figure with an error inset.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((9, 4.6), columns=2))
    mu_max = float(np.abs(sweep.mu).max())
    mark_transition(ax, hopping=hopping, mu_max=mu_max, two_sided=two_sided)

    ax.plot(sweep.mu, sweep.energy_exact, color=INK, lw=2.2, label="exact")
    ax.plot(
        sweep.mu,
        sweep.energy_pred,
        color=CORAL,
        lw=1.8,
        ls=(0, (4, 2)),
        label=model_label,
    )
    ax.fill_between(
        sweep.mu, sweep.energy_exact, sweep.energy_pred, color=CORAL, alpha=0.12, lw=0
    )
    ax.set_title(r"Lowest non-negative eigenvalue $E(\mu)$")
    ax.set_xlabel(r"$\mu / t$")
    ax.set_ylabel(r"$E$")
    annotate_phases(ax, hopping=hopping, y=ax.get_ylim()[1] * 0.88, two_sided=two_sided)
    ax.legend(loc="upper left")

    inset = ax.inset_axes((0.6, 0.16, 0.36, 0.42))
    inset.plot(sweep.mu, sweep.abs_error, color=SLATE, lw=1.3)
    for boundary in (-2 * hopping, 2 * hopping) if two_sided else (2 * hopping,):
        inset.axvline(boundary, color=SLATE, ls=(0, (4, 3)), lw=1.0)
    inset.set_yscale("log")
    inset.set_title(r"$|E_{\rm pred} - E_{\rm exact}|$", fontsize=font_size(9), pad=4)
    inset.tick_params(labelsize=font_size(8))
    inset.grid(True, alpha=0.4)

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_eigenvector_agreement(
    sweep: SpectralSweep,
    *,
    hopping: float,
    model_label: str,
    two_sided: bool = True,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot near-zero subspace fidelity and combined edge weight vs ``mu``.

    Args:
        sweep: The result of
            :func:`analysis.visualisation.evaluation.sweep_spectrum`.
        hopping: The hopping amplitude ``t``, for the transition markers.
        model_label: Legend label for the predicted edge-weight curve.
        two_sided: Passed through to
            :func:`analysis.visualisation.style.mark_transition`.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The two-panel figure (subspace fidelity; combined edge weight).
    """
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=figure_size((12, 4.4), columns=2))
    mu_max = float(np.abs(sweep.mu).max())

    mark_transition(axes[0], hopping=hopping, mu_max=mu_max, two_sided=two_sided)
    axes[0].plot(sweep.mu, sweep.subspace_fidelity, color=INK, lw=2.0)
    axes[0].set_ylim(min(0.95, float(sweep.subspace_fidelity.min()) - 0.01), 1.003)
    axes[0].axhline(1.0, color=SLATE, lw=0.8, ls=":")
    axes[0].set_title(r"subspace fidelity  $\|P\,\psi_{\rm pred}\|$")
    axes[0].set_xlabel(r"$\mu / t$")

    mark_transition(axes[1], hopping=hopping, mu_max=mu_max, two_sided=two_sided)
    axes[1].plot(sweep.mu, sweep.edge_weight_exact, color=INK, lw=2.2, label="exact")
    axes[1].plot(
        sweep.mu,
        sweep.edge_weight_pred,
        color=CORAL,
        lw=1.8,
        ls=(0, (4, 2)),
        label=model_label,
    )
    axes[1].set_title(f"Combined edge weight ({sweep.n_edge_sites} sites / end)")
    axes[1].set_xlabel(r"$\mu / t$")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_mu_reflection(
    sweep: MuReflectionSweep,
    *,
    hopping: float,
    structural_fold: bool = False,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot ``|E(+mu)|`` and ``|E(-mu)|`` over ``[0, mu_max]``.

    Args:
        sweep: The result of
            :func:`analysis.visualisation.evaluation.sweep_mu_reflection`.
        hopping: The hopping amplitude ``t``, for the transition marker.
        structural_fold: When ``True`` the title states evenness in ``mu``
            holds by construction; when ``False`` it is presented as a
            learned property.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The single-axis figure.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((9, 4.0), columns=1))
    mu_max = float(sweep.mu_half[-1])
    mark_transition(ax, hopping=hopping, mu_max=mu_max, two_sided=False)
    ax.plot(sweep.mu_half, sweep.energy_pos, color=INK, lw=2.0, label=r"$|E(\mu)|$")
    ax.plot(
        sweep.mu_half,
        sweep.energy_neg,
        color=CORAL,
        lw=1.6,
        ls=(0, (4, 2)),
        label=r"$|E(-\mu)|$",
    )
    if structural_fold:
        title = r"Spectrum is even in $\mu$ by construction"
    else:
        title = r"Learned evenness of the spectrum in $\mu$"
    ax.set_title(title)
    ax.set_xlabel(r"$\mu / t$")
    ax.set_ylabel(r"$E$")
    ax.legend(loc="upper left")

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig


def plot_spectral_fan(
    low: LowSpectrumSweep,
    *,
    hopping: float,
    predicted: SpectralSweep | None = None,
    model_label: str = "model",
    two_sided: bool = True,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot the lowest exact ``|E_k(mu)|`` levels, optionally with a model branch.

    Shows the ``+-lambda_1`` pair collapsing towards zero inside the
    topological phase and the bulk gap closing at ``|mu| = 2t`` -- the
    context for why the topological eigenvector is under-determined.

    Args:
        low: The result of
            :func:`analysis.visualisation.evaluation.sweep_low_spectrum`.
        hopping: The hopping amplitude ``t``, for the transition markers.
        predicted: Optional
            :class:`~analysis.visualisation.evaluation.SpectralSweep` whose
            ``energy_pred`` is overlaid as the model's tracked branch.
        model_label: Legend label for that overlay.
        two_sided: Passed to
            :func:`analysis.visualisation.style.mark_transition`.
        save_path: If given, the figure is also saved here.
        dpi: Resolution used when saving, unless the active style sets one.

    Returns:
        The single-axis figure.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figure_size((9, 4.6), columns=1))
    mu_max = float(np.abs(low.mu).max())
    mark_transition(ax, hopping=hopping, mu_max=mu_max, two_sided=two_sided)

    n_levels = low.levels.shape[1]
    for k in range(n_levels):
        colour = LEVEL_COLOURS[k % len(LEVEL_COLOURS)]
        ax.plot(
            low.mu,
            low.levels[:, k],
            color=colour,
            lw=1.8 if k == 0 else 1.2,
            label=rf"exact $\sigma_{{{k + 1}}}$",
        )
    if predicted is not None:
        ax.plot(
            predicted.mu,
            _rolling_median(predicted.energy_pred),
            color=CORAL,
            lw=1.7,
            ls=(0, (4, 2)),
            label=f"{model_label} branch",
        )
    ax.set_yscale("log")
    ax.set_title(r"Lowest exact levels $|E_k(\mu)|$")
    ax.set_xlabel(r"$\mu / t$")
    ax.set_ylabel(r"$|E_k|$")
    if active_style().fixed_size:
        # A column-width axis has no free corner: the legend goes above it.
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    else:
        ax.legend(loc="lower left", fontsize=font_size(9), ncol=2)

    fig.tight_layout()
    finish_figure(fig, save_path, dpi)
    return fig
