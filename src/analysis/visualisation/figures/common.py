"""Helpers shared by the figure modules: density heatmaps, legends, smoothing."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.image import AxesImage

from ..style import active_style


def _legend_below() -> dict[str, Any]:
    """Return ``fig.legend`` placement keywords for a legend under the panels.

    Returns:
        Below the figure for a cropped save; inside it, as a constrained
        layout ``outside`` legend, for a fixed-size style.
    """
    if active_style().fixed_size:
        return {"loc": "outside lower center"}
    return {"loc": "lower center", "bbox_to_anchor": (0.5, -0.04)}


def _density_heatmap(
    ax: Axes,
    data: np.ndarray,
    mu: np.ndarray,
    *,
    transition: float,
    cmap: str,
    vmax: float,
) -> AxesImage:
    """Image an ``(n_mu, n_sites)`` density over ``(mu, site)``, transitions marked.

    Returns:
        The image, for a shared colour bar.
    """
    n_sites = data.shape[1]
    extent = (float(mu.min()), float(mu.max()), -0.5, n_sites - 0.5)
    image = ax.imshow(
        data.T,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
    )
    ax.grid(False)
    ax.set_yticks(np.arange(0, n_sites, max(1, n_sites // 5)))
    for boundary in (-transition, transition):
        if extent[0] <= boundary <= extent[1]:
            ax.axvline(boundary, color="white", ls=(0, (4, 3)), lw=1.0)
    return image


def _difference_ceiling(*differences: np.ndarray) -> float:
    """Return the colour ceiling shared by the difference panels.

    The ceiling is the largest 99th percentile of the absolute differences, so
    a handful of single-seed gauge stripes cannot wash the scale out. When
    that is zero it falls back to the largest difference, and to ``1.0`` when
    the error is exactly zero, so the colour range is never degenerate.

    Args:
        *differences: Non-negative difference arrays of any shape.

    Returns:
        A strictly positive colour ceiling.
    """
    percentile = max(float(np.percentile(d, 99.0)) for d in differences)
    return percentile or max(float(d.max()) for d in differences) or 1.0


def _draw_triptych(
    axes: np.ndarray,
    pred: np.ndarray,
    exact: np.ndarray,
    mu: np.ndarray,
    *,
    transition: float,
    model_label: str,
    peak: float,
    diff_peak: float,
    titled: bool,
) -> tuple[Any, Any]:
    """Image ``pred``, ``exact`` and ``|pred - exact|`` side by side.

    Args:
        axes: Three axes, in that order.
        pred: The predicted density, shape ``(n_mu, n_sites)``.
        exact: The exact density, same shape.
        mu: The ``mu`` values of the rows, shape ``(n_mu,)``.
        transition: The topological transition, for the markers.
        model_label: Title of the predicted panel.
        peak: Colour ceiling of the two density panels.
        diff_peak: Colour ceiling of the difference panel.
        titled: Whether to set the panel titles.

    Returns:
        ``(density_image, difference_image)``, each for a shared colour bar.
    """
    panels = (
        (model_label, pred, "viridis", peak),
        ("exact", exact, "viridis", peak),
        (r"$|\,$model $-$ exact$\,|$", np.abs(pred - exact), "magma", diff_peak),
    )
    images = []
    for ax, (title, data, cmap, vmax) in zip(axes, panels, strict=True):
        images.append(
            _density_heatmap(ax, data, mu, transition=transition, cmap=cmap, vmax=vmax)
        )
        if titled:
            ax.set_title(title)
    return images[1], images[2]


def _rolling_median(y: np.ndarray, window: int = 5) -> np.ndarray:
    """Return an odd-window centred rolling median, edges shrinking to fit.

    Returns:
        ``y`` smoothed, or ``y`` itself if ``window < 2`` or ``y`` is shorter.
    """
    if window < 2 or y.size < window:
        return y
    half = window // 2
    return np.array(
        [np.median(y[max(0, i - half) : i + half + 1]) for i in range(y.size)]
    )
