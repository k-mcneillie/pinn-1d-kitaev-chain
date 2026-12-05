"""Helpers shared by the figure modules: density heatmaps, legends, smoothing."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.image import AxesImage

from ..style import active_style


def _legend_below() -> dict[str, Any]:
    """Return ``fig.legend`` placement keywords for a legend under the panels.

    See ../README.md, Design notes: Journal styles.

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
    hopping: float,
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
    for boundary in (-2 * hopping, 2 * hopping):
        if extent[0] <= boundary <= extent[1]:
            ax.axvline(boundary, color="white", ls=(0, (4, 3)), lw=1.0)
    return image


def _rolling_median(y: np.ndarray, window: int = 5) -> np.ndarray:
    """Return an odd-window centred rolling median, edges shrinking to fit.

    See README.md, Design notes: Smoothing the plotted median.

    Returns:
        ``y`` smoothed, or ``y`` itself if ``window < 2`` or ``y`` is shorter.
    """
    if window < 2 or y.size < window:
        return y
    half = window // 2
    return np.array(
        [np.median(y[max(0, i - half) : i + half + 1]) for i in range(y.size)]
    )
