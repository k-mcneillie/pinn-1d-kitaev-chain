"""Helpers shared by the animations: the styled figure and saving."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.figure import Figure

from ..style import (
    use_house_style,
)


def _styled_figure(
    nrows: int, ncols: int, *, figsize: tuple[float, float], dpi: int | None
) -> tuple[Figure, Any]:
    """House-styled ``plt.subplots``; a lower ``dpi`` keeps embedded frames small.

    See README.md, Design notes: Frame resolution.

    Returns:
        ``(fig, axes)`` as from ``plt.subplots``.
    """
    use_house_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    if dpi is not None:
        fig.set_dpi(dpi)
    return fig, axes


def save_animation(
    anim: FuncAnimation, save_path: str | Path, *, fps: int = 15
) -> Path:
    """Write ``anim`` to ``save_path`` as a gif.

    Args:
        anim: A built animation.
        save_path: Destination path. Must end ``.gif`` -- mp4 needs ffmpeg,
            which is not a dependency.
        fps: Frames per second.

    Returns:
        The path written.

    Raises:
        ValueError: If ``save_path`` does not end ``.gif``.
    """
    save_path = Path(save_path)
    if save_path.suffix.lower() != ".gif":
        raise ValueError(f"save_path must be a .gif, got {save_path.name!r}")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(save_path), writer=PillowWriter(fps=fps))
    return save_path


def _finish(anim: FuncAnimation, save_path: str | Path | None, fps: int) -> None:
    if save_path is not None:
        save_animation(anim, save_path, fps=fps)
