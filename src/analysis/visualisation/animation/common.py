"""Helpers shared by the animations: the house style, the figure and saving."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.figure import Figure

from ..style import HOUSE, style_context

#: Decorates an animation builder: it draws in the house style, and the
#: style active before the call is reactivated on return.
_in_house_style = style_context(HOUSE)


class _HouseAnimation(FuncAnimation):
    """A ``FuncAnimation`` whose frames are rendered in the house style.

    ``to_jshtml`` and ``to_html5_video`` render through :meth:`save`, so
    they are covered too. See README.md, Design notes: The house style.
    """

    def save(self, *args: Any, **kwargs: Any) -> None:
        """Render every frame in the house style, as ``FuncAnimation.save``.

        Args:
            *args: Passed on to ``FuncAnimation.save``.
            **kwargs: Passed on to ``FuncAnimation.save``.
        """
        with style_context(HOUSE):
            super().save(*args, **kwargs)


def _subplots(
    nrows: int, ncols: int, *, figsize: tuple[float, float], dpi: int | None
) -> tuple[Figure, Any]:
    """``plt.subplots`` at ``dpi``; a lower ``dpi`` keeps embedded frames small.

    See README.md, Design notes: Frame resolution.

    Returns:
        ``(fig, axes)`` as from ``plt.subplots``.
    """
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
