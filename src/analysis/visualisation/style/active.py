"""The active figure style: activating it, and sizing, lettering and saving by it.

See README.md, and ../README.md, Design notes: Journal styles.
"""

from __future__ import annotations

import string
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import matplotlib as mpl
import matplotlib.style as mpl_style
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D

from .model import FigureStyle
from .profiles import HOUSE

#: Height bounds, in inches, of a figure sized to a journal column.
MIN_HEIGHT = 2.2
MAX_HEIGHT = 8.5

# The active style, and the rcParams values its activation overwrote.
_state: dict[str, Any] = {"style": HOUSE, "overwritten": {}}


def active_style() -> FigureStyle:
    """Return the style the standard figures are drawn in.

    Returns:
        The style last passed to :func:`use_style`; :data:`HOUSE` at import.
    """
    style: FigureStyle = _state["style"]
    return style


def use_style(style: FigureStyle | None = None) -> None:
    """Activate ``style`` and apply its ``rcParams`` to the global matplotlib state.

    Values a previous activation overwrote are restored first, so switching
    styles leaves no key of the earlier style behind.

    Args:
        style: The style to activate; ``None`` re-applies the active one, as
            each standard figure function does before drawing.
    """
    if style is not None:
        _state["style"] = style
    params = active_style().rc_params()
    rc = cast("dict[str, Any]", mpl.rcParams)
    rc.update(_state["overwritten"])
    _state["overwritten"] = {key: rc[key] for key in params}
    mpl_style.use(params)


def use_house_style() -> None:
    """Activate the house style, :data:`HOUSE`; see :func:`use_style`."""
    use_style(HOUSE)


@contextmanager
def style_context(style: FigureStyle) -> Iterator[FigureStyle]:
    """Activate ``style`` for a ``with`` block, then reactivate the previous style.

    Also usable as a decorator, which activates ``style`` for each call.

    Args:
        style: The style to activate inside the block.

    Yields:
        ``style``, active until the block exits, normally or by an exception.
    """
    previous = active_style()
    use_style(style)
    try:
        yield style
    finally:
        use_style(previous)


def style_dir(root: str | Path) -> Path:
    """Return the directory under ``root`` that the active style's figures go in.

    See ../README.md, Design notes: Journal styles.

    Args:
        root: A figure directory, such as a session's ``figures/``.

    Returns:
        ``root`` under :data:`HOUSE`; ``root / <style name>`` under any
        other style, so a journal render never overwrites a house figure.
    """
    style = active_style()
    return Path(root) if style == HOUSE else Path(root) / style.name


def figure_size(default: tuple[float, float], columns: int = 1) -> tuple[float, float]:
    """Return a figure's size in the active style.

    Args:
        default: The figure's house-style ``(width, height)`` in inches.
        columns: The journal columns the figure spans, 1 or 2.

    Returns:
        ``default`` in a style without column widths; otherwise the column
        width and that width times ``default``'s aspect ratio, kept within
        :data:`MIN_HEIGHT` and :data:`MAX_HEIGHT`.

    Raises:
        ValueError: If ``columns`` is not 1 or 2.
    """
    if columns not in (1, 2):
        raise ValueError(f"columns must be 1 or 2, got {columns}")
    widths = active_style().column_widths
    if widths is None:
        return default
    width = widths[columns - 1]
    height = width * default[1] / default[0]
    return width, min(max(height, MIN_HEIGHT), MAX_HEIGHT)


def font_size(points: float) -> float:
    """Return the size of a piece of text in the active style.

    Args:
        points: The text's house-style size in points.

    Returns:
        ``points``, or the style's single text size if it sets one.
    """
    style_points = active_style().font_pt
    return points if style_points is None else style_points


def finish_figure(fig: Figure, save_path: str | Path | None, dpi: int) -> list[Path]:
    """Lay ``fig`` out for the active style, then save it if ``save_path`` is given.

    Lines are thinned by the style's ``line_scale``. A style without titles
    drops the suptitle and a single panel's title, keeping their text in the
    saved files' ``Title`` metadata, and letters every panel of a multi-panel
    figure (a), (b), ... A fixed-size style saves uncropped at its own
    resolution, plus its vector formats beside ``save_path``.

    Args:
        fig: A finished standard figure.
        save_path: Where to save it, or ``None`` not to save.
        dpi: The raster resolution of a style that does not set its own.

    Returns:
        Every file written: ``save_path``, then any vector copies.
    """
    style = active_style()
    if style.line_scale != 1.0:
        for line in fig.findobj(Line2D):
            scaled = float(line.get_linewidth()) * style.line_scale
            line.set_linewidth(max(scaled, style.min_line_pt))
    removed = [] if style.titles else _move_titles_to_caption(fig)
    if style.fixed_size and not isinstance(
        fig.get_layout_engine(), ConstrainedLayoutEngine
    ):
        fig.tight_layout()
    if save_path is None:
        return []
    path = Path(save_path)
    if not style.fixed_size:
        fig.savefig(path, dpi=style.dpi or dpi, bbox_inches="tight")
        return [path]
    metadata = {"Title": " | ".join(removed)} if removed else None
    fig.savefig(path, dpi=style.dpi or dpi, metadata=metadata)
    written = [path]
    for fmt in style.vector_formats:
        if path.suffix.lower() != f".{fmt}":
            written.append(path.with_suffix(f".{fmt}"))
            fig.savefig(written[-1], metadata=metadata)
    return written


def _panels(fig: Figure) -> list[Axes]:
    """Return ``fig``'s visible grid panels, one per grid cell, in creation order."""
    panels: dict[tuple[int, ...], Axes] = {}
    for ax in fig.axes:
        spec = ax.get_subplotspec()
        if spec is None or not ax.get_visible() or ax.get_label() == "<colorbar>":
            continue
        key = (id(spec.get_gridspec()), spec.num1, spec.num2)
        panels.setdefault(key, ax)  # a twin axes shares its parent's cell
    return list(panels.values())


def _move_titles_to_caption(fig: Figure) -> list[str]:
    """Drop the suptitle and a lone panel's title, or letter several panels.

    Returns:
        The text removed, for the caption.
    """
    removed = []
    if fig.get_suptitle():
        removed.append(fig.get_suptitle())
        fig.suptitle("").set_in_layout(False)
    panels = _panels(fig)
    if len(panels) == 1 and panels[0].get_title():
        removed.append(panels[0].get_title())
        panels[0].set_title("")
    elif len(panels) > 1:
        for letter, ax in zip(string.ascii_lowercase, panels, strict=False):
            ax.set_title(f"({letter}) {ax.get_title()}".rstrip())
    return removed


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from .profiles import PHYS_REV_B

    use_style(PHYS_REV_B)
    assert figure_size((12.0, 4.0), columns=2) == (7.0, 7.0 / 3)
    fig, axes = plt.subplots(1, 2, figsize=figure_size((12.0, 4.0), columns=2))
    for ax, title in zip(axes, ("left", "right"), strict=True):
        ax.set_title(title)
    finish_figure(fig, None, dpi=300)
    assert [ax.get_title() for ax in axes] == ["(a) left", "(b) right"]
    assert style_dir("figures") == Path("figures", "prb")
    with style_context(HOUSE):
        assert style_dir("figures") == Path("figures")
    assert active_style() is PHYS_REV_B
    use_house_style()
    assert figure_size((12.0, 4.0), columns=2) == (12.0, 4.0) and font_size(9) == 9
    print(f"prb two-column figure: {tuple(fig.get_size_inches())} in")
