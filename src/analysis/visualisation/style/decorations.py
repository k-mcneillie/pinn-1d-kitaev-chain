"""Axis decorations: the phase transition, the phase labels and the optimiser split.

See ../README.md, Design notes: The house style.
"""

from __future__ import annotations

from typing import Any

from matplotlib.axes import Axes
from matplotlib.ticker import MultipleLocator

from .active import font_size
from .palette import SLATE, TEAL


def mark_transition(
    ax: Axes,
    *,
    hopping: float,
    mu_max: float,
    two_sided: bool = True,
    major_tick: float = 1.0,
) -> None:
    """Shade the topological phase and draw the transition line(s) on ``ax``.

    Args:
        ax: The axes to decorate. Assumed to have ``mu`` on its x-axis.
        hopping: The hopping amplitude ``t``; the transition sits at
            ``|mu| = 2t``.
        mu_max: The largest ``|mu|`` on the axis, used to set ``xlim``.
        two_sided: When ``True`` the axis spans ``[-mu_max, mu_max]`` and
            both transitions at ``+-2t`` are drawn; when ``False`` the axis
            spans ``[0, mu_max]`` (the folded half-domain) and only the
            ``+2t`` transition is drawn.
        major_tick: Spacing of the x-axis major ticks, in units of ``t``.
    """
    transition = 2.0 * hopping
    if two_sided:
        ax.axvspan(-transition, transition, color=TEAL, alpha=0.07, lw=0)
        for x in (-transition, transition):
            ax.axvline(x, color=SLATE, ls=(0, (4, 3)), lw=1.1)
        ax.set_xlim(-mu_max, mu_max)
    else:
        ax.axvspan(0.0, transition, color=TEAL, alpha=0.07, lw=0)
        ax.axvline(transition, color=SLATE, ls=(0, (4, 3)), lw=1.1)
        ax.set_xlim(0.0, mu_max)
    ax.xaxis.set_major_locator(MultipleLocator(major_tick))


def annotate_phases(
    ax: Axes,
    *,
    hopping: float,
    y: float,
    two_sided: bool = True,
) -> None:
    """Label the topological and trivial regions of ``ax`` inline.

    Args:
        ax: The axes to annotate.
        hopping: The hopping amplitude ``t``.
        y: The y-coordinate (in data units) to place the labels at.
        two_sided: When ``True`` a single ``topological`` label sits at
            ``mu = 0`` and a ``trivial`` label sits at each of ``+-3t``;
            when ``False`` the ``topological`` label sits at ``mu = t`` and
            a single ``trivial`` label at ``mu = 3t``.
    """
    common: dict[str, Any] = {
        "ha": "center",
        "va": "center",
        "fontsize": font_size(9),
        "weight": "bold",
    }
    if two_sided:
        ax.text(0.0, y, "topological", color=TEAL, **common)
        for x in (-3 * hopping, 3 * hopping):
            ax.text(x, y, "trivial", color=SLATE, **common)
    else:
        ax.text(hopping, y, "topological", color=TEAL, **common)
        ax.text(3 * hopping, y, "trivial", color=SLATE, **common)


def mark_phase_split(ax: Axes, split_epoch: int, *, top: bool = True) -> None:
    """Draw the AdamW -> L-BFGS hand-over line at ``split_epoch`` on ``ax``.

    Args:
        ax: A loss- or metric-vs-epoch axes.
        split_epoch: The epoch at which the optimiser switches (the AdamW
            epoch count, i.e. the first L-BFGS epoch minus one).
        top: Anchor the ``L-BFGS`` caption to the top of the axis when
            ``True``, otherwise to the bottom. Call after the series are
            plotted so the axis limits are already final.
    """
    ax.axvline(split_epoch, color=SLATE, ls=(0, (2, 2)), lw=1.0)
    ax.text(
        split_epoch,
        ax.get_ylim()[1] if top else ax.get_ylim()[0],
        "  L-BFGS",
        ha="left",
        va="top" if top else "bottom",
        fontsize=font_size(8),
        color=SLATE,
    )


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([-4.0, 4.0], [0.0, 1.0])
    mark_transition(ax, hopping=1.0, mu_max=4.0)
    annotate_phases(ax, hopping=1.0, y=0.9)
    mark_phase_split(ax, 2)
    assert ax.get_xlim() == (-4.0, 4.0)
    assert [t.get_text() for t in ax.texts][:2] == ["topological", "trivial"]
    print(f"{len(ax.lines)} lines, {len(ax.texts)} labels on the demo axes")
