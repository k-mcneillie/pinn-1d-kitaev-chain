"""The figure-style description: sizes, ``rcParams``, saving and titles.

See README.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

#: The ``rcParams`` keys that :attr:`FigureStyle.font_pt` sets.
FONT_SIZE_KEYS = (
    "font.size",
    "axes.titlesize",
    "axes.labelsize",
    "xtick.labelsize",
    "ytick.labelsize",
    "legend.fontsize",
    "legend.title_fontsize",
    "figure.titlesize",
    "figure.labelsize",
)


@dataclass(frozen=True)
class FigureStyle:
    """One figure style: the house look or a journal's figure specification.

    Attributes:
        name: Short name, also the value of the scripts' ``--journal`` flag.
        rc: The complete ``rcParams`` the style applies.
        column_widths: ``(single, double)`` column widths in inches; ``None``
            keeps each figure's own size.
        font_pt: The size of all text, in points; ``None`` keeps each
            figure's own sizes.
        line_scale: The factor every drawn line's width is multiplied by.
        min_line_pt: The thinnest line width, in points, a scaled line keeps.
        dpi: The raster resolution a save uses; ``None`` keeps the caller's.
        vector_formats: Formats written beside each saved raster figure.
        titles: Draw figure titles; ``False`` leaves them to the caption.
    """

    name: str
    rc: Mapping[str, Any] = field(default_factory=dict)
    column_widths: tuple[float, float] | None = None
    font_pt: float | None = None
    line_scale: float = 1.0
    min_line_pt: float = 0.0
    dpi: int | None = None
    vector_formats: tuple[str, ...] = ()
    titles: bool = True

    @property
    def fixed_size(self) -> bool:
        """Whether figures are sized to the style's column widths.

        Returns:
            ``True`` if :attr:`column_widths` is set.
        """
        return self.column_widths is not None

    def rc_params(self) -> dict[str, Any]:
        """Return :attr:`rc` with the font sizes and resolution filled in.

        Returns:
            The ``rcParams`` to apply; the :data:`FONT_SIZE_KEYS` are
            :attr:`font_pt` and ``savefig.dpi`` is :attr:`dpi` when those
            are set.
        """
        params = dict(self.rc)
        if self.font_pt is not None:
            params.update(dict.fromkeys(FONT_SIZE_KEYS, self.font_pt))
        if self.dpi is not None:
            params["savefig.dpi"] = self.dpi
        return params


if __name__ == "__main__":
    plain = FigureStyle(name="plain", rc={"axes.grid": True})
    sized = FigureStyle(name="sized", column_widths=(3.0, 6.0), font_pt=8, dpi=600)
    assert plain.rc_params() == {"axes.grid": True} and not plain.fixed_size
    assert sized.fixed_size and sized.rc_params()["axes.labelsize"] == 8
    assert sized.rc_params()["savefig.dpi"] == 600
    print(
        f"{sized.name}: {len(sized.rc_params())} rcParams, widths {sized.column_widths}"
    )
