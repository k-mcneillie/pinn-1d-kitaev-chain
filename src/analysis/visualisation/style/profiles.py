"""The house style and the Phys. Rev. B and IEEE journal styles.

See README.md, and ../README.md, Design notes: Journal styles, for the sources.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from .model import FigureStyle
from .palette import INK, SLATE

_HOUSE_RC: dict[str, Any] = {
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#e6e8ec",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlepad": 12,
    "axes.labelsize": 11,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "font.family": "sans-serif",
    "legend.frameon": False,
    "legend.fontsize": 10,
}

# Both journals set text in Times; the fallbacks keep a Times-like serif
# where Times New Roman is not installed. STIX matches it in mathtext, and
# font type 42 embeds TrueType rather than Type 3 fonts.
_JOURNAL_RC: dict[str, Any] = {
    **_HOUSE_RC,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.titleweight": "normal",
    "axes.titlepad": 4,
    "axes.labelpad": 2,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    # At column width a legend often sits on the data; a white box keeps
    # its text legible.
    "legend.frameon": True,
    "legend.framealpha": 0.85,
    "legend.edgecolor": "none",
    "legend.fancybox": False,
    "legend.borderpad": 0.3,
    "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

#: The house style: each figure keeps its own size and fonts, PNG at 300 dpi.
HOUSE = FigureStyle(name="house", rc=_HOUSE_RC)

#: Physical Review B (APS): 8.6 cm / 17.8 cm columns, 9 pt Times, 600 dpi.
PHYS_REV_B = FigureStyle(
    name="prb",
    rc=_JOURNAL_RC,
    column_widths=(3.375, 7.0),
    font_pt=9,
    line_scale=0.6,
    min_line_pt=0.5,
    dpi=600,
    vector_formats=("pdf",),
    titles=False,
)

#: IEEE journals and transactions: 3.5 in / 7.16 in columns, 9 pt Times, 600 dpi.
IEEE = FigureStyle(
    name="ieee",
    rc=_JOURNAL_RC,
    column_widths=(3.5, 7.16),
    font_pt=9,
    line_scale=0.6,
    min_line_pt=0.5,
    dpi=600,
    vector_formats=("pdf",),
    titles=False,
)

#: Every style, the house style first.
STYLES = (HOUSE, PHYS_REV_B, IEEE)


class _StyleByName(argparse.Action):
    """Store the :data:`STYLES` entry whose name was passed."""

    def __call__(
        self,
        _parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        _option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, {s.name: s for s in STYLES}[str(values)])


def add_journal_flag(parser: argparse.ArgumentParser) -> None:
    """Add ``--journal {house,prb,ieee}``, parsed to a :class:`FigureStyle`.

    Args:
        parser: The script's argument parser; ``args.journal`` is the style,
            :data:`HOUSE` by default, for the script to pass to ``use_style``.
    """
    parser.add_argument(
        "--journal",
        choices=[s.name for s in STYLES],
        default=HOUSE,
        action=_StyleByName,
        help=(
            "figure style: the house style (default), Physical Review B or "
            "IEEE; a journal sizes figures to its columns and adds a vector PDF"
        ),
    )


if __name__ == "__main__":
    demo = argparse.ArgumentParser()
    add_journal_flag(demo)
    assert demo.parse_args([]).journal is HOUSE
    assert demo.parse_args(["--journal", "prb"]).journal is PHYS_REV_B
    assert IEEE.rc_params()["pdf.fonttype"] == 42 and HOUSE.column_widths is None
    print(", ".join(f"{s.name}: {s.column_widths}" for s in STYLES))
