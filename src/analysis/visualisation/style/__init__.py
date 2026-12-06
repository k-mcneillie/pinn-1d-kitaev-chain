"""The figure styles (house, Phys. Rev. B, IEEE), the palette and axis decorations.

See README.md.
"""

from __future__ import annotations

from .active import (
    MAX_HEIGHT,
    MIN_HEIGHT,
    active_style,
    figure_size,
    finish_figure,
    font_size,
    style_context,
    style_dir,
    use_house_style,
    use_style,
)
from .decorations import annotate_phases, mark_phase_split, mark_transition
from .model import FONT_SIZE_KEYS, FigureStyle
from .palette import (
    CORAL,
    GOLD,
    INK,
    LEVEL_COLOURS,
    PALETTE,
    SERIES_COLOURS,
    SLATE,
    TEAL,
    seed_colours,
)
from .profiles import HOUSE, IEEE, PHYS_REV_B, STYLES, add_journal_flag

__all__ = [
    "FONT_SIZE_KEYS",
    "MAX_HEIGHT",
    "MIN_HEIGHT",
    "FigureStyle",
    "HOUSE",
    "IEEE",
    "PHYS_REV_B",
    "STYLES",
    "active_style",
    "add_journal_flag",
    "figure_size",
    "finish_figure",
    "font_size",
    "style_context",
    "style_dir",
    "use_house_style",
    "use_style",
    "annotate_phases",
    "mark_phase_split",
    "mark_transition",
    "CORAL",
    "GOLD",
    "INK",
    "LEVEL_COLOURS",
    "PALETTE",
    "SERIES_COLOURS",
    "SLATE",
    "TEAL",
    "seed_colours",
]
