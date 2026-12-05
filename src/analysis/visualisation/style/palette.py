"""The project's colours, shared by every style, figure and animation.

See README.md.
"""

from __future__ import annotations

from typing import Any

from matplotlib import colormaps

#: Deep navy, used for the exact / ground-truth curve and primary text.
INK = "#1b2a41"
#: Warm red, used for the model / predicted curve.
CORAL = "#e4572e"
#: Teal, used for the topological phase and manifold-density overlays.
TEAL = "#2a9d8f"
#: Muted grey, used for gridlines, trivial-phase labels and secondary axes.
SLATE = "#8d99ae"
#: Gold, used to mark the chain's two edge sites.
GOLD = "#e9c46a"

#: Muted ramp for the lowest few exact spectral levels, E_1 darkest. Kept
#: clear of CORAL so an overlaid model branch stands out against E_1.
LEVEL_COLOURS = (INK, "#4a5a78", SLATE, "#b8c0d0", GOLD)

#: Colour order for several models or sweeps drawn on one axis.
SERIES_COLOURS = (INK, CORAL, TEAL, SLATE)

#: The palette as a mapping, for callers that would rather look colours up
#: by name than import the module-level constants.
PALETTE = {"ink": INK, "coral": CORAL, "teal": TEAL, "slate": SLATE, "gold": GOLD}


def seed_colours(n_seeds: int) -> list[Any]:
    """Return distinct per-seed colours from viridis, shared by figures and animations.

    Args:
        n_seeds: Number of seeds to colour.

    Returns:
        ``n_seeds`` RGBA colours, evenly spaced along viridis.
    """
    ramp = colormaps["viridis"]
    if n_seeds == 1:
        return [ramp(0.25)]
    return [ramp(0.08 + 0.84 * i / (n_seeds - 1)) for i in range(n_seeds)]


if __name__ == "__main__":
    colours = seed_colours(4)
    assert len(colours) == 4 and len(set(colours)) == 4
    assert PALETTE["coral"] == CORAL
    print(f"{len(PALETTE)} named colours; 4 seed colours, first {colours[0]}")
