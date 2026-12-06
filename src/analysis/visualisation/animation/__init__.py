"""Animated, time-scrubbed views of the Kitaev-chain models.

See README.md, Design notes: Wavefunction animations.
"""

from __future__ import annotations

from .common import save_animation
from .fans import animate_seed_fan, animate_spectrum
from .movie import (
    MovieModel,
    WavefunctionMovie,
    animate_wavefunction_residual,
    build_wavefunction_movie,
)

__all__ = [
    "MovieModel",
    "WavefunctionMovie",
    "animate_seed_fan",
    "animate_spectrum",
    "animate_wavefunction_residual",
    "build_wavefunction_movie",
    "save_animation",
]
