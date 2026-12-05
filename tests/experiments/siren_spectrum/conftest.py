"""Put ``experiments/siren_spectrum/`` on ``sys.path`` so its scripts import."""

from __future__ import annotations

import sys
from pathlib import Path

_EXPERIMENTS = Path(__file__).resolve().parents[3] / "experiments" / "siren_spectrum"
if str(_EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS))
