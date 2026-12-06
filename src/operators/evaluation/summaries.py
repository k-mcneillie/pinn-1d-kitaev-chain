"""Per-band summaries of operator case scores."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass
from .model import OperatorCaseScore, _masked_mean

_WORST_CASE_MINIMUM = ("basin_rate", "wedin_valid")


def summarise_by_band(
    scores: Sequence[OperatorCaseScore],
) -> dict[str, dict[str, float]]:
    """Aggregate case summaries per band.

    Means are taken over the cases of a band, except ``infidelity_max``,
    which is the worst case, and ``basin_rate`` and ``wedin_valid``, which
    are the worst case as well: a band passes only if every chain does.
    Cases where a metric is undefined (a per-phase energy MAE on a grid
    without that phase) are skipped, and a metric no case defines is NaN.

    Args:
        scores: Case scores from :meth:`OperatorScorer.score`.

    Returns:
        ``{band: {metric: value}}`` in order of first appearance.
    """
    grouped: dict[str, list[dict[str, float]]] = {}
    for score in scores:
        grouped.setdefault(score.case.band, []).append(score.summary)
    result: dict[str, dict[str, float]] = {}
    for band, summaries in grouped.items():
        result[band] = {}
        for key in summaries[0]:
            values = np.array([s[key] for s in summaries])
            if key == "infidelity_max":
                result[band][key] = float(values.max())
            elif key in _WORST_CASE_MINIMUM:
                result[band][key] = float(values.min())
            else:
                result[band][key] = _masked_mean(values, ~np.isnan(values))
    return result
