"""The data model the samplers share."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingRegion:
    """One weighted interval of a mixture distribution over ``mu``.

    See README.md, Design notes: SamplingRegion.

    Attributes:
        low: Lower bound of the interval (inclusive).
        high: Upper bound of the interval (exclusive).
        weight: Weight relative to the other regions of the same mixture.
            Weights need not sum to one.
    """

    low: float
    high: float
    weight: float
