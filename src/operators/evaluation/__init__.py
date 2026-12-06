"""Scoring an operator against exact diagonalisation. See README.md."""

from __future__ import annotations

from .model import OperatorCase, OperatorCaseScore
from .probe import OperatorEvaluationProbe
from .scorer import OperatorScorer
from .summaries import summarise_by_band

__all__ = [
    "OperatorCase",
    "OperatorCaseScore",
    "OperatorEvaluationProbe",
    "OperatorScorer",
    "summarise_by_band",
]
