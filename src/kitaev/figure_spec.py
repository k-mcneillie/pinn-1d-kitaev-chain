"""How the standard figures label and annotate one model's run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class FigureSpec:
    """The per-model metadata the standard run figures read.

    See README.md, Design notes: FigureSpec.

    Attributes:
        plot_label: Legend label for the model's predicted curves.
        component_keys: Loss-component series drawn on the loss figure, as
            history keys without the ``train_`` prefix.
        weight_key: The loss's annealing-weight series, without the
            ``train_`` prefix, if it has one.
        structural_fold: Whether the model is even in ``mu`` by construction.
        fsm_floor_factor: Number of residual terms the folded-spectrum
            loss sums, which scales the analytic floor on the loss figure,
            or ``None`` for a loss with no such floor.
        basis: The basis of the model's residual (``"nambu"``, ``2N``
            entries; ``"chiral"``, ``N``), used by the interpretability
            pipeline and to normalise the floor.
    """

    plot_label: str
    component_keys: tuple[str, ...]
    weight_key: str | None = None
    structural_fold: bool = False
    fsm_floor_factor: float | None = 1.0
    basis: Literal["nambu", "chiral"] = "nambu"
