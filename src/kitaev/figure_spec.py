"""How the standard figures label and annotate one model's run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: The basis a model's residual is written in: ``"nambu"`` (``2N`` entries per
#: ``mu``) or ``"chiral"`` (``N``).
Basis = Literal["nambu", "chiral"]

#: How many Nambu-residual terms the folded-spectrum residual sums in each
#: basis; the chiral residual is this multiple of the Nambu one of its
#: eigenvector.
RESIDUAL_TERMS: dict[Basis, float] = {"nambu": 1.0, "chiral": 2.0}

#: Residual entries per site in each basis.
ENTRIES_PER_SITE: dict[Basis, int] = {"nambu": 2, "chiral": 1}


@dataclass(frozen=True)
class FigureSpec:
    """The per-model metadata the standard run figures read.

    Attributes:
        plot_label: Legend label for the model's predicted curves.
        component_keys: Loss-component series drawn on the loss figure, as
            history keys without the ``train_`` prefix.
        weight_key: The loss's annealing-weight series, without the
            ``train_`` prefix, if it has one.
        structural_fold: Whether the model is even in ``mu`` by construction.
        has_fsm_floor: Whether the loss is a folded-spectrum loss, so that
            the loss figure draws its analytic floor.
        basis: The basis of the model's residual, used by the
            interpretability pipeline and to normalise the floor.
    """

    plot_label: str
    component_keys: tuple[str, ...]
    weight_key: str | None = None
    structural_fold: bool = False
    has_fsm_floor: bool = True
    basis: Basis = "nambu"

    @property
    def fsm_residual_terms(self) -> float:
        """The residual terms the folded-spectrum loss sums, set by ``basis``.

        Returns:
            ``RESIDUAL_TERMS[basis]``; it scales the analytic floor on the
            loss figure.
        """
        return RESIDUAL_TERMS[self.basis]

    @property
    def entries_per_site(self) -> int:
        """The residual entries each site contributes, set by ``basis``.

        Returns:
            ``ENTRIES_PER_SITE[basis]``.
        """
        return ENTRIES_PER_SITE[self.basis]
