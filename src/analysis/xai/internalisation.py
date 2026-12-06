"""Accounting for how much known structure each model has internalised.

See README.md, Design notes: Internalisation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InternalisationProfile:
    """A static description of what one model guarantees versus penalises.

    Attributes:
        name: The model identifier, matching the comparison harness recipe
            name.
        structural_guarantees: Physical properties that hold exactly by
            construction, as short human-readable labels.
        penalised_constraints: Physical properties that are only encouraged
            by a loss term rather than guaranteed.
        n_loss_terms: Number of additive terms in the training loss.
        n_tunable_weights: Number of relative weights or annealing
            schedules the optimiser has to balance across those terms.
        raw_output_dim: Width of the network's output head.
        effective_target: One line describing the object the network must
            actually fit once the structural guarantees are removed.
    """

    name: str
    structural_guarantees: tuple[str, ...]
    penalised_constraints: tuple[str, ...]
    n_loss_terms: int
    n_tunable_weights: int
    raw_output_dim: int
    effective_target: str

    @property
    def n_structural(self) -> int:
        """Number of physical properties guaranteed by construction."""
        return len(self.structural_guarantees)

    @property
    def loss_workload(self) -> int:
        """Loss terms plus tunable weights the optimiser has to balance.

        A compact proxy for how much bookkeeping has been left to the
        loss rather than moved into the architecture or the
        representation.
        """
        return self.n_loss_terms + self.n_tunable_weights


#: The four profiles for the current Kitaev-chain study, keyed by the
#: comparison harness recipe name. Counts follow the model cards in
#: ``experiments/siren_lowest/_recipe_cards.py``, and
#: ``tests/experiments/siren_lowest/test_recipe_cards.py`` checks them against the
#: recipes' models and losses.
KITAEV_PROFILES: dict[str, InternalisationProfile] = {
    "semi_supervised": InternalisationProfile(
        name="semi_supervised",
        # Single-head SirenPINN + SemiSupervisedFSMLoss: only the unit norm
        # is structural. The energy is the signed Rayleigh quotient
        # psi^T H psi, pinned to the +E branch by the label on the 700
        # labelled rows and by evaluation-time alignment elsewhere -- not a
        # softplus head, so "energy non-negative" is no longer structural.
        # Same structural content as nambu_baseline; the two differ only in
        # labels vs the annealed pin.
        structural_guarantees=("unit norm",),
        penalised_constraints=(
            "eigen-equation",
            "energy non-negative",
            "particle-hole partner",
            "evenness in mu",
        ),
        n_loss_terms=4,  # data E, data psi, fsm, var
        n_tunable_weights=1,  # physics-weight anneal
        raw_output_dim=40,
        effective_target=(
            "a 2N eigenvector with a Rayleigh-quotient energy, anchored by a "
            "few exact labels"
        ),
    ),
    "nambu_baseline": InternalisationProfile(
        name="nambu_baseline",
        structural_guarantees=("unit norm",),
        penalised_constraints=(
            "eigen-equation",
            "energy non-negative",
            "particle-hole partner",
            "evenness in mu",
        ),
        n_loss_terms=4,  # fsm, var, particle-hole, pin
        n_tunable_weights=2,  # pin-weight anneal, fixed 0.1 on the ph term
        raw_output_dim=40,
        effective_target="a 2N eigenvector from a pure physics residual",
    ),
    "structural_nambu": InternalisationProfile(
        name="structural_nambu",
        structural_guarantees=("unit norm", "evenness in mu"),
        penalised_constraints=("eigen-equation", "energy-branch selection"),
        n_loss_terms=2,  # fsm, var
        n_tunable_weights=0,
        raw_output_dim=40,
        effective_target="a 2N eigenvector on the folded half-domain",
    ),
    "chiral": InternalisationProfile(
        name="chiral",
        structural_guarantees=(
            "unit norm",
            "plus-minus pairing",
            "particle-hole partner",
            "energy non-negative",
            "evenness in mu",
        ),
        penalised_constraints=("singular-pair consistency",),
        n_loss_terms=2,  # fsm, var
        n_tunable_weights=0,
        raw_output_dim=40,
        effective_target="one singular pair of a known N x N tridiagonal operator",
    ),
}
