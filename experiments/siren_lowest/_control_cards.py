"""The prose of the ``sesh`` cards built on the chiral card, by preset name.

Cards derived from the chiral card: chiral_symmetrised, the study's chiral rung,
and chiral_fsm_only, a control.
"""

from __future__ import annotations

from dataclasses import replace

from _recipe_cards import CARDS, ModelCard

#: The chiral card, whose loss chiral_symmetrised shares.
_CHIRAL = CARDS["chiral"]

CONTROL_CARDS: dict[str, ModelCard] = {
    "chiral_fsm_only": replace(
        _CHIRAL,
        intended_use=["Matched optimisation control for the chiral consistency term."],
        loss={**_CHIRAL.loss, "total": "fsm", "relative_weights": {"var": 0.0}},
        description=(
            "SirenPINNChiral with consistency weight 0. The unweighted consistency "
            "residual is logged alongside the folded-spectrum objective."
        ),
    ),
    "chiral_symmetrised": ModelCard(
        architecture=(
            "SIREN coordinate backbone; one head -> (u, v), the left/right "
            "singular vectors of the smallest singular value of the chiral block "
            "h(mu), as in the chiral model. The mu -> -mu reflection is the "
            "structural model's symmetrised projection in the chiral basis: "
            "(u, v)(mu) = normalise_{u,v}(0.5 [g(mu) + R_N g(-mu)]), "
            "R_N(u, v) = ((-1)^(N+1) D u, D v), D = diag((-1)^n), the chiral "
            "image of the structural model's R_N. Energy = Rayleigh-quotient "
            "singular value "
            "u^T h(mu) v; +-E branch fixed by resolve_singular_branch."
        ),
        static_parameters={
            "fold": (
                "symmetrised (R_N = (-1)^(N+1) D (+) D, the chiral image of the "
                "structural R_N)"
            ),
            "structural_guarantees": [
                "||u|| = ||v|| = 1",
                "+-E spectral pairing (SVD)",
                "(u, v)(-mu) = R_N (u, v)(mu), continuous through mu = 0",
                "E(-mu) = E(mu)",
            ],
        },
        intended_use=[
            "The study's chiral rung: against "
            "structural_nambu at a matched AdamW budget the basis is the only "
            "difference (same fold, sampling, width and schedule).",
            "Separates the effect of the chiral basis from that of the |mu| "
            "input fold of the plain chiral model.",
        ],
        limitations=[
            "Two backbone evaluations per forward pass, as structural_nambu.",
        ],
        loss=_CHIRAL.loss,
        description=(
            "SirenPINNChiralSymmetrised + ChiralFSMLoss. The chiral model with "
            "the structural model's symmetrised fold and budget, so that only "
            "the basis differs from structural_nambu."
        ),
    ),
}
