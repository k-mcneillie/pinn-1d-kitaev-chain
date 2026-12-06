"""The prose of each ablation control's ``sesh`` card, by preset name. See README.md."""

from __future__ import annotations

from _harness import N
from _recipe_cards import _SIREN_STATIC, CARDS, ModelCard

#: The chiral card, whose loss the fold-matched control shares.
_CHIRAL = CARDS["chiral"]

CONTROL_CARDS: dict[str, ModelCard] = {
    "chiral_symmetrised": ModelCard(
        architecture=(
            "SIREN coordinate backbone; one head -> (u, v), the left/right "
            "singular vectors of the smallest singular value of the chiral block "
            "h(mu), as in the chiral model. The mu -> -mu reflection is the "
            "structural model's symmetrised projection in the chiral basis: "
            "(u, v)(mu) = normalise_{u,v}(0.5 [g(mu) + R g(-mu)]), "
            "R(u, v) = (-D u, D v), D = diag((-1)^n), the chiral image of "
            "Gamma = -(tau_x (x) D). Energy = Rayleigh-quotient singular value "
            "u^T h(mu) v; +-E branch fixed by resolve_singular_branch."
        ),
        static_parameters={
            **_SIREN_STATIC,
            "n_sites_arg": N,
            "output_dim": 2 * N,
            "fold": (
                "symmetrised (R = -D (+) D, the chiral image of Gamma); "
                "trains on [0.01, 4t]; even N only"
            ),
            "structural_guarantees": [
                "||u|| = ||v|| = 1",
                "+-E spectral pairing (SVD)",
                "(u, v)(-mu) = R (u, v)(mu), continuous through mu = 0",
                "E(-mu) = E(mu)",
            ],
        },
        intended_use=[
            "Ablation control, not a study model: compared with "
            "structural_nambu at a matched AdamW budget, the basis is the only "
            "difference (same fold, sampling, width and schedule).",
            "Separates the effect of the chiral basis from that of the |mu| "
            "input fold of the chiral model.",
        ],
        limitations=[
            "Even N only: at odd N the true mu = 0 pair is R-odd, which the "
            "projection cannot represent.",
            "Not part of the four-model paper scope; its results are a control "
            "on the basis claim, not a fifth rung.",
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
