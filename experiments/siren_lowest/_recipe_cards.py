"""Provenance text for each model's ``sesh`` model card, keyed by preset name.

Consumed only by :func:`four_model_comparison.log_model_card`. Kept apart
from the presets in ``siren_lowest.presets`` so the behaviour of each model
and the prose that documents it can each be read without the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from _harness import N

from siren_lowest import SemiSupervised

#: The semi-supervised preset at the study's defaults, for its label counts.
_SEMI = SemiSupervised()


@dataclass(frozen=True)
class ModelCard:
    """The free-text fields of one model's ``sesh`` card."""

    architecture: str
    static_parameters: dict[str, Any]
    intended_use: list[str]
    limitations: list[str]
    loss: dict[str, Any]
    description: str


_SIREN_STATIC = {
    "backbone": "SIREN (sinusoidal representation network)",
    "hidden_features": 64,
    "hidden_layers": 2,
    "first_layer_omega_0": 30.0,
    "hidden_omega_0": 1.0,
    "input_scale": 4.0,
    "in_features": 1,
}

CARDS: dict[str, ModelCard] = {
    "structural_nambu": ModelCard(
        architecture=(
            "SIREN coordinate backbone; one linear head -> 2N Nambu-basis BdG "
            "eigenvector. The mu -> -mu reflection is folded into the forward "
            "pass: psi(mu) = normalise(0.5 [g(mu) + Gamma g(-mu)]), "
            "Gamma = -(tau_x (x) D), D = diag((-1)^n). Energy is the Rayleigh "
            "quotient psi^T H(mu) psi, evaluated by the loss, not a head output."
        ),
        static_parameters={
            **_SIREN_STATIC,
            "n_sites_arg": 2 * N,
            "output_dim": 2 * N,
            "fold": "structural (Gamma = -(tau_x (x) D)); trains on [0, 4t] only",
            "structural_guarantees": ["||psi|| = 1", "E(-mu) = E(mu)"],
        },
        intended_use=[
            "Label-free continuous surrogate for the lowest-|E| BdG eigenpair "
            "of the 1D Kitaev chain vs mu over -4t < mu < 4t.",
            "Gauge-invariant spectral quantities: energy, gap, combined edge "
            "weight, near-zero subspace fidelity.",
            "The 'symmetry in the architecture, not the loss' rung of the "
            "four-model comparison; baseline for the chiral-basis model.",
        ],
        limitations=[
            "Topological phase |mu| < 2t: fsm + var is exactly flat over the "
            "2D near-zero Majorana manifold (tie-breaking term ~ lambda_1^2 ~ "
            "e^{-2N/xi}), so the per-mu eigenvector is undetermined; only "
            "subspace-level quantities are meaningful there "
            "(docs/markdown/derivations/topological-eigenvector-ambiguity.md, "
            "manifold-density-rho.md).",
            "The +-E branch is a gauge (loss_pin dropped); resolved at "
            "evaluation by sign/Xi-alignment to the reference, not "
            "structurally.",
            "Trivial phase |mu| > 2t: energy MAE ~1e-6 (median of five seeds "
            "at 9000 + 300 epochs), about twice the chiral model's, with a "
            "worst seed near 1e-5. An earlier ~1e-3 figure was an artefact "
            "of thin transition-shoulder sampling, not of the basis.",
            "Real Kitaev chain (class BDI) only.",
        ],
        loss={
            "class": "NambuFSMLoss",
            "terms": {
                "fsm": "mean(||H(mu) psi||^2)",
                "var": "mean(||H(mu) psi - E_R psi||^2), E_R = psi^T H(mu) psi",
            },
            "total": "fsm + var",
            "schedule": None,
            "relative_weights": None,
            "dropped_vs_PinnedFSMLoss": [
                "0.1 * ph  (== var identically; Xi H Xi = -H, Xi orthogonal)",
                "w_pin(epoch) * pin  (branch gauge; resolved at evaluation)",
            ],
        },
        description=(
            "SirenPINNNambuFolded + NambuFSMLoss. Two loss terms (fsm + var), "
            "no schedule, no weights; norm and mu-parity structural."
        ),
    ),
    "chiral": ModelCard(
        architecture=(
            "SIREN coordinate backbone; one head -> (u, v), the left/right "
            "singular vectors of the smallest singular value of the real "
            "N x N bidiagonal chiral block h(mu) (Majorana/BDI reduction, "
            "Omega H Omega^dag = i [[0, h], [-h^T, 0]]). Energy = "
            "Rayleigh-quotient singular value u^T h(mu) v. mu -> -mu folded "
            "via h(-mu) = -D h(mu) D; +-E branch fixed by "
            "resolve_singular_branch at reconstruction."
        ),
        static_parameters={
            **_SIREN_STATIC,
            "n_sites_arg": N,
            "output_dim": 2 * N,
            "reduced_block": (
                "h(mu): real N x N bidiagonal, diag -mu, super -(t+d), sub -(t-d); "
                "its singular values are the non-negative BdG spectrum"
            ),
            "fold": "structural (h(-mu) = -D h(mu) D); trains on [0.05, 4t]",
            "structural_guarantees": [
                "||u|| = ||v|| = 1",
                "+-E spectral pairing (SVD)",
                "Xi-partner = block swap",
                "E >= 0 (singular value)",
                "E(-mu) = E(mu)",
            ],
        },
        intended_use=[
            "Label-free continuous surrogate for the lowest-|E| BdG eigenpair "
            "of the 1D Kitaev chain vs mu over -4t < mu < 4t.",
            "A determined near-zero eigenvector: sigma_1(h) is simple (O(t) "
            "gap), so the reconstruction is the balanced energy eigenstate "
            "(site density rho/2).",
            "The 'symmetry in the representation' rung of the four-model "
            "comparison; the basis where +-E pairing and E >= 0 are structural.",
        ],
        limitations=[
            "mu = 0: the -D factor makes u sign-discontinuous unless u(0) is "
            "odd-supported -- a measure-zero gauge artefact; sampling excludes "
            "mu in [0, 0.05 t).",
            "Reconstructs the energy eigenstates {psi_+, psi_-}, not the "
            "end-localised Majoranas {gamma_L, gamma_R} (a further 45-degree "
            "rotation, or the delta-W construction).",
            "Single-triple parametrisation: the smallest singular pair only, "
            "not the full spectrum -- per-mode wavefunctions across the "
            "degenerate phase need the O(N) SVD extension.",
            "Class BDI only: complex Delta, NNN hopping that spoils the "
            "bipartite lattice, or a Zeeman term removes the "
            "block-off-diagonal form.",
        ],
        loss={
            "class": "ChiralFSMLoss",
            "terms": {
                "fsm": "mean(||h v||^2) + mean(||h^T u||^2)",
                "var": (
                    "mean(||h v - sigma_R u||^2) + mean(||h^T u - sigma_R v||^2), "
                    "sigma_R = u^T h v"
                ),
            },
            "total": "fsm + var",
            "schedule": None,
            "relative_weights": None,
            "notes": "Nambu-basis loss_ph / loss_pin are structural here, so absent.",
        },
        description=(
            "SirenPINNChiral + ChiralFSMLoss. Two loss terms (fsm + var), no "
            "schedule, no weights; norm, +-E pairing, Xi-partner, E >= 0 and "
            "mu-parity all structural."
        ),
    ),
    "nambu_baseline": ModelCard(
        architecture=(
            "SIREN coordinate backbone; one linear head -> 2N Nambu-basis BdG "
            "eigenvector, L2-normalised. No mu-fold: trained on the full "
            "[-4t, 4t] domain. Energy is the Rayleigh quotient psi^T H(mu) psi "
            "(RayleighEnergyAdapter), returned signed -- the E >= 0 branch is "
            "only softly selected, by the annealed loss_pin term."
        ),
        static_parameters={
            **_SIREN_STATIC,
            "n_sites_arg": 2 * N,
            "output_dim": 2 * N,
            "fold": "none (full-domain training over [-4t, 4t])",
            "structural_guarantees": ["||psi|| = 1"],
        },
        intended_use=[
            "Label-free continuous surrogate for the lowest-|E| BdG eigenpair "
            "of the 1D Kitaev chain vs mu over -4t < mu < 4t.",
            "The soft-constraint status quo: the 'symmetry in the loss' rung "
            "of the four-model comparison, the baseline the folded, chiral and "
            "semi-supervised models are all measured against.",
            "Gauge-invariant spectral quantities only (energy, gap, edge "
            "weight, near-zero subspace fidelity).",
        ],
        limitations=[
            "Topological phase |mu| < 2t: fsm + var is flat over the 2D "
            "near-zero Majorana manifold, so the per-mu eigenvector is "
            "undetermined; only subspace-level quantities are meaningful "
            "there (docs/markdown/derivations/manifold-density-rho.md).",
            "The +-E branch and evenness in mu are both only learned / softly "
            "enforced, never structural; a trivial-phase sign flip or "
            "particle/hole swap is a genuine property of this model.",
            "loss_ph is provably redundant (Xi H Xi = -H, Xi orthogonal makes "
            "it equal to loss_var term by term) yet is still computed and "
            "weighted -- four terms and one anneal schedule to tune.",
            "Real Kitaev chain (class BDI) only.",
        ],
        loss={
            "class": "PinnedFSMLoss",
            "terms": {
                "fsm": "mean(||H(mu) psi||^2)",
                "var": "mean(||H(mu) psi - E_R psi||^2), E_R = psi^T H(mu) psi",
                "ph": "mean(||H(mu) (Xi psi) + E_R (Xi psi)||^2)  [== var]",
                "pin": "mean(softplus(-E_R, beta=10))  [selects E_R >= 0]",
            },
            "total": "fsm + var + 0.1 * ph + w_pin(epoch) * pin",
            "schedule": (
                "w_pin anneals 1.0 -> 0.01 linearly over anneal_duration "
                "(= floor(2/3 * adam_epochs)), then holds at 0.01"
            ),
            "relative_weights": "ph fixed at 0.1; fsm, var at 1.0",
        },
        description=(
            "SirenPINN + PinnedFSMLoss. The original soft-constraint recipe: "
            "four terms, one annealed weight; only ||psi|| = 1 is structural, "
            "everything else is penalised."
        ),
    ),
    "semi_supervised": ModelCard(
        architecture=(
            "SIREN coordinate backbone; one linear head -> 2N Nambu-basis BdG "
            "eigenvector, L2-normalised. No mu-fold: trained on the full "
            "[-4t, 4t] domain against a small exact-label set plus a large "
            "label-free collocation stream. Energy is the Rayleigh quotient "
            "psi^T H(mu) psi (RayleighEnergyAdapter), not a head output; the "
            "+E branch is pinned exactly on the labelled rows by the energy "
            "label and is a gauge elsewhere. Identical architecture to "
            "nambu_baseline -- only the loss differs."
        ),
        static_parameters={
            **_SIREN_STATIC,
            "n_sites_arg": 2 * N,
            "output_dim": 2 * N,
            "fold": "none (full-domain training over [-4t, 4t])",
            "structural_guarantees": ["||psi|| = 1"],
        },
        intended_use=[
            "Semi-supervised continuous surrogate for the lowest-|E| BdG "
            "eigenpair of the 1D Kitaev chain vs mu over -4t < mu < 4t.",
            "The label-anchored rung of the four-model study: what a handful "
            "of exact eigh labels buys over a pure physics residual, on the "
            "same backbone and energy mechanism as the label-free baseline.",
            "Energy, gap, edge weight, near-zero subspace fidelity; per-mu psi "
            "in the trivial phase (the global-sign label fixes its branch "
            "there).",
        ],
        limitations=[
            "Needs exact labels: N_LABELLED_TRAIN exact diagonalisations, "
            "gauge-fixed for sign continuity, are computed up front.",
            "The psi label MSE only breaks the overall sign of psi; it does "
            "not resolve the 2D topological-phase manifold ambiguity, so "
            "per-mu topological eigenvectors remain under-determined with or "
            "without labels.",
            "physics_weight anneals 0.01 -> 1.0 (over 1/3 of the AdamW "
            "epochs) -- a schedule to tune.",
            "The +-E branch is exact only on the labelled rows (via loss_e); "
            "off them it is a gauge fixed at evaluation. Evenness in mu is "
            "learned, not structural. Class BDI (real Kitaev chain) only.",
        ],
        loss={
            "class": "SemiSupervisedFSMLoss",
            "terms": {
                "e": "mse(E_R, E_exact) on labelled rows, E_R = psi^T H(mu) psi",
                "psi": "mse(psi_pred, sign-aligned psi_exact) on labelled rows",
                "fsm": "mean(||H(mu) psi_pred||^2), all rows",
                "var": "mean(||H(mu) psi_pred - E_R psi_pred||^2), all rows",
            },
            "total": "e + psi + w_phys(epoch) * (fsm + var)",
            "schedule": (
                "w_phys anneals 0.01 -> 1.0 linearly over anneal_duration "
                "(= adam_epochs // 3), then holds at 1.0"
            ),
            "relative_weights": "e, psi unweighted; fsm + var share w_phys",
            "dropped_vs_SemiSupervisedLoss": [
                "energy head + softplus (energy is the Rayleigh quotient; "
                "E >= 0 is a branch gauge, not a head)",
                "loss_ph  (== var identically; Xi H Xi = -H, Xi orthogonal)",
            ],
            "data": {
                "labelled_train": _SEMI.n_labelled_train,
                "labelled_val": _SEMI.n_labelled_val,
                "labelled_batch": _SEMI.labelled_batch_size,
                "label_free_per_step": _SEMI.loaders.batch_size,
                "labels": "exact eigh (mu, E, psi), sign-continuity gauge-fixed",
                "region_mixture": "FULL_REGIONS (same as the other two-sided models)",
            },
        },
        description=(
            "SirenPINN + SemiSupervisedFSMLoss. A few exact labels anchor a "
            "Rayleigh-quotient energy and the global psi sign; a label-free "
            "folded-spectrum residual (fsm + var) does the rest under one "
            "annealed weight. Only ||psi|| = 1 is structural. Same backbone "
            "as nambu_baseline."
        ),
    ),
}
