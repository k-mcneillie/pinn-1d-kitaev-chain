"""The prose of each model's ``sesh`` card, by preset name."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelCard:
    """The free-text fields of one model's ``sesh`` card."""

    architecture: str
    static_parameters: dict[str, Any]
    intended_use: list[str]
    limitations: list[str]
    loss: dict[str, Any]
    description: str


CARDS: dict[str, ModelCard] = {
    "structural_nambu": ModelCard(
        architecture=(
            "SIREN coordinate backbone; one linear head -> 2N Nambu-basis BdG "
            "eigenvector. The mu -> -mu reflection is folded into the forward "
            "pass: psi(mu) = normalise(0.5 [g(mu) + R_N g(-mu)]), R_N = Gamma = "
            "-(tau_x (x) D) for even N, D (+) D for odd N, D = diag((-1)^n). "
            "Energy is the Rayleigh quotient psi^T H(mu) psi, from the loss."
        ),
        static_parameters={
            "fold": "structural (R_N, Gamma at even N)",
            "structural_guarantees": ["||psi|| = 1", "E(-mu) = (-1)^N E(mu)"],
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
            "(derivations 'topological eigenvector ambiguity' and 'manifold "
            "density rho', local notes, not published).",
            "The +-E branch is a gauge (loss_pin dropped); probes and "
            "metrics use |E_R|, and trivial-phase figures keep the branch "
            "with psi^T H psi >= 0 (Hamiltonian only).",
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
                "the 1.1 weight on var, which folds in the particle-hole term "
                "(== var identically; Xi H Xi = -H, Xi orthogonal)",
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
            "SIREN coordinate backbone; one head -> (u, v), the left/right singular "
            "vectors of the smallest singular value of the real N x N tridiagonal "
            "chiral block h(mu) (Majorana/BDI reduction, Omega H Omega^dag = i [[0, "
            "h], [-h^T, 0]]). Energy = Rayleigh-quotient singular value u^T h(mu) v. "
            "mu -> -mu folded via h(-mu) = -D h(mu) D; +-E branch fixed by "
            "resolve_singular_branch at reconstruction."
        ),
        static_parameters={
            "reduced_block": (
                "h(mu): real N x N tridiagonal, diag -mu, super -(t+d), sub -(t-d); "
                "its singular values are the non-negative BdG spectrum"
            ),
            "fold": "structural (h(-mu) = -D h(mu) D)",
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
            "The plain |mu|-fold chiral model, outside the study's default set "
            "(chiral_symmetrised); the basis where +-E pairing, E >= 0 are structural.",
        ],
        limitations=[
            "At mu = 0 the absolute-value fold is continuous only when the learned "
            "pair has fixed-point parity. The exact smallest pair has this parity "
            "for even N at the study couplings. Samples mu >= 0.01t.",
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
            "notes": "The architecture supplies the particle-hole partner and "
            "chooses the nonnegative energy branch.",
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
            "fold": "none (trained on both signs of mu)",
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
            "there (derivation 'manifold density rho', local note, not "
            "published).",
            "The +-E branch and evenness in mu are both only learned / softly "
            "enforced, never structural; a trivial-phase sign flip or "
            "particle/hole swap is a genuine property of this model.",
            "The particle-hole term is provably redundant (Xi H Xi = -H, Xi "
            "orthogonal makes it equal to loss_var term by term), so it is "
            "folded into var -- three terms and one anneal schedule to tune.",
            "Real Kitaev chain (class BDI) only.",
        ],
        loss={
            "class": "PinnedFSMLoss",
            "terms": {
                "fsm": "mean(||H(mu) psi||^2)",
                "var": "mean(||H(mu) psi - E_R psi||^2), E_R = psi^T H(mu) psi",
                "pin": "mean(softplus(-E_R, beta=10))  [selects E_R >= 0]",
            },
            "total": "fsm + 1.1 * var + w_pin(epoch) * pin",
            "schedule": (
                "w_pin anneals 1.0 -> 0.01 linearly over anneal_duration "
                "(= floor(2/3 * adam_epochs)), then holds at 0.01"
            ),
            "relative_weights": (
                "fsm at 1.0; var at 1.1 (folds in the redundant particle-hole term)"
            ),
        },
        description=(
            "SirenPINN + PinnedFSMLoss. The original soft-constraint recipe: "
            "three terms, one annealed weight; only ||psi|| = 1 is structural, "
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
            "fold": "none (trained on both signs of mu)",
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
            "The psi label MSE only breaks the overall sign of psi; it does not "
            "resolve the 2D topological-phase manifold ambiguity, so per-mu "
            "topological eigenvectors remain under-determined with or without labels.",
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
            ],
        },
        description=(
            "SirenPINN + SemiSupervisedFSMLoss. A few exact labels anchor a "
            "Rayleigh-quotient energy and the global psi sign; a label-free "
            "folded-spectrum residual (fsm + var) does the rest under one annealed "
            "weight. Only ||psi|| = 1 is structural. Same backbone as nambu_baseline."
        ),
    ),
}
