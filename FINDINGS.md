# Findings: physics-informed eigensolvers for the 1-D Kitaev chain

This file is the canonical record of results for the project. Entries are
organised by topic. Analytical claims are stated as propositions with a short
proof or a pointer to one; empirical claims cite the run they come from, and
every number in a table is computed from that run's CSV. Long-form derivations
are kept in working notes under `docs/markdown/`, which are not tracked in the
repository; entries cite them by file name.

Conventions: spinless Kitaev chain with open boundaries, `N = 20` sites unless
stated, hopping `t = 1`, `p`-wave pairing `Δ = 0.5 t`. The phase is topological
for `|μ| < 2t`, with the transition at `|μ| = 2t`. The Bogoliubov–de Gennes
(BdG) Hamiltonian `H(μ) = H_base + μ H_μ` is a real symmetric `2N × 2N` matrix
in the Nambu basis `Ψ = (c_1 … c_N, c_1† … c_N†)ᵀ`, with particle–hole
symmetry `Ξ H(μ) Ξ = −H(μ)`, `Ξ = τ_x ⊗ I_N`. The learning target is the map
`μ ↦ (E(μ), ψ(μ))` to the lowest non-negative BdG eigenpair over
`−4t < μ < 4t`.

Contents:

1. Scope and framing
2. The particle–hole penalty is redundant
3. The folded-spectrum objective is flat over the near-zero manifold
4. Invariants and the single-vector density
5. The chiral basis determines the eigenvector
6. Four-model comparison (run of record)
7. Budget sensitivity
8. Origin of the loss reduction
9. Secondary observations
10. System-size behaviour of the chiral model (provisional)
11. Full-SVD chiral extension (not converged)
12. Neural operators over the chain family (exploratory)
13. Methods notes and corrections
14. Open items
15. Run inventory

---

## 1. Scope and framing

The Kitaev chain is exactly solvable: `numpy.linalg.eigh` on a `40 × 40`
matrix, or the analytic transfer-matrix solution. A neural surrogate offers no
efficiency gain here. The study is methodological. It uses a small, fully
controlled problem to measure how symmetry constraints, placed in the loss, in
the architecture or in the representation, affect a physics-informed neural
network (PINN) solving a parametric spectral problem with a
symmetry-protected degeneracy.

The four models form a diagnostic sequence in three steps: remove the labels,
localise the failure, change the representation.

| # | model | basis | supervision | objective | constraints carried by |
|---|---|---|---|---|---|
| 1 | `semi_supervised` (`SirenPINN` + `SemiSupervisedFSMLoss`) | Nambu | 700 `eigh` labels | 2 data terms + 2 physics terms, one anneal | labels and soft penalties |
| 2 | `nambu_baseline` (`SirenPINN` + `PinnedFSMLoss`) | Nambu | none | `fsm + var + 0.1·ph + w(epoch)·pin` | four soft physics terms |
| 3 | `structural_nambu` (`SirenPINNNambuFolded` + `NambuFSMLoss`) | Nambu, folded `μ` domain | none | `fsm + var` | symmetry arguments |
| 4 | `chiral` (`SirenPINNChiral` + `ChiralFSMLoss`) | chiral (`N × N` block) | none | `fsm + var` | the representation |

Model 3 is the diagnostic control. It stays in the Nambu basis and removes, by
symmetry argument alone, the redundant particle–hole term, the soft pin and the
learned `μ`-parity. It fails to resolve the topological eigenvector in the same
way as Model 2 (Section 6), which rules out loss design as the cause. Model 4
changes the representation, and the per-site eigenvector is recovered.

Shared methodology:

- a SIREN backbone (first-layer `ω_0 = 30`, two hidden layers of 64 units,
  input divided by `4.0`), 11 048 parameters;
- the single-particle energy formed as the Rayleigh quotient of the predicted
  state, never as a network output;
- two-phase optimisation (`run_two_phase`): AdamW with a cosine schedule, then
  L-BFGS on a frozen collocation pool;
- a fixed epoch budget with the final-epoch state scored, and no
  validation-loss early stopping or best-validation rollback;
- one model-agnostic scorer (`BdGEvaluationProbe`) on a fixed 240-point `μ`
  grid;
- region-weighted collocation sampling.

**Relation to published physics-informed eigensolvers.** Checked on
8 October 2026 against four sources: Jin, Mattheakis and Protopapas
(arXiv:2203.00451, method section read), and from their abstracts only,
Mattheakis *et al.* (arXiv:2211.04607), Holliday, Lindner and Ditto
(AIP Advances **13**, 085013) and Mian (arXiv:2512.21349). All four are
label-free, so the absence of labels does not distinguish this study. They
solve single-particle Schrödinger problems (finite wells, the hydrogen atom,
the hydrogen molecular ion, two-dimensional billiards, a honeycomb periodic
potential). In the first, the network maps position to the eigenfunction, the
eigenvalue is a trainable parameter, and the loss is the equation residual
with penalty terms for normalisation and for orthogonality to states already
found. The same paper perturbs its training points at every epoch and embeds
even or odd symmetry in the architecture, and the second is parametric in the
interatomic distance, so resampling, architectural symmetry and a parametric
solution are also shared features. The differences are the problem class (a
BdG Hamiltonian with a `±E` spectrum, a topological transition and an
exponentially split pair, where the target is the level nearest zero), the
parametric map `μ ↦ ψ(μ)` to a whole lattice eigenvector, the
Rayleigh-quotient energy, an objective with no normalisation or
orthogonality penalty, and the dependence of eigenvector determination on
the basis (Sections 3 and 5). Two web searches returned neural-network work
on classifying or detecting Majorana modes and no physics-informed
eigensolver for a BdG Hamiltonian. This was not a systematic review.

---

## 2. The particle–hole penalty is redundant

**Proposition 1.** For any particle–hole-symmetric `H` (`Ξ H Ξ = −H`, with `Ξ`
a real orthogonal involution) and any pair `(ψ, E)`,

```
‖H(Ξψ) + E(Ξψ)‖ = ‖−Ξ(Hψ − Eψ)‖ = ‖Hψ − Eψ‖.
```

A particle–hole residual added to a BdG PINN loss therefore equals the
eigenvector-consistency (Rayleigh-variance) residual in value and in gradient
at every optimisation step. The identity extends to any residual built from
orthogonally invariant norms of `Hψ`, `Hψ − Eψ` or `ψ`, including the
folded-spectrum term. It requires `Ξ H Ξ = −H` to machine precision, which
holds when the pairing block of the assembled `H` is exactly antisymmetric; a
unit test guards this.

*Proof:* the display above, using `HΞ = −ΞH` and `‖Ξx‖ = ‖x‖`. Long form in the
derivation *particle-hole redundancy* (local note, not published).

*Empirical signature:* in `nambu_baseline` the logged `ph` and `var` terms
coincide for the whole run, to `|ph − var| ~ 2×10⁻⁹`.

**Consequence.** The four-term objective
`L_fsm + L_var + 0.1·L_ph + w(epoch)·L_pin` equals
`L_fsm + 1.1·L_var + w(epoch)·L_pin`, so it has three independent terms. The
step from Model 2 to Model 3 consists of two substantive changes: the annealed
pin `L_pin` is removed (it was the only term selecting the `+E` branch, which
becomes a gauge fixed at evaluation), and `E(−μ) = E(μ)` becomes structural.
Describing the step as a reduction from four terms to two overstates it.

---

## 3. The folded-spectrum objective is flat over the near-zero manifold

**Setup.** In the topological phase the open chain hosts one Majorana bound
state at each end. On a finite chain their tails hybridise, and the pair
splits to energies `±λ₁` with

```
λ₁(μ) ≃ C(μ) e^{−N/ξ(μ)},   ξ(μ)⁻¹ = −ln|z_⋆(μ)|,
```

where `z_⋆` is the larger-modulus root of `(t+Δ) z² + μ z + (t−Δ) = 0`
(`kitaev.analytical.majorana_decay_rate`). At `μ = 0`, `|z_⋆| = 1/√3` and
`ξ = 2/ln 3 ≈ 1.82` sites. For even `N` the exact splitting is
`λ₁(0) = (4/3)·3^{−N/2}`, which is `2.3×10⁻⁵` at `N = 20`. The next
eigenvalue is of order `t` at every `N` (`λ₂/λ₁ ≈ 4.6×10⁴` at `N = 20`,
`μ = 0`), so the near-zero eigenspace `M = span{ψ₊, ψ₋}` is an isolated
two-dimensional manifold.

**Proposition 2.** Parametrise a unit vector in `M` by an internal angle,
`φ(θ) = cos θ · ψ₊ + sin θ · ψ₋`. Then

```
L_fsm(φ(θ)) = ‖H φ(θ)‖²       = λ₁²                (independent of θ),
L_var(φ(θ)) = ‖Hφ − E_R φ‖²   = λ₁² sin²(2θ)       ≤ λ₁².
```

`L_fsm` is exactly invariant under rotations within `M`. `L_var` vanishes at
the energy eigenstates (`sin 2θ = 0`), so the minimiser over `M` is the
correct vector, but the selecting term has depth `λ₁² ~ e^{−2N/ξ}`:

| `N` | `λ₁(0)` | selecting depth `λ₁(0)²` |
|----:|--------:|-------------------------:|
| 10 | `5.5×10⁻³` | `3.0×10⁻⁵` |
| 20 | `2.3×10⁻⁵` | `5.1×10⁻¹⁰` |
| 40 | `3.8×10⁻¹⁰` | `1.5×10⁻¹⁹` |
| 80 | `1.1×10⁻¹⁹` | `1.2×10⁻³⁸` |

At `N = 20` the depth is more than seven orders of magnitude below the
training-loss floor (about `1.3×10⁻²`, set by `⟨E₁²⟩` over the sampled `μ`)
and comparable to float32 round-off of that floor. By `N ≈ 40` it is below
float64 round-off. Beyond that point the objective carries no information
that distinguishes the energy eigenstate from any other member of `M`, at any
budget or precision. The general observation that neural eigensolvers
struggle with degeneracy takes an exact form here: the objective is flat,
with a depth tied to a physical length scale and a predicted dependence on
`N`.

*Proof:* expand `H φ(θ) = λ₁ (cos θ · ψ₊ − sin θ · ψ₋)`. Long form in
the derivations *topological eigenvector ambiguity* and
*under-determination and N scaling* (local notes, not published).

**The flatness belongs to the representation.** Every label-free objective
built on `H` in the Nambu basis inherits it. Variational energy minimisation
applied to `H²` is the folded-spectrum objective. Gram–Schmidt deflation
within `M` returns an arbitrary orthonormal frame. The `structural_nambu`
control runs the same `fsm + var` loss with two terms and fails in the same
way. The folded-spectrum choice is otherwise sound: at spectral shift
`σ = 0` the residual is minimised over the unit sphere by the
smallest-`|E|` eigenvector, an extremal eigenpair of `H²` with an `O(t²)`
curvature gap, so the interior-eigenvalue difficulty of general folded
spectrum does not arise
(derivation *folded spectrum vs VMC and deflation*, local note, not
published).

---

## 4. Invariants and the single-vector density

In the topological phase the quantities of interest divide into two kinds.

- **Gauge-invariant quantities** are unchanged by a rotation within `M`:
  the subspace fidelity `‖P_M ψ_pred‖`, the combined edge weight
  `W_edge = tr(P_M P_edge)`, `|E_R|`, and the manifold density
  `ρ(n) = (P_M)_{nn}`, which sums to `tr P_M = 2`. Every model recovers these
  without labels (Section 6).
- **The single-vector site density `|ψ_pred(n)|²`** is not a well-posed
  per-`μ` target for a Nambu-basis folded-spectrum model. The prediction lies
  in the correct manifold (`‖P_M ψ‖ ≈ 1`) at an arbitrary internal angle `θ`,
  in practice a one-sided, Majorana-like profile. It matches neither the
  column returned by `eigh` (an energy eigenstate whose sign and `ψ₊/ψ₋`
  choice jump with `μ`) nor the invariant `ρ/2`.

**Proposition 3.** `ρ(n)/2` is the density of a member of `M` averaged over
the internal angle `θ`. Among unit vectors in `M`, the energy eigenstates
`{±ψ₊, ±ψ₋}` are the only ones whose per-site density equals `ρ(n)/2`, up to
`e^{−N/ξ}`. Every other member deviates at order one:

```
|φ(θ)(n)|² − ρ(n)/2 = ½ sin(2θ) (γ_L(n)² − γ_R(n)²) + O(e^{−N/ξ}),
```

with `γ_L`, `γ_R` the left- and right-localised Majorana profiles.

*Proof:* the derivation *manifold density rho* (local note, not published).

**Reporting rule.** Where the spectrum is degenerate, report the subspace:
`‖P_M ψ‖`, `W_edge`, `ρ(n)`. Topological-phase figures compare against
`ρ(n)/2`. In the trivial phase the target is non-degenerate, and the per-site
vector is a valid test once the `±E` branch is aligned to the reference.

---

## 5. The chiral basis determines the eigenvector

The Kitaev chain is in symmetry class BDI: in addition to particle–hole
symmetry it has a chiral symmetry. A fixed unitary `Ω` rotates `H(μ)` to the
sublattice-ordered Majorana basis, `Ω H(μ) Ω† = i M(μ)`, with `M` real
antisymmetric. The chiral symmetry `S = diag(+I_N, −I_N)` forces

```
M(μ) = [[0, h(μ)], [−h(μ)ᵀ, 0]],   h(μ) real N × N tridiagonal,
h_{nn} = −μ,  h_{n,n+1} = −(t+Δ),  h_{n+1,n} = −(t−Δ).
```

The non-negative BdG spectrum is the singular-value spectrum of `h(μ)`. The
`2N × 2N` eigenproblem becomes the singular value decomposition (SVD) of one
real tridiagonal `N × N` matrix that is linear in `μ` (derivation
*Nambu to chiral*, local note, not published).

Consequences of the change of basis:

1. **Halved dimension.** One non-negative `σ_k` carries both Nambu spinors
   through `ψ_c^± = ((u_k ± v_k)/2, (u_k ∓ v_k)/2)`.
2. **The `±E` pairing is a theorem**, `spec H = {±σ_k(h)}`, so no
   particle–hole term arises.
3. **`E ≥ 0` is structural.** The energy is the Rayleigh quotient
   `σ_R = u₁ᵀ h v₁`, non-negative once one global sign is fixed. No softplus
   pin is needed.
4. **Normalisation is structural.** For a chiral-symmetric `H`, every
   eigenstate at `±σ ≠ 0` has equal weight on the two sublattices, so
   `‖u‖ = ‖v‖ = 1` is an identity. The Nambu models normalise the stacked
   `2N` vector jointly, because normalising its halves separately would
   impose the false constraint `‖particle‖ = ‖hole‖`
   (derivation *eigenvector normalisation convention*, local note, not
   published).
5. **`μ → −μ` is a fold of a single vector.** `h(−μ) = −D h(μ) D` with
   `D = diag((−1)ⁿ)`, so `u₁(−μ) = −D u₁(μ)`, `v₁(−μ) = +D v₁(μ)` and
   `σ_k(−μ) = σ_k(μ)`. Feeding `|μ|` to the backbone makes `E(−μ) = E(μ)`
   exact and halves the training domain. At `μ = 0` the parity of `N`
   decides what the fold does. With `n` counted from 0, `h(0)` has a zero
   diagonal and couples even-index to odd-index components only. For even
   `N` it is non-singular (`σ₁(0) = 2.26×10⁻⁵` at `N = 20`, a local
   maximum), `u₁(0)` lies entirely on the odd indices, so `−D u₁(0) = u₁(0)`
   and the fold is continuous at `μ = 0`. For odd `N` it is singular,
   `σ₁(0) = 0`, and the fold flips the sign of `u₁` across `μ = 0`; the flip
   exchanges `ψ` and `−Ξψ` within an exactly degenerate pair and changes no
   gauge-invariant quantity. The chiral model samples `μ ∈ [0.01 t, 4t]`.
   The Nambu structural fold feeds `μ` itself to its backbone, whereas the
   chiral model feeds `|μ|`, which puts a kink in its features at `μ = 0`.
   *Corrected 5 December 2026:* this item previously said that `−D` is
   sign-discontinuous at `μ = 0` unless `u₁(0)` is supported on odd sites,
   implying a generic discontinuity, and gave the sampling edge as `0.05 t`.
   For even `N`, which includes every run of Sections 6 and 7, the condition
   always holds (`tests/kitaev/analytical/test_mu_zero_parity.py`).
6. **The near-zero eigenvector is determined.** The two-fold near-zero
   degeneracy of `H` is the particle–hole pair `(+λ₁, −λ₁)`. The SVD
   represents it by one singular value `σ₁ = λ₁`, which is simple and
   separated from `σ₂ = O(t)` by a factor of order `10⁴` that does not close
   with `N`. A simple singular value has singular vectors unique up to one
   shared sign (fixed by `resolve_singular_branch`). Since `u₁` and `v₁`
   localise at opposite ends, the reconstruction
   `ψ_c⁺ = ((u₁+v₁)/2, (u₁−v₁)/2)` carries weight at both ends: it is the
   balanced energy eigenstate `ψ₊`, with density `ρ/2`. The selection gap
   changes from `O(λ₁)` to `O(t)`, at every `N`.
7. **The objective reduces to `L_fsm + L_var`** on the `N × N` block, with
   equal weights, no schedule and no tunable parameters.
8. **The physics can be read from `h(μ)`:** the transition `|μ| = 2t` (from
   the characteristic equation, independent of `Δ`), the localisation length
   `ξ⁻¹ = −ln max|z_±|`, and the `ℤ₂` diagnostic `sign det h(μ)`.

**The internal angle is the particle–hole overlap.** For the members
`φ(θ) = cos θ · ψ₊ + sin θ · ψ₋` of the near-zero manifold (Section 3), with
`ψ₋ = ±Ξψ₊`,

```
φ(θ)ᵀ Ξ φ(θ) = ± sin 2θ.
```

An eigenvector with `E ≠ 0` is orthogonal to its partner `Ξψ`, which has
eigenvalue `−E`, so the energy eigenstates are the members of `M` with zero
overlap. The single Majorana modes (`θ = ±π/4`) are eigenvectors of `Ξ`. For
`ψ = (p, h)` the overlap is `2 p·h`, and `p·h = 0` is equivalent to
`‖p + h‖ = ‖p − h‖`, the equal sublattice weight of item 4. The separate
normalisation `‖u‖ = ‖v‖ = 1` of the chiral model therefore imposes
`ψᵀΞψ = 0` by construction. This constraint removes the continuous freedom
`θ`, and the `O(t²)` gap of item 6 then fixes the directions of `u₁` and
`v₁`. Checked numerically at `N = 20`: `|φᵀΞφ ∓ sin 2θ| < 10⁻¹⁰` on the
circle for `μ ∈ {0, 0.5, 1, 1.5}`, and `|ψ_kᵀΞψ_k| < 10⁻¹⁰` for all 40
eigenvectors at `μ = 0.7`. Recorded on 8 October 2026.

One consequence has not been tested. A Nambu-basis model whose output is
constrained to `p·h = 0` would be restricted, within `M`, to the energy
eigenstates. Section 8 attributes the determined eigenvector to the change of
basis. If such a model also recovers the per-site eigenvector, the
attribution belongs to the constraint, with the chiral basis as one way of
imposing it (Section 14).

Supporting notes: the derivations *chiral basis: what it buys* and
*parity vs energy eigenstate* (local notes, not published).

The failure of `nambu_baseline` and `structural_nambu` to recover the
per-site topological eigenvector is treated as settled: it is proved in
Section 3 and observed in Section 6. Later analyses study the chiral model on
its own.

---

## 6. Four-model comparison (run of record)

Run of record: session `20260830_canonical_four-model-comparison` (local run,
not published). Five seeds per model, final-epoch state
(`restore_best = False`), no early stopping. All four recipes share the
backbone, the Rayleigh-quotient energy, the probe, the metric set and the
240-point `μ` grid.

*Provenance.* The CSV is assembled from two runs, as recorded in the
session's `PROVENANCE.md`. The `nambu_baseline`, `structural_nambu` and
`chiral` rows are those of `20260829_144215_four-model-comparison`. The
`semi_supervised` rows come from `20260830_100538_four-model-comparison`,
which replaced an earlier dual-head model with the single-head
Rayleigh-quotient one.

*Epoch budget* (AdamW + L-BFGS): `semi_supervised` 4000 + 300,
`nambu_baseline` and `structural_nambu` 9000 + 300, `chiral` 12 000 + 300.
The budgets follow from the single-seed sweeps of Section 7. The final-epoch
protocol matters most for `semi_supervised`: once its physics weight has
annealed to 1 its validation loss is dominated by the folded-spectrum term,
reaches a minimum at epoch 136–239 and then rises, so best-validation
selection would cut training to a few hundred epochs.

*Optimiser footing.* `ChiralFSMLoss` averages each residual over the `N`
entries of a vector, the Nambu-basis losses over `2N`. AdamW is nearly
invariant to that scale, but the gradient-norm clip at 1.0 (AdamW phase only)
and the absolute default tolerances of L-BFGS act on the unscaled loss, so the
models are not on exactly equal optimiser footing. The effect has not been
measured.

*Trivial-phase alignment in the figures.* Branch canonicalisation
(`resolve_singular_branch`, tolerance `10⁻³`) leaves 88% of the topological
points of the 240-point grid ambiguous, because `σ₁ < 10⁻³` there; this is
consistent with scoring that phase by the gauge-invariant pair density. In the
trivial phase, `sweep_wavefunction_grid`, which draws the wavefunction
figures, chooses `ψ` or `Ξψ` by its overlap with the exact eigenvector. For
the Nambu-basis models the trivial-phase densities in those figures are
therefore not label-free. No column of the CSV uses that alignment.
Recorded on 5 December 2026.

Entries are the median over the five seeds, with the worst seed in
parentheses.

| metric | `semi_supervised` | `nambu_baseline` | `structural_nambu` | `chiral` |
|---|---|---|---|---|
| energy MAE, topological | `2.3e-4 (2.6e-4)` | `3.4e-5 (1.1e-4)` | `1.0e-5 (5.9e-5)` | `2.9e-6 (1.2e-5)` |
| energy MAE, trivial | `2.4e-5 (2.7e-5)` | `3.6e-6 (9.6e-5)` | `1.3e-6 (1.2e-5)` | `5.5e-7 (1.1e-6)` |
| subspace infidelity `1 − ‖P_M ψ‖`, mean over `μ` | `2.7e-4 (4.5e-4)` | `2.6e-5 (3.1e-4)` | `4.4e-6 (3.5e-5)` | `4.5e-6 (2.1e-5)` |
| subspace infidelity, worst `μ` | `6.7e-3 (1.0e-2)` | `2.7e-4 (4.9e-2)` | `7.7e-5 (2.8e-3)` | `9.6e-5 (2.8e-4)` |
| pair-density MAE, topological | `1.7e-3 (2.2e-3)` | `4.5e-4 (8.4e-4)` | `4.1e-4 (1.1e-3)` | `1.1e-4 (2.2e-4)` |
| single-vector density MAE, topological | `1.6e-2 (1.6e-2)` | `2.6e-2 (3.0e-2)` | `4.1e-2 (4.3e-2)` | `1.5e-4 (3.2e-4)` |
| `μ`-reflection residual, max over `μ` of `abs(E_R(−μ) − E_R(μ))` | `2.0e-3 (2.5e-3)` | `3.4e-4 (7.8e-2)` | `4.8e-7 (6.0e-7)` | `0 (0)` |
| independent loss terms / tunable weights | 4 / one anneal | 3 / one weight, one anneal | 2 / none | 2 / none |

Readings:

1. **Every label-free model recovers the gauge-invariant quantities**, at or
   below the semi-supervised model's error: energy MAE between `5×10⁻⁷` and
   `3×10⁻⁵` across both phases, mean subspace infidelity of order `10⁻⁵` or
   below, pair-density MAE of order `10⁻⁴`. The near-zero plateau and the
   kink at `|μ| = 2t` are captured. The failure in reading 2 is specific to
   the single vector.
2. **The single-vector topological density separates the chiral model from
   the three Nambu-basis models** by a factor of about 100 to 270 in the
   median (`1.5×10⁻⁴` against `1.6×10⁻²` to `4.1×10⁻²`). For the chiral
   model the single-vector and pair-density errors are both of order `10⁻⁴`:
   the prediction is the balanced member. For the Nambu models the
   single-vector error is one to two orders above the pair-density error, so
   the error lies in the undetermined angle `θ`, as Proposition 2 predicts.
3. **No Nambu-basis seed reaches a balanced member.** The single-vector
   density MAE of `structural_nambu` lies between `2.7×10⁻²` and `4.3×10⁻²`
   on all five seeds, and that of `nambu_baseline` between `1.8×10⁻²` and
   `3.0×10⁻²`. The seeds settle on different one-sided profiles (the spread
   visible in the seed-density figures), which is the behaviour expected of
   a flat objective whose angle is set by the initialisation. The chiral
   seeds all give the same balanced profile (`1.8×10⁻⁵` to `3.2×10⁻⁴`). The
   pair density of `structural_nambu`, a gauge-invariant quantity, varies
   more across seeds (`2.4×10⁻⁵` to `1.1×10⁻³`). An earlier version of this
   record reported the pair-density minimum as a single-vector value and
   described the single-vector error as bimodal; the CSV does not support
   that description.
4. **The `μ`-reflection residual is zero for the chiral model**, because the
   folded backbone evaluates `E(−μ)` and `E(μ)` as one computation. It is at
   float32 round-off for `structural_nambu` (two backbone passes) and is
   learned for the other two, where it reaches `7.8×10⁻²` on one
   `nambu_baseline` seed.
5. **An earlier trivial-phase advantage did not survive multi-seed
   re-running.** Single runs with an intermediate sampling configuration had
   suggested that the chiral model was about 700 times more accurate than
   `structural_nambu` in the trivial phase (`6.5×10⁻⁶` against `4.6×10⁻³`),
   which was attributed to the conditioning of the dense `2N × 2N` residual.
   At fixed budget over five seeds, with the transition shoulders sampled
   properly, both reach a trivial-phase energy MAE of order `10⁻⁶`. The gap
   was a sampling artefact. The chiral model keeps a modest advantage
   (`5.5×10⁻⁷` against `1.3×10⁻⁶`). The `structural_nambu` model card has
   been corrected accordingly.
6. **Structural constraints bound the worst case; soft constraints do not.**
   The worst-`μ` subspace infidelity stays at or below `2.8×10⁻³` on every
   seed of `structural_nambu` and `chiral`. It reaches `4.9×10⁻²` on one
   `nambu_baseline` seed and lies between `4×10⁻³` and `1.0×10⁻²` on every
   `semi_supervised` seed. In the earlier 3300-epoch pilot
   (`20260828_185352`) the soft-constraint models were worse: up to `0.29`
   for `nambu_baseline` and `0.77` for the old dual-head `semi_supervised`.
   The large values are localised at a few `μ` near the parity crossings and
   the transition.
7. **Failures of the soft-constraint models are partly correlated within a
   seed.** In the pilot, the two `nambu_baseline` seeds with the largest
   energy error also had the largest reflection residual (`0.02`, `0.08`)
   and the largest subspace infidelity. In the run of record the largest
   energy error and the largest subspace infidelity again fall on one seed
   (seed 1), while the largest reflection residual falls on another
   (seed 2). The structural models show no comparable outlying seed.
8. **The chiral model does not resolve the exponentially small splitting.**
   Inside the topological phase its predicted `σ₁(μ)` has a floor of about
   `3×10⁻⁵`, its own noise level, while the true `λ₁` is between `10⁻⁷` and
   `10⁻⁵` over most of the phase. The model gets the near-zero subspace, the
   energy magnitude and the balanced eigenvector; it does not reproduce the
   finite-size hybridisation gap.
9. **The magnitude of the training loss is not a measure of quality.** Its
   floor is set by the loss family and the sampling: about `0.053` for
   `chiral` (twice `⟨σ₁²⟩`, from `‖hv‖² + ‖hᵀu‖²`), and about
   `0.012`–`0.013` for the three Nambu-basis models (`⟨E₁²⟩`). The chiral
   model has the highest final training loss and the best accuracy against
   exact diagonalisation. Only the tail slope and the probe metrics are
   informative.
10. **The chiral model is less accurate than `structural_nambu` in the
    combined edge weight.** The edge-weight MAE (`edge_mae` in the CSV,
    which the table above omits) has median `3.7×10⁻⁴` and worst seed
    `7.4×10⁻⁴` for `chiral`, against `1.4×10⁻⁴` and `2.8×10⁻⁴` for
    `structural_nambu`. The cross-seed standard deviation of the edge weight
    in the `xai` dispersion figures shows the same ordering (up to about
    `2×10⁻³` against about `10⁻³`). Both values are small, and the edge
    weight is a gauge-invariant quantity that every model recovers
    (reading 1), but the chiral model's advantage does not extend to this
    metric. Recorded on 8 October 2026; the cause has not been examined.

**Labels do not resolve the topological eigenvector.** The `ψ`-label term of
`semi_supervised` acts on 700 gauge-fixed `eigh` rows, but it fixes only the
global sign of `ψ`; it does not select a member of the near-zero manifold.
Its single-vector topological density MAE (`1.6×10⁻²`) is in the same range
as the label-free Nambu models. Replacing the dual-head model with the
single-head Rayleigh-quotient model removed the seeds on which the subspace
was lost (worst-`μ` infidelity `0.6` reduced to `10⁻²`) and put the model on
the same protocol as the label-free ones.

---

## 7. Budget sensitivity

Single-seed (seed 0) sweeps over 3300, 6300, 9300 and 12 300 total epochs:
sessions `20260829_081741_four-model-comparison-budget-sweep` and
`20260829_145835_four-model-comparison-budget-sweep` (local runs, not
published).

| model | full-domain energy MAE, 3300 → 12 300 epochs | behaviour |
|---|---|---|
| `chiral` | `5.2×10⁻⁵ → 3.5×10⁻⁶` | monotone descent; consistency residual still falling at every budget |
| `structural_nambu` | `2.0×10⁻⁴ → 1.8×10⁻⁵` | plateau by about 9300 |
| `nambu_baseline` | `2.7×10⁻⁴ → 2.5×10⁻⁵` | largely flat by about 9300 |
| `semi_supervised` (old dual-head model, `restore_best = True`) | `2.7×10⁻⁴ → 1.9×10⁻⁴` | insensitive to budget |

Two consequences follow. First, the unequal budgets of the run of record are
justified: the two Nambu-basis label-free models would not benefit from more
epochs. Second, the chiral model's numbers in Section 6 are upper bounds on
its error: its consistency residual was still descending at 12 300 epochs on
every seed (the tail slope `var_tail_decades` is between `0.5` and `1.2` in
the run-of-record CSV).

Longer training does not make the Nambu objective select a balanced member:
at the 9300-epoch budget of the run of record every `structural_nambu` seed
remains one-sided (Section 6, reading 3).

---

## 8. Origin of the loss reduction

| | `nambu_baseline` (`PinnedFSMLoss`) | `chiral` (`ChiralFSMLoss`) |
|---|---|---|
| physics terms | `fsm`, `var` | `fsm`, `var` |
| redundant term | `0.1·ph` (equal to `var`, Proposition 1) | none |
| soft branch pin | `w(epoch)·pin`, annealed from `1.0` to `0.01` | none |
| tunable parameters | one fixed weight, one anneal schedule | none |

Model 3 already removes `ph` and `pin` by symmetry argument while staying in
the Nambu basis, so the reduction to a two-term objective without schedule or
weights does not depend on the change of basis. The change of basis adds what
Model 3 cannot reach: the determined eigenvector, the halved dimension and
the single-vector `μ`-fold.

**General prescription.** When the target degeneracy of a PINN eigensolver is
protected by a group `G`, decompose the output space into irreducible
representations of `G`. In the block containing the target the degeneracy is
lifted (here, to a simple smallest singular value), the eigenvector becomes
determined, and the loss no longer needs terms that enforce `G`. The argument
is group-theoretic and should transfer to other symmetry classes. It is
demonstrated once here, and the literature search for this project did not
find it stated as a general recipe for PINN eigensolvers.

---

## 9. Secondary observations

1. **A structural constraint can leave a residual gauge.** With the norm,
   the `±E` pairing and the `μ`-parity structural, a branch gauge
   `(u, v) → (u, −v)` remained. It is invisible in every gauge-invariant
   metric and appears only in the split of a single vector between particle
   and hole sectors. In `structural_nambu` the trivial-phase sectors were
   swapped until an evaluation-time `Ξ`-branch alignment was added. In
   `chiral` the gauge is closed structurally by `resolve_singular_branch`.
2. **A flat loss does not indicate a converged model.** `L_fsm` reaches its
   floor `⟨λ₁²⟩` by about epoch 150 and stays there, while the probe-measured
   errors keep falling for thousands of epochs. Stopping on the total loss
   would end training an order of magnitude early in accuracy. This is the
   reason for the fixed epoch budget.
3. **L-BFGS requires a stationary objective.** Run with strong-Wolfe line
   search on a frozen collocation pool, it lowers `L_var` by a further order
   of magnitude (about `3×10⁻⁵` to `4×10⁻⁷`) in a few hundred iterations
   while the total loss appears flat. On a streaming objective the
   quasi-Newton curvature estimate has no fixed function to approximate.
4. **A redundant loss term has a cost** (Section 2): it adds computation, and
   the loss appears to enforce more physics than it does.
5. **The chiral model's branch gauge is weak at finite-size zero-mode
   points.** `det h(μ)` changes sign `N` times for `|μ| < 2√(t²−Δ²)`
   (`≈ 1.73 t`), so `σ_min(μ) → 0` at isolated interior points. There the
   consistency term is weighted by `σ₁` and nearly vanishes, and a seed can
   acquire a local flip of the relative sign of `u` and `v`. The subspace
   infidelity then has a spike at that `μ` only. The effect is discrete and
   seed-dependent, occurs at isolated points, and does not change the
   direction of either singular vector. For odd `N` the fold point `μ = 0`
   is a second instance, because `h(0)` is then singular. For even `N` it is
   not: at `N = 20` the zeros of `σ₁` lie near `μ = 0.129, 0.385, 0.633,
   0.866, 1.08, 1.27, 1.43, 1.56, 1.66` and `1.71 t`, while `σ₁(0) =
   2.26×10⁻⁵` is a local maximum. *Corrected 5 December 2026:* this item
   previously named `μ = 0` as a second instance without the parity
   condition (note *more info*, local note, not published); that holds
   only for odd `N`.

---

## 10. System-size behaviour of the chiral model (provisional)

Experiment `experiments/siren_lowest/chiral_n_sweep.py`, session
`20260829_144145_chiral-n-sweep` (local run, not published):
`N ∈ {5, 10, 25, 50, 75, 100}`, three seeds, `chiral` (9000 + 300 epochs)
and `structural_nambu` (6000 + 300, trained for provenance; the analysis
concerns the chiral model).

**Status.** These numbers are provisional. Every run of this session was
scored at a best-validation state instead of the final epoch (Section 13,
item 1), so the protocol differs from Section 6. The sweep must be re-run
before the values below are quoted.

Observations from the existing session (median over seeds):

- **Energy is recovered at every `N`.** The chiral topological energy MAE is
  between `2×10⁻⁶` and `3×10⁻⁵` across the ladder. The `O(t)` singular gap
  that protects `σ₁` does not close with `N`.
- **The worst-`μ` subspace infidelity of the chiral model stays bounded.** It
  is at most `1.9×10⁻²` over the ladder (`1.6×10⁻²` median at `N = 100`). For
  `structural_nambu` it rises from below `10⁻³` at `N ≤ 25` to `3×10⁻²` at
  `N = 50`, `0.10` (worst seed `0.65`) at `N = 75` and `0.08` (worst seed
  `0.25`) at `N = 100`: the Nambu model loses the near-zero subspace at some
  `μ` once `N ≳ 50`.
- **`N = 5`.** The localisation length `ξ ≈ 1.8` sites is a large fraction
  of the chain, so the near-zero pair is only weakly separated from the bulk,
  and the fold point `μ = 0` occupies a visible part of the topological
  window. The chiral advantage in single-vector density narrows but remains
  (`5.0×10⁻⁴` against `1.3×10⁻¹` for `structural_nambu`), and the chiral
  error is concentrated near `μ = 0`. Gauge-invariant recovery is unaffected.
  *Corrected 5 December 2026:* this is consistent with `N = 5` being odd,
  so that `σ₁(0) = 0` and `μ = 0` is an exact zero-mode point (Section 9,
  item 5). It does not carry over to even `N`, where `μ = 0` is not a zero
  of `σ₁`; there the `|μ|` input kink of the chiral model is an untested
  candidate cause of error near `μ = 0`.
- **A large-`N` chiral density gap, not yet explained.** The difference
  between the chiral single-vector and pair-density MAE is below `10⁻³` up
  to `N = 50` (`3.7×10⁻⁵` there) and then rises to `1.1×10⁻²` at `N = 75`
  and `8.7×10⁻³` at `N = 100`. Dilution of a per-site average would lower
  the value as `N` grows, so it is not the cause. Two candidate causes have not been
  separated: the number of interior `σ_min → 0` points grows with `N`
  (Section 9, item 5), and the fixed 9000-epoch budget becomes insufficient
  for larger `N` (Section 7 shows the chiral model does not plateau). The
  best-validation scoring is a third possible contributor. A fourth was noted
  on 5 December 2026: `N = 75` is odd, so `μ = 0` is an exact zero of `σ₁`
  there (Section 9, item 5). `N = 100` is even and shows a gap of similar
  size, so parity alone does not explain it.

One caveat applies to the `structural_nambu` rows. The per-site density MAE
averaged over all `N` sites depends on length, because the edge modes occupy
about `2ξ` sites at every `N`, so no monotonicity claim should be read from
those rows directly (derivation *under-determination and N scaling*,
local note, not published).

---

## 11. Full-SVD chiral extension (not converged)

This work lives on the `chiral-full-svd` branch and is outside the scope of
the four-model study. It is recorded here as a partial result.

The single-triple chiral model fixes the near-zero subspace and the balanced
eigenstate. It does not provide a signed, smooth left or right Majorana
wavefunction in the degenerate phase. The variant `SirenPINNChiralFull` with
`ChiralSVDLoss` targets this by emitting the whole decomposition
`h(μ) = U(μ) Σ(μ) V(μ)ᵀ`, with `U ∈ SO(N)` from the matrix exponential of a
skew generator, `Σ ≥ 0` from a softplus, and a single Frobenius residual
`⟨‖hV − UΣ‖_F²⟩`.

Analytical results (derivation *chiral-SVD determinant and fold*, local note,
not published):

- `det h(μ) = gᴺ U_N(−μ/2g)` with `g = √(t²−Δ²)` and `U_N` the Chebyshev
  polynomial of the second kind, so `det h` changes sign `N` times for
  `|μ| < 2g`. An unconstrained `SO(N) × ℝ₊ × SO(N)` frame has
  `det = Π σ_k ≥ 0` and cannot represent `h(μ)` where `det h < 0`, which is
  about the inner 86 % of the topological phase. The remedy is an analytic
  reflection of the last column, `V = V_so · diag(1, …, 1, s(μ))` with
  `s(μ) = sign det h(μ)`.
- The `μ → −μ` fold acts on the whole frame: `U(−μ) = −D U(μ)`,
  `V(−μ) = D V(μ)`, `Σ(−μ) = Σ(μ)`. The determinant bookkeeping assumes even
  `N`.
- The agreement of the frame's `det_sign` with the analytic value is `1.000`
  on the full grid from early in training in every run.

Empirical status (`N = 20`, CPU, because the matrix exponential is not
supported on MPS):

| session | epochs, seeds | outcome |
|---|---|---|
| `20260830_164847` | 3000 + 100, 1 seed | topological energy MAE `8.5×10⁻²`; spectrum MAE `5.1×10⁻²` |
| `20260830_174935` | 3000, seeds 0–1 | full-domain energy MAE `1.3×10⁻¹` and `3.3×10⁻¹` |
| `20260830_194617` | 12 000, seeds 0–2, `reweight_eps = 10⁻²` | at 10 000 epochs: spectrum MAE about `8.7×10⁻²`, lowest-pair energy MAE about `5.7×10⁻²`, subspace infidelity about `0.10` |

The best result is one to two orders of magnitude short of the single-triple
chiral model on every shared metric. Fitting a full orthogonal frame is a
stiffer optimisation than fitting one singular triple.

---

## 12. Neural operators over the chain family (exploratory)

Branch `feat/neural-operators`; notebook
`notebooks/operators/chiral-neural-operator.ipynb`; session
`20261015_213105_chiral-neural-operator` (local run, not published; one seed,
final-epoch state). The single-chain models of Sections 6–10 fix `N` and
`Δ`. Here one network learns the map `(μ, Δ, N) ↦ (u, v)` to the smallest
singular pair of `h(μ; Δ, N)` over `Δ ∈ [0.2, 0.8] t` and a set of chain
lengths, with `ψ` and `E` reconstructed as in the chiral model. Two operator
families are compared:

- a DeepONet, which takes `N` as an input;
- a Fourier neural operator (FNO), whose grid is the site axis.

Each is trained label-free on the chiral functional (`L_fsm + L_var`, with
per-row norms) and, as a control, supervised on exact singular pairs.

Setup:
- training lengths `N ∈ {8, 10, …, 32}`;
- held-out lengths `15, 21, 27`; extrapolation lengths `40, 48, 64`;
- 2000 epochs × 8 steps × 1024 points of AdamW, with no L-BFGS.

Per-band means over the length sweep at `Δ = 0.5` (relative L² error of
`(u, v)`, minimised over the two sign gauges; a random unit vector scores
about 1.4):

| run | rel. L², training N | held-out N | extrapolation N | energy MAE, training N |
|---|---|---|---|---|
| DeepONet, label-free | 0.70 | 0.74 | 1.16 | `6.6×10⁻²` |
| DeepONet, supervised | 0.32 | 0.72 | 1.13 | `6.6×10⁻²` |
| FNO, label-free | `3.9×10⁻³` | 0.53 | 0.84 | `4.1×10⁻⁶` |
| FNO, supervised | `7.8×10⁻³` | 0.65 | 0.83 | `2.9×10⁻⁵` |

Readings:

1. **The label-free FNO learns every training length**, more accurately than
   its supervised twin. On the training length `N = 20` it reaches the
   accuracy of the chiral PINN trained on that chain alone (Section 6
   medians):

   | metric | label-free FNO | chiral PINN, `N = 20` only |
   |---|---|---|
   | topological energy MAE | `5.2×10⁻⁶` | `2.9×10⁻⁶` |
   | mean subspace infidelity | `9.1×10⁻⁶` | `4.5×10⁻⁶` |
   | worst-`μ` infidelity | `7.1×10⁻⁵` | `9.6×10⁻⁵` |

   The comparison is indicative only: one seed against five, a 200-point
   half-domain grid against 240 two-sided points.
2. **Neither FNO generalises in `N`.** The error is low at every trained
   (even) length and large at every untrained one. Relative L², averaged
   per phase, at `Δ = 0.5`:

   | chain length | topological | trivial |
   |---|---|---|
   | trained (even, 8–32) | ≤ `8.4×10⁻³` | ≤ `2.9×10⁻³` |
   | odd, 9–31 | `5×10⁻²` – 0.20 | 0.22 – 1.25 |
   | 34 (even, beyond the range) | 0.20 | 1.11 |
   | 40–64 | 0.27 – 0.31 | 1.33 – 1.40 |

   The supervised FNO fails in the same way, so the cause is not the physics
   functional.
3. **The DeepONet does not fit the training lengths**, with or without
   labels.

Diagnosis (plan *neural-operator v2*, local note, not published):

- **The solutions learned are high-frequency.** The bulk symbol
  `ε(k) = −μ − 2t cos k − 2iΔ sin k` of `h` has its minimum modulus at
  `k = π` for `μ > 0`, the half both operators represent: deep in the
  trivial phase `u` and `v` change sign at every site.
- **The FNO keeps too little of that signal.** Its 16 retained Fourier bins
  hold a mean of 17 % of the spectral power of the exact `(u, v)` at
  `N = 32`, and 4 % at `N = 64`.
- **The DeepONet trunk cannot easily produce it.** A smooth function of the
  site position is biased against an alternating sign.
- **The fix is exact.** The reflection `u(−μ) = −D u(μ)`, `v(−μ) = D v(μ)`
  lets the operator represent the smooth `μ ≤ 0` half instead, which raises
  the FNO's retained fraction to 96 % at `N = 32` and 81 % at `N = 64`.
- **Training on even lengths only explains the odd-length failure.** Where
  the solution alternates, the relative sign of the two ends is
  `(−1)^(N−1)`, and the training set contains only one parity. The failure
  sits in the trivial phase, where the alternating standing wave spans the
  chain.
- **A fixed bin count explains the failure beyond the range.** With a fixed
  number of retained bins, bin `j` is the wavenumber `2πj/L`, so each weight
  means a different physical wavenumber at every length, and the band shrinks
  as `N` grows. The FNO therefore learns the training lengths individually.
  An FNO is invariant under refinement of a fixed domain; a longer chain at
  fixed spacing is domain extension.

### Version 2

Session `20261016_032449_chiral-neural-operator` (local run, not published; one
seed).

Changes from version 1:
- the operators represent the smooth `μ ≤ 0` half and obtain `μ > 0` by the
  reflection;
- training lengths: all `N` in 8–32 except `13, 20, 22, 27`, which are held
  out (both parities, every residue mod 4);
- extrapolation lengths 33–64;
- a third model, FNO-k, whose spectral weights are defined on 33 physical
  wavenumbers in `[0, π]` and which has no grid coordinate.

Same budget as version 1 (2000 epochs × 8 steps). Acceptance criteria were
fixed in advance (plan *neural-operator v2*, local note, not published).

| run | parameters | rel. L², training N | held-out N | held-out / training | beyond the range | energy MAE, held-out N |
|---|---|---|---|---|---|---|
| DeepONet, label-free | 34k | `9.7×10⁻³` | `9.7×10⁻³` | 1.0 | 0.37 | `2.3×10⁻⁵` |
| DeepONet, supervised | 34k | `1.9×10⁻²` | `1.9×10⁻²` | 1.0 | 0.39 | `1.9×10⁻⁴` |
| FNO, label-free | 625k | `1.3×10⁻³` | `1.5×10⁻³` | 1.1 | 0.084 | `6.4×10⁻⁷` |
| FNO, supervised | 625k | `1.8×10⁻³` | `2.3×10⁻³` | 1.3 | 0.096 | `3.8×10⁻⁶` |
| FNO-k, label-free | 1.18M | `1.1×10⁻³` | `2.0×10⁻³` | 1.9 | 0.080 | `8.1×10⁻⁷` |

Readings:

1. **The diagnosis is confirmed.** Held-out lengths now cost a factor of
   1.1–1.9 over training lengths, against about 140 in version 1, and the
   DeepONet fits (`10⁻²` against 0.7). The parity criterion is passed by
   every FNO run.
2. **The fit gate is passed by the FNO and missed narrowly by the supervised
   DeepONet** (`1.9×10⁻²` against `10⁻²`). Its label-free twin reaches
   `9.7×10⁻³`. The label-free runs are more accurate than the supervised ones
   for both architectures.
3. **On a held-out chain the operator beats the dedicated model.** At
   `N = 20`, a held-out length, the label-free FNO is more accurate than the
   Section 6 chiral PINN trained on that chain alone:

   | metric | label-free FNO | chiral PINN |
   |---|---|---|
   | topological energy MAE | `6.0×10⁻⁷` | `2.9×10⁻⁶` |
   | mean infidelity | `1.1×10⁻⁶` | `4.5×10⁻⁶` |
   | worst-`μ` infidelity | `5.9×10⁻⁶` | `9.6×10⁻⁵` |

   Single seed against a five-seed median, on different `μ` grids.
4. **The runs are budget-limited inside the range.** The training and
   held-out errors were still falling at the cut-off (−0.10 to −0.26 decades
   per 1000 epochs). The extrapolation error settles within about 100 epochs
   and does not move.
5. **The jump in error at `N = 33` is caused by the padding rule.** The
   padding `max(⌈N/4⌉, 8)` is 8 sites for every training length and first
   changes at `N = 33`. Re-scoring the saved weights with the padding held at
   8 sites removes the jump. At `N = 33` FNO-k goes from `4.1×10⁻²` to
   `5.1×10⁻³` (topological phase).
6. **With fixed padding, the two FNOs extrapolate the two length scales
   separately.** Relative L² at `N = 64`:

   | phase | FNO-k | FNO |
   |---|---|---|
   | topological (end modes) | `6.3×10⁻²` | 0.30 |
   | trivial (standing wave) | 0.25 | `3.8×10⁻²` |

   The end modes are fixed in sites, and FNO-k is a convolution in site
   units. The standing wave scales with the chain, and the FNO's bin-indexed
   weights and grid coordinate are relative to the chain. For FNO-k, a long
   chain's standing wave lies at wavenumbers below every bin seen in
   training.
7. **Pairing.** At `N = 24` the FNO errors are flat inside the training
   interval (≈ `10⁻³`), larger at its long-`ξ` edge `Δ = 0.2 t` (≈ `10⁻²`),
   and reach `6×10⁻³` at `Δ = 0.9 t` and `9×10⁻²` at `Δ = 0.1 t`, where the
   end modes overlap.
8. **Per-chain fine-tuning (the PINO step) from the operator.** At `N = 64`
   it reaches an energy MAE of `1.6×10⁻⁶` and relative L² of `3.4×10⁻³`
   within 130 epochs (100 AdamW + 30 L-BFGS). The same architecture from
   scratch on that fine-tuning schedule stays at about 0.65 and 0.5. That
   control uses a fine-tuning learning rate, so it shows the operator's
   head start rather than the cost of a well-tuned single-chain run.

Status: provisional (single seed). Open next:
- a fixed padding width;
- a model with both a site-scale and a chain-scale path;
- a longer budget;
- a seed ensemble.

### Post-v2 analysis (no new training)

These results come from exact linear algebra and from re-scoring the v2
weights. Scripts: *neural-operator v3 checks* (local scripts, not published).
Review and v3 proposal: *neural-operator v3 review* (local note, not
published).

1. **Exact reflection symmetry.** `R h R = hᵀ` with `R : n ↦ N−1−n`, so
   `u = ±R v` for the simple pair. Verified to `10⁻⁸` for `Δ ∈ {0.2, 0.5,
   0.8}`, `N ∈ {8, 9, 20, 33}` and `μ` of both signs. Projecting the v2
   outputs onto the identity lowers the error by 10–30 % in the trivial
   phase and leaves the topological phase almost unchanged.
2. **The target is a four-term exponential sum at every `N`.** `v` is a
   combination of `zⁿ` with `a(z) a(1/z) = σ₁²`,
   `a(z) = −(t−Δ)/z − μ − (t+Δ) z`. The least-squares residual is
   `10⁻¹¹`–`10⁻¹⁶` for `N ∈ {16, 64, 128}`. At `Δ = 0.5`:
   - **topological phase:** `|z| = ρ, 1/ρ`, edge exponentials fixed in
     sites;
   - **trivial phase:** two roots on the unit circle (the standing wave)
     and one boundary layer of under one site at each end.

   In the reflected representation, the trivial-phase target overlaps
   `sin(π(n+1)/(N+1))` at 0.991–0.9999.
3. **The physics loss becomes harder to optimise as `N²` in the trivial
   phase.** The condition number `σ_max² / (σ₂² − σ₁²)` is 6.2–6.8 at
   `μ = 0.5` for `N` from 16 to 128. At `μ = 3.5` it is 75, 280, 1100 and
   4300 for `N` = 16, 32, 64 and 128.
4. **The v2 predictions lie in the basin of the correct pair at every
   extrapolated length.**
   - Two steps of Rayleigh-quotient iteration from the FNO or FNO-k output
     reach `σ₁` for 100 % of the 160-point `μ` grid at `N ∈ {20, 32, 48,
     64}`.
   - The refined error is `≤ 5×10⁻⁶`, including where the raw error is 0.3.
   - From a uniform start the same iteration finds `σ₁` for none of them.
5. **The Wedin bound held for every prediction but does not rank errors.**
   The bound `sin θ ≤ ‖residual‖ / (σ₂ − |λ|)` held for 100 % of
   predictions. Within a phase, the Spearman correlation between residual
   and error ranges from −0.88 to 0.98.

---

## 13. Methods notes and corrections

These items were found during the code review of October 2026. Each records
what was affected.

1. **The system-size sweep was scored at a best-validation state.**
   `chiral_n_sweep.py` built its trainer configuration from the
   `TrainerConfig` defaults, which set `restore_best = True`. With a
   validation loader present, each phase of each run ended by restoring its
   lowest-validation-loss state, contrary to the fixed-budget protocol of
   Section 1. In session `20260829_144145` all 36 runs were restored in both
   phases. The AdamW state came from as early as epoch 4353 of 9000
   (`chiral`) and 2880 of 6000 (`structural_nambu`). The L-BFGS state came
   from a median of the 11th (`chiral`) and 7th (`structural_nambu`) of 300
   epochs, and from the first five epochs in 17 of the 36 runs, so the
   second phase contributed little to the scored models. Session
   `20260905_083358` (float64, unfinished) has the same defect. Fixed in
   `7dc25be`: both experiment scripts now share one configuration with
   `restore_best = False` and no early stopping. The four-model runs of
   Sections 6 and 7 set `restore_best = False` explicitly and are not
   affected. Section 10 is provisional until the sweep is re-run.
2. **Float64 training used a float32-rounded pairing.** The training
   operators `(H_base, H_μ, Ξ)` were assembled in float32 and then cast, so a
   float64 run with a pairing that float32 cannot represent exactly trained
   on a perturbed value (for example `Δ = 0.3` became `0.30000001192…`).
   `Δ = 0.5` is exact in float32, so no run at the study's parameters is
   affected. Fixed in `7b3041b`.
3. **Three analysis routines failed on float64 models.**
   `sweep_seed_dispersion`, `sweep_residual_field` and
   `build_wavefunction_movie` built their `μ` grid in float32 and raised a
   dtype error on a float64 model. They produced no wrong values. Fixed in
   `d934034`; every sweep now uses the model's own dtype.
4. **Seed colours differed between the static figures and the seed-fan
   animation.** The two used different colour ramps, so a seed's colour in
   the animation did not match its colour in the publication figure. Both
   now use `style.seed_colours`, which is the static figures' ramp
   (`f632ff2`). Animations rendered before this change should not be compared
   with the static figures by colour.
5. **The `structural_nambu` model card carried an outdated trivial-phase
   claim** (Section 6, reading 5). Corrected in `e380407`. Cards written by
   earlier runs retain the old text.
6. **`notebooks/analysis/n-sweep-analysis.ipynb` could not be run**, because it
   imported names that `chiral_n_sweep.py` no longer provided. The imports
   work again. Its stored outputs are those of session `20260829_144145` and
   inherit item 1.
7. **The code refactor of October 2026 leaves the results unchanged.** A
   reduced-budget, two-seed run of `four_model_comparison.py` gives the same
   CSV entries (including the hash of each model's weights), the same
   checkpoint tensors and byte-identical figures under the pre-refactor code
   (commit `8defbe9`) and the current code. For `chiral_n_sweep.py`, reduced
   float32 and float64 runs give identical trained weights once the
   correction of item 1 is applied to the old code. Their evaluation metrics
   then agree to round-off (relative differences below `10⁻¹³` in float64 and
   below `10⁻⁶` in float32), because both scripts now share one scoring
   routine. The check used short runs; the full runs of Sections 6, 7 and 10
   were not repeated.
8. **The analytic-floor line on the loss-component figures is not on the
   scale of the plotted series.** Found on 8 October 2026 while reviewing
   presentation figures. `fsm_convergence_floor` returns
   `factor · mean(E₁²)` over the uniform 240-point evaluation grid
   `MU_GRID`, which gives `0.712` for the Nambu losses and `1.424` for the
   chiral loss. The logged `fsm` series is a mean over vector components as
   well as over the batch, and the batch follows the region-weighted
   training distribution. With `⟨E₁²⟩ = 0.516` over `HALF_REGIONS` (and, by
   symmetry, `FULL_REGIONS`), its attainable minimum is `⟨E₁²⟩/2N = 0.0129`
   for the Nambu losses and `2⟨E₁²⟩/N = 0.0516` for the chiral loss, in
   agreement with the observed plateaus (Section 6, reading 9). The plotted
   line lies above the attainable minimum by a factor of about 55 (Nambu)
   and 28 (chiral), so the `fsm` curve sits below the line labelled as its
   floor. The floors quoted as `⟨E₁²⟩` and `2⟨σ₁²⟩` in Sections 3 and 6 are
   these per-component values. No metric, table entry or trained model is
   affected. Fixed on 27 November 2026: `fsm_convergence_floor` now divides
   by the residual's entry count (`2N` in the Nambu basis, `N` in the
   chiral basis) and accepts weights, and `save_figures` averages it over
   the preset's training mixture of regions. At `N = 20` the line is now
   drawn at `1.29×10⁻²` (half-domain Nambu), `1.20×10⁻²` (full-domain Nambu,
   whose mixture weights the transition band differently) and `5.15×10⁻²`
   (chiral). Figures rendered before that date still carry the old line.
9. **`h(μ)` is tridiagonal.** Found on the same date. Section 5, the README,
   the chiral notebook, the recipe cards and several docstrings describe the
   chiral block as bidiagonal (19 tracked occurrences in 10 files). With
   diagonal `−μ`, super-diagonal `−(t+Δ)` and sub-diagonal `−(t−Δ)` it has
   three non-zero diagonals, and it is bidiagonal only at `Δ = ±t`. The
   error is one of terminology. The entries, the code and every result are
   unaffected, and the Chebyshev form of `det h` in Section 11 is that of a
   tridiagonal matrix. Corrected on 6 December 2026 in Section 5, the
   README, the three chiral notebooks, the recipe cards, the package
   READMEs, the chiral entry of the XAI internalisation table and the
   name of the test of the block's entries. Model cards written from
   that date call `h(μ)` tridiagonal; cards written earlier keep the
   old word.
10. **The sampler re-organisation of November 2026 leaves the results
    unchanged.** Phase 2 of the package re-organisation moved the samplers
    into `trainkit.sampling` and replaced `build_sampling` and its `mode`
    strings with the `frozen` and `stream` loaders. Seeded draws through the
    new interface reproduce those of the old one bit for bit for every
    sampler (the frozen pool, streamed batches, the curriculum and adaptive
    samplers, the operators' labelled and label-free parameter batches, and
    the labelled dataset), as does the loss history of a short two-phase
    chiral run on the CPU. Smoke runs of `four_model_comparison.py` (four
    models, five seeds) and `chiral_svd_spectrum.py` (seed 0) give identical
    CSV entries, apart from wall time, and identical checkpoint tensors under
    the code before the change (commit `85a4b7a`) and after it. The operator
    models have no scripted run; `tests/operators/test_pinned_training.py`,
    written before the change, pins the per-step losses of four three-step
    operator runs and passes unchanged. The check used short runs; the full
    runs of Sections 6, 7, 10, 11 and 12 were not repeated.
11. **Moving the physics out of the trainer leaves the results unchanged.**
    Phase 3 of the re-organisation changed the loss interface to
    `loss(model, batch, epoch)`: each loss now builds its own operators from a
    `Problem` (the chain's `N`, `t` and `Δ`), and the trainer no longer passes
    `(H_base, H_μ, Ξ)`. The per-`μ` residuals moved to `kitaev.residuals`.
    Short seeded two-phase runs on the CPU, recorded through the old
    interface before the change, reproduce bit for bit through the new one:
    every loss (`PinnedFSMLoss`, `NambuFSMLoss`, `SemiSupervisedFSMLoss`,
    `SemiSupervisedLoss`, `ChiralFSMLoss` and `ChiralSVDLoss` with its
    reweighting, curriculum and gauge term), the probe metrics, the final
    weights, the three pointwise residuals and the conditioning and
    residual-field sweeps. The smoke runs of item 10 again give identical CSV
    entries, apart from wall time, and identical checkpoints, and the pinned
    operator losses are unchanged. A second change in the same phase sums
    the logged loss components on the device and reads them back once per
    epoch, in place of one host synchronisation per component and batch
    (a 9% shorter wall time on a short MPS run). The per-epoch averages of
    the training metrics then accumulate in float32 and differ from the
    float64 sums by at most `6 × 10⁻⁸` relative in the runs above; the
    weights, the validation losses and the probe metrics are unchanged. The
    full runs were not repeated.
12. **Splitting the source into packages leaves the results unchanged.**
    Phase 4 of the re-organisation moved the code into six top-level
    packages (`kitaev`, `trainkit`, `siren_lowest`, `siren_spectrum`,
    `operators`, `analysis`), with the experiment scripts under
    `experiments/siren_lowest/` and `experiments/siren_spectrum/`, and
    changed no code path. The smoke runs of item 10, run from the new
    script locations, give CSV entries identical to those of item 11 (460
    and 24 cells, apart from wall time) and identical checkpoints (21), and
    the pinned operator losses are unchanged. The full runs were not
    repeated.
13. **Training through presets leaves the results unchanged.** Phase 6 of
    the re-organisation added one generic `trainkit.train(preset, ...)` and a
    `Preset` per model in each thread (`Chiral`, `Nambu`, `Structural`,
    `SemiSupervised`, `ChiralSVD`, `DeepONet`, `FNO`, `TwoScaleFNO`), and
    moved the experiment scripts and notebooks onto them. Short seeded runs
    on the CPU reproduce the old wiring bit for bit (identical loss
    histories, probe metrics and final weights):
    - The four `siren_lowest` presets against the experiment harness, both
      at the smoke budget and with the full loaders at a reduced epoch count.
    - The four-model smoke run (CSV entries apart from wall time, and 20
      checkpoints) and three `chiral_n_sweep.py` invocations, including
      float64 and the budget sweep, against commit `97cd0b0`.
    - The `chiral_svd_spectrum.py` smoke run, against both that commit and
      the baseline of item 10, and a float64 two-seed run against that
      commit.
    - Every training and fine-tuning configuration of the two operator
      notebooks, at three epochs, against their direct `run_two_phase`
      wiring.

    The four-model smoke run no longer reproduces the CSV of item 10 on the
    development machine. The largest relative differences are `8 × 10⁻³`
    (`semi_supervised`), `4 × 10⁻⁵` (`chiral`) and `2 × 10⁻⁵`
    (`nambu_baseline`); for `structural_nambu`, the reflection residual of
    about `5 × 10⁻⁷` is round-off. The drift is unrelated to the code. Code
    tagged at the end of phases 4 and 5, run on 27 November 2026, misses the
    item 10 values by the same amounts and agrees exactly with the phase 6
    code (CSV entries and 20 checkpoints). The phase 4 code reproduced those
    values exactly on 24 November. No Python package that training uses
    changed in between; a macOS update was installed on 26 November.
    The full-SVD run, which is forced onto the CPU, still reproduces its item
    10 values, which points to the MPS kernels. The new reference smoke
    session is kept outside the repository, in `~/pinn-baseline/phase-6/`.
    The collapsed SIREN notebooks now train with the study's settings (the
    harness values used throughout this document) in place of their earlier
    3000-epoch settings; their stored outputs were cleared and have not yet
    been regenerated. The full runs were not repeated.
14. **The `μ = 0` explanation was wrong for even `N`.** Found in the external
    code-and-physics review of 5 December 2026. The model and preset READMEs,
    the chiral model card and Sections 5, 9 and 10 said or implied that the
    chiral fold is generically sign-discontinuous at `μ = 0`, or that
    `σ₁ → 0` there, so that the folded-spectrum objective has no gradient
    and a residual bump at `μ = 0` is a domain-edge degeneracy. Both hold
    only for odd `N`. For even `N`, `σ₁(0) > 0` and
    `−D u₁(0) = u₁(0)`, so the fold is continuous there
    (`tests/kitaev/analytical/test_mu_zero_parity.py`). Every run of
    Sections 6 and 7 and every default `N` of the current system-size sweep
    is even. The `|μ|` input of the chiral model is recorded instead as an
    untested candidate cause of a bump at `μ = 0`. The READMEs also gave the
    SIREN's purpose as smooth `μ`-derivatives for the physics residual; no
    loss differentiates with respect to `μ`, and the reason is now given as
    spectral bias and smoothness in `μ`. The `0.01 t` lower sampling edge,
    the code and every result are unchanged; cards written by earlier runs
    retain the old text. The `μ = 0` text of the notebooks
    `chiral-pinn-experiment`, `structural-nambu` and `n-sweep-analysis` was
    corrected on 6 December 2026, as was the SIREN wording of
    `chiral-pinn-experiment`, `dual-head-experiement`, `semi-supervised-fsm`
    and `nambu-fsm-baseline`. The same review prompted the two protocol notes
    of Section 6 (optimiser footing, trivial-phase alignment).

---

## 14. Open items

- **Re-run the system-size sweep** under the fixed-budget protocol
  (Section 13, item 1), then assemble the intended deliverables: the
  per-seed density comparison across `N` (chiral seeds coinciding, Nambu
  seeds spread over one-sided profiles) and `σ₁`, `σ₂` against `N` on a
  semilog axis.
- **Explain the large-`N` chiral density gap** (Section 10) by separating
  the zero-mode-point and budget hypotheses, for example with a longer budget
  at `N = 75`.
- **Nambu-basis control with the orthogonality constraint.** Train a
  Nambu-basis model whose output is projected onto `p·h = 0` (Section 5), to
  test whether the constraint alone determines the per-site eigenvector.
- **Second system.** Repeat the comparison on the SSH chain, or on a Kitaev
  chain with next-nearest-neighbour hopping, to test the general prescription
  of Section 8 outside a single example
  (plan *SSH second system*, local note, not published).
- **Baselines.** Add an `eigh` spline through the diagnostic grid and a
  label-trained regressor to the comparison table, to isolate the
  contribution of the physics residual.
- **Analytic figures that need no training.** The `θ`-flatness of
  Proposition 2 across `N ∈ {10, 20, 30, 40}` against the `N`-independent
  chiral selection gap, and the selecting depth against `e^{−2N/ξ}` with the
  float32 and float64 round-off levels marked.
- **Full-SVD model** (Section 11). Reach the accuracy of the single-triple
  model before reporting signed per-mode wavefunctions.
- **Neural operators** (Section 12). Version 2 confirmed the diagnosis
  within the trained range of lengths. Open:
  - a fixed padding width;
  - one model with both a site-scale and a chain-scale path for size
    extrapolation;
  - a longer budget;
  - a seed ensemble.

  See the plan *neural-operator v2* §7, revised by the *neural-operator
  v3 review* §5 (local notes, not published). The revision
  proposes:
  - a two-coordinate FNO;
  - the exact reflection symmetry;
  - a refinement-target loss;
  - an `N ≤ 64` in-distribution control.

  Implemented in `src/operators/` and
  `notebooks/operators/chiral-neural-operator-v3.ipynb`. Run of record
  pending.

---

## 15. Run inventory

All sessions are under `results/logs/`, which is not tracked.

| session | content | use |
|---|---|---|
| `20260828_185352_four-model-comparison` | first five-seed four-model run, 3300 epochs, old dual-head `semi_supervised` | superseded for numbers; source of the pilot observations in Section 6, readings 6 and 7 |
| `20260829_081741_four-model-comparison-budget-sweep` | seed-0 budget sweep, `chiral` and `structural_nambu` | Section 7 |
| `20260829_145835_four-model-comparison-budget-sweep` | seed-0 budget sweep, `nambu_baseline` and old `semi_supervised` | Section 7 |
| `20260829_144215_four-model-comparison` | five-seed four-model run at the per-recipe budgets | source of three models' rows in the run of record |
| `20260830_100538_four-model-comparison` | single-head `SemiSupervisedFSMLoss`, five seeds | source of the `semi_supervised` rows in the run of record |
| `20260830_canonical_four-model-comparison` | run of record, assembled from the two sessions above; `PROVENANCE.md` | Section 6 |
| `20260829_144145_chiral-n-sweep` | `N ∈ {5, …, 100}`, three seeds, complete ladder, best-validation scoring | Section 10 (provisional) |
| `20261016_032449_chiral-neural-operator` | operator v2: reflected representation, mixed-parity lengths, FNO-k, per-chain fine-tuning; one seed; executed notebook archived in the session | Section 12 |
| `20261015_213105_chiral-neural-operator` | operator v1: DeepONet and FNO, label-free and supervised, one seed; executed notebook archived in the session | Section 12 |
| `20260905_083358_chiral-n-sweep` | float64 sweep over `N ∈ {8, …, 56}`, unfinished, best-validation scoring | not used |
| `20260830_164847_chiral-svd-experiment` and seven `*_chiral-svd-spectrum` sessions (30–31 August) | full-SVD attempts (`chiral-full-svd` branch) | Section 11 summarises three; the sessions from `20260830_204859` onwards have not been analysed here |
