# Refactor the lowest-mode Kitaev-chain SIRENs

## Objective

Make the two representations and their symmetry constraints easy to compare in code. All study models take the physical chain length `n_sites=N` and a chemical-potential batch of shape `(B, 1)`. The Nambu models predict one `2N`-component vector. The chiral models predict two `N`-component vectors.

| Model | Backbone input | Reflection | Normalisation |
|---|---|---|---|
| `SirenPINN` | `μ` | None | Full Nambu vector |
| `SirenPINNNambuFolded` | `μ` and `−μ` | Average the two predictions after reflecting the second | Full Nambu vector |
| `SirenPINNChiral` | `abs(μ)` | Reflect the prediction on negative rows | Each chiral vector |
| `SirenPINNChiralSymmetrised` | `μ` and `−μ` | Average the two predictions after reflecting the second | Each chiral vector |

## 1. Standardise dimensions and constructor interfaces

- `SirenPINN` and `SirenPINNNambuFolded` now take physical `n_sites`. Pass `n_sites=20` for a 20-site chain to receive 40 amplitudes. The study uses the single-head models, and the exploratory dual-head model was removed.
- Make the shared preset factory obtain `n_sites` directly from `self.problem`. Update direct callers, fixtures, loss demos, experiment-card metadata, and documentation. Keep tests that independently assert the physical site count and the output width.
- The four study architectures validate the scalar `(B, 1)` input contract. Scalar-input tests cover the plain Nambu baseline.
- Keep `n_sites` and `input_scale` on study model instances. Use hidden width, depth, and frequency directly during construction. Presets own those settings, experiment cards read the layers, and archived checkpoints store state dictionaries. Preserve parameter names, buffer names, initialisation order, and standalone width defaults.

## 2. Share prediction code within each model family

**Nambu models.** Make `SirenPINNNambuFolded` inherit from `SirenPINN`. Add `_predict_unfolded_vector(x)` to the parent for input scaling, backbone evaluation, and head prediction. Rename the folded model’s `_fold` method to `_reflect`. It splits `psi` with `chunk(2, dim=-1)` and applies `(−Dh, −Dp)` at even N and `(Dp, Dh)` at odd N. Keep the two network evaluations and the projection `0.5 * (psi + self._reflect(psi_ref))` explicit in `forward()`, followed by global L2 normalisation.

**Chiral models.** Add `_predict_unfolded_pair(x)` and `_normalise_pair(u, v)` to `SirenPINNChiral`. The prediction helper splits `head_output` with `chunk(2, dim=-1)`. The normalisation helper applies `F.normalize` independently to each vector with `eps=1e-12`. The baseline predicts at `abs(x)`, normalises, and reflects negative rows. The symmetrised subclass predicts at both signs and applies the projection before normalisation:

```python
u, v = self._predict_unfolded_pair(x)
u_ref, v_ref = self._reflect(*self._predict_unfolded_pair(-x))
return self._normalise_pair(0.5 * (u + u_ref), 0.5 * (v + v_ref))
```

**Adapter and demos.** Move `ChiralToBdGAdapter` and its tests into dedicated modules. Preserve the exports from `siren_lowest` and `siren_lowest.models`. Require an explicit `Problem` and raise `ValueError` when its lattice size differs from the model’s. All repository callers already supply the problem. Preserve the existing branch-resolution tolerance and BdG reconstruction. Remove the study model modules’ `__main__` demos, retain their assertions in pytest, and update the README commands.

## 3. Document the scientific distinctions

- **Equivalent reflections.** Under `T(u, v) = ((u+v)/2, (u−v)/2)`, the chiral reflection `R_N(u, v) = ((−1)^(N+1) Du, Dv)` maps to the corresponding Nambu reflection. The unnormalised symmetry projections therefore commute with the change of basis.
- **Different normalisation constraints.** Reconstruction gives `‖ψ‖² = (‖u‖² + ‖v‖²)/2` and `pᵀh = (‖u‖² − ‖v‖²)/4`. Unit chiral constituents enforce both `‖ψ‖=1` and `pᵀh=0`. Global Nambu normalisation enforces the first constraint. Describe network outputs as candidate vectors and qualify unit-norm claims for vectors below epsilon.
- **Behavior at `μ=0`.** For the absolute-value chiral fold, continuity requires `g(0)=Rg(0)` and differentiability also requires `g′(0)=−Rg′(0)`, where `g` is the normalised prediction on the positive branch. The symmetrised projection enforces fixed-point parity and continuity. Its normalised output is smooth wherever the projected norms exceed epsilon.
- **Odd chains.** At `μ=0`, both constituents of the exact odd-chain zero-mode pair have support on sites where `D=+1`. The odd-N reflection `(Du, Dv)` fixes both constituents. The symmetrised models therefore support the odd-chain zero mode, with signed energy parity `E(−μ) = (−1)^N E(μ)`.
- Put these distinctions in the tracked model notes and the local manuscript methodology. The manuscript source is Git-ignored. Keep public constructor documentation in Google style and use the model docstrings for the input, output, and fold-specific behavior.

## 4. Verify compatibility and experimental controls

| Check | Acceptance criterion |
|---|---|
| Dimensions and inputs | Every study preset passes physical `N`. Nambu outputs have shape `(B, 2N)` and chiral outputs each have shape `(B, N)`. Malformed inputs are rejected. |
| Reflection and regularity | Test Nambu `_reflect` against chiral reflection followed by reconstruction on arbitrary vectors. Retain equivariance, sublattice, and continuity checks. Verify derivative parity at zero with float64 autograd. |
| Normalisation and gradients | Retain ordinary unit-norm and gradient checks. With fixed head biases, a projected norm of `5e-13` yields output norm `0.5`, and a fully cancelled vector stays zero. |
| Physical reconstruction | Verify the odd-chain Nambu state against the exact degenerate subspace. For a nondegenerate exact singular pair, check the adapter result against `Hψ = Eψ`. Test adapter gradients and lattice-size rejection. |
| Capacity and initialisation | Assert identical initial state dictionaries for the two chiral models under the same seed. At `N=20`, the structural Nambu, baseline chiral, and symmetrised chiral presets each have width 64 and 11,048 trainable parameters. |
| Archived checkpoints | Capture pre-refactor outputs at `μ = −1, 0, 1` and compare model predictions and adapted `(E, ψ)` after migration. Seed-zero checkpoints for all five study presets already loaded strictly and produced `(3, 40)` BdG states on this grid. |

### Archived checkpoint and timing results

All five archived seed-zero checkpoints loaded with `strict=True` after the
migration. The raw model predictions and adapted `(E, ψ)` at `μ = −1, 0, 1`
were bitwise identical to the pre-refactor outputs in float32. Each adapter
returned a `(3, 40)` BdG state. Seeded initial state dictionaries also matched
bitwise before and after the migration.

| Preset | Archived run | AdamW + L-BFGS epochs | Training seconds |
|---|---|---:|---:|
| Structural Nambu | `20260830_canonical_four-model-comparison` | 9,000 + 300 | 364.9 |
| Symmetrised chiral | `20261206_084044_four-model-comparison` | 9,000 + 300 | 327.9 |
| Baseline chiral | `20260830_canonical_four-model-comparison` | 12,000 + 300 | 451.2 |

These are seed-zero end-to-end training times. The budgets and run sessions
vary across models, so the table gives the cost of each recorded recipe.

All five preset smoke runs completed. Pytest reported 923 passed and one
MPS-only skip, with 99.83% coverage. Ruff lint and format, mypy, and the
four import-layer checks passed. The local manuscript built with `latexmk`.

### Matched-budget chiral consistency ablation

`chiral` used consistency weight 1 and `chiral_fsm_only` used weight 0.
Each arm ran 12,000 AdamW and 300 L-BFGS epochs on the 20-site chain in
CPU float32. The five seed jobs ran concurrently with two Torch threads
per job, alternating which arm ran first. Within each seed, the initial
weights, first streaming batch, validation pool and L-BFGS pool matched.
All ten final checkpoints loaded strictly and matched their recorded hashes.

| Seed | Energy MAE, weight 1 | Energy MAE, weight 0 | Mean subspace infidelity, weight 1 | Mean subspace infidelity, weight 0 | Seconds, weight 1 | Seconds, weight 0 | Session |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 2.583e-6 | 2.086e-5 | 8.427e-6 | 2.806e-5 | 337.1 | 320.1 | `20261206_101148_four-model-comparison` |
| 1 | 1.007e-6 | 1.474e-5 | 1.854e-6 | 1.178e-5 | 331.6 | 314.0 | `20261206_101149_four-model-comparison` |
| 2 | 4.881e-6 | 3.334e-5 | 1.643e-5 | 3.783e-5 | 331.1 | 314.0 | `20261206_101151_four-model-comparison` |
| 3 | 1.743e-6 | 8.130e-6 | 4.607e-6 | 1.118e-5 | 338.1 | 308.9 | `20261206_101152_four-model-comparison` |
| 4 | 4.832e-8 | 6.045e-8 | 8.378e-9 | 1.108e-8 | 325.0 | 316.4 | `20261206_101153_four-model-comparison` |
| Median | 1.743e-6 | 1.474e-5 | 4.607e-6 | 1.178e-5 | 331.6 | 314.0 | |

Weight 1 lowered both errors on every seed. The median errors fell by
factors of 8.5 for energy and 2.6 for subspace infidelity, with a median
training time of 331.6 seconds versus 314.0 seconds under concurrent load.
The result supports retaining the consistency term for this study recipe.
`results/logs/20261206_chiral-consistency-ablation/` contains the per-run
and paired CSVs and `paired_consistency` in PNG and PDF formats. The five
session directories contain the individual checkpoints and diagnostic plots.

### Full-SVD smoke checks

All three CPU float32 smoke runs completed their 40 AdamW and 5 L-BFGS
epochs. The signed Rayleigh checkpoint also regenerated its spectrum,
Majorana-density and determinant figures through `--figures-only`.

| Readout | Gauge weight | Run |
|---|---:|---|
| Head | 0 | `20261206_101433_chiral-svd-spectrum` |
| Head | `1e-3` | `20261206_101548_chiral-svd-spectrum` |
| Signed Rayleigh | 0 | `20261206_101810_chiral-svd-spectrum` |

The full-SVD loss still defaults to gauge weight zero. Its fixed-column-sign
invariance is tested directly. Cross-seed reproducibility and full-budget
accuracy of the signed readout remain unmeasured.

`results/logs/20261206_chiral-svd-smoke/` contains `smoke_results.csv` and
the `smoke_spectrum_mae` comparison in PNG and PDF formats. Each run also
has individual spectrum, Majorana-density and determinant plots.
