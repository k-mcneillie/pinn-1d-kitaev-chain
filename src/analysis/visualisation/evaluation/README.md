# analysis.visualisation.evaluation

Post-training sweeps that compare a trained `(E, psi)` model with exact
diagonalisation of the same Hamiltonian, returning plain dataclasses that
the figures and animations draw.

## Public API

| Name | What it is | File |
|---|---|---|
| `SpectralSweep`, `LowSpectrumSweep` | Energy, edge weight and eigenvector fidelity over `mu`; the lowest exact levels | `model.py` |
| `WavefunctionSweep` | Particle/hole densities at probe `mu`, model and exact | `model.py` |
| `ModelErrorBand` | One model's seed-ensemble energy error, median and IQR | `model.py` |
| `MuReflectionSweep` | The model's spectrum at `+mu` and at `-mu` | `model.py` |
| `SeedDensitySweep` | Raw and pair densities for every seed of an ensemble | `model.py` |
| `SVDSpectrumSweep`, `MajoranaDensitySweep` | A full-SVD model's `2N` spectrum, `sign det h` and `sigma_min`; its two end-mode densities | `svd.py` |
| `sweep_spectrum`, `sweep_low_spectrum`, `sweep_mu_reflection` | The spectrum sweeps | `spectral.py` |
| `build_model_error_band`, `fsm_convergence_floor` | Seed-ensemble error bands; the analytic floor of the folded-spectrum loss | `spectral.py` |
| `model_dtype` | A model's parameter dtype | `spectral.py` |
| `sweep_wavefunctions`, `sweep_wavefunction_grid`, `sweep_seed_densities` | The wavefunction sweeps | `wavefunctions.py` |
| `near_zero_pair_density`, `predicted_pair_density` | The gauge-invariant pair density, exact and predicted | `wavefunctions.py` |
| `sweep_svd_spectrum`, `sweep_majorana_densities`, `frame_dispersions` | The full-SVD sweeps, read off a model returning `(U, sigma, V)` | `svd.py` |
| `det_sign_agreement`, `near_zero_criteria` | Scalar pass criteria of a full-SVD model: `sign det h` agreement; near-zero subspace, `sigma` gap and Majorana localisation | `svd_metrics.py` |

## How it fits

- Imports: `torch`, `numpy` and `kitaev.analytical`.
- Imported by: `analysis.visualisation.figures`, `.animation` and `.report`,
  `analysis.xai`, and the experiment scripts.

## Run

```bash
pytest tests/analysis/visualisation/test_evaluation.py tests/analysis/visualisation/test_seed_density.py
pytest tests/analysis/visualisation/test_spectrum_svd.py tests/analysis/visualisation/test_svd_metrics.py
python -m analysis.visualisation.evaluation.svd_metrics
```

## Design notes

### Sweeps against exact diagonalisation

Kept separate from `analysis.visualisation.figures` so the numerical
comparison (this module) can be tested, reused, and reasoned about
independently of how it is visualised.

### LowSpectrumSweep

The BdG spectrum is `{+- sigma_k}`, so the `|E_k|` come in equal
`+-` pairs. `levels` keeps only the distinct non-negative half:
`sigma_1` collapses towards zero for `|mu| < 2t` (the near-zero
edge mode) and `sigma_2, sigma_3, ...` are the bulk levels whose gap
closes at `|mu| = 2t`. This is the context for why the topological
eigenvector is under-determined.

### ModelErrorBand

The per-mu curve is summarised as a median with an inter-quartile
band. The full inter-seed range is dominated by single-seed,
single-mu outliers on a log axis, so the 25th-to-75th percentile band
is what the comparison figure shades. The scalar trivial / topological
MAEs are kept per seed so a plot can scatter them over the summary
bars.

### SeedDensitySweep

Built from every seed's checkpoint of a single model. It carries two
parallel views of the same forward passes so a figure can show, side
by side, what is a gauge artefact and what is physical:

- the **raw** per-sector density `|psi^p_n|^2` / `|psi^h_n|^2` of
  each seed's unit-normalised prediction. Inside the topological phase
  (`|mu| < 2t`) the `+-lambda_1` pair is degenerate and the
  folded-spectrum objective is flat over it, so which representative a
  seed lands on (and hence this raw split) is a gauge choice. The
  seeds fan apart here even when every one of them has solved the
  physics.
- the **gauge-invariant** pair density `rho_n / 2` of each seed
  (`predicted_pair_density`), the diagonal of the projector onto
  `span{psi, Xi psi}`. Invariant to any rotation within the
  degenerate pair, so it collapses onto the exact curve for every
  model that has found the right near-zero subspace, Nambu-basis
  models included.

Both views are normalised the same way: each sector array and its
reference sum to `~1` when the two sectors are added.

### SeedDensitySweep.edge_weight

`which` is `"raw"` or `"pair"`; `end` is `"both"`,
`"left"` or `"right"`. The weight is the total density on the
outermost `n_edge_sites` sites of the chosen end(s). The
`"both"` sum is nearly gauge-invariant on its own (a rotation
within the Majorana pair moves weight from one end to the other,
leaving the total put), so the `"left"` weight is the scalar
that actually fans across seeds inside the topological phase.

### near_zero_pair_density

`rho_sector(n) = sum_{k in {-lambda_1, +lambda_1}} |psi_k(n)|^2` for
that sector, from the two smallest-`|E|` exact eigenvectors. Unlike
either eigenvector on its own this is invariant to any rotation within
the (near-)degenerate pair, so it is well defined even where `eigh`
hands back an arbitrary basis of the doublet: which it routinely
does inside the topological phase, where the `+-lambda_1` splitting
falls below machine precision and a single column comes out an
arbitrary, often one-sided, Majorana combination. Each returned array
sums to ~1; the two together sum to ~2.

This is the exact reference for the gauge-invariant pair density; the
model counterpart is `predicted_pair_density`. Both are reused
by the wavefunction and seed-density sweeps in this module and by the
four-model comparison script, so there is a single implementation.

### predicted_pair_density

The projector diagonal of `span{psi, Xi psi}` (`Xi` the
particle-hole swap), Gram-Schmidt orthonormalised. `{psi, Xi psi}`
spans the model's near-zero 2D subspace (exactly for the chiral
model where `Xi psi` is structural, to within its branch error for
the Nambu-basis models) so it is gauge-invariant in the same sense.
Each returned array sums to ~1; the two together sum to ~2.

### sweep_wavefunctions

Outside the topological phase the reference is the single lowest
non-negative `eigh` eigenvector and the prediction is its raw
density. Inside it (`|mu| < 2t`) the `+-lambda_1` pair is
(near-)degenerate, so a single eigenvector is an arbitrary member of
the doublet; both sides are then the gauge-invariant pair density
`rho/2` (`near_zero_pair_density` for the reference,
`predicted_pair_density` for the model) which is the density
a balanced energy eigenstate carries and is comparable between models.

This is `sweep_wavefunction_grid` with `branch_align=False`: the
model's trivial-phase eigenvector is compared as it comes.

### sweep_seed_densities

Each element of `models` is a trained `(E, psi)` model or adapter
for the same architecture at a different seed. Every one is evaluated
once over `mu_grid`; the exact reference is diagonalised once. The
result feeds the publication figures
`analysis.visualisation.figures.plot_seed_density_dispersion_maps`,
`analysis.visualisation.figures.plot_seed_density_slices` and
`analysis.visualisation.figures.plot_seed_edge_weight_envelope`:
the static counterparts of the cross-seed fan animation.

### sweep_spectrum

One exact-diagonalisation pass caches, per mu, the lowest non-negative
eigenvalue, its edge weight, and the two eigenvectors of smallest
`|E|`; the model is then evaluated once, batched, over the whole
grid. This is the data behind
`analysis.visualisation.figures.plot_energy_sweep` and
`analysis.visualisation.figures.plot_eigenvector_agreement`.

### sweep_wavefunction_grid

Extends `sweep_wavefunctions` with the record the standard
density figure needs beyond a raw exact-vs-model overlay:

- **Trivial phase (`|mu| >= 2t`).** Reference is the single lowest
  non-negative `eigh` eigenvector. A model whose `+-E` branch is
  only a gauge (no `loss_pin`, no structural resolver) can settle on
  `Xi psi` here: particle and hole sectors swapped relative to
  `eigh`'s column: so whichever of `{psi, Xi psi}` better
  overlaps the reference is kept before the split into sectors, and
  `branch` records which.
- **Topological phase (`|mu| < 2t`).** The `+-lambda_1` pair is
  (near-)degenerate, so a single eigenvector is an arbitrary,
  frequently one-sided, member of the doublet. Both `*_exact` and
  `*_pred` are the gauge-invariant pair density `rho/2` instead
  (`near_zero_pair_density` / `predicted_pair_density`): the density a balanced energy eigenstate carries. `branch` is
  `"keep"` for these columns (no flip is applied). `manifold_density`
  additionally carries the un-halved `rho(n) = |psi_+(n)|^2 +
  |psi_-(n)|^2` split into `[particle, hole]` halves.

### The full-SVD figures

The three sweeps in `svd.py` take any module that maps `mu` of shape
`(n_mu, 1)` to the full frame `(U, sigma, V)`, such as
`siren_spectrum.SirenPINNChiralFull`, so `analysis` needs no thread class.
They evaluate in the model's dtype, so a float64 model needs no global
default.
Their two result dataclasses, `SVDSpectrumSweep` and
`MajoranaDensitySweep`, sit in `svd.py` beside the only sweeps that build
them; `model.py` holds the results of the `(E, psi)` sweeps.

- `sweep_svd_spectrum` returns the predicted levels `{+-sigma_k}`, sorted,
  the frame's `sign det U * sign det V` and `min_k sigma_k`, beside exact
  diagonalisation and `sign det h(mu)` of the exact chiral block.
- `sweep_majorana_densities`: in the chiral SVD the near-zero pair is the
  *single* smallest triple `(u_1, v_1)` (the second singular value is
  `O(t)`), and its left and right singular vectors are the two
  end-localised Majorana modes: `psi_left` has density `|u_1(n)|^2` and
  `psi_right` density `|v_1(n)|^2`. They are compared with the smallest
  singular vectors of the exact chiral block. The predicted pair is matched
  to the exact pair by overlap, then both are ordered so the first is the
  left-localised mode.
- `frame_dispersions` returns two numbers. `density` is the std across seeds
  of every triple's per-site density `u_k^2 + v_k^2`, then meaned:
  gauge-invariant, expected near zero. `frame` is, after
  `kitaev.analytical.resolve_svd_sign` and sorting the columns by `sigma`,
  the mean over `mu` and seed pairs of `||U_a - U_b||_F`: gauge-dependent.

### near_zero_criteria

Gauge-robust pass criteria for the near-zero sector, reported alongside the
raw spectrum MAE rather than in place of it. Below the finite-size splitting
the *value* of `sigma_min` is not physical: what matters is that the
near-zero subspace is right, that `sigma_1 << sigma_2`, and that each
individual Majorana localises on one end.

- `infidelity_topological`: the mean over the topological `mu` of
  `1 - ||P psi||`, with `psi` the adapter's unit-normalised prediction and `P`
  the projector onto the two smallest-`|E|` exact eigenvectors. Invariant to
  any rotation within the near-degenerate pair.
- `sigma_gap_ratio`: the median of `sigma_1 / sigma_2`, the two smallest
  predicted singular values.
- `majorana_localisation`: for the smallest triple, the larger half-chain
  weight of `u_1^2`, averaged with that of `v_1^2`, then meaned over `mu`:
  `1` for modes wholly on one end each, `0.5` for delocalised ones. The
  halves split at `N // 2`, so for odd `N` the middle site counts towards
  the right end.

`infidelity_topological` is clamped to `[0, 1]` by
`kitaev.analytical.subspace_fidelity`, as is every subspace infidelity: in
float32 the projected norm can round just above 1, and until phase 9 a model
that had the pair right could report a value of order `-1e-9` here.

The caller chooses the `mu` (the experiment script passes the grid points
with `|mu|` below the transition). Inputs take the model's dtype, as in the
sweeps of `svd.py`. Moved from `experiments/siren_spectrum/chiral_svd_spectrum.py`
(`_physical_criteria`) in phase 7; `det_sign_agreement` came from the same
script's `_spectrum_metrics`.

### fsm_convergence_floor

$\lVert H\psi \rVert^2$ is minimised over the unit sphere by the lowest
state, giving $E_1(\mu)^2$. Every folded-spectrum loss logs its `fsm` term
as `torch.mean(residual**2)`, a mean over the batch and over the residual's
entries, so the value the logged series flattens onto once the energy is
right is

$$
\text{floor} = \frac{\text{factor}}{\text{components}}
\,\big\langle E_1(\mu)^2 \big\rangle_{\mu \sim \text{training mixture}} .
$$

| Loss | `factor` | `components` | Floor |
|---|---|---|---|
| Nambu folded spectrum (`NambuFSMLoss`, `PinnedFSMLoss`, `SemiSupervisedFSMLoss`) | 1 | $2N$ | $\langle E_1^2 \rangle / 2N$ |
| Chiral (`ChiralFSMLoss`), $\lVert h v\rVert^2 + \lVert h^\top u\rVert^2$ | 2 | $N$ | $2\langle E_1^2 \rangle / N$ |

The average runs over the distribution the batches are drawn from, which
`save_figures` reproduces from the preset's `regions`. At $N = 20$ this gives
about $1.29 \times 10^{-2}$ (half-domain Nambu), $1.20 \times 10^{-2}$
(full-domain Nambu) and $5.15 \times 10^{-2}$ (chiral), in line with the
observed plateaus. Before 27 November 2026 the line was drawn as
`factor * <E_1^2>` over the uniform evaluation grid, a factor of about 55
(Nambu) and 28 (chiral) too high (findings record, a local note, not published).
