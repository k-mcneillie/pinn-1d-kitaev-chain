# siren_spectrum

The full-spectrum SIREN thread: a model that predicts the whole singular
value decomposition of the chiral block, its loss and residual, the probe
that scores the predicted `2N` spectrum against exact diagonalisation, and
the preset that trains them together.

## Public API

| Name | What it is | File |
|---|---|---|
| `SirenPINNChiralFull` | SIREN returning the full SVD `(U, sigma, V)` of `h(mu)` | `siren_chiral_full.py` |
| `ChiralFullToBdGAdapter` | Presents a `SirenPINNChiralFull` as an `EigenpairModel`, and returns its full spectrum | `siren_chiral_full.py` |
| `ChiralSVDLoss` | Frobenius residual of the full SVD of `h(mu)` | `loss.py` |
| `chiral_svd_pointwise_residual` | The full-SVD residual of each `mu`, unreduced and normalised by `N**2` | `residuals.py` |
| `SpectrumEvaluationProbe` | Callback scoring the full predicted spectrum against `eigvalsh` | `probes.py` |
| `ChiralSVD` | The preset: model, loss, loaders and spectrum probe, with the experiment's defaults | `presets/chiral_svd.py` |

Quickstart, from a notebook or a script:

```python
from analysis import save_figures
from siren_lowest import BdGEvaluationProbe
from siren_spectrum import ChiralSVD
from trainkit import train

# defaults, seed 0, the whole-spectrum probe only
run = train(ChiralSVD())
# overrides by keyword, plus the study's lowest-pair probe
preset = ChiralSVD(sigma_source="rayleigh")
probe = BdGEvaluationProbe(preset.problem, mu_grid=preset.mu_grid, adapt=preset.adapt)
run = train(preset, seed=3, adam_epochs=500, callbacks=[probe])
# into the run's session
save_figures(run)
```

`ChiralSVD().smoke()` is the experiment's `--smoke` budget. The full-SVD
figures (`plot_full_spectrum`, `plot_majorana_densities`, `plot_det_sign`,
`plot_frame_reproducibility`) are in `analysis.visualisation`. See
[presets/README.md](presets/README.md) for every field.

## How it fits

```
kitaev (Problem, EigenpairModel, analytical) ──┐
trainkit (Loss, Callback, nn, Preset) ─────────┴──> model, loss, residual, probe
                                                      └──> presets.ChiralSVD
                                                             └──> experiments/siren_spectrum/, notebooks/siren_spectrum/
```

- Imports: `torch`, `numpy`, `kitaev` and `trainkit`. It imports no other
  thread and not `analysis` (the `.importlinter` contracts
  `threads-are-independent` and `nothing-imports-analysis`).
- Imported by: `experiments/siren_spectrum/chiral_svd_spectrum.py` and
  `notebooks/siren_spectrum/chiral-svd-experiment.ipynb`.

## Run

```bash
python -m siren_spectrum.siren_chiral_full   # orthogonal frames, sigma >= 0, the Z2 datum
python -m siren_spectrum.loss                # zero loss at the exact SVD: no floor
python -m siren_spectrum.probes              # the exact spectrum scores zero error
python -m siren_spectrum.presets.chiral_svd  # trains a tiny budget; the loss falls
python experiments/siren_spectrum/chiral_svd_spectrum.py --smoke
python experiments/siren_spectrum/chiral_svd_spectrum.py --smoke --journal ieee
pytest tests/siren_spectrum
```

`torch.matrix_exp` has no MPS kernel, so the model runs on CPU or CUDA; the
demos run on the CPU.

## Design notes

### A thread of its own

The full-SVD model shares no code with the lowest-eigenpair thread: it
imports only `kitaev.analytical` and the SIREN layers in `trainkit.nn`, and
`SpectrumEvaluationProbe` does not call `BdGEvaluationProbe`. The
`ChiralSVD` preset builds only the spectrum probe; a run that wants both
scores passes `BdGEvaluationProbe` to `train` as an extra callback, as the
experiment script and the notebook do.

### The full-SVD residual

`chiral_svd_pointwise_residual` stays beside `ChiralSVDLoss` rather than in
the core with the chiral and Nambu residuals, since only this model uses it.

It is normalised by `N**2`, so its scale is comparable across chain lengths
and its batch mean equals the unweighted reconstruction term of
`ChiralSVDLoss`. It deliberately skips the loss's `reweight_eps`, curriculum
and gauge options: adaptive sampling should follow the raw reconstruction
error, not an objective that depends on the training schedule.

### The full-SVD model

`siren_lowest.SirenPINNChiral` learns only the *smallest* singular
triple of the `N x N` tridiagonal chiral block `h(mu)` (see
`kitaev.analytical.chiral_block`). Inside the topological phase the two
near-zero singular values are split by only `lambda_1 ~ e^(-N/xi)`, so that
model pins the near-zero subspace and the balanced energy eigenstate but not
the individual end-localised Majorana modes, their signed per-mode
wavefunctions, or the rest of the spectrum.

`SirenPINNChiralFull` instead learns the entire decomposition

$$
h(\mu) = U(\mu)\, \Sigma(\mu)\, V(\mu)^T
$$

with `U` in `SO(N)` and `V` in `O(N)` by construction (matrix
exponentials of skew generators, plus a determinant-fixing last-column
reflection on `V`) and `Sigma >= 0` by construction. Paired with
`ChiralSVDLoss` (a single Frobenius residual
with no folded-spectrum floor), it yields the whole `2N` BdG spectrum in
one pass, the individual Majoranas as smooth signed curves, and the `Z2`
datum `sign(det h(mu))` from the frame.

#### Singular-value source
`sigma_source="head"` (the default) takes `Sigma = softplus(head_s)` from
a dedicated linear head. `sigma_source="rayleigh"` instead reads it off the
frames, $\sigma_k = |u_k^T h(\mu) v_k|$. There is then no head trying to
regress an exponentially small number (`softplus` has slope `~ sigma`
there, so a near-zero `sigma_k` is effectively frozen), only the two
`O(1)` orthogonal frames are learned, and the Frobenius residual
`||h V - U diag(Sigma)||_F` reduces to `||offdiag(U^T h V)||_F` plus a
soft push for `u_k^T h v_k >= 0`.

#### The determinant reflection
`det h(mu) = det U * prod sigma_k * det V`. With `U, V` both in `SO(N)`
and `sigma_k >= 0` this forces `det h >= 0`, but the determinant of the
tridiagonal `h` follows a Chebyshev recurrence and changes sign `N` times
across $|\mu| < 2\sqrt{t^2 - \Delta^2}$, most of the topological phase.
The model therefore multiplies the last column of `V` by the analytic `s(mu) = sign(det h(mu))` (from
`kitaev.analytical.chiral_block_det_sign`, `O(N)` and detached), so
`V` reaches `O(N)` and every `mu` is representable. The only
discontinuity is a sign flip of that column where `sigma_min(mu) = 0`
(a gap closing), where the corresponding singular vector is a null vector of
`h` defined only up to sign; energies, densities, the spectrum and
subspace fidelity are untouched. `N` is assumed even (physical chains), so
`s(-mu) = s(mu)` and the `mu`-fold bookkeeping is clean.

#### Device note
`torch.matrix_exp` has no MPS kernel, so this model runs on CPU or CUDA
only; on Apple Silicon either force CPU or set
`PYTORCH_ENABLE_MPS_FALLBACK=1`.

#### Not built here (documented for later)
- A truncated `r`-triple Stiefel / Householder frame for `N` in the
  hundreds; unnecessary at `N = 20` where `matrix_exp` is free, and it
  reintroduces a folded-spectrum pull term.
- A rank curriculum that grows the number of retained triples; add only if
  the Frobenius residual plateaus above float precision.

#### Chemical-potential reflection
`h(-mu) = -D h(mu) D` with `D = diag((-1)^n)`, so
`U(-mu) = -D U(mu)`, `V(-mu) = D V(mu)` (both column-wise / row-scaled)
and `Sigma(-mu) = Sigma(mu)`. Only `|mu|` is fed to the backbone and the
fixed transform is applied for `mu < 0`; training only needs `mu >= 0`.
For even `N` the lowest pair is continuous at `mu = 0`, as in
`SirenPINNChiral`, but the full frame is not: every second column of
`U(0)` is supported on the even sites (counted from 0), so the `-D` factor
flips its sign, and that of the matching column of `V`, across `mu = 0`.
This is a measure-zero gauge artefact that does not affect `E` or
`|psi|^2`; sample `mu` in `[0.05 t, 4 t]`.

### SirenPINNChiralFull

The network maps the chemical potential to two orthogonal frames and a
non-negative singular spectrum:

```text
mu -> SIREN backbone -> features -> (skew_u, skew_v[, s_raw])
    -> U = matrix_exp(fill_skew(skew_u))            in SO(N)
       V = matrix_exp(fill_skew(skew_v)) . R(mu)    in O(N)
       Sigma = softplus(s_raw)  or  |diag(U^T h V)| >= 0
```

where `R(mu) = diag(1, ..., 1, sign(det h(mu)))` is the analytic
last-column reflection (see The full-SVD model above). `Sigma` is returned
unsorted: sorting would break smoothness in `mu` and the column
correspondence with `U`, `V`, and the Frobenius loss is
permutation-agnostic. Consumers that want the smallest triple take
`sigma.argmin(dim=1)` (`ChiralFullToBdGAdapter` does).

### ChiralFullToBdGAdapter

`forward` selects the smallest singular triple `argmin(sigma)` and
reconstructs the same `(E_pred, psi_pred)` pair as
`siren_lowest.ChiralToBdGAdapter`, so
`siren_lowest.BdGEvaluationProbe`, the visualisation sweeps and
the four-model comparison metrics all run unchanged. The branch / sign of
the selected pair is fixed by
`kitaev.analytical.resolve_singular_branch`, identically to the
single-triple adapter.

Two extra methods expose the capability the full frame adds:

- `full_spectrum`: all `2N` BdG eigenvalues $\{\pm\sigma_k\}$,
  sorted, from one forward pass.
- `det_sign`: `sign(det h(mu))` read off the learned frame
  (`det U` times `det V`); equal by construction to the analytic
  value the model was fed, so it verifies the frame carries the `Z2`
  datum consistently rather than discovering it.

### ChiralSVDLoss

Intended for `siren_spectrum.SirenPINNChiralFull`, which returns
the whole decomposition `(U, sigma, V)` of the real `N x N`
tridiagonal operator `h(mu)` with `U` in `SO(N)`, `V` in
`O(N)` and `sigma >= 0` all structural. Nothing then has to be
enforced except that the frames actually diagonalise `h(mu)`:

$$
L = \mathrm{mean}\, \lVert h(\mu) V - U \,\mathrm{diag}(\sigma) \rVert_F^2
$$

Column `k` of the residual is `h(mu) v_k - sigma_k u_k`, so driving
it to zero fits every singular triple at once. Unlike
`ChiralFSMLoss` there is no folded-spectrum shift (the model is
not hunting the smallest singular value) and no eigenvector-consistency
term (a matched orthonormal frame is structural), so the residual has
no $\langle \lambda_1^2 \rangle$ floor: it goes to zero when the frames are exact.

An optional gauge term (default off, `gauge_weight = 0.0`) adds a
finite-difference smoothness penalty
`mean(||U(mu + delta) - U(mu)||^2) + mean(||V(mu + delta) - V(mu)||^2)`
that makes the frame reproducible across seeds. Every physical
observable (energies, densities, spectrum, subspace fidelity,
`sign(det h)`) is gauge-invariant, so `gauge_weight = 0` is the
right default for a single run; a small positive value
(e.g. `1e-3`) is used only when cross-seed frame agreement is being
measured.

**Conditioning the smallest triple.** The bare residual weights column
$k$ by $\sigma_k$: the term for a near-zero singular value
contributes `~ sigma_k^2` to the Frobenius norm and is swamped by the
`O(t)` bulk columns, so the exponentially small topological triple is
gradient-starved and `sigma_min(mu)` plateaus well above its true
value. Two default-off options address this and compose:

- `reweight_eps`: divide each column's squared residual by
  `sigma_k^2 + reweight_eps^2` (the weight is detached, so it cannot
  be gamed by inflating `sigma_k`). This is `~ sigma_k^-2` for
  `sigma_k >> reweight_eps` and saturates at `~ reweight_eps^-2`
  for `sigma_k << reweight_eps`, so every triple contributes
  comparably with the near-zero column's up-weighting bounded. The
  smooth `sigma^2 + eps^2` form (rather than
  `max(sigma, eps)^2`) has no kink, so it does not break the
  L-BFGS phase's quasi-Newton curvature estimate. A mild
  folded-spectrum flavour, far gentler than the `ChiralFSMLoss`
  shift.
- `curriculum_triples`: for the first `curriculum_hold` epochs the
  `curriculum_triples` smallest predicted triples carry weight
  `curriculum_start` (`0` excludes them), so the network fits the
  well-conditioned bulk frame first; the weight then rises linearly to
  `1.0` over `curriculum_ramp` epochs. Keyed off `epoch` exactly
  as the annealing schedules of the other losses.

`epoch` is used only by the optional curriculum.

### SpectrumEvaluationProbe

`BdGEvaluationProbe` scores only the lowest eigenpair, which is
all the four soft-constraint models predict. A model that emits every
singular value of the chiral block (`SirenPINNChiralFull`, via
`ChiralFullToBdGAdapter.full_spectrum`) can be scored on the full `2N` spectrum as well. This
`Callback` evaluates the model
on a fixed `mu` grid every `every` epochs and appends, under the
`probe_spectrum_*` keys:

- `probe_spectrum_mae`: mean absolute error over the grid and all
  `2N` levels;
- `probe_spectrum_mae_nearzero`: the same restricted to the innermost
  `+-lambda_1` pair, where the finite-size splitting lives;
- `probe_spectrum_mae_bulk`: the same over the other `2N - 2`
  levels;
- `probe_spectrum_max_abs`: the worst single level / `mu`;
- `probe_spectrum_epoch`: the cumulative evaluation index, kept on the
  instance so one probe shared across both `run_two_phase` phases
  gives a continuous axis.

It runs alongside `BdGEvaluationProbe` in the same `callbacks`
list. The exact spectrum is diagonalised once, at construction.
