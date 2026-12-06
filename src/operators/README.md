# operators

Neural operators over the Kitaev-chain family: one network maps the chain
parameters `(mu, pairing, N)` to the smallest singular pair `(u, v)` of the
chiral block `h(mu; pairing, N)`, for every chain length at once. A preset
per operator family trains it under the study's protocol.

## Public API

| Name | What it is | File |
|---|---|---|
| `ChiralDeepONet`, `ModifiedMLP` | A DeepONet: SIREN branch over `(mu, pairing)`, gated MLP trunk over the sites | `models/deeponet.py` |
| `ChiralFNO1d` | A Fourier neural operator over the site axis | `models/fno.py` |
| `TwoScaleFNO1d` | Two FNO paths, chain-scale and site-scale, summed | `models/two_scale_fno.py` |
| `OperatorToBdGAdapter` | Presents an operator as a `kitaev.EigenpairModel` on one chain | `models/adapter.py` |
| `apply_mu_fold` | The exact `mu -> -mu` reflection applied to a predicted pair | `models/fold.py` |
| `ChiralOperatorFSMLoss` | The label-free chiral functional, per-row normalised | `losses/fsm.py` |
| `ChiralOperatorRefinementLoss` | Regression onto the operator's own RQI-refined output | `losses/refinement.py` |
| `ChiralOperatorSupervisedLoss` | The supervised control, against exact singular pairs | `losses/supervised.py` |
| `OperatorCase`, `OperatorCaseScore` | A scored chain and its per-`mu` metrics | `evaluation/model.py` |
| `OperatorScorer` | Scores an operator against exact diagonalisation, case by case | `evaluation/scorer.py` |
| `summarise_by_band` | Per-band summaries of case scores | `evaluation/summaries.py` |
| `OperatorEvaluationProbe` | Callback recording per-band errors during training | `evaluation/probe.py` |
| `ChannelMLP`, `SoftGating`, `FNOBlock1d`, `FNOStack1d` | The FNO layers | `layers.py` |
| `SpectralConv1d` | The spectral convolution, by FFT bin or by wavenumber | `spectral.py` |
| `make_params`, `split_params` | Build and split `(mu, pairing, N)` parameter rows | `params.py` |
| `OperatorParamSampler`, `exact_singular_pair` | Parameter batches, optionally labelled | `sampling.py` |
| `rqi_refine`, `refine_operator_output`, `augmented_block`, `folded_energy` | Rayleigh-quotient refinement of a predicted pair | `refinement.py` |
| `DeepONet`, `FNO`, `TwoScaleFNO` | The three operator families as presets for `trainkit.train` | `presets/` |
| `OperatorPreset` | Abstract base of the presets: chain family, objective, probe, warm start | `presets/interface.py` |
| `Objective`, `Functional`, `Supervised`, `Refinement` | The loss a preset trains on, chosen by type | `presets/config.py` |

The sub-packages' design notes are in [models/README.md](models/README.md),
[losses/README.md](losses/README.md),
[evaluation/README.md](evaluation/README.md) and
[presets/README.md](presets/README.md).

## How it fits

```
params ──> sampling ──> stream ──> UnifiedTrainer ──> losses (chiral functional, refinement, labels)
                                        └──> models (DeepONet, FNO, two-scale FNO) ──> adapter ──> evaluation
models, losses, sampler, probe ──> presets ──> trainkit.train
```

- Imports: `torch`, `numpy`, `kitaev` (`EigenpairModel`,
  `kitaev.analytical`) and `trainkit` (`Loss`, `Callback`, the sampling
  interface and loaders, the SIREN layers). It imports no other thread and
  not `analysis`.
- Imported by: `notebooks/operators/`. `tests/operators/test_pinned_training.py`
  pins the losses of four seeded three-step training runs.

## Run

Quickstart, from a notebook or a script:

```python
from operators import FNO, Supervised, TwoScaleFNO
from trainkit import train

# the label-free FNO at the study defaults, seed 0
run = train(FNO())
# the supervised control, FNO-k, and an ablation, with overrides by keyword
run = train(FNO(objective=Supervised()), seed=3, adam_epochs=500)
run = train(FNO(n_modes=33, mode_basis="wavenumber", grid_embedding=False))
run = train(TwoScaleFNO(edge=False), batch_size=512)
```

`run.model`, `run.history` (with the probe's `probe_<band>_<metric>` keys)
and `run.wall_seconds` are what the operator notebooks read.

```bash
python -m operators.sampling                 # parameter batches, one N per batch
python -m operators.models.fno               # and the other model demos: unit-norm (u, v) on any N
python -m operators.losses.fsm               # and the other loss demos
python -m operators.evaluation.scorer        # the exact pair scores zero error
python -m operators.refinement               # RQI from a perturbed pair reaches sigma_1
python -m operators.presets.fno             # and deeponet, two_scale_fno: a small copy trains 6 epochs
pytest tests/operators
```

## Design notes

### Parameter rows

A neural operator in this package maps the chain parameters to the chain's
lowest singular pair, so its input is a batch of parameter rows rather than
a batch of `mu` values. Each row is `(mu, pairing, N)`: the chemical
potential, the p-wave pairing and the number of sites, all in units of the
hopping `t`. The output length depends on `N`, so every row of one batch
carries the same `N`; the samplers in `operators.sampling`
draw one `N` per batch, the way multi-resolution operator training groups
samples by grid size.

The batch travels through `trainkit.UnifiedTrainer` as the
first tensor of each loss batch, which the trainer forwards without
inspecting it, so the operators train through the study's one training loop.

### Sampling the chain family

A `trainkit.sampling.Sampler`, streamed with
`trainkit.sampling.stream` so that every optimiser step sees a freshly
drawn batch and the residual is never evaluated twice on the same points. One
chain length `N` is drawn per batch (the output length depends on it);
`mu` comes from the project's usual region mixture and `pairing` uniformly
from an interval.

With `labels=True` each batch also carries the exact smallest singular
triple of `h(mu; pairing, N)`, which the supervised baseline
`operators.ChiralOperatorSupervisedLoss` trains against. The
labelled rows are drawn from a fixed pool of `label_pool_size` rows per
`N`, diagonalised once at construction: a finite labelled training set,
as in standard operator learning, and the only affordable way to label
every step (a batched SVD costs far more than an operator step). The
label-free losses need no labels and keep streaming fresh points.

### Rayleigh-quotient refinement

A predicted pair `(u, v)` of the chiral block `h` is refined by
Rayleigh-quotient iteration (RQI) on the symmetric augmented matrix

$$
A = \begin{pmatrix} 0 & h \\ h^T & 0 \end{pmatrix},
$$

whose eigenvalues are $\pm\sigma_k$ with eigenvectors $(u_k, \pm v_k)/\sqrt 2$.
One step from `x = (u, v) / sqrt(2)` solves `(A - lambda I) y = x` with
the Rayleigh quotient `lambda = x^T A x = u^T h v` and normalises `y`.
RQI converges locally and cubically to the eigenpair nearest `lambda`, and
its fixed points are exactly the singular pairs.

In the topological phase `+sigma_1` and `-sigma_1` are exponentially
close, so the iterate settles in the plane of `(u_1, v_1)` and
`(u_1, -v_1)` rather than on one of them. Normalising `u` and `v`
separately removes that mixing: any vector in the plane splits into
multiples of `u_1` and `v_1`.

The refinement serves two purposes:
- `operators.ChiralOperatorRefinementLoss` regresses the
  operator onto its own refined output, a label-free Newton-type target;
- `operators.OperatorScorer` reports whether a few steps from
  the prediction reach the smallest pair, the operator's value as a warm
  start.

The solves are dense and run in float64 on the CPU: on Apple-silicon GPUs a
batched dense solve is about a hundred times slower than on the CPU at these
sizes.

### The FNO layers

The layout mirrors the defaults of the reference implementation,
`neuraloperator` (`neuralop.models.FNO` and `neuralop.layers`), so that
the model built from these layers is a standard FNO rather than a
project-specific variant:

- lifting and projection are two-layer pointwise `ChannelMLP` maps
  whose hidden width is twice the latent width;
- each `FNOBlock1d` computes `spectral conv + linear 1x1 skip`,
  a GELU, then a pointwise `ChannelMLP` (expansion `0.5`) added to
  a `SoftGating` skip of the block input, then a GELU; the two
  activations are dropped on the last block;
- spectral convolutions use `norm="forward"` FFTs, so a retained Fourier
  coefficient has the same scale at every grid length.

One convention differs in form: `n_modes` here counts the retained
real-FFT bins, zero frequency included. The reference library's `n_modes`
counts all modes and keeps `n_modes // 2 + 1` bins, so `n_modes = 16`
here corresponds to about `30` there.

`SpectralConv1d` also offers a second weight basis,
`mode_basis="wavenumber"`, for operators applied to grids of different
length at fixed spacing (here, chains of different `N`). The library's
weights are indexed by FFT bin, and bin `j` of a grid of length `L` is
the wavenumber `2 pi j / L`; a weight therefore means a different physical
wavenumber on every grid, and a fixed number of bins covers a band that
narrows as the grid grows. The wavenumber basis stores the weights on a fixed
grid of wavenumbers in `[0, pi]` and interpolates them to each grid's bins,
so the layer is the same translation-equivariant convolution, defined in
site units, at every length.

One addition follows Liu-Schaffer et al. (ICML 2024), who pair the global
Fourier kernel with a local one: an optional kernel-3 `Conv1d` summed
with the spectral and skip paths. For the Kitaev chain it matches the
nearest-neighbour operator `h` and resolves the Majorana edge decay, whose
length is fixed in sites, which the low Fourier modes alone cannot.

The spectral weights are stored as real tensors with a trailing `(re, im)`
axis and viewed as complex in the forward pass, so optimiser state and
gradient clipping see ordinary real parameters on every backend.

### SpectralConv1d

`y = irfft(W . rfft(x)) + b` on a grid of length `L`, with `W` a
complex `(in_channels, out_channels)` matrix per frequency. Two bases
for `W`:

- `mode_basis="index"` (the reference library's): `n_modes` weights,
  one per real-FFT bin `j < n_modes`; higher bins are dropped. On a
  grid with fewer than `n_modes` bins only the first ones are used.
- `mode_basis="wavenumber"`: `n_modes` weights at the equally spaced
  wavenumbers `kappa_m = m pi / (n_modes - 1)`. Every bin
  `j = 0, ..., L // 2` is used, with the weight linearly interpolated
  to its wavenumber `k_j = 2 pi j / L`. A weight then means the same
  physical wavenumber on every grid. On `L = 2 (n_modes - 1)` the bins
  fall on the nodes and the two bases coincide.

### FNOStack1d

The reference FNO body as one module: a `ChannelMLP` lift,
`n_layers` `FNOBlock1d` blocks (the last without activations)
and a `ChannelMLP` projection. The latent field is zero-padded by
`padding` points per side after the lift and cropped back before the
projection; the padding is an argument of the forward pass, so the
caller sets the rule (a fixed number of points, or a fraction of the
grid).
