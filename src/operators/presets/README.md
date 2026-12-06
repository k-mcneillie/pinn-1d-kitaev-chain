# operators.presets

The neural operators of the operator study as `trainkit.Preset` subclasses,
so `train(FNO())` trains the reference FNO under the study's protocol.

## Public API

| Name | What it is | File |
|---|---|---|
| `OperatorPreset` | Abstract base: the chain family, objective, probe and warm start of one operator | `interface.py` |
| `DeepONet` | `ChiralDeepONet`, $p = 64$, branch and trunk 64 x 3 | `deeponet.py` |
| `FNO` | `ChiralFNO1d`, width 64, 4 blocks, 16 bins; FNO-k by its fields | `fno.py` |
| `TwoScaleFNO` | `TwoScaleFNO1d`, width 48, both paths or one | `two_scale_fno.py` |
| `Objective` | Abstract base of the loss choice: builds the loss and its sampler | `config.py` |
| `Functional` | The label-free chiral functional, `ChiralOperatorFSMLoss` | `config.py` |
| `Supervised` | `ChiralOperatorSupervisedLoss` on a fixed labelled pool | `config.py` |
| `Refinement` | `ChiralOperatorRefinementLoss`: the functional plus an RQI target | `config.py` |

`operators` re-exports all eight. `defaults.py` holds the study's chain
family, probe cases and schedule; it is not exported, since a preset is how
those values are used.

## How it fits

```
kitaev (analytical) ───────────────────────────┐
trainkit (Preset, LoaderConfig, sampling) ─────┤
operators (models, losses, sampler, scorer) ───┴──> presets ──> trainkit.train
```

- Imports: `trainkit` and the rest of `operators`. It imports no other
  thread and not `analysis`.
- Imported by: `notebooks/operators/`, through `operators`.

## Run

```bash
python -m operators.presets.deeponet       # each trains a small copy for 6 epochs on the CPU
python -m operators.presets.fno
python -m operators.presets.two_scale_fno
pytest tests/operators/presets
```

## Design notes

### OperatorPreset

One network covers the whole chain family, so the base holds the family and
the probe rather than a single `Problem`:

| Field | Default | Meaning |
|---|---|---|
| `hopping` | 1.0 | $t$ of every chain, passed to the loss, sampler and scorer |
| `objective` | `Functional()` | The loss and the sampler that feeds it (see Objectives) |
| `mu_regions` | $[0.05, 4]\,t$ and $[1.8, 2.2]\,t$, equal weight | The `mu` mixture of the training rows |
| `n_train` | 8 to 32 except 13, 20, 22, 27 | Training lengths, one drawn per batch |
| `pairing_range` | $(0.2, 0.8)\,t$ | Uniform pairing draw |
| `represent` | `"negative"` | The smooth half of the `mu` axis (see below) |
| `probe_cases` | per preset | The chains the probe scores, by band |
| `probe_mu_grid` | 120 points on $[0.05, 4]\,t$ | The probe's grid |
| `transition_halfwidth` | 0.2 | The probe's transition window, in $t$ |
| `probe_every` | 50 | Epochs between probe evaluations |
| `start` | `None` | A trained model whose weights the run starts from (see Fine-tuning) |
| `trainer`, `two_phase`, `loaders` | the study's | See The study defaults |

A subclass implements `build_operator()`, the fresh network at its
architecture; `build_model()` returns `build_operator()`, with `start`'s weights loaded
when one is set. `build_loaders` streams fresh rows at every
step and builds a frozen pool only for a non-zero `val_size` or
`lbfgs_size`. The L-BFGS pool is one unshuffled batch drawn once, the
stationary objective the quasi-Newton phase needs. `build_callbacks`
returns one `OperatorEvaluationProbe` over an `OperatorScorer` built from
the probe fields.

`mu_regions`, `probe_mu_grid` and `transition_halfwidth` are absolute
values, chosen for the default $t = 1$; the loss, the sampler's labels and
the scorer follow `hopping`, so a run at another hopping sets these three
too. A validation pool (`val_size > 0`) is one `sample` call, so it holds a
single, randomly drawn chain length; the study trains on a fixed budget and
keeps none.

Every operator represents the $\mu \le 0$ half and obtains $\mu > 0$ by the
exact reflection: the $\mu \ge 0$ solution alternates in sign from site to
site, which the FNO's retained bins and the DeepONet's smooth trunk both
fit poorly (`notebooks/operators/chiral-neural-operator.ipynb`, Sec. II D).

### The presets

| Preset | `name` | Model | Architecture | Default probe bands |
|---|---|---|---|---|
| `DeepONet` | `deeponet` | `ChiralDeepONet` | $p = 64$, branch and trunk 64 x 3, `n_ref = 32` | train, held-out, extrapolation (40, 47, 64) |
| `FNO` | `fno` | `ChiralFNO1d` | width 64, 4 blocks, 16 bins, local kernel 3 | as `DeepONet` |
| `TwoScaleFNO` | `two_scale_fno` | `TwoScaleFNO1d` | width 48, 4 blocks; chain path 16 bins, padding $N/4$; site path 13 wavenumbers, kernel 3, padding 24 | train, held-out, extrapolation (48, 64), far (128) |

The variants of the notebooks are fields, not further classes:

- FNO-k: `FNO(n_modes=33, mode_basis="wavenumber", grid_embedding=False)`,
  spectral weights on the physical wavenumber and no length-relative input.
- The two-scale ablations: `TwoScaleFNO(edge=False)` (chain path alone)
  and `TwoScaleFNO(chain=False)` (site path alone).
- The control trained up to $N = 64$: `TwoScaleFNO(n_train=...)`.

`n_ref` is a field rather than `max(n_train)`, so that a fine-tuning copy
on one long chain still builds the network it was trained as.

### Objectives

The loss is chosen by the type of `objective`, never by a string. Each
objective builds its loss and the sampler that loss needs:

| Objective | Loss | Sampler | Fields |
|---|---|---|---|
| `Functional()` | `ChiralOperatorFSMLoss` | label-free, fresh rows every step | none |
| `Supervised()` | `ChiralOperatorSupervisedLoss` | labelled pool per length | `label_pool_size = 32768`, `pool_seed = 0` |
| `Refinement()` | `ChiralOperatorRefinementLoss` | label-free | `weight = 1`, `steps = 1`, `warmup_epochs = 200` |

`Supervised` draws its pool under `pool_seed` inside
`torch.random.fork_rng`, so the global random state after the pool is the
state before it. Two consequences: every architecture and training seed
trains on the same labelled set, and a supervised run draws its
initialisation and batches exactly as the label-free run of the same seed.
This reproduces the notebooks, which built the labelled sampler once after
`torch.manual_seed(0)` and reseeded before every run. The pool is rebuilt
for each run: 21 lengths of 32 768 rows, about 30 s of batched SVD on an
Apple-silicon CPU.

`Refinement.warmup_epochs` counts epochs, not a fraction of the budget: a
run shorter than the warm-up trains on the functional alone.

### The study defaults

`study_two_phase()` is AdamW at $10^{-3}$ with weight decay $10^{-4}$ and
a cosine decay to zero, for a fixed 2000 epochs, with no L-BFGS phase: the
objective is stochastic over chain lengths, which is not the deterministic
objective L-BFGS needs. `study_trainer()` logs every 200 epochs, clips the
gradient norm at 1, turns early stopping off and keeps the final-epoch
state. `study_loaders()` is 8 streamed batches of 1024 rows per epoch and
no frozen pools (`val_size = lbfgs_size = 0`).

These are the settings both operator notebooks trained with, so a notebook
run through `train` reproduces the earlier direct `run_two_phase` wiring
to `rtol = 1e-5` on every history key, with matching weights. The one
visible difference is the log: the probe always writes to the run's
session, including in a fine-tune, where the notebooks' probe wrote nothing.

### Fine-tuning

A per-chain fine-tune is the same preset on one chain, started from the
trained weights:

```python
tune = replace(
    preset,
    n_train=(64,),
    pairing_range=(0.5, 0.5),
    probe_cases=(OperatorCase(64, 0.5, "instance"),),
    probe_every=5,
    start=run.model,
)
train(tune, session=session, two_phase=FINETUNE, print_freq=50)
```

`build_model` builds a fresh operator inside `torch.random.fork_rng` and
loads `start`'s state dict into it, so the trained model is left as it
was and the warm start consumes no random numbers; the fine-tune's batches are those
of a fresh run of the same seed. With `start=None` the same call is the
from-scratch control. An L-BFGS stage takes its frozen batch from
`lbfgs_size`, for example `lbfgs_size=2048`.

The weights are loaded rather than the module deep-copied. A trained model
has been through `accelerator.prepare`, which marks it as prepared, and a
deep copy carries the mark: the next run's `prepare` would then skip the
copy and leave it on the CPU while its batches go to the GPU. Loading the
state dict also checks that `start` has this preset's architecture, and
puts the copy on the CPU in the run's dtype.
