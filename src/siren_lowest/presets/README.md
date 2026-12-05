# siren_lowest.presets

The four models of the comparative study, and an ablation control, as
`trainkit.Preset` subclasses, so `train(Chiral())` trains the chiral model
under the study's protocol.

## Public API

| Name | What it is | File |
|---|---|---|
| `EigenpairPreset` | Abstract base: a lowest-eigenpair model with its chain, figure metadata, probe and smoke copy | `interface.py` |
| `Chiral` | Model 4: `SirenPINNChiral` + `ChiralFSMLoss`, half domain, 12k AdamW epochs | `chiral.py` |
| `Structural` | Model 3: `SirenPINNNambuFolded` + `NambuFSMLoss`, half domain, 9k | `structural.py` |
| `Nambu` | Model 2: `SirenPINN` + `PinnedFSMLoss`, full domain, 9k | `nambu.py` |
| `SemiSupervised` | Model 1: `SirenPINN` + `SemiSupervisedFSMLoss` on exact labels, full domain, 4k | `semi_supervised.py` |
| `ChiralSymmetrised` | Ablation control, not a study model: `SirenPINNChiralSymmetrised` + `ChiralFSMLoss`, half domain, 9k | `chiral_symmetrised.py` |

`siren_lowest` re-exports all six. `defaults.py` holds the study's
schedule, trainer settings, probe grid and smoke budget; `loaders.py` the
sampling regions and the two loader builders. Neither is exported: a preset
is how they are used.

## How it fits

```
kitaev (Problem, FigureSpec, EigenpairModel) ──┐
trainkit (Preset, LoaderConfig, sampling) ─────┤
siren_lowest (models, losses, probe) ──────────┴──> presets ──> trainkit.train ──> analysis.save_figures
```

- Imports: `kitaev`, `trainkit` and the rest of `siren_lowest`.
- Imported by: the notebooks and experiment scripts of the thread, through
  `siren_lowest`.

## Run

```bash
python -m siren_lowest.presets.chiral            # each trains its smoke budget on the CPU
python -m siren_lowest.presets.structural
python -m siren_lowest.presets.nambu
python -m siren_lowest.presets.semi_supervised
python -m siren_lowest.presets.chiral_symmetrised   # the fold-matched control
pytest tests/siren_lowest/presets
```

## Design notes

### EigenpairPreset

Every model of the thread is scored as a lowest BdG eigenpair, so the base
adds what all four share to `trainkit.Preset`:

| Field | Default | Meaning |
|---|---|---|
| `problem` | `Problem()` | The chain; the one positional field, so `Chiral(Problem(n_sites=40))` |
| `figures` | per model | The `kitaev.FigureSpec` that `analysis.save_figures` reads |
| `regions` | `HALF_REGIONS` | The `mu` mixture of the collocation points |
| `mu_grid` | 240 points on $[-4t, 4t]$ | The probe's and the figures' grid |
| `probe_every` | 50 | Epochs between probe evaluations |
| `hidden_features`, `hidden_layers`, `input_scale` | 64, 2, 4.0 | The SIREN's architecture, the same for all four models |
| `trainer`, `two_phase`, `loaders` | the study's | See The study defaults |

`adapt(model)` presents the trained model as a `kitaev.EigenpairModel`
(`ChiralToBdGAdapter` or `RayleighEnergyAdapter`). The probe and
`save_figures` both go through it, so they score the same view of the
model. `build_callbacks` returns the `BdGEvaluationProbe` on `mu_grid` with
`adapt`, and `build_loaders` the label-free loaders over `regions`.

`residual_key` is a class attribute: the history key, without `train_`, of
the loss's eigenvector-consistency term (`var` for all four). The
comparison script reads its tail slope to tell whether the wavefunction was
still sharpening when the budget ran out.

### The four presets

Each `name` is the key the experiment scripts used before the presets existed,
so CSV rows and artefact paths are unchanged.

| Preset | `name` | Model, outputs | Loss | Adapter | Domain | AdamW epochs |
|---|---|---|---|---|---|---|
| `SemiSupervised` | `semi_supervised` | `SirenPINN`, $2N$ | `SemiSupervisedFSMLoss`, anneal `adam // 3` | Rayleigh | full | 4000 |
| `Nambu` | `nambu_baseline` | `SirenPINN`, $2N$ | `PinnedFSMLoss`, anneal `int(adam * 2/3)` | Rayleigh | full | 9000 |
| `Structural` | `structural_nambu` | `SirenPINNNambuFolded`, $2N$ | `NambuFSMLoss` | Rayleigh | half | 9000 |
| `Chiral` | `chiral` | `SirenPINNChiral`, $N$ | `ChiralFSMLoss` | chiral | half | 12000 |

The anneal lengths are computed in `build_loss` from the resolved schedule,
so `train(Nambu(), adam_epochs=600)` anneals the pin over 400 epochs
without the caller typing it. Both are floored at one epoch.

The AdamW budget is per model, each taken from the 20260829 pilot sweep:
`Structural` plateaus by about 9k epochs (flat from 9k to 12k), `Chiral`
settles by about 12k (energy MAE about $3 \times 10^{-6}$, two orders under
the pass bar), `SemiSupervised` converges early because it is driven by its
labels, and `Nambu` has no direct pilot and follows `Structural` (same
basis, softer loss).

`SemiSupervised` is the one label-consuming model, kept to show what a
handful of exact labels buys over a pure physics residual. It has the same
`SirenPINN` backbone and Rayleigh-quotient energy as `Nambu`; only the loss
differs (labels and an anneal, against the four-term pin). Its
`fsm_floor_factor` is 1.0, the Nambu single-term folded-spectrum floor
$\langle E_1^2 \rangle / 2N$; the chiral loss sums two residual terms,
$\lVert h v\rVert^2 + \lVert h^\top u\rVert^2$, each averaged over $N$
entries, so its factor is 2.0 and its floor $2\langle E_1^2 \rangle / N$.
Both averages run over the preset's `regions`.

### The fold-matched chiral control

`ChiralSymmetrised` (`name` `chiral_symmetrised`) is an ablation control,
not one of the four study models; `four_model_comparison.py` accepts it in
`--models` but leaves it out of the default `MODEL_ORDER`. `Chiral` and
`Structural` differ in three things: the basis, the fold (`|mu|` with
`torch.where` against the symmetrised projection) and the AdamW budget
(12k against 9k). This preset subclasses `Chiral`, keeping its loss,
adapter and figure keys, and swaps in `SirenPINNChiralSymmetrised` (the
structural model's fold in the chiral basis, see the models README) and
`Structural`'s 9k budget. Against `Structural` the basis is then the only
difference. The matched-budget comparison of the published pair goes
through `--budget-sweep 12000`, which overrides each chosen model's AdamW
budget. The model needs an even `N`.

### The study defaults

`study_two_phase(adam_epochs)` is the matched schedule: AdamW at $8 \times
10^{-4}$ with weight decay $10^{-6}$ and a cosine schedule, then 300
L-BFGS epochs of 25 strong-Wolfe iterations with a history of 20. Each
preset sets only its AdamW budget.

The models are not on exactly equal optimiser footing. `ChiralFSMLoss`
averages each residual over the $N$ entries of a vector and the
Nambu-basis losses over $2N$, so the losses differ in scale. Adam is
nearly invariant to that scale. The gradient-norm clip at 1.0 in the AdamW
phase and PyTorch's default absolute L-BFGS tolerances are not, since both
act on the unscaled loss.

`study_trainer()` turns early stopping off and sets `restore_best=False`:
every model runs its full fixed budget, and the final-epoch state is the
one scored and checkpointed. Best-validation selection is unwanted because
the label-free loss plateaus at its energy-squared floor long before the
eigenvector stops sharpening, so a rollback would freeze a worse
wavefunction. `SemiSupervised` is no exception: its physics-weight anneal
makes the early epochs an artificial validation-loss minimum (the physics
residual is still discounted there), so a rollback would land on a barely
physics-trained checkpoint. The best epoch is still recorded per run.

### Sampling regions

One mixture, dense on the transition shoulders and the deep interior.
`HALF_REGIONS` is for the folded models, which train on $[0, 4t]$;
`FULL_REGIONS` is its mirror for the two-sided models, at twice the batch
(`full_domain_config()`: batches and validation pool of 2048, L-BFGS pool
of 4096) to match the density.

The lower edge is $0.01t$. It is not forced by the physics: for even $N$
the smallest singular value $\sigma_1(0)$ is non-zero (a local maximum,
$2.26 \times 10^{-5}$ at $N = 20$), and the exact fold is continuous at
$\mu = 0$ (`siren_lowest.models` README, SirenPINNChiral). A small
residual bump at $\mu = 0$ more likely comes from the chiral model's
input: it feeds $|\mu|$ to the SIREN, whose features then have a kink at
0, whereas the structural Nambu model symmetrises
$g(\mu) + \Gamma g(-\mu)$. This is a hypothesis and has not been tested.
The fold itself ($\psi(-\mu)$ from $\psi(\mu)$) is exact, so the lower
edge can sit as close to 0 as needed without breaking anything.

### Loaders

`unsupervised_loaders` streams a fresh collocation batch at every step and
draws the validation and L-BFGS pools once, in that order. The L-BFGS pool
is one frozen batch, so the quasi-Newton curvature estimate sees a
stationary objective.

`semisupervised_loaders` draws the labelled training and validation sets
from the same `FULL_REGIONS` mixture by exact diagonalisation, then a
label-free pool of `batch_size * steps_per_epoch` rows and a label-free
L-BFGS batch. The label-free budget matches the other two-sided models;
only the small labelled set (700 training and 140 validation rows, batches
of 70) is extra. The L-BFGS phase gets both contributions as one frozen
batch each.

### Smoke runs

`preset.smoke()` returns a copy at the smoke budget, a wiring check of a
few seconds: 6 AdamW and 4 L-BFGS epochs (5 iterations, history 10), 3
steps per epoch, the probe every 2 epochs, and for `SemiSupervised` a
labelled set of 28 and 14 rows in batches of 14. Batch sizes, learning
rates and every other setting stay as they were, and the AdamW budget is
the same 6 epochs for every model.

A script maps `--smoke` onto it:

```python
preset = Chiral()
if args.smoke:
    preset = preset.smoke()
run = train(preset, seed=seed, session=session)
```

This reproduces the experiment harness's smoke runs exactly (the same
schedule, loaders, labelled sizes and probe interval), and the preset
demos run it. It is a method because a preset knows which of its own fields
belong to the budget; `SemiSupervised` extends it with the labelled sizes.
