# trainkit

Generic machine-learning and training building blocks, with no imports from
the Kitaev-chain physics, so that a second problem could reuse them.

## Public API

| Name | What it is | File |
|---|---|---|
| `UnifiedTrainer` | One optimiser's training loop over a `Loss` | `trainer.py` |
| `run_two_phase` | AdamW warm-up, then L-BFGS fine-tuning, on one model | `two_phase.py` |
| `TrainerConfig`, `TwoPhaseConfig` | Trainer and two-phase schedule settings | `config.py` |
| `Callback` | Abstract base class: optional `on_epoch_start` and `on_epoch_end` hooks | `callbacks.py` |
| `Loss` | Abstract base class: `loss(model, batch, epoch)` returns `(loss, metrics)` | `loss.py` |
| `TrainingHistory` | The per-epoch record of every logged scalar | `history.py` |
| `describe_environment` | The torch, numpy and Python versions, platform, device and dtype of a run | `environment.py` |
| `train` | Seed, build and two-phase train a `Preset`; flat keywords override its configs | `preset/train.py` |
| `Preset` | Abstract base class: builds one model's matched model, loss, loaders and callbacks | `preset/interface.py` |
| `LoaderConfig`, `Loaders`, `Run` | Loader sizes, the loaders of one run, and a trained run | `preset/` |

`history.py` also holds `EpochAccumulator`, `format_epoch_line` and
`EarlyStopping`, which only the trainer uses. The sub-packages export their own names:

| Package | What it is |
|---|---|
| `trainkit.sampling` | Samplers of training inputs and the `frozen` and `stream` loaders; see [sampling/README.md](sampling/README.md) |
| `trainkit.preset` | `Preset`, `train` and their models, plus `default_dtype` and `default_output_root`; see [preset/README.md](preset/README.md) |
| `trainkit.nn` | The SIREN layers: `SineLayer`, `siren_backbone`, `init_siren_head_` (`nn/sine.py`) |

## How it fits

```
Preset ──> train ──> run_two_phase ──> UnifiedTrainer (AdamW), UnifiedTrainer (L-BFGS) ──> Run
loader ──> batch tuple ──> UnifiedTrainer ──> loss(model, batch, epoch)
                                  └──> callbacks: probes, CurriculumSampler, AdaptiveSampler
```

- Imports: `torch`, `accelerate` and `sesh`, and nothing from the project.
  The `.importlinter` contract `trainkit-is-generic` checks this.
- Imported by: the three threads (`siren_lowest`, `siren_spectrum`,
  `operators`), `analysis` (for `TrainingHistory`), the experiment scripts
  and the notebooks.

## Run

```bash
python -m trainkit.trainer        # fits y = x^2 with one optimiser
python -m trainkit.two_phase      # the same fit, AdamW then L-BFGS
python -m trainkit.preset.train   # the same fit through a toy Preset and train
python -m trainkit.history        # averaging, the history and early stopping
python -m trainkit.environment    # the environment record of a CPU float64 run
python -m trainkit.nn.sine        # see nn/README.md
python -m trainkit.sampling.fixed # and the other sampler demos, see sampling/README.md
pytest tests/trainkit
```

The trainer demos pass a small object with an `info` method in place of a
`sesh.Session`, so they write no files.

## Design notes

### What belongs here

Anything a second, unrelated physics problem would reuse unchanged. What
does not: anything that names a Hamiltonian, a loss term of this study, or a
figure.

### UnifiedTrainer

The one training loop for every loss in the study, so that runs across
losses stay comparable: a label-free loss trains from `train_loader` alone,
and a semi-supervised loss from a labelled `train_loader` plus a label-free
`unlabeled_loader` (see `fit`). Device placement belongs to the caller's
`Accelerator`, which prepares the model, optimiser and scheduler at
construction and the dataloaders in `fit`.

A validation loader enables best-state tracking and, if configured, early
stopping. A label-free `unlabeled_loader` is cycled as needed: each step
appends the first tensor of one of its batches to the first tensor of the
train batch, and a separate cycle does the same for the validation batch, so
draining one does not advance the other. Unlike `itertools.cycle`, the cycle
caches nothing, so a shuffling loader reshuffles every pass.

One optimiser step runs the zero-grad, loss and backward closure once, then
clips and steps; L-BFGS may run the closure several times per step, on the
one batch it is bound to. The loss and metrics come back through the
closure, since accelerate's `AcceleratedOptimizer.step` discards its return
value. Whether the optimiser is L-BFGS is recorded before
`accelerator.prepare` wraps it, since an `isinstance` check against the
wrapped object would no longer see the underlying type.

### TrainerConfig

Bundling the numeric training knobs as a dataclass rather than loose
constructor arguments keeps `UnifiedTrainer.__init__` focused on wiring
together its collaborators (model, optimiser, accelerator), with the knobs
kept separately and easy to snapshot, log, or sweep over independently of the
trainer's other state.

### The two-phase schedule

`TwoPhaseConfig` and `run_two_phase` implement the established PINN recipe:
a first-order method (AdamW here) to get the parameters into a good basin
quickly and robustly, then a quasi-Newton method (L-BFGS with a strong-Wolfe
line search) to drive the residual down the last few orders of magnitude,
which L-BFGS does far more efficiently than Adam once the loss surface is
locally well-behaved.

`run_two_phase` builds and runs two `UnifiedTrainer` instances back to back
over the *same* model: first AdamW (with a cosine schedule) for
`adam_epochs`, then L-BFGS for `lbfgs_epochs`, starting from the AdamW
result. The two phases share one continuous epoch axis: the L-BFGS phase
counts from `adam_epochs + 1` (via `UnifiedTrainer(start_epoch=...)`), not
from 1, so an epoch-keyed loss schedule such as `SemiSupervisedFSMLoss`'s
`physics_weight` anneal keeps the value it had reached at the AdamW
hand-over instead of resetting.

If `patience` stops the AdamW phase early, the L-BFGS phase still counts
from `adam_epochs + 1`, so it optimises the objective the schedule reaches at
the end of its planned budget, and the epoch numbers skip the epochs AdamW
did not run. The concatenated history has no gap: its axis is the epochs
that ran. Each history row carries its epoch number (the `epoch` series), so
`Run.split_epoch` counts the rows at or below `adam_epochs` to place the
hand-over on that axis.

L-BFGS builds its inverse-Hessian estimate from gradient differences across
steps and is destabilised when each step sees a freshly drawn batch (as
`trainkit.sampling.stream` produces). `lbfgs_train_loader` therefore takes a
fixed, large-batch `trainkit.sampling.frozen` loader, so the second phase
optimises a stationary objective. For a semi-supervised run this is the
labelled loader, passed as a single full-size batch
(`batch_size=len(dataset)`, `shuffle=False`) so the labelled contribution is
fixed too. When such a run streams label-free collocation points through
`unlabeled_loader`, each L-BFGS step would otherwise see a different
label-free batch and break the stationarity the quasi-Newton update relies
on, so `lbfgs_unlabeled_loader` takes a single fixed `frozen` batch as well.

The callbacks are forwarded to the L-BFGS phase too, unless
`lbfgs_train_loader` is given (a fixed objective is the whole point of
passing a dedicated loader) or `lbfgs_callbacks` is set. `lbfgs_callbacks`
keeps a diagnostic callback (for example an evaluation probe) running in the
second phase while dropping the streaming sampler that came with
`callbacks`.

### TrainingHistory

A thin wrapper around `dict[str, list[float]]` rather than a bare
dictionary of lists inline in the trainer, so the "append, creating the list
on first use" pattern lives in one place.

`UnifiedTrainer` records one row per epoch that ran: `epoch`, the epoch
number (from `start_epoch`), then the `train_*` averages and, with a
validation loader, the `val_*` ones. The series are aligned by position, and
the `epoch` series maps a position to the number the loss and the callbacks
saw, which differ once an early stop leaves a gap between the two phases.

### EarlyStopping

Separated out from the trainer so the "is this the best epoch so far, and
should we stop" decision is independently readable and testable, rather than
interleaved with logging and the epoch loop. With `track_state=False` only
the best loss and epoch are kept, for logging and provenance, and the
per-improvement copy of the state dict is skipped.

### Callback

A callback is a small, optional object the trainer calls once at the start
and once at the end of every epoch. Both hooks default to no-ops, so a
subclass overrides only the one it needs, which is why `Callback` is an
abstract base class with no abstract method. The trainer calls the
callbacks in the order it was given them, passing the accelerate-unwrapped
model and the run's `TrainingHistory`, so a callback can inspect progress
so far.

Two families use it: the stateful samplers in `trainkit.sampling`, each of
which updates what the next epoch samples, and the exact-diagonalisation
probes of the threads. Both stay out of the trainer's own epoch loop.

### Loss

A loss is called as `loss(model, batch, epoch)` and returns the scalar to
minimise with a dictionary of named scalar components for the log. Each
loss holds everything else it needs (in this project its `Problem`, weights
and schedule), so the trainer knows nothing of the physics. Before phase 3
of the re-organisation the trainer passed the constant operators
`(H_base, H_mu_diag, Xi)` to every loss, although only the Nambu losses read
them; the operator notebooks built dummy tensors to satisfy the signature.

`batch` is the loader's batch as a tuple: the model inputs first, shape
`(batch, in_features)`, then any labels the loader carries. A labelled
loader yields `(mu, energy, psi)`, so a semi-supervised loss reads its
labels by position and a label-free loss ignores everything after `mu`.
When the trainer is given an `unlabeled_loader`, it appends that loader's
inputs to the first tensor of every batch, so the labelled rows come first
and the labels describe them.

The metrics are detached 0-dim tensors, left on the device (or Python
floats, for schedule weights). `EpochAccumulator` sums them where they are
and reads them back once per epoch with a single `tolist`, so a training
step costs no host synchronisation. Before phase 3 every loss called
`.item()` on each metric, about twelve synchronisations per batch; on the
MPS profile of a short chiral run (script *profile chiral*, local note, not
published; 200 AdamW and 5 L-BFGS epochs) removing them cut the wall time
from 8.1 s to 7.4 s. The per-epoch averages of the training metrics now accumulate in
float32 and differ from the former float64 sums by about $10^{-7}$
relative; the training itself is unchanged.

`epoch` is 1-based and continues across the two phases of
`run_two_phase`, so an epoch-keyed schedule (the anneals of
`PinnedFSMLoss` and `SemiSupervisedFSMLoss`, the curriculum of
`ChiralSVDLoss`) keeps the value it had reached at the hand-over.

### describe_environment

A run's numbers depend on more than its seed: the torch and numpy versions,
the device (MPS, CUDA and CPU kernels round differently) and the float dtype
all move the last digits. `describe_environment` returns these as one flat
dictionary of strings, so the same record lands as columns of a CSV row
(`experiments/siren_spectrum/chiral_svd_spectrum.py`) or under
`environment` on a `sesh` model card
(`experiments/siren_lowest/four_model_comparison.py`). The caller passes the
device and dtype it actually trained with, since neither can be read back
reliably from global state afterwards.

### The SIREN layers

`SineLayer`, `siren_backbone` and `init_siren_head_` import only `torch`,
and every SIREN in the project is built on them: the lowest-eigenpair
models, the full-SVD model, the dual-head exploration and the operators'
DeepONet. They were the only code the threads shared besides the physics,
so with them here the threads depend on `kitaev` and `trainkit` alone.
