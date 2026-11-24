# trainkit

Generic machine-learning and training building blocks, with no imports from
the Kitaev-chain physics, so that a second problem could reuse them.

## Public API

| Name | What it is | File |
|---|---|---|
| `UnifiedTrainer` | One optimiser's training loop over a `Loss` | `trainer.py` |
| `run_two_phase` | AdamW warm-up, then L-BFGS fine-tuning, on one model | `trainer.py` |
| `TrainerConfig`, `TwoPhaseConfig` | Trainer and two-phase schedule settings | `config.py` |
| `Callback` | Abstract base class: optional `on_epoch_start` and `on_epoch_end` hooks | `callbacks.py` |
| `Loss` | Abstract base class: `loss(model, batch, epoch)` returns `(loss, metrics)` | `loss.py` |
| `TrainingHistory` | The per-epoch record of every logged scalar | `history.py` |

`history.py` also holds `EpochAccumulator` and `EarlyStopping`, which only
the trainer uses. The sub-packages export their own names:

| Package | What it is |
|---|---|
| `trainkit.sampling` | Samplers of training inputs and the `frozen` and `stream` loaders; see [sampling/README.md](sampling/README.md) |
| `trainkit.nn` | The SIREN layers: `SineLayer`, `siren_backbone`, `init_siren_head_` (`nn/sine.py`) |

## How it fits

```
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
python -m trainkit.sampling.fixed       # and the other sampler demos, see sampling/README.md
pytest tests/trainkit
```

## Design notes

### What belongs here

Anything a second, unrelated physics problem would reuse unchanged. What
does not: anything that names a Hamiltonian, a loss term of this study, or a
figure.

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
MPS profile of a short chiral run (`docs/markdown/plans/profile-chiral.py`,
200 AdamW and 5 L-BFGS epochs) removing them cut the wall time from 8.1 s to
7.4 s. The per-epoch averages of the training metrics now accumulate in
float32 and differ from the former float64 sums by about $10^{-7}$
relative; the training itself is unchanged.

`epoch` is 1-based and continues across the two phases of
`run_two_phase`, so an epoch-keyed schedule (the anneals of
`PinnedFSMLoss` and `SemiSupervisedFSMLoss`, the curriculum of
`ChiralSVDLoss`) keeps the value it had reached at the hand-over.

### The SIREN layers

`SineLayer`, `siren_backbone` and `init_siren_head_` import only `torch`,
and every SIREN in the project is built on them: the lowest-eigenpair
models, the full-SVD model, the dual-head exploration and the operators'
DeepONet. They were the only code the threads shared besides the physics,
so with them here the threads depend on `kitaev` and `trainkit` alone.
