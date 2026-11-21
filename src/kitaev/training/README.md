# kitaev.training

The training loop, its configs and callbacks, the losses of the SIREN models
and the probes that score them against exact diagonalisation.

## Public API

| Name | What it is | File |
|---|---|---|
| `UnifiedTrainer` | One optimiser's training loop over a `Loss` | `trainer.py` |
| `run_two_phase` | AdamW warm-up, then L-BFGS fine-tuning, on one model | `trainer.py` |
| `TrainerConfig`, `TwoPhaseConfig` | Trainer and two-phase schedule settings | `config.py` |
| `Callback` | Abstract base class: optional `on_epoch_start` and `on_epoch_end` hooks | `callbacks.py` |
| `BdGEvaluationProbe` | Callback scoring the lowest eigenpair against `eigh` | `probes.py` |
| `SpectrumEvaluationProbe` | Callback scoring the full predicted spectrum against `eigvalsh` | `probes.py` |
| `loss.Loss` | Abstract base class: `loss(model, batch, epoch)` returns `(loss, metrics)` | `loss/base.py` |
| `loss.PinnedFSMLoss`, `NambuFSMLoss`, `SemiSupervisedFSMLoss`, `ChiralFSMLoss`, `ChiralSVDLoss` | The SIREN models' losses | `loss/losses.py` |
| `loss.chiral_svd_pointwise_residual` | The full-SVD residual of each `mu`, unreduced | `loss/residuals.py` |

## How it fits

```
Problem ──> Loss, probes
loader ──> batch tuple ──> UnifiedTrainer ──> loss(model, batch, epoch)
                                  └──> callbacks: probes, CurriculumSampler, AdaptiveSampler
```

- Imports: `torch`, `accelerate`, `sesh`, `kitaev` (`Problem`,
  `EigenpairModel`) and `kitaev.analytical`.
- Imported by: the experiment scripts, the notebooks, `kitaev.operators`
  (its losses and probe follow `Loss` and `Callback`) and
  `trainkit.sampling` (its stateful samplers are callbacks).

Phase 4 of the re-organisation moves the trainer, the configs, `Callback`
and `Loss` into `trainkit`, and the losses and probes into their threads.

## Design notes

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
probes. Both stay out of the trainer's own epoch loop.

### Loss

A loss is called as `loss(model, batch, epoch)` and returns the scalar to
minimise with a dictionary of named scalar components for the log. Each
loss holds everything else it needs (its `Problem`, weights and schedule),
so the trainer knows nothing of the physics. Before phase 3 the trainer
passed the constant operators `(H_base, H_mu_diag, Xi)` to every loss,
although only the Nambu losses read them; the operator notebooks built
dummy tensors to satisfy the signature.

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

### The Nambu losses' operators

`PinnedFSMLoss`, `NambuFSMLoss`, `SemiSupervisedFSMLoss` and
`SemiSupervisedLoss` form $H(\mu) = H_\mathrm{base} + \mu\,H_{\mu}$ from the
constant matrices of `bdg_operator_split`. `bdg_operators(problem, like)`
builds them once per problem, device and dtype and returns the cached
tensors afterwards, so a GPU run copies them to the device once and a
float64 run builds them in float64 directly, without the float32 rounding of
`hopping` and `pairing` that a cast would keep. The values are those the
trainer used to receive, so training histories are unchanged.

### Probes

A probe scores an `EigenpairModel`. A model that returns something else is
bridged with the probe's `adapt` argument, for example
`adapt=lambda m: ChiralToBdGAdapter(m, problem)`, so every architecture is
scored on the same grid with the same metrics. The exact references are
diagonalised once, at construction, from `problem.hamiltonian()`.
