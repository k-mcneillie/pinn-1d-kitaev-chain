# trainkit.preset

The one generic `train`: a `Preset` states what differs between models, and
`train` seeds, builds and runs the two-phase schedule for any of them.

## Public API

| Name | What it is | File |
|---|---|---|
| `Preset` | Abstract base class: builds the matched model, loss, loaders and callbacks, and carries the default configs | `interface.py` |
| `LoaderConfig` | Batch shape and pool sizes: `batch_size`, `steps_per_epoch`, `val_size`, `lbfgs_size` | `config.py` |
| `Loaders` | Every loader one run hands to `run_two_phase` | `model.py` |
| `Run` | One trained (preset, seed): model, history, preset, session, device, seed, resolved configs, wall time | `model.py` |
| `train` | `train(preset, *, seed=0, **overrides) -> Run` | `train.py` |
| `default_dtype` | Context manager setting the global default dtype | `train.py` |
| `default_output_root` | `results/logs` under the project holding the working directory | `train.py` |

`trainkit` re-exports `Preset`, `LoaderConfig`, `Loaders`, `Run` and `train`.

## How it fits

```
thread preset (Chiral, ...) ──> train ──> run_two_phase ──> Run
   build_model, build_loss,       │                           └──> analysis.save_figures(run)
   build_loaders, build_callbacks └── Accelerator, sesh.Session, seed, default dtype
```

- Imports: `torch`, `numpy`, `accelerate`, `sesh` and the rest of `trainkit`.
  Nothing from the project (the `.importlinter` contract
  `trainkit-is-generic`).
- Imported by: the threads, whose presets subclass `Preset`
  (`siren_lowest.EigenpairPreset` and its four models), and the notebooks and
  experiment scripts, which call `train`.

## Run

```bash
python -m trainkit.preset.train   # a toy preset fits y = x^2 in 45 epochs
pytest tests/trainkit/preset
```

The demo passes a small object with an `info` method in place of a
`sesh.Session`, so it writes no files.

## Design notes

### Preset

A thread adds presets, not training code. A preset is a frozen dataclass:
its fields are the settings a caller may change (the chain, the sampling
regions, a labelled-set size), and its methods build the parts that must
match each other (a loss and the model whose output it reads, an adapter and
a probe). `train` calls the builders, so every model of every thread is
seeded, built and trained the same way.

`trainkit` cannot import the physics, so the default problem lives on the
thread's preset. The builders take no problem argument; a preset
reads its own fields. `build_loss` receives the resolved `TwoPhaseConfig`
because some losses couple to the budget: the semi-supervised physics
weight anneals over a third of `adam_epochs`, and before phase 6 of the
re-organisation each notebook typed `anneal_duration=4000 // 3` by hand.

`name` names the run's session and, in the threads, the artefact paths and
CSV rows, so a preset's name is the key the experiment scripts used before
presets existed (`chiral`, `nambu_baseline`, ...). The base class declares
its fields keyword-only, so a subclass is free to add one positional field
(`siren_lowest.EigenpairPreset` makes `problem` positional, giving
`Chiral(Problem(n_sites=40))`). A subclass changes a default by
redeclaring the field.

`cpu_only` is a class attribute: whether a model can run on a GPU is a fact
about its operations, which no caller chooses. A model that calls
`torch.linalg.matrix_exp` or a full SVD on MPS has no kernel to run on. With
it set, `train` builds a CPU accelerator, and rejects a non-CPU one.

### LoaderConfig

The batch shape had no home after phase 2 of the re-organisation: `frozen`
and `stream` take it as arguments, so a sampler config holding it would
have been read by nothing. It lives here because `train` routes
`batch_size=...` to it, and every two-phase run has the same three pools: a
streaming training loader, a frozen validation pool, and a frozen pool the
L-BFGS phase optimises on as one batch.

The pool sizes are absolute row counts (`val_size`, `lbfgs_size`), so each
is set independently and what a run used is readable from `Run.loaders`. Overriding `batch_size` alone therefore
leaves the pools as they were. The defaults are the study's half-domain
values (1024, 8, 1024, 2048); the two-sided presets double the three sizes.

Settings that only one preset has stay on that preset. The
semi-supervised model's labelled set (`n_labelled_train`,
`n_labelled_val`, `labelled_batch_size`) is drawn by exact diagonalisation,
which `trainkit` cannot do, and no other model reads it, so it is a field
of `siren_lowest.SemiSupervised`, changed with
`SemiSupervised(n_labelled_train=1400)`.

### Loaders

`train_loader`, `val_loader`, `lbfgs_train_loader`, `unlabeled_loader` and
`lbfgs_unlabeled_loader` of `run_two_phase`, as one dataclass. A label-free
preset fills `train`, `val` and `lbfgs_train`; a semi-supervised one puts
the labelled set in those three and the label-free collocation points in
`unlabeled` and `lbfgs_unlabeled`. It replaces the experiment harness's
`LoaderBundle`.

### Run

Everything a script or notebook needs after training, without retraining
or re-deriving: the final-epoch model, the concatenated history, the preset
(so `save_figures` reads its figure metadata and adapter), the session (so
artefacts land beside the log), and the three configs after overrides. The
AdamW-to-L-BFGS hand-over, `split_epoch`, is the number of AdamW epochs that
ran: `two_phase.adam_epochs`, or fewer if `patience` stopped the phase early.
It is read off the history's `epoch` series (the rows numbered at most
`adam_epochs`), since the L-BFGS phase is numbered from `adam_epochs + 1`
either way, and the figures plot against the history's position, on which
the hand-over sits after the last AdamW row that ran.

`Run` is generic in its preset: `train(Chiral())` returns a `Run[Chiral]`,
so a type checker knows `run.preset.problem` exists and accepts the run
wherever a thread-specific protocol (such as `analysis.FigureRun`) is
required.

### train

`train(preset, *, seed=0, session=None, accelerator=None, cpu=False,
dtype=float32, callbacks=(), trainer=None, two_phase=None, loaders=None,
output_root=None, **overrides)`.

**Override routing.** A flat keyword names a field of exactly one of
`TrainerConfig`, `TwoPhaseConfig` and `LoaderConfig` (a test asserts their
field names are disjoint), and `train` applies it to that config with
`dataclasses.replace`. An unknown name raises `TypeError`, as an unknown
keyword of any function does. A full config object may be passed instead
(`two_phase=TwoPhaseConfig(...)`), replacing the preset's default, and flat
keywords then apply on top of it, so nothing is reachable only through the
preset. `TrainerConfig.epochs` is the one field not routed: `run_two_phase`
sets each phase's length from `adam_epochs` and `lbfgs_epochs`, so
`epochs=...` would do nothing, and raises instead.

| Keyword | Goes to |
|---|---|
| `print_freq`, `patience`, `grad_clip_norm`, `restore_best` | `TrainerConfig` |
| `adam_epochs`, `adam_lr`, `adam_weight_decay`, `lbfgs_epochs`, `lbfgs_lr`, `lbfgs_max_iter`, `lbfgs_history_size`, `lbfgs_line_search_fn` | `TwoPhaseConfig` |
| `batch_size`, `steps_per_epoch`, `val_size`, `lbfgs_size` | `LoaderConfig` |

**Order.** Everything that consumes the random number generator happens
after the seed and in a fixed order, so a (preset, seed) pair is
reproducible: seed torch and numpy, then `build_model`, `build_loss`,
`build_loaders` (frozen pools are drawn here), `build_callbacks`, then the
two phases (streamed batches are drawn during training). This is the order
of the experiment harness's `train`, so a preset run reproduces a harness
run bit for bit. The session, if `train` creates it, is created before the
seed, since `sesh.Session` seeds the generators itself.

**Callbacks.** The preset's callbacks (a probe) come first, then the
caller's, and the same list runs in both phases, so a probe keeps one
continuous evaluation axis across AdamW and L-BFGS.

**Device.** The default accelerator is accelerate's best device, or the CPU
when `cpu=True`, for a float64 run (MPS has no float64) or a `cpu_only`
preset. A caller's own accelerator is used as given, and rejected with a
`ValueError` if the run needs the CPU and it is elsewhere.

accelerate keeps one device per process: once an `Accelerator` exists, a
second one built with the other `cpu` flag raises, or silently keeps the
first device. A notebook that trains a float32 model on MPS and then a
float64 one would hit this, so `train` resets accelerate's shared state
(`AcceleratorState._reset_state`, the call the operators' pinned test also
uses) whenever the device it needs differs from the one the process holds.
An earlier run's model keeps the device it trained on.

**Sessions.** Unless one is passed, `train` creates a `sesh.Session` named
`preset.name`, with mlflow off, under `output_root`. Its default,
`default_output_root()`, is `results/logs` under the nearest ancestor of the
working directory that holds a `pyproject.toml`. A notebook runs with its
own folder (`notebooks/<thread>/`) as the working directory and a script
with the repository root, and both resolve to the repository's
`results/logs`; a git worktree resolves to its own. Outside any project it
is `results/logs` under the working directory. The experiment scripts pass
their own session, so several runs share one session directory.

`output_root` only places the session `train` creates. A `sesh.Session`
makes its timestamped directory in its constructor, under its own
`output_root`, so a passed session cannot be moved; `train` raises
`ValueError` when given both rather than ignoring `output_root`. To put a
shared session elsewhere, build it with `Session(name, output_root=...)`.

### default_dtype

`MuSampler.sample` creates tensors with `torch.rand` and no explicit
`dtype`, so it picks up `torch.get_default_dtype()` when it is called. A
model's parameters follow the dtype in effect when it is built, but the
`mu` batches it is fed follow the dtype in effect when they are sampled,
which happens at every step of training. `train`
therefore holds the run's dtype for the whole of building and training,
and restores the previous default afterwards, also on error.
