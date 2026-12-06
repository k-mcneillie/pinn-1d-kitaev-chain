# analysis

Evaluation sweeps, figures, animations and interpretability on top of the
physics core and `trainkit`. Nothing in `src/` imports it.

## Public API

`analysis` itself exports one name, the entry point after `trainkit.train`:

| Name | What it is | File |
|---|---|---|
| `save_figures` | Writes the standard figures of a run returned by `trainkit.train` | `visualisation/run_figures.py` |

Its two sub-packages export their own names:

| Package | What it is |
|---|---|
| `analysis.visualisation` | Sweeps of a trained model against exact diagonalisation, the house style, the standard run figures (`save_figures`, `save_run_figures`), seed-density figures and the wavefunction animations |
| `analysis.xai` | The interpretability pipeline on a completed comparison run: what each model internalises, conditioning, seed dispersion and the residual field (`save_xai_report`) |

## How it fits

```
kitaev (Problem, residuals, analytical) ──┐
trainkit (TrainingHistory) ───────────────┴──> analysis.visualisation ──> analysis.xai
                                                 └──> experiments, notebooks
```

- Imports: `torch`, `numpy`, `matplotlib`, `kitaev` and
  `trainkit.TrainingHistory`. It imports no thread: `save_figures` reads a
  run through the protocols `FigureRun` and `FigurePreset`.
- Imported by: the experiment scripts and the notebooks. The `.importlinter`
  contract `nothing-imports-analysis` keeps it out of every other package.

## Run

```bash
pytest tests/analysis
```

## Design notes

### One package on top

`visualisation` and `xai` hold about 4,100 lines, a third of the source.
They take a trained model as a callable or an `EigenpairModel`, a run's
history as a `TrainingHistory`, and checkpoints through a model factory
passed to `load_seed_checkpoints`, so no figure or sweep needs a thread's
code. With the pointwise residuals in `kitaev` and `TrainingHistory` in
`trainkit`, both sub-packages depend on those two packages alone, and any
thread's results can be plotted with them.
