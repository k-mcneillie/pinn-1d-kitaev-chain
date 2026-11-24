# analysis.visualisation

Sweeps of a trained model against exact diagonalisation, the figures built
from them in one house style, and animations over `mu`. It works on any
thread's results: a model is a callable returning `(E, psi)`.

## Public API

| Name | What it is | File |
|---|---|---|
| `save_run_figures` | Writes the six standard figures of a finished run | `report.py` |
| `rerender_wavefunctions` | Redraws the wavefunction grid from a saved run | `report.py` |
| `use_house_style`, `PALETTE` | The shared matplotlib style and colours | `style.py` |
| `mark_transition`, `annotate_phases`, `mark_phase_split` | Axis markers for the phase transition and the training phases | `style.py` |
| `sweep_spectrum`, `sweep_wavefunction_grid`, ... | The sweeps and their result dataclasses | `evaluation/` |
| `plot_loss_history`, `plot_energy_sweep`, ... | The standard figures | `figures/` |
| `build_wavefunction_movie`, `animate_seed_fan`, ... | The animations | `animation/` |

The sub-packages' own tables and design notes are in
[evaluation/README.md](evaluation/README.md),
[figures/README.md](figures/README.md) and
[animation/README.md](animation/README.md). The package root re-exports
all of their public names.

## How it fits

```
evaluation (sweeps) ──> figures ──> report (save_run_figures)
        └──────────────> animation
style ──> figures, animation
```

- Imports: `torch`, `numpy`, `matplotlib`, `kitaev` (`Problem`, the
  pointwise residuals, `kitaev.analytical`) and `trainkit.TrainingHistory`.
- Imported by: `analysis.xai` (`model_dtype` and the style), the experiment
  scripts, the notebooks and `tests/analysis/visualisation`.

## Run

```bash
pytest tests/analysis/visualisation
```

## Design notes

### The run report

`save_run_figures` is what a training script calls once a model is
trained: give it the `(E, psi)` adapter, the run history and the exact
Hamiltonian, and it builds the sweeps and writes all six standard figures
(see `analysis.visualisation.figures`) into a directory, returning the
path of each.

### rerender_wavefunctions

`save_run_figures` needs the training `history` for the loss and
probe panels, which is not checkpointed. This renders just the density
figure (the one that consumes
`analysis.visualisation.evaluation.sweep_wavefunction_grid`) so
the `--figures-only` paths of the experiment scripts can refresh it
against runs already on disk when that sweep changes (e.g. the
gauge-invariant topological-phase reference).

### The house style

The four model notebooks (semi-supervised, Nambu FSM baseline,
structural Nambu, chiral) each open with an identical block of
`matplotlib` `rcParams` and a small set of axis-decoration helpers
(phase shading, transition markers, the AdamW -> L-BFGS split line). That
block lives here now so a script or a notebook gets the same look from one
import, and `analysis.visualisation.figures` builds every standard
figure on top of it.

Nothing here knows about a `Session` or a model; the functions
take a bare `Axes` and draw onto it.
