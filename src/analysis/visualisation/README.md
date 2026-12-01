# analysis.visualisation

Sweeps of a trained model against exact diagonalisation, the figures built
from them in one house style, and animations over `mu`. It works on any
thread's results: a model is a callable returning `(E, psi)`.

## Public API

| Name | What it is | File |
|---|---|---|
| `save_figures` | Writes the six standard figures of a run returned by `trainkit.train` | `run_figures.py` |
| `FigureRun`, `FigurePreset` | Protocols: what `save_figures` reads from a run and its preset | `run_figures.py` |
| `save_run_figures` | Writes the six standard figures of a finished run | `report.py` |
| `rerender_wavefunctions` | Redraws the wavefunction grid from a saved run | `report.py` |
| `save_comparison_figures` | Writes the cross-model figures of a multi-seed comparison | `comparison_report.py` |
| `use_house_style`, `PALETTE` | The shared matplotlib style and colours | `style.py` |
| `mark_transition`, `annotate_phases`, `mark_phase_split` | Axis markers for the phase transition and the training phases | `style.py` |
| `SpectralSweep`, `LowSpectrumSweep`, `ModelErrorBand`, `MuReflectionSweep` | The spectrum sweeps' results | `evaluation/model.py` |
| `WavefunctionSweep`, `SeedDensitySweep` | The density sweeps' results | `evaluation/model.py` |
| `sweep_spectrum`, `sweep_low_spectrum`, `sweep_mu_reflection` | The spectrum sweeps | `evaluation/spectral.py` |
| `build_model_error_band`, `fsm_convergence_floor`, `model_dtype` | Seed-ensemble error bands; the folded-spectrum loss floor; a model's dtype | `evaluation/spectral.py` |
| `sweep_wavefunctions`, `sweep_wavefunction_grid`, `sweep_seed_densities` | The wavefunction sweeps | `evaluation/wavefunctions.py` |
| `near_zero_pair_density`, `predicted_pair_density` | The gauge-invariant pair density, exact and predicted | `evaluation/wavefunctions.py` |
| `sweep_svd_spectrum`, `sweep_majorana_densities`, `frame_dispersions` | The full-SVD sweeps | `evaluation/svd.py` |
| `SVDSpectrumSweep`, `MajoranaDensitySweep` | The full-SVD sweeps' results | `evaluation/svd.py` |
| `det_sign_agreement`, `near_zero_criteria` | Scalar pass criteria of a full-SVD model | `evaluation/svd_metrics.py` |
| `plot_loss_history`, `plot_probe_history` | Loss components and probe metrics against epoch | `figures/training.py` |
| `plot_energy_sweep`, `plot_eigenvector_agreement`, `plot_mu_reflection`, `plot_spectral_fan` | The spectrum figures | `figures/spectrum.py` |
| `plot_model_comparison` | Every model's energy error, with a trivial/topological bar | `figures/comparison.py` |
| `plot_wavefunction_grid`, `plot_wavefunction_waterfall`, `plot_pair_density_waterfall` | The density figures | `figures/wavefunctions.py` |
| `plot_seed_density_dispersion_maps`, `plot_seed_density_slices`, `plot_seed_edge_weight_envelope` | A seed ensemble's spread | `figures/seeds.py` |
| `plot_full_spectrum`, `plot_det_sign`, `plot_majorana_densities`, `plot_frame_reproducibility` | The full-SVD figures | `figures/spectrum_svd.py` |
| `plot_gauge_gap_scaling`, `plot_budget_plateau` | The system-size figures: the gauge gap against `N` and against the AdamW budget | `figures/scaling.py` |
| `MovieModel`, `WavefunctionMovie`, `build_wavefunction_movie`, `animate_wavefunction_residual` | The wavefunction movie: its inputs, frames and animation | `animation/movie.py` |
| `animate_seed_fan`, `animate_spectrum` | A seed ensemble's densities over `mu`; the lowest exact levels | `animation/fans.py` |
| `save_animation` | Writes an animation as a gif | `animation/common.py` |

The package root re-exports every public name of its three sub-packages.
Their design notes are in [evaluation/README.md](evaluation/README.md),
[figures/README.md](figures/README.md) and
[animation/README.md](animation/README.md).

## How it fits

```
evaluation (sweeps) ──> figures ──> report (save_run_figures) ──> run_figures (save_figures)
        │                  └──────> comparison_report (save_comparison_figures)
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

### save_figures

`save_figures(run)` is `save_run_figures` for a run returned by
`trainkit.train`. Everything the six figures need is on the run: the model
and history, the hand-over epoch (`run.split_epoch`), and on the preset the
chain, the `mu` grid, the adapter and the `kitaev.FigureSpec` (legend
label, loss components, annealing weight, structural fold, floor factor).
The analytic folded-spectrum floor on the loss figure is
`fsm_convergence_floor` averaged over the preset's training `regions` (200
midpoints per region, weighted by the region's share), with
`factor=figures.fsm_floor_factor` and `components` the residual's entry
count ($2N$ for `basis="nambu"`, $N$ for `"chiral"`). It is omitted when the
factor is `None`.

By default the figures go to `figures/<preset name>/seed_<seed>/` in the
run's session, the layout the comparison script and the interpretability
notebooks expect; `out_dir` and `model_label` override the directory and the
legend label (the size sweep labels its rungs `chiral PINN (N=40)`).

`analysis` imports no thread and a thread may not import `analysis`, so the
run and its preset are typed by two `typing.Protocol` classes defined here,
`FigureRun` and `FigurePreset`, which `trainkit.Run` and
`siren_lowest.EigenpairPreset` satisfy structurally. This is convention 4's
exception, as for `kitaev.data`'s `MuSource`: the implementer cannot inherit
from the consumer's package. Their members are read-only properties, so a
frozen preset's fields satisfy them.

### The comparison report

`save_comparison_figures` is the cross-model counterpart of
`save_run_figures`. Given the `(E, psi)` model of each seed for each model,
keyed by seed (rebuilt from a comparison run's checkpoints by the caller,
which knows the presets), it writes into one directory:

- `energy_error.png`: the headline energy-error panel
  (`plot_model_comparison`), one band per model over its seeds;
- `spectral_fan.png`: the lowest exact levels with one model's branch on
  top (`fan_model`, the chiral model in the comparison script);
- `waterfall_<model>.png` and `pair_density_<model>.png`: the raw
  particle/hole density over `mu` and site, and the gauge-invariant pair
  density, for one seed per model. The seed drawn is the one whose mean
  energy error is nearest the seed-wise median, so it is not an unlucky
  outlier; its seed is in the legend. The raw split is
  gauge-dependent inside the topological phase and the pair density is not,
  which makes the second the fair cross-model view (see
  `figures/README.md`, Design notes: plot_pair_density_waterfall);
- for every model with at least two seeds, `seed_density_maps_<label>.png`
  and `seed_density_slices_<label>.png`, plus one shared
  `seed_edge_weight_envelope.png`: the static counterparts of the fan
  animation. They show the raw per-sector density scattering across seeds
  inside `|mu| < 2t` (the unresolved Majorana representative, a gauge
  degree of freedom) while the gauge-invariant pair density `rho_n/2`
  collapses onto the exact curve. `<label>` is the legend label lower-cased,
  with spaces and slashes replaced by underscores.

The density figures use 160 points spanning the energy grid. No training
is involved, so the comparison script's `--figures-only` path calls the
same function against a run already on disk.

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
