# analysis.visualisation.figures

The project's standard figures. Each takes plain data, a `TrainingHistory`
or a sweep dataclass, and returns a matplotlib `Figure`.

## Public API

| Name | What it is | File |
|---|---|---|
| `plot_loss_history`, `plot_probe_history` | Loss components and probe metrics against epoch | `training.py` |
| `plot_energy_sweep`, `plot_eigenvector_agreement` | Model against exact `E(mu)`; subspace fidelity and edge weight | `spectrum.py` |
| `plot_mu_reflection`, `plot_spectral_fan` | The energy at `+mu` against `-mu`; the lowest exact levels | `spectrum.py` |
| `plot_model_comparison` | Every model's energy error, with a trivial/topological bar | `comparison.py` |
| `plot_wavefunction_grid` | Particle/hole densities at probe `mu` | `wavefunctions.py` |
| `plot_wavefunction_waterfall`, `plot_pair_density_waterfall` | Densities over `mu` and site | `wavefunctions.py` |
| `plot_seed_density_dispersion_maps`, `plot_seed_density_slices`, `plot_seed_edge_weight_envelope` | A seed ensemble's spread | `seeds.py` |
| `plot_full_spectrum`, `plot_det_sign` | A full-SVD model's `2N` levels over exact; `sign det h` and `sigma_min` | `spectrum_svd.py` |
| `plot_majorana_densities`, `plot_frame_reproducibility` | The two end-mode densities; the inter-seed density and frame dispersions | `spectrum_svd.py` |
| `plot_gauge_gap_scaling` | A seed ensemble's gauge gap against chain length `N`, with a fit and a predicted decay | `scaling.py` |
| `plot_budget_plateau` | A seed ensemble's gauge gap against the AdamW budget at one `N` | `scaling.py` |

`common.py` holds the private helpers the modules share: the placement of
a legend below the panels, the density heatmap and the rolling median.
Every figure sizes itself with `style.figure_size` and ends with
`style.finish_figure`, which lays it out and saves it in the active style
(see ../README.md, Design notes: Journal styles).

## How it fits

- Imports: `matplotlib`, `numpy`, `trainkit.TrainingHistory` and, from this
  package, the sweep dataclasses and `analysis.visualisation.style`.
- Imported by: `analysis.visualisation.report`, the experiment scripts and
  the notebooks.

## Run

```bash
pytest tests/analysis/visualisation/test_figures.py tests/analysis/visualisation/test_seed_density.py
pytest tests/analysis/visualisation/test_spectrum_svd.py
pytest tests/analysis/visualisation/test_scaling.py
python -m analysis.visualisation.figures.scaling
```

## Design notes

### The standard figures

These are the six figures every experiment notebook produces, lifted out
of the notebooks so a script (e.g.
`experiments/siren_lowest/four_model_comparison.py`) can render the same
set with one call:

1. `plot_loss_history`: total train/val loss and its components.
2. `plot_probe_history`: physical errors vs epoch from the
   `BdGEvaluationProbe`.
3. `plot_energy_sweep`: exact vs model `E(mu)` with an error inset.
4. `plot_eigenvector_agreement`: near-zero subspace fidelity and combined
   edge weight vs `mu`.
5. `plot_wavefunction_grid`: particle/hole density profiles at chosen `mu`
   values, model vs exact, with the `rho / 2` manifold density where it is
   defined.
6. `plot_mu_reflection`: `|E(+mu)|` vs `|E(-mu)|`.

Each takes plain data (a `TrainingHistory` or
one of the sweep dataclasses from `analysis.visualisation.evaluation`)
and returns a `Figure`; passing `save_path`
also writes it. `analysis.visualisation.save_run_figures` wires all six
together for a finished run.

### plot_wavefunction_waterfall

Two rows, particle sector then hole sector; three columns, model then
exact then `|model - exact|`. A good Majorana end mode has the two
rows matching site by site. The continuous form of the discrete probe
columns, and the natural per-`N` panel for the neural-operator work.

In the topological band (`|mu| < 2t`) both the model and the exact
panels show the gauge-invariant pair density `rho/2` rather than a
single arbitrary eigenvector of the near-degenerate `+-lambda_1`
pair (see `sweep_wavefunctions`).

### plot_pair_density_waterfall

Inside the topological phase the $\pm\sigma_1$ pair is
near-degenerate, so the individual particle/hole density of one
representative is gauge-dependent and not comparable between models.
The site-resolved density of the *pair* $\{\psi, \Xi\psi\}$ (the diagonal of the projector onto their 2D span) is
gauge-invariant: exactly so for the chiral model, where
$\Xi\psi$ is structural, and to within the model's own branch
error for the Nambu-basis models. This panel is therefore a fair
cross-model view where the raw particle/hole waterfall is not.

### plot_seed_density_dispersion_maps

Two stacked `site` $\times$ $\mu$ heatmaps on a shared
colour scale: the standard deviation across seeds of the **raw**
particle-plus-hole density, then of the **gauge-invariant** pair
density $\rho_n/2$. Where the training objective leaves the
near-degenerate Majorana pair unresolved the raw panel carries a
bright band inside $|\mu| < 2t$ while the gauge-invariant panel
stays dark: the seeds disagree only on the representative, not on
the physical subspace. The static counterpart of one model's cross-
seed fan animation.

### plot_seed_density_slices

Columns are the chemical-potential slices (nearest grid points to
`mu_values_in_t` times `t`); rows are the raw particle sector, the
raw hole sector, and the gauge-invariant pair density
$\rho_n/2$. Each panel draws one line per seed over the grey
exact $\rho_n/2$ reference. A frozen snapshot of the fan
animation: inside $|\mu| < 2t$ the raw rows spread between
seeds, the gauge-invariant row collapses onto the reference.

### plot_seed_edge_weight_envelope

One panel per model, shading the full inter-seed range (min to max
over seeds) of the weight on the `n_edge_sites` sites of the **left**
end against $\mu$, once for the **raw** per-sector density and
once for the **gauge-invariant** pair density $\rho_n/2$, with
the exact $\rho_n/2$ value on top. The *combined* two-end edge
weight is nearly gauge-invariant by itself (a rotation within the
Majorana pair just moves weight between the ends) so the single-end
weight is the scalar that fans: for a model that does not resolve the
representative the raw band spans much of $[0, 1]$ inside
$|\mu| < 2t$, while the $\rho_n/2$ band stays pinned near
$1/2$.

### Smoothing the plotted median

A per-`mu` error sweep wiggles by up to an order of magnitude
between neighbouring grid points; smoothing the *plotted* median over
a few points lets the trivial-vs-topological trend read without
touching the underlying data or the band.

### The full-SVD figures

`spectrum_svd.py` draws what only a full-SVD model produces, from the
sweeps of `evaluation/svd.py` (see its README, Design notes: The full-SVD
figures). The script `experiments/siren_spectrum/chiral_svd_spectrum.py`
and the notebook `notebooks/siren_spectrum/chiral-svd-experiment.ipynb`
share them. They save at 200 dpi by default, the script's resolution.

### plot_gauge_gap_scaling

The system-size figure of `experiments/siren_lowest/chiral_n_sweep.py`.
Per model it plots the seed median of the gauge gap (the raw minus the pair
density MAE) against `N` on a log axis, with an IQR band and worst-seed
markers, beside the parameter-free prediction
`propto exp(-2N/xi)`, `2/xi = 2 ln((t+Delta)/(t-Delta))`, which has no free
parameter beyond the run's own `Delta`. The prediction is anchored at the
smallest-`N` median of `anchor_model`; the caller computes
`predicted_slope`, so the physics stays with the thread.

Each model also gets a dashed log-linear fit through its medians. Rungs at
or below the run's numerical noise floor (float32 or float64) are left out
of that fit: the signal vanishing there, exactly where predicted, is itself
part of the result, and fitting it would only add a spurious flat tail.

The gauge gap is a difference of two MAEs, so a seed can score it at or
below zero, and a log axis cannot place such a value. A non-positive median
or worst seed is left out of its series, so the line breaks there rather
than diving off the axis. A band whose upper quartile is not positive is
left out at that `N`. A band whose lower quartile alone is not positive is
kept: its lower edge runs off the bottom of the axis, which is how the log
scale shows a spread reaching zero. A legend entry, "k non-positive points
omitted", counts every median, worst-seed marker and band point left out;
it is absent when every value is positive, and the figure is then
byte-identical to the one drawn before phase 9. If the anchoring median is
not positive the prediction cannot be anchored and is not drawn.
`plot_budget_plateau` treats its medians and band the same way. Until
phase 9 these values were passed to the log axis unmasked.

### plot_budget_plateau

The plateau control for the scaling figure: the seed-median gauge gap
against the AdamW budget at the ladder's largest `N`. A flat line over the
last two budgets shows the trend in `plot_gauge_gap_scaling` reflects the
physics rather than undertraining of the largest chains.
