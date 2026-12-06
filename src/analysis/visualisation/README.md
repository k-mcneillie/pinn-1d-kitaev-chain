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
| `FigureStyle`, `HOUSE`, `PHYS_REV_B`, `IEEE` | The figure styles: the house style and the two journal styles | `style/model.py`, `style/profiles.py` |
| `use_style`, `use_house_style`, `figure_size`, `add_journal_flag` | Activate a style; size a figure by it; the scripts' `--journal` flag | `style/active.py`, `style/profiles.py` |
| `style_context`, `style_dir` | Activate a style for a block, then reactivate the previous one; the active style's figure directory | `style/active.py` |
| `PALETTE` | The shared colours | `style/palette.py` |
| `mark_transition`, `annotate_phases`, `mark_phase_split` | Axis markers for the phase transition and the training phases | `style/decorations.py` |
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

The package root re-exports every public name of its evaluation, figures
and animation sub-packages, and the main names of `style`.
Their design notes are in [evaluation/README.md](evaluation/README.md),
[figures/README.md](figures/README.md),
[animation/README.md](animation/README.md) and
[style/README.md](style/README.md).

## How it fits

```
evaluation (sweeps) ──> figures ──> report (save_run_figures) ──> run_figures (save_figures)
        │                  └──────> comparison_report (save_comparison_figures)
        └──────────────> animation
style ──> figures, animation, analysis.xai.figures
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
notebooks expect (under a journal style, `figures/<journal>/<preset
name>/seed_<seed>/`; see Design notes: Journal styles); `out_dir` and `model_label` override the directory and the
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
- for every model with at least two seeds, `seed_density_maps_<model>.png`
  and `seed_density_slices_<model>.png`, plus one shared
  `seed_edge_weight_envelope.png`: the static counterparts of the fan
  animation. They show the raw per-sector density scattering across seeds
  inside `|mu| < 2t` (the unresolved Majorana representative, a gauge
  degree of freedom) while the gauge-invariant pair density `rho_n/2`
  collapses onto the exact curve.

`<model>` is the model's key in `adapters`, as for the waterfalls. Keys are
unique, so no two models share a file; until phase 9 the seed-density
stems came from the legend label, and two labels that lower-cased to the
same stem overwrote each other's figures.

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

### Journal styles

Every static figure can be drawn in the house style (the default) or sized
and lettered for Physical Review B or an IEEE journal or transactions.
`style/` holds the three `FigureStyle` profiles, `HOUSE`, `PHYS_REV_B` and
`IEEE`. `use_style(style)` activates one globally, as `use_house_style()`
always has. The three experiment scripts take
`--journal {house,prb,ieee}` (`add_journal_flag`), and the flag reaches
their `--figures-only` re-render paths too. Animations always use the
house style.

`style_context(style)` activates a style for a `with` block (or, as a
decorator, for each call of a function) and then reactivates the style that
was active before. `style_dir(root)` is where the active style's figures go
under a figure directory `root`: `root` itself under `HOUSE`, `root/<name>`
under any other style.

The specifications, as published by each journal (read December 2026):

| | Physical Review B (APS) | IEEE journals and transactions |
|---|---|---|
| Single column | 8.6 cm, 3 3/8 in (`3.375`) [1, 2] | 3.5 in, 88.9 mm, 21 pc [4] |
| Double column | 1.5 or 2 columns "if the detail shown requires it" [1, 2]; 7.0 in (17.8 cm), within REVTeX's 42.5 pc text width [3] | 7.16 in, 182 mm, 43 pc [4] |
| Lettering | Smallest capitals and numerals at least 2 mm high on the page [1, 2] | Type "approximately 9-10 point" at full size, consistent across figures [5] |
| Fonts | Not specified; uncommon fonts must be embedded [6] | Helvetica, Times New Roman, Arial, Cambria or Symbol; embedded or outlined [5] |
| Lines | At least 0.18 mm (0.5 pt) [1, 2] | Not specified |
| Resolution | 600 dpi or higher [1, 2] | Line art above 600 dpi; colour and greyscale above 300 dpi [4] |
| Formats | PostScript or EPS preferred; JPEG or PNG for photographs [2, 6] | PS, EPS, PDF, PNG or TIFF [5] |
| Text | "Text should be placed in the caption, not on the figure"; label panels (a), (b) [1, 2] | Not specified |

1. Physical Review B, Information for Contributors, <https://journals.aps.org/prb/info/infoB.html>.
2. APS Style Basics, Figures, <https://journals.aps.org/authors/style-basics>, and the APS Journals Style Guide for Authors linked from <https://journals.aps.org/prb/authors> (both give the column as 8.5 cm, 3 3/8 in).
3. REVTeX 4.2 `aps10pt4-2.rtx`: `\textwidth 42.5pc`, `\columnsep 1.5pc`.
4. IEEE Author Center, Resolution and Size, <https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/>.
5. IEEE Author Center, File Formatting, <https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/>.
6. Physical Review B, Submission FAQ, <https://journals.aps.org/prb/authors/submission-faq>.

What the profiles choose from these:

- **Width.** `figure_size(default, columns)` returns `default` unchanged
  under `HOUSE`, so default outputs are byte-identical to before. Under a
  journal it returns the one- or two-column width and that width times
  the house aspect ratio, kept between `MIN_HEIGHT` (2.2 in, so a wide
  multi-panel strip keeps legible panels) and `MAX_HEIGHT` (8.5 in, inside
  both journals' page height). Wide multi-panel figures span two columns,
  single plots one. A figure with one panel per input (a `mu` or a model)
  spans one column per panel, up to two. `plot_energy_sweep` spans two
  because its error inset needs the room. The spectral fan's legend moves
  above the axis, where a column-width plot still has room for it.
- **Animations.** Every animation builder is drawn inside
  `style_context(HOUSE)`, so it is drawn in the house style and the style
  active before the call is reactivated when it returns: a journal run
  that also renders animations keeps the journal style for its later
  static figures. Until phase 9 the builders called `use_house_style()`
  and left the house style active.
- **Lettering.** All text is 9 pt Times New Roman (with Times-like serif
  fallbacks) and STIX mathtext. 9 pt satisfies IEEE's 9-10 pt, and its
  capital height (0.66 em, 2.1 mm) satisfies APS's 2 mm. Fixed sizes in
  figure code go through `font_size(points)`, which returns `points` under
  `HOUSE` and 9 under a journal, so one figure never mixes sizes.
  Mathtext sub- and superscripts (log-axis exponents, `psi^p_n`) are drawn
  at matplotlib's fixed 70 % script ratio, 6.3 pt. That is the same
  convention as TeX body text, and no `rcParams` key changes it.
- **Lines.** Each line's width is multiplied by 0.6, so the house widths
  drawn for 9-16 in figures scale to column size, with a floor of 0.5 pt
  (the APS minimum).
- **Fonts and formats.** `pdf.fonttype` and `ps.fonttype` are 42, so fonts
  are embedded as TrueType and never as Type 3. `text.usetex` is not used,
  so there is no LaTeX dependency.
- **Saving.** `finish_figure` saves the PNG at the given path at 600 dpi
  (line-art resolution for both journals), uncropped so the width is
  exact. A vector PDF with the same stem is written beside it, and that
  PDF is the file to submit. APS lists EPS first, but it also accepts PDF
  and matplotlib's EPS backend cannot draw transparency. `finish_figure`
  returns every path it wrote. The house style still crops tight and
  writes only the PNG.
- **Output directory.** A journal render keeps the house file names but
  goes into its own subdirectory, `figures/<journal>/` (`figures/prb/` or
  `figures/ieee/`), mirroring the house layout below it, for example
  `figures/prb/comparison/energy_error.png` and
  `figures/prb/<model>/seed_<seed>/wavefunctions.png`. Every path the
  scripts build passes through `style_dir`, which leaves house paths as
  they were, so `--figures-only <session> --journal prb` never overwrites a
  house PNG. Until phase 9 a journal render wrote over the house files.
- **Titles.** APS asks for text in the caption, so a journal figure
  carries no suptitle, and a single-panel figure carries no title. The
  removed text is kept in the saved files' `Title` metadata, ready for the
  caption, since some titles carry information (whether the evenness in
  `mu` of `plot_mu_reflection` is structural, the `Delta` of the scaling
  figure). In a multi-panel figure every panel is lettered (a), (b), ... in
  reading order, ahead of its own title where it has one, because those
  titles name what each panel shows (`exact`, `mu = 0.30 t`). IEEE's
  guidance is silent here; it gets the same treatment so that the two
  styles differ only in width.
- **Legends.** A journal legend gets a white, 85 % opaque box, because at
  column width it often lies on the data. A figure legend below the panels
  becomes a constrained-layout `outside lower center` legend
  (`figures/common.py`, `_legend_below`), so it stays inside the fixed-size
  canvas.
