# experiments/siren_lowest

The two studies of the lowest-mode SIREN models: the matched four-model
comparison and the system-size ladder of the chiral and structural Nambu models.

## Public API

The two scripts are the entry points; the `_`-prefixed modules are their
shared parts and are imported by nothing else (the tests aside).

| Name | What it is | File |
|---|---|---|
| `four_model_comparison.py` | The multi-seed comparison of the four models, its budget sweep and its re-render | `four_model_comparison.py` |
| `chiral_n_sweep.py` | The system-size ladder, its budget-plateau control and its re-renders | `chiral_n_sweep.py` |
| `PRESETS`, `PROBLEM`, `MU_GRID`, `N`, `T`, `DELTA`, `TRANSITION` | The four presets and the ablation controls at the study's defaults, and the study's chain | `_harness.py` |
| `add_float64_flag`, `run_dtype` | The shared `--float64` switch and the dtype it selects | `_harness.py` |
| `study_presets`, `base_schedule` | The presets and the shared schedule, at the run-of-record or the smoke budget | `_harness.py` |
| `open_session`, `train_and_save`, `save_checkpoint`, `load_adapter`, `write_csv` | Train a preset and write or reload its artefacts | `_harness.py` |
| `comparison_columns`, `ladder_columns` | The metric columns of one comparison or ladder run | `_scoring.py` |
| `topo_density_maes` | The topological-phase density errors, gauge-invariant and raw | `_scoring.py` |
| `provenance`, `tail_decades`, `state_dict_sha256`, `CONVERGENCE_DECADE_TOL` | The provenance and convergence read-out of a run | `_scoring.py` |
| `energy_band_columns`, `band_masks`, `baseline_key`, `ENERGY_BANDS`, `DEEP_EDGE` | The energy MAE per topological band and its E = 0 baseline | `_energy_bands.py` |
| `seed_table`, `seed_agg`, `group_by` | The seed-ensemble table both scripts print | `_summaries.py` |
| `energy_band_table`, `baseline_line`, `BASELINE_LABEL` | The energy MAE per band with its E = 0 baseline row | `_summaries.py` |
| `summarise_comparison`, `summarise_comparison_budgets` | The comparison's printed summaries | `_summaries.py` |
| `summarise_ladder`, `summarise_ladder_budgets` | The ladder's printed summaries | `_summaries.py` |
| `rerender_density_figures`, `comparison_checkpoints`, `ladder_checkpoints` | Redraw each run's `wavefunctions.png` from its checkpoint | `_rerender.py` |
| `render_comparison_figures` | Draw the cross-model figures from a comparison's checkpoints | `_rerender.py` |
| `render_scaling_figure`, `render_budget_plateau_figure`, `fit_decay_constant`, `NOISE_FLOOR` | The ladder's decay fit and figures, from its CSVs | `_scaling.py` |
| `log_dataset_cards`, `log_model_card` | The comparison's `sesh` cards | `_cards.py` |
| `sampling_metadata`, `frozen_pool_metadata`, `eval_grid_metadata`, `model_metadata`, `optimiser_metadata` | The computed blocks of those cards | `_card_payloads.py` |
| `CARDS`, `ModelCard` | The hand-written prose of each model card | `_recipe_cards.py` |
| `CONTROL_CARDS` | The hand-written prose of each ablation control's card | `_control_cards.py` |

The analysis notebooks import `MODEL_ORDER`, `MU_GRID`, `PROBLEM`, `N`, `T`
and `DELTA` from `four_model_comparison`, and `DELTA`, `MU_GRID`,
`TRANSITION`, `T` and `load_adapter` from `chiral_n_sweep`.

## How it fits

- Imports: the `siren_lowest` presets, `trainkit.train`, `kitaev`,
  `analysis` (`save_figures`, the sweeps, `save_comparison_figures`,
  `plot_gauge_gap_scaling`, `plot_budget_plateau`) and `sesh`.
- Imported by: `tests/experiments/siren_lowest` and the notebooks under
  `notebooks/analysis/`, which put this directory on `sys.path`.

## Run

```bash
python experiments/siren_lowest/four_model_comparison.py --smoke
python experiments/siren_lowest/four_model_comparison.py --seeds 0 1 2 3 4
python experiments/siren_lowest/four_model_comparison.py --budget-sweep \
    --models chiral structural_nambu --seeds 0 1
python experiments/siren_lowest/four_model_comparison.py --float64 --models structural_nambu
python experiments/siren_lowest/four_model_comparison.py --budget-sweep 12000 \
    --models chiral_symmetrised structural_nambu
python experiments/siren_lowest/four_model_comparison.py --figures-only results/logs/<session>
python experiments/siren_lowest/four_model_comparison.py --figures-only \
    results/logs/<session> --journal prb

python experiments/siren_lowest/chiral_n_sweep.py --float64
python experiments/siren_lowest/chiral_n_sweep.py --n-values 10 20 40 --seeds 0 1 2
python experiments/siren_lowest/chiral_n_sweep.py --figures-only results/logs/<session>
python experiments/siren_lowest/chiral_n_sweep.py --scaling-figure \
    results/logs/<session>/chiral_n_sweep.csv
python experiments/siren_lowest/chiral_n_sweep.py --budget-sweep --float64

pytest tests/experiments/siren_lowest
```

Both scripts, and `experiments/siren_spectrum/chiral_svd_spectrum.py`, take
`--journal {house,prb,ieee}`, which also applies to their `--figures-only`
re-render paths. The default house style leaves the figures unchanged.
`prb` and `ieee` size every figure to the journal's column width, set its
text in 9 pt Times and write a vector PDF beside each PNG. Their figures
go under `figures/<journal>/` (for example `figures/prb/comparison/`), in
the house layout, so a journal render never overwrites a house PNG. See
`src/analysis/visualisation/README.md`, Design notes: Journal styles.

## Design notes

### The four-model comparison

Every model shares the evaluation harness: an identical `SamplingRegion`
mixture (mirrored for the two-sided models), an identical `mu` grid, an
identical two-phase *structure* (AdamW warm-up then L-BFGS fine-tune), and
the shared `BdGEvaluationProbe` metric set plus a mu-reflection residual.

The AdamW epoch budget is set *per model* (each preset's `two_phase`), each
to its own convergence plateau from the `--budget-sweep` pilot. A single
shared budget would guard against "model X only won because it trained
longer"; that objection does not apply here, because every model reaches its
floor on the gauge-invariant metrics (energy, subspace) well inside any of
these budgets, and the Nambu-basis models' per-site density error in the
topological phase is under-determined by the objective and so does not
improve with more epochs (Proposition 2 of the findings record, a local note, not published).
Training each model to its own plateau is therefore the honest choice; the
L-BFGS tail is fixed across models. `base_schedule` is the shared schedule at the
study's default AdamW budget: the base the budget sweep's budgets replace
and the budget logged as `adam_epochs`.

All configuration is recorded exhaustively: per-region sample counts (per
batch, per epoch, over the AdamW phase), the frozen validation and L-BFGS
pools, the evaluation grid, the full optimiser spec, and per-model
architecture (layer list, parameter counts, buffers) go out as `sesh` model
and dataset cards; per-run outcomes go via `log_metrics`; the six standard
figures per (model, seed) are rendered by `analysis.save_figures`; a tidy CSV
and a per-model median, IQR, worst-seed and pass-rate summary are also
written. The CSV lives in the session directory, so a run never overwrites an
earlier one and the interpretability notebook can load it from the same
place as the checkpoints.

Every model runs its full fixed budget and the final-epoch state is the one
scored, checkpointed and figured (`restore_best=False`). Best-validation
selection is avoided because the label-free loss plateaus at its
energy-squared floor while the eigenvector is still sharpening, and
`semi_supervised`'s physics-weight anneal makes its early epochs an
artificial validation-loss minimum. The ladder's `TRAINER_CONFIG` holds the
same protocol.

The comparison exists to settle the trivial-phase accuracy finding
(structural Nambu ~= 4.6e-3 against chiral ~= 6.5e-6): the two earlier runs
differed in both the sampling regions and the L-BFGS budget (notebook 4 ran
100 L-BFGS epochs, notebook 3 ran 300). Here both are held fixed so the
comparison is clean.

`MODEL_ORDER` is the narrative order of the study: remove crutches (labels:
`semi_supervised` then `nambu_baseline`), localise the failure
(`structural_nambu`, the diagnostic control that rules out loss design), then
fix it by representation (`chiral`). It is the default `--models` list and
the summary order.

After the seed loop the cross-model figures are rendered from the
checkpoints into `<session>/figures/comparison/` by
`analysis.visualisation.save_comparison_figures` (see its README, Design
notes: The comparison report). `--figures-only <session dir>` re-renders
those against an existing run without retraining, and also refreshes every
per-seed `figures/<model>/**/seed_*/wavefunctions.png` from its checkpoint.

### The budget sweep

`four_model_comparison.py --budget-sweep` replaces the comparison with an
AdamW epoch-count ablation, to show the trivial-phase gap is stable across
training budgets. Only the AdamW count varies: the L-BFGS tail stays fixed,
so the sweep asks whether more first-stage optimisation helps with everything
else held. The cosine schedule's `T_max` tracks the budget (see
`run_two_phase`), so every point is a complete schedule rather than a
truncated one. Each (model, budget, seed) run writes the same per-run figures
and checkpoint as the main comparison, keyed by budget under
`figures/<model>/adam_<budget>/seed_<seed>/` and the matching `checkpoints/`
path, so the loss curve and probe history at every budget can be inspected
directly; the plain `<model>/seed_<seed>` layout of the comparison is the one
the interpretability notebook expects. The sweep multiplies the run count by
the number of budgets, so pair it with a reduced `--models` and `--seeds`.

A single budget, `--budget-sweep 12000`, is the matched-budget comparison:
the flat `adam_epochs` override replaces every chosen preset's own AdamW
budget, so `chiral` and `structural_nambu` then share their whole schedule.

### The ablation controls

`PRESETS` also holds the ablation controls, which `--models` accepts but
`MODEL_ORDER`, and so the default run, leaves out. `chiral_symmetrised`
(`siren_lowest.ChiralSymmetrised`) is the chiral model with the structural
model's symmetrised `mu`-fold and budget, so against `structural_nambu` the
basis is the only difference (see `src/siren_lowest/presets/README.md`, The
fold-matched chiral control). Its card prose is in `_control_cards.py`.

### Double precision

`--float64` (shared with the ladder through `add_float64_flag` and
`run_dtype`) passes `dtype=torch.float64` to `trainkit.train`, which builds
the model, the pools and every batch under that default dtype and trains on
the CPU. The losses build their operators lazily in the dtype of the batch,
and the model card is built in the run's dtype, so its `float_dtype` and
`device` match the run. The session parameters record `float64`; the CSV
columns are unchanged. It is the precision control for the topological
phase, where the selecting term of `loss_var` ($E_0^2 \approx 10^{-10}$ to
$10^{-16}$) falls below float32 resolution of the loss.

### The CSV columns

Comparison rows carry the final probe metrics, then:

- `pair_density_mae_topo` and `raw_density_mae_topo`: the topological-phase
  density error, gauge-invariant (`rho_n`) and raw (the 2N sectors of one
  representative), from `topo_density_maes`. The gap `raw - pair` is the
  gauge-confined part; it is expected to persist for the Nambu models across
  budgets and vanish for the chiral model.
- `reflection_residual`: `max_mu ||E(mu)| - |E(-mu)||` over `[0, 4t]`, zero
  if and only if mu-parity is exact.
- the provenance of the state the row describes (`completed`,
  `final_epoch`, `best_val_epoch`, `best_val_loss`, `state_dict_sha256`) and
  the convergence read-out below;
- last, the energy-band columns of `energy_band_columns` (see The energy
  baseline): `e_mae_topo_deep` and `e_mae_topo_shoulder`, then
  `e_zero_mae_{full,topological,topo_deep,topo_shoulder}`.

`state_dict_sha256` hashes each parameter and buffer's raw bytes in
sorted-key order, so the digest identifies exactly the weights that were
scored and checkpointed and can be matched against the `seed_*.pt` file
later.

Ladder rows carry, per (N, model, seed):

- `e_mae_topological`: the energy MAE over `|mu| < 2t` against `eigh`;
- `subspace_infidelity_{mean,max}`: `1 - ||P_M psi_pred||` over the
  near-zero pair;
- `pair_density_mae_topo`: the error of the gauge-invariant projector
  diagonal `(P_M)_{nn}` (basis-free);
- `raw_density_mae_topo`: the error of a single representative's per-site
  density against one `eigh` eigenvector;
- `gauge_gap = raw - pair`: the part of the density error confined to the
  internal gauge of the degenerate subspace;
- the same six energy-band columns as a comparison row, at that row's N.

The ladder's energy and infidelity columns come from
`analysis.visualisation.sweep_spectrum` on `MU_GRID`, the sweep the
`evaluate` function of earlier versions re-implemented. The output is the
same bit for bit for any `psi` whose norm is above `1e-12`, where
`sweep_spectrum` clips the norm before normalising (the old code divided by
it and returned `nan`). The `mu` grid is built in the adapter's own dtype, matching the
probe and the visualisation sweeps, so a `--float64` model is evaluated at
full double precision rather than silently downcast.

### The energy baseline

In the topological phase the exact lowest energy `E_0` is the Majorana
splitting, which falls exponentially with `N` away from the transition. A
model that predicts `E = 0` everywhere therefore scores a small energy MAE
there without having learnt anything. The `e_zero_mae_<band>` columns record
the MAE of that prediction, the mean `|E_exact|` over the band, so each
`e_mae_<band>` can be read against it. They depend only on the chain and the
grid, and are read off the exact energies of the model's own
`sweep_spectrum`, so they share its grid and its `eigh` reference. In a
comparison row that sweep runs on the preset's `mu_grid`, the probe's grid,
and scores the final weights, as the density columns do; `e_mae_full` and
`e_mae_topological` are the last probe snapshot. The two describe one state
whenever the final epoch is a probe epoch, which holds for every study and
smoke budget (`restore_best=False`), so the deep and shoulder MAEs pool back,
weighted by point count, to `e_mae_topological`.

The topological phase is split at `|mu| = DEEP_EDGE |t|` (`DEEP_EDGE = 1.8`):

| Band | `mu` range | Points of `MU_GRID` | `e_zero_mae` (N = 20, t = 1, Δ = 0.5) |
|---|---|---|---|
| `full` | `[-4t, 4t]` | 240 | 5.26e-1 |
| `topological` | `\|mu\| < 2t` | 120 | 3.45e-3 |
| `topo_deep` | `\|mu\| < 1.8t` | 108 | 6.08e-5 |
| `topo_shoulder` | `1.8t ≤ \|mu\| < 2t` | 12 | 3.40e-2 |

The shoulder carries almost all of the topological baseline: there `E_0` is
no longer small, so a topological-phase MAE near the deep baseline is mostly
a statement about the shoulder. The deep band is where a model has to resolve
an exponentially small splitting, and its MAE is informative only when it is
well below `e_zero_mae_topo_deep`. The comparison summary prints the energy
MAE per band with an `E = 0 baseline` row beneath it; the ladder summary
prints `e_zero_mae_topological` beside `e_mae_topological` at each N. The
pass rule (`PASS_E_MAE_MAX`) is unchanged.

### Convergence read-out

`var_tail_decades` and `infidelity_tail_decades` are the base-10 decades of
descent of the residual and of the subspace infidelity over the final
quarter of training (`tail_decades`). A small positive number means the
series had flattened by the budget cut-off; a large one means it was still
descending and the budget is too short. Endpoints are averaged over a
quarter of the tail to damp the L-BFGS tail's jumpiness. `converged` is true
when both are below `CONVERGENCE_DECADE_TOL = 0.3`.

### Seed summaries

Central tendency is the median with the inter-quartile range; the worst seed
(max) sits alongside because several models are bimodal over seeds and a
median alone hides that. In the comparison summary, `pass` counts the seeds
clearing a fixed reliability bar on both counts at once: full-domain energy
MAE below `PASS_E_MAE_MAX = 1e-4` and worst-`mu` subspace infidelity below
`PASS_INFIDELITY_MAX = 1e-2`. The pass rate over seeds is the single most
legible reliability number, and it exposes the models that are bimodal over
seeds. In the budget-sweep summaries the convergence read-outs
(`var_tail_decades` and the `converged` count) are the point: they say where
a fixed budget can stop.

### The sesh cards

`sesh` writes every model card to `<sub_folder>/model_card.md` and every
dataset card to `<sub_folder>/dataset_card.md`, a fixed filename, so two
cards sharing a `sub_folder` overwrite each other. Every card here is
therefore given its own `sub_folder` (`model_artifacts/<model>`,
`data_artifacts/<mixture>`). The computed blocks are read off the presets
and an instantiated model rather than hand-typed: `sampling_metadata`
splits a batch over regions exactly as `MuSampler` does (floor by weight,
remainder to the last region), so it records how many `mu` values each
region contributes to every batch, and `optimiser_metadata` takes the
model's own schedule, so its per-model AdamW budget is the one it ran. A
collocation card's `domain` is the mixture's `MuSampler.span` (`[0.01, 4] t`
for `HALF_REGIONS`, `[-4, 4] t` for `FULL_REGIONS`), so it follows a change
to the regions; the note after it and the card's description are prose. The
free-text fields of each model card are in `_recipe_cards.py`, read only by
`_cards.log_model_card`. They are kept apart from the presets in
`siren_lowest.presets` so the behaviour of each model and the prose that
documents it can each be read without the other.

### Re-rendering from checkpoints

Only `wavefunctions.png` of the per-seed set can be refreshed from a
checkpoint: it is the one that consumes `sweep_wavefunction_grid`, and the
training history the other five need is not checkpointed. The comparison
walks every `checkpoints/<model>/**/seed_*.pt` (the plain layout and the
budget sweep's `adam_<budget>/seed_*.pt` one) and the ladder every
`checkpoints/<model>/N<n>/**/seed_*.pt` (its budget sweep's `adam_<budget>`
level included). Each figure is written to the checkpoint's path under the
active style's figure directory (`style_dir`): the run's own
`figures/<model>/.../seed_*` in the house style, `figures/<journal>/...`
under a journal. Until phase 9 both walks also required the house figure
directory to exist, so a run trained with `--journal` could not be
re-rendered. The ladder's `--delta` must match the value the run was trained
with, since it is not recoverable from the weights. Checkpoints are reloaded
in their own dtype (`load_adapter`), so a float64 run is redrawn in float64,
and the comparison's seeds are read in numeric order, so the seed named in a
waterfall legend is the checkpoint's own.

### The system-size ladder

`chiral_n_sweep.py` trains `chiral` (`SirenPINNChiral` + `ChiralFSMLoss`) and
`structural_nambu` (`SirenPINNNambuFolded` + `NambuFSMLoss`) at several `N`.
The prediction (the selecting depth and the simple singular value of the
findings record, a local note, not published, which also holds provisional
numbers):
`gauge_gap` stays ~0 for `chiral` at every `N` (the smallest singular value
of `h` is simple, with an `O(t)` gap independent of `N`) and decays as
`O(lambda_1^2) ~ exp(-2N/xi)` for `structural_nambu` (the selecting signal),
with `2/xi = 2 ln((t+Delta)/(t-Delta))` a parameter-free prediction from
`Delta` alone. Budgets are per model, matched to the plateau each showed in
`four_model_comparison.py --budget-sweep` and checked directly at the top
rung by the ladder's own `--budget-sweep`; the point is the trend in
`gauge_gap` rather than ultimate precision. `--float64` trains and evaluates in
double precision, needed once the signal falls below the fp32 floor
(`N >~ 20`; below float64 round-off itself by `N >~ 30`). A budget-sweep run
gets an `adam_<budget>` path segment after `N<n>`, so it cannot overwrite
the ladder's own run at that `N`.

### The budget-plateau control

The 9000 and 6000 AdamW budgets of the ladder were tuned at `N = 20`
(`four_model_comparison.py --budget-sweep`); `chiral_n_sweep.py
--budget-sweep` repeats that check directly at the ladder's largest `N` (or
`--budget-sweep-n`), so a flat `gauge_gap` over the last two budgets is
evidence the scaling trend is the physics rather than undertraining of the
biggest matrices. It writes `budget_plateau.png` (`analysis.visualisation.plot_budget_plateau`).

### The scaling fit

`render_scaling_figure` aggregates a ladder CSV into
`scaling_gauge_gap.png` (`analysis.visualisation.plot_gauge_gap_scaling`)
and `scaling_fit.csv`. The prediction's `Delta` comes from the CSV, and the
noise floor from its `eval_dtype` column: below `NOISE_FLOOR` (5e-7 in
float32, 5e-13 in float64; see the derivation, §4) a measured `gauge_gap` is
round-off rather than signal. `fit_decay_constant` fits `ln(gauge_gap) = a - b*N`
per seed, using only the points above the floor and only seeds with at least
two of them, and the table reports the median and range of `b` over seeds
beside `2/xi`. Rungs at or below the floor are excluded: the signal vanishing
there, exactly where predicted, is itself part of the result, and fitting it
would only add a spurious flat tail.
