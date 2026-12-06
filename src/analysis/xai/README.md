# analysis.xai

The interpretability pipeline for a completed model comparison: what each
model internalises, how well conditioned its residual operator is, how much its seeds
disagree, and where its physics residual stays large.

## Public API

| Name | What it is | File |
|---|---|---|
| `InternalisationProfile`, `KITAEV_PROFILES` | What each model guarantees by construction and what it penalises | `internalisation.py` |
| `ConditioningSweep`, `sweep_conditioning` | The residual operator's spectrum over `mu`, for one basis | `conditioning.py` |
| `SeedDispersion`, `sweep_seed_dispersion` | Cross-seed spread of the densities and edge weight | `dispersion.py` |
| `ResidualField`, `sweep_residual_field` | The pointwise physics residual over `mu` | `residual_field.py` |
| `read_comparison_errors`, `load_seed_checkpoints`, `psi_only` | Loading a finished run back into objects | `loading.py` |
| `plot_transparency_axis`, `plot_conditioning`, `plot_seed_dispersion`, `plot_residual_field` | The figures | `figures.py` |
| `XaiAnalysis`, `save_xai_report`, `shared_dispersion_ylim` | Collects the results and writes the figure set | `report.py` |

## How it fits

```
loading ──> conditioning, dispersion, residual_field ──> XaiAnalysis ──> save_xai_report
internalisation ────────────────────────────────────────┘
```

- Imports: `torch`, `numpy`, `matplotlib`, `kitaev`, and from
  `analysis.visualisation` only `model_dtype` and the style.
- Imported by: `notebooks/analysis/four-model-interpretability.ipynb` and
  `tests/analysis/xai`.

## Run

```bash
pytest tests/analysis/xai
```

## Design notes

### The pipeline

The four models solve one problem but differ in how much known structure
they carry in the architecture rather than the loss. This package measures
the consequences of that choice.

- `internalisation` counts what each model guarantees by
  construction versus penalises.
- `conditioning` measures the residual-operator spectral
  gap across the transition, per basis, analytically.
- `dispersion` measures how far a model's predictions move
  across seeds, which maps where they are under-determined.
- `residual_field` resolves a trained model's own physics
  residual per chemical potential, a difficulty map.
- `figures` and `report` render the set.

`notebooks/analysis/four-model-interpretability.ipynb` wires these onto a
completed `four_model_comparison.py` run.

### Conditioning

The label-free losses pin the solution through a residual whose small
singular values are physical spectral gaps. When such a gap collapses the
residual stops distinguishing the wanted state from nearby ones, the
optimiser loses its signal, and the eigenvector becomes under-determined.
This module measures that directly.

At a fixed `mu` the eigen-residual is linear in the state, so its
Jacobian is the residual operator itself and its spectrum can be read off
by exact diagonalisation rather than autodiff. No trained model is needed.
Two bases are compared.

- `"nambu"` uses the full `2N x 2N` BdG Hamiltonian `H(mu)`. The
  residual operator is `H(mu) - E I` with `E` the target eigenvalue, so
  its singular values are `|E_k - E|` over the whole spectrum.
- `"chiral"` uses the `N x N` tridiagonal block `h(mu)`. The relevant
  gaps are `|sigma_k - sigma_1|` between the singular values, with
  `sigma_1` the smallest.

In the topological phase the Nambu gap includes the exponentially small
Majorana splitting, whereas the chiral gap to the next singular value stays
of order `t`. The condition number `sigma_max / sigma_min` makes the
contrast visible across the transition.

### Seed dispersion

When the training objective is flat over a subspace of solutions, as the
folded-spectrum loss is over the two-dimensional near-zero Majorana
manifold in the topological phase, the particular solution a run lands on
is set by the random seed rather than by the physics. Repeating a model
over several seeds and measuring how much its output moves therefore maps
out exactly where its predictions are under-determined.

No cross-seed alignment is required: the predicted energy is compared
through its magnitude, invariant to the sign branch, and the eigenvector
through its per-site probability density, invariant to the overall sign.
Note that inside the topological phase the per-site density of a single
representative is *not* invariant to rotation within the degenerate
`+-lambda_1` pair: so the `density_std` a Nambu-basis model shows
there is a genuine measure of under-determination, but one confined to
that gauge degree of freedom rather than to the physical near-zero
subspace. The gauge-invariant companion: the pair density `rho_n/2`
stacked over seeds, which collapses for every model that found the right
subspace: is
`analysis.visualisation.evaluation.sweep_seed_densities` and its
figures.

### The xai figures

Four figures, each taking a computed dataclass from elsewhere in
`analysis.xai` and returning a `Figure`.
Passing `save_path` also writes it. Styling is reused from
`analysis.visualisation.style` so these sit alongside the standard
run figures without a second look-and-feel.

- `plot_transparency_axis` plots accuracy against the number of
  properties a model guarantees by construction.
- `plot_conditioning` plots the residual-operator condition number
  and spectral gap against the chemical potential, per basis.
- `plot_seed_dispersion` plots how far one model's predictions move
  across seeds, against the chemical potential.
- `plot_residual_field` overlays the trained models' per-`mu`
  physics residuals.

### Internalisation

The project's four models solve the same spectral problem but differ in
*where* the physics lives. Some properties (unit norm, energy sign, the
plus-minus pairing, the particle-hole partner relation, evenness in the
chemical potential) can either be guaranteed by the architecture or merely
encouraged by a loss term. This module turns that qualitative distinction
into a small set of counts, so the four-model progression can be plotted as
a measured trade-off between what the network is asked to learn and how
accurate it is (see `analysis.xai.figures.plot_transparency_axis`).

Nothing here runs a model. A `InternalisationProfile` is a static
description assembled by hand from a model and its loss, and
`KITAEV_PROFILES` holds the four profiles for the current study.

### Loading a run

A `four_model_comparison.py` run leaves a checkpoint per (model, seed)
under `<session>/checkpoints/` and a CSV of per-run errors. These helpers
reload those so the rest of `analysis.xai` can consume them. They take
plain callables and paths and never import anything from `experiments/`.

### The xai report

`XaiAnalysis` collects everything the pipeline computes for a
completed model comparison, and `save_xai_report` turns it into the
figure set on disk. The heavy lifting, loading checkpoints and running
forward passes, belongs to the caller (see
`notebooks/analysis/four-model-interpretability.ipynb`); this module only
renders.

### The residual field

Averaged into a scalar the residual is just the training loss. Kept per
`mu` it is a difficulty map that shows where a trained model still
violates the physics, which is the interpretable artefact a self-adaptive
weighting scheme would also produce, obtained here without changing the
training loop.

Because the particular solution a run lands on is partly set by the seed,
especially in the topological phase, the map is taken over every available
seed and reported as a median with the full observed inter-seed range,
matching how `analysis.xai.dispersion` treats the same models.

The residual is the folded-spectrum plus eigenvector-consistency quantity
that `siren_lowest.NambuFSMLoss` and
`siren_lowest.ChiralFSMLoss` sum, evaluated through
`kitaev.nambu_pointwise_residual` or
`kitaev.chiral_pointwise_residual` depending on the
basis the model works in.

### shared_dispersion_ylim

The cross-seed section compares models by the magnitude of their
spread, so every panel needs the same y-axis. The range spans the smallest
positive and largest value over all four plotted series of every
dispersion, padded by half a decade each side. It is `None` if
nothing positive is present (a degenerate all-zero case).
