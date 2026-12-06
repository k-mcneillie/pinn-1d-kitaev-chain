# siren_lowest

The lowest-eigenpair SIREN thread: the four models of the comparative study,
their losses, the probe that scores them against exact diagonalisation, a
preset per model, and the superseded dual-head exploration.

## Public API

| Name | What it is | File |
|---|---|---|
| `SirenPINN` | SIREN returning a unit-norm `2N` Nambu eigenvector (models 1 and 2) | `models/siren_single.py` |
| `RayleighEnergyAdapter` | Presents a `psi`-only model as an `EigenpairModel`, with the Rayleigh-quotient energy | `models/siren_single.py` |
| `SirenPINNNambuFolded` | `SirenPINN` with the `mu`-parity folded into the architecture (model 3) | `models/siren_folded.py` |
| `SirenPINNChiral` | SIREN returning the smallest singular pair `(u, v)` of the chiral block (model 4) | `models/siren_chiral.py` |
| `ChiralToBdGAdapter` | Presents a `SirenPINNChiral` as an `EigenpairModel` | `models/siren_chiral.py` |
| `SirenPINNChiralSymmetrised` | `SirenPINNChiral` with `SirenPINNNambuFolded`'s symmetrised fold (ablation control, not a study model) | `models/siren_chiral_symmetrised.py` |
| `SemiSupervisedFSMLoss` | Label-anchored folded-spectrum loss (model 1) | `losses/semi_supervised.py` |
| `PinnedFSMLoss` | Folded-spectrum loss with a pinned-eigenstate term (model 2) | `losses/pinned.py` |
| `NambuFSMLoss` | Minimal Nambu-basis folded-spectrum loss (model 3) | `losses/nambu.py` |
| `ChiralFSMLoss` | Folded-spectrum loss on the chiral block `h(mu)` (model 4) | `losses/chiral.py` |
| `BdGEvaluationProbe` | Callback scoring the lowest eigenpair against `eigh` | `probes.py` |
| `SemiSupervised`, `Nambu`, `Structural`, `Chiral` | The four models as presets for `trainkit.train` (models 1 to 4) | `presets/` |
| `ChiralSymmetrised` | The fold-matched chiral control as a preset (not in the study) | `presets/chiral_symmetrised.py` |
| `EigenpairPreset` | Abstract base of the four presets and the control | `presets/interface.py` |

`siren_lowest.models`, `siren_lowest.losses` and `siren_lowest.presets`
export the same models, losses and presets; their design notes are in
[models/README.md](models/README.md), [losses/README.md](losses/README.md)
and [presets/README.md](presets/README.md). `siren_lowest.explorations` exports `SirenPINNDualHead` and
`SemiSupervisedLoss`, which the study does not use; they are kept so that its
negative result stays reproducible.

## How it fits

```
kitaev (Problem, EigenpairModel, FigureSpec, analytical) ──┐
trainkit (Loss, Callback, nn, Preset) ─────────────────────┴──> models, losses, probe ──> presets
                                                                  └──> experiments/siren_lowest/, notebooks/siren_lowest/
```

- Imports: `torch`, `numpy`, `kitaev` and `trainkit`. It imports no other
  thread and not `analysis` (the `.importlinter` contracts
  `threads-are-independent` and `nothing-imports-analysis`).
- Imported by: `experiments/siren_lowest/`, `notebooks/siren_lowest/`, and
  the full-SVD experiment and notebook, which also score their model with
  `BdGEvaluationProbe`.

## Run

Quickstart, from a notebook or a script:

```python
from analysis import save_figures
from kitaev import Problem
from siren_lowest import Chiral
from trainkit import train

# study defaults, seed 0
run = train(Chiral())
# overrides by keyword
run = train(Chiral(Problem(n_sites=40)), seed=3, adam_epochs=500)
# into the run's session
save_figures(run)
```

`Chiral` can be any of `SemiSupervised`, `Nambu`, `Structural` and
`Chiral`; `Chiral().smoke()` is the few-second wiring check. Sessions land
in the repository's `results/logs/`. See
[presets/README.md](presets/README.md) and
[../trainkit/preset/README.md](../trainkit/preset/README.md) for every
option.

```bash
python -m siren_lowest.presets.chiral  # and the other three: the smoke budget on the CPU
python -m siren_lowest.probes          # an exact model scores zero error
python -m siren_lowest.models.siren_chiral   # and the other model and loss demos,
python -m siren_lowest.losses.chiral         # see models/README.md and losses/README.md
python experiments/siren_lowest/four_model_comparison.py --smoke
pytest tests/siren_lowest
```

## Design notes

### BdGEvaluationProbe

The label-free training losses in this project (for example
`ChiralFSMLoss`) are, after a few hundred epochs, numerically dominated by a
folded-spectrum floor $\langle \lambda_1(\mu)^2 \rangle$. That floor is a
property of the exact spectrum (it is non-zero because the trivial-phase gap
is of order $t$), and its flatness is convergence, not stagnation. To make
that visible, `BdGEvaluationProbe` compares the model against exact
diagonalisation on a fixed $\mu$ grid every few epochs and records
interpretable errors into the run's `TrainingHistory`:

| Key | What it measures |
|---|---|
| `probe_e_mae` (and `_topological`, `_trivial`) | Mean absolute error of the predicted lowest non-negative eigenvalue |
| `probe_edge_mae` | Mean absolute error of the combined particle and hole probability weight on the outermost `n_edge_sites` sites at each end |
| `probe_subspace_infidelity` (mean, and `_max`) | $1 - \lVert P \psi_\mathrm{pred} \rVert$, where $P$ projects onto the span of the two exact eigenvectors of smallest $\lvert E \rvert$. This is the well-defined eigenvector-accuracy measure even where the $\pm\lambda_1$ pair is degenerate (the topological phase). Clamped to $[0, 1]$ by `kitaev.analytical.subspace_fidelity`, so float32 rounding never makes it negative. |
| `probe_psi_norm` | Mean Euclidean norm of $\psi_\mathrm{pred}$ (should be about 1), a sanity check when comparing architectures |
| `probe_epoch` | The cumulative evaluation index |

The cumulative index lets the series be plotted against the loss curves.
The counter is kept on the instance, so a single probe passed to both stages
of `run_two_phase` produces a continuous `probe_epoch` axis across the AdamW
and L-BFGS phases. The first epoch is always evaluated, so there is a
baseline point.

The exact references are computed once, at construction, in a single
diagonalisation sweep; each probe call is then only a forward pass.

### Probes

A probe scores an `EigenpairModel`. A model that returns something else is
bridged with the probe's `adapt` argument, for example
`adapt=lambda m: ChiralToBdGAdapter(m, problem)`, so every architecture is
scored on the same grid with the same metrics. The exact references are
diagonalised once, at construction, from `problem.hamiltonian()`.
