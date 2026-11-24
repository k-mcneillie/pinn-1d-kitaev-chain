# siren_lowest

The lowest-eigenpair SIREN thread: the four models of the comparative study,
their losses, the probe that scores them against exact diagonalisation, and
the superseded dual-head exploration.

## Public API

| Name | What it is | File |
|---|---|---|
| `SirenPINN` | SIREN returning a unit-norm `2N` Nambu eigenvector (models 1 and 2) | `models/siren_single.py` |
| `RayleighEnergyAdapter` | Presents a `psi`-only model as an `EigenpairModel`, with the Rayleigh-quotient energy | `models/siren_single.py` |
| `SirenPINNNambuFolded` | `SirenPINN` with the `mu`-parity folded into the architecture (model 3) | `models/siren_folded.py` |
| `SirenPINNChiral` | SIREN returning the smallest singular pair `(u, v)` of the chiral block (model 4) | `models/siren_chiral.py` |
| `ChiralToBdGAdapter` | Presents a `SirenPINNChiral` as an `EigenpairModel` | `models/siren_chiral.py` |
| `SemiSupervisedFSMLoss` | Label-anchored folded-spectrum loss (model 1) | `losses/losses.py` |
| `PinnedFSMLoss` | Folded-spectrum loss with a pinned-eigenstate term (model 2) | `losses/losses.py` |
| `NambuFSMLoss` | Minimal Nambu-basis folded-spectrum loss (model 3) | `losses/losses.py` |
| `ChiralFSMLoss` | Folded-spectrum loss on the chiral block `h(mu)` (model 4) | `losses/losses.py` |
| `BdGEvaluationProbe` | Callback scoring the lowest eigenpair against `eigh` | `probes.py` |

`siren_lowest.models` and `siren_lowest.losses` export the same models and
losses. `siren_lowest.explorations` exports `SirenPINNDualHead` and
`SemiSupervisedLoss`, which the study does not use; they are kept so that its
negative result stays reproducible.

## How it fits

```
kitaev (Problem, EigenpairModel, analytical) ──┐
trainkit (Loss, Callback, nn) ─────────────────┴──> models, losses, probe
                                                      └──> experiments/siren_lowest/, notebooks/siren_lowest/
```

- Imports: `torch`, `numpy`, `kitaev` and `trainkit`. It imports no other
  thread and not `analysis` (the `.importlinter` contracts
  `threads-are-independent` and `nothing-imports-analysis`).
- Imported by: `experiments/siren_lowest/`, `notebooks/siren_lowest/`, and
  the full-SVD experiment and notebook, which also score their model with
  `BdGEvaluationProbe`.

## Run

```bash
python experiments/siren_lowest/four_model_comparison.py --smoke
pytest tests/siren_lowest
```

## Design notes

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
