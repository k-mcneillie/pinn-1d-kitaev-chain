# siren_spectrum

The full-spectrum SIREN thread: a model that predicts the whole singular
value decomposition of the chiral block, its loss and residual, and the probe
that scores the predicted `2N` spectrum against exact diagonalisation.

## Public API

| Name | What it is | File |
|---|---|---|
| `SirenPINNChiralFull` | SIREN returning the full SVD `(U, sigma, V)` of `h(mu)` | `siren_chiral_full.py` |
| `ChiralFullToBdGAdapter` | Presents a `SirenPINNChiralFull` as an `EigenpairModel`, and returns its full spectrum | `siren_chiral_full.py` |
| `ChiralSVDLoss` | Frobenius residual of the full SVD of `h(mu)` | `loss.py` |
| `chiral_svd_pointwise_residual` | The full-SVD residual of each `mu`, unreduced | `residuals.py` |
| `SpectrumEvaluationProbe` | Callback scoring the full predicted spectrum against `eigvalsh` | `probes.py` |

## How it fits

```
kitaev (Problem, EigenpairModel, analytical) ──┐
trainkit (Loss, Callback, nn) ─────────────────┴──> model, loss, residual, probe
                                                      └──> experiments/siren_spectrum/, notebooks/siren_spectrum/
```

- Imports: `torch`, `numpy`, `kitaev` and `trainkit`. It imports no other
  thread and not `analysis` (the `.importlinter` contracts
  `threads-are-independent` and `nothing-imports-analysis`).
- Imported by: `experiments/siren_spectrum/chiral_svd_spectrum.py` and
  `notebooks/siren_spectrum/chiral-svd-experiment.ipynb`.

## Run

```bash
python experiments/siren_spectrum/chiral_svd_spectrum.py --smoke
pytest tests/siren_spectrum
```

## Design notes

### A thread of its own

The full-SVD model shares no code with the lowest-eigenpair thread: it
imports only `kitaev.analytical` and the SIREN layers in `trainkit.nn`, and
`SpectrumEvaluationProbe` does not call `BdGEvaluationProbe`. A run that
wants both scores passes both probes in its `callbacks` list, as the
experiment script and the notebook do.

### The full-SVD residual

`chiral_svd_pointwise_residual` stays beside `ChiralSVDLoss` rather than in
the core with the chiral and Nambu residuals, since only this model uses it.
