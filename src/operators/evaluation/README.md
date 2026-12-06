# operators.evaluation

Scoring a chiral neural operator against exact diagonalisation, on a set of
chains and a common `mu` grid, once on a final model or every few epochs
during training.

## Public API

| Name | What it is | File |
|---|---|---|
| `OperatorCase` | One scored chain `(N, pairing)` and its band | `model.py` |
| `OperatorCaseScore` | A case's per-`mu` metrics and their summary | `model.py` |
| `OperatorScorer` | Scores an operator on every case | `scorer.py` |
| `summarise_by_band` | Per-band summaries of case scores | `summaries.py` |
| `OperatorEvaluationProbe` | Callback recording per-band errors during training | `probe.py` |

## How it fits

- Imports: `numpy`, `torch`, `kitaev.analytical`, `trainkit` (`Callback`,
  `TrainingHistory`) and the package's `models` (the adapter), `params` and
  `refinement`.
- Imported by: the package root, the notebooks and the tests.

## Run

```bash
python -m operators.evaluation.scorer   # an exact-pair "operator" scores zero error
python -m operators.evaluation.probe    # the probe records per-band metrics
```

## Design notes

### Scoring an operator

An operator is scored on a set of chains, each an `OperatorCase`
`(N, pairing)` tagged with a band (for example `"train"`,
`"held-out"`, `"extrapolation"`), over a common `mu` grid. Per case
and per `mu` the scorer records:

- the energy, the branch-resolved Rayleigh quotient, against the lowest
  non-negative BdG eigenvalue;
- the subspace infidelity `1 - ||P psi||`, with `P` the projector on the
  two exact eigenvectors of smallest `|E|`, clamped to `[0, 1]` by
  `kitaev.analytical.subspace_fidelity` (the computation
  `siren_lowest.BdGEvaluationProbe` shares);
- the relative L2 error of the singular pair,
  $\sqrt{\tfrac12 \left( \min_s \lVert u - s u^* \rVert^2 + \min_s \lVert v - s v^* \rVert^2 \right)}$, the standard
  neural-operator metric, made sign-free over the chiral gauges;
- the edge weight of `psi` against exact;
- the relative L2 error after `refine_steps` Rayleigh-quotient iterations
  from the prediction (`operators.rqi_refine`), and whether
  they reach the smallest singular pair: the operator's value as a warm
  start for an iterative solver;
- the residual $\sqrt{\lVert h v - \lambda u \rVert^2 + \lVert h^T u - \lambda v \rVert^2}$ of
  the prediction, $\lambda = u^T h v$, and Wedin's bound
  $\sin\theta \le \text{residual} / (\sigma_2 - |\lambda|)$ on its angle to the
  exact pair, with the true angle for comparison. The bound needs a lower
  bound on `sigma_2`; the scorer uses the exact value. In use, an
  estimate of the bulk gap would take its place.

Phase means are reported over three disjoint regions of `|mu|`: the
topological region below `2t - w`, the trivial region above `2t + w` and
the transition window between, of half-width `w`. Near the transition the
decay length is comparable to `N`, and no coordinate makes the solution
independent of the chain length, so mixing the window into either phase
would hide what each phase does. The energy errors keep the plain split at
`|mu| = 2t`.

The exact references are computed once per case at construction, so
`OperatorScorer` can run every few epochs inside
`OperatorEvaluationProbe` as well as once on the final model.
