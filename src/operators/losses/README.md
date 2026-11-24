# operators.losses

The operator losses, one module per loss. Each follows `trainkit.Loss` and
reads the batch's first tensor as parameter rows `(mu, pairing, N)` with one
shared `N`.

## Public API

| Name | What it is | File |
|---|---|---|
| `ChiralOperatorFSMLoss` | The label-free chiral functional, per-row normalised | `fsm.py` |
| `ChiralOperatorRefinementLoss` | The functional plus a regression onto the RQI-refined output | `refinement.py` |
| `ChiralOperatorSupervisedLoss` | The supervised control, against exact singular pairs | `supervised.py` |

`terms.py` holds the residual terms the three share: the Rayleigh-quotient
terms, the per-row squared norm and the sign-free squared distance.

## How it fits

- Imports: `torch`, `kitaev.analytical` (`chiral_block_matvec`), `trainkit`
  (`Loss`) and the package's `params` and `refinement`.
- Imported by: the package root, the notebooks and the tests.

## Run

```bash
python -m operators.losses.fsm          # each demo scores an FNO on a parameter batch
python -m operators.losses.refinement
python -m operators.losses.supervised
```

## Design notes

### The operator losses

Three training signals for the same models:

- `ChiralOperatorFSMLoss`, label-free: the folded-spectrum and
  eigenvector-consistency functional of
  `siren_lowest.ChiralFSMLoss`, with `h` rebuilt per row
  from that row's `(mu, pairing)` at the batch's `N`.
- `ChiralOperatorRefinementLoss`, label-free: the same functional
  plus a regression onto the model's own output after one Rayleigh-quotient
  step, a Newton-type preconditioner of the functional.
- `ChiralOperatorSupervisedLoss`, the supervised baseline: the
  distance to the exact singular pair, minimised over the two chiral sign
  gauges.

Training both on one architecture separates two questions: whether the
architecture can represent the map at all (the supervised fit), and whether
the physics functional can train it without labels.

All follow the `trainkit.Loss` contract, so all train
through `trainkit.UnifiedTrainer`. The model input, first in
the batch, is a parameter batch (`operators.params`).

### ChiralOperatorFSMLoss

The functional of `siren_lowest.ChiralFSMLoss`,

$$
\begin{aligned}
L_\mathrm{fsm} &= \langle \lVert h v \rVert^2 \rangle + \langle \lVert h^T u \rVert^2 \rangle, \\
L_\mathrm{var} &= \langle \lVert h v - \lambda_R u \rVert^2 \rangle + \langle \lVert h^T u - \lambda_R v \rVert^2 \rangle,
\end{aligned}
$$

with $\lambda_R = u^T h v$, summed with equal weight and no schedule.
One difference in normalisation: each squared norm is summed over the
sites and then averaged over the batch, where `ChiralFSMLoss` averages
over sites as well. At a fixed `N` the two differ by the constant
factor `N`; across a family of chains the per-row norm keeps the
minimum of `||h v||^2` equal to `sigma_1^2`, independent of `N`,
so batches of different length carry the same weight.

### ChiralOperatorRefinementLoss

$$
L = L_\mathrm{fsm} + L_\mathrm{var} + w\, L_\mathrm{ref}, \qquad
L_\mathrm{ref} = \left\langle \min_s \lVert u - s\tilde u \rVert^2 + \min_s \lVert v - s\tilde v \rVert^2 \right\rangle,
$$

with `loss_fsm` and `loss_var` as in `ChiralOperatorFSMLoss`
and `(u~, v~)` the model's own prediction after `steps`
Rayleigh-quotient iterations (`operators.rqi_refine`),
held fixed (no gradient flows through the refinement).

**Why.** The functional is a variational problem whose Hessian condition
number is about `sigma_max^2 / (sigma_2^2 - sigma_1^2)`. In the
trivial phase `sigma_1` and `sigma_2` are neighbouring standing
waves, so the condition number grows as `N^2`; in the topological
phase it is fixed by the bulk gap. The refined pair is far closer to the
exact pair than the prediction (RQI converges cubically), so regressing
onto it gives a gradient whose conditioning does not depend on `N`.
The target uses only `h`, as the functional does: no labels enter.
This is the Newton-step loss of the Newton-informed neural operator
(Hao, Liu & Yang, NeurIPS 2024) applied to the singular-pair problem.

**Guards.** RQI converges to the pair nearest the current Rayleigh quotient,
which is the smallest only once the prediction is close to it. The
refinement term is therefore off for the first `warmup_epochs` epochs,
and afterwards a row contributes only if refinement does not raise its
folded energy `||h v||^2 + ||h^T u||^2`. For unit vectors that energy
is at least `2 sigma_1^2` and attains it only at the smallest pair, so
a refinement onto that pair is always accepted, while one onto a larger
pair from a prediction already nearer the smallest is rejected and left
to the functional. The Rayleigh quotient would not serve as the test: it
can lie below `sigma_1` for a vector that is not a singular pair.

The refinement runs in float64 on the CPU (see
`operators.refinement`).

### ChiralOperatorSupervisedLoss

$$
L = \left\langle \min_s \lVert u - s u^* \rVert^2 \right\rangle + \left\langle \min_s \lVert v - s v^* \rVert^2 \right\rangle,
\qquad s \in \{+1, -1\},
$$

with `(u*, v*)` the exact smallest singular pair. Minimising over the
sign of each vector separately makes the loss invariant to both gauges
the chiral problem leaves open, the global sign `(u, v) -> (-u, -v)`
and the branch `(u, v) -> (u, -v)`. For unit vectors each term is the
squared relative L2 error, the standard neural-operator training loss.
The physics components are also reported, without gradient, so the
supervised and label-free runs can be read on the same axes.

The labels arrive in the batch, `(params, sigma_1, (u*, v*))`, from an
`operators.OperatorParamSampler` built with
`labels=True`.
