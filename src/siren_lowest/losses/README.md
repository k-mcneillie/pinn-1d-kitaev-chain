# siren_lowest.losses

The training losses of the four-model study, one module per loss. Each
follows `trainkit.Loss`: it is called as `loss(model, batch, epoch)`, holds
its own `Problem`, and returns the scalar loss with its logged components.

## Public API

| Name | What it is | Model | File |
|---|---|---|---|
| `SemiSupervisedFSMLoss` | Label-anchored folded-spectrum loss for a single-head Nambu model | 1 · `SirenPINN` | `semi_supervised.py` |
| `PinnedFSMLoss` | Folded-spectrum loss with a pinned-eigenstate term | 2 · `SirenPINN` | `pinned.py` |
| `NambuFSMLoss` | Minimal folded-spectrum loss on the Nambu-basis BdG Hamiltonian | 3 · `SirenPINNNambuFolded` | `nambu.py` |
| `ChiralFSMLoss` | Folded-spectrum loss on the chiral block `h(mu)` | 4 · `SirenPINNChiral` | `chiral.py` |

`bdg.py` holds what the Nambu losses share: `bdg_operators` (the cached
`(H_base, H_mu_diag, Xi)`), `batched_hamiltonian` and `align_sign`. The
dual-head exploration imports them too.

## How it fits

- Imports: `torch`, `kitaev` (`Problem`, `kitaev.analytical`) and `trainkit`
  (`Loss`).
- Imported by: `siren_lowest`'s root, `siren_lowest.explorations`, the
  experiment recipes and the notebooks. The per-`mu` forms of the chiral and
  Nambu residuals live in the core, as `kitaev.chiral_pointwise_residual`
  and `kitaev.nambu_pointwise_residual`.

## Run

```bash
python -m siren_lowest.losses.pinned            # each demo scores a model on a mu batch
python -m siren_lowest.losses.nambu
python -m siren_lowest.losses.semi_supervised
python -m siren_lowest.losses.chiral
```

## Design notes

### The Nambu losses' operators

`PinnedFSMLoss`, `NambuFSMLoss`, `SemiSupervisedFSMLoss` and the
exploration's `SemiSupervisedLoss` form $H(\mu) = H_\mathrm{base} + \mu\,H_{\mu}$
from the constant matrices of `bdg_operator_split`. `bdg_operators(problem,
like)` builds them once per problem, device and dtype and returns the cached
tensors afterwards, so a GPU run copies them to the device once and a
float64 run builds them in float64 directly, without the float32 rounding of
`hopping` and `pairing` that a cast would keep. The values are those the
trainer used to receive, so training histories are unchanged.

### align_sign

An eigenvector is defined only up to an overall sign, and the physics
residuals are invariant under $\psi \to -\psi$, so nothing else breaks that
ambiguity. Without this alignment an MSE against the "wrong" sign reports a
large, misleading error (4 times the mean squared amplitude of a unit vector)
for a prediction that is in fact the correct eigenstate. The sign is chosen
without gradient; a zero overlap keeps $+1$.

### PinnedFSMLoss

Penalises deviation from a zero-energy eigenstate of the batched Hamiltonian
(the FSM residual), while pinning the solution towards a non-negative
Rayleigh quotient via a softplus penalty whose weight anneals from 1.0 down
to 0.01 over `anneal_duration` epochs. A Rayleigh-variance term and a
particle-hole symmetry residual term are also included.

### NambuFSMLoss

The two-term, schedule-free physics loss for a single-head model that returns
a $2N$ Nambu eigenvector (`SirenPINN` or `SirenPINNNambuFolded`). It is
`PinnedFSMLoss` with `loss_ph` and `loss_pin` removed: the Nambu-basis
counterpart of `ChiralFSMLoss`, which is already exactly this shape on the
$N \times N$ chiral block,

$$
L = L_\mathrm{fsm} + L_\mathrm{var},
$$

with no relative weight and no annealing schedule:

| Term | Definition | Role |
|---|---|---|
| $L_\mathrm{fsm}$ | $\mathrm{mean}\, \lVert H(\mu)\psi \rVert^2$ | The folded-spectrum residual: its minimiser over the unit sphere is the eigenvector of the eigenvalue nearest zero. Identical to `PinnedFSMLoss`'s `loss_fsm`. |
| $L_\mathrm{var}$ | $\mathrm{mean}\, \lVert H(\mu)\psi - E_R \psi \rVert^2$, with $E_R = \psi^T H(\mu) \psi$ | Forces $\psi$ to be a genuine eigenvector, so the Rayleigh quotient $E_R$ is a meaningful energy. Identical to `PinnedFSMLoss`'s `loss_var`. |

Dropped relative to `PinnedFSMLoss`:

- `loss_ph`: $\Xi H \Xi = -H$ with $\Xi$ orthogonal makes the particle-hole
  residual numerically equal to $L_\mathrm{var}$ term by term, so it carries
  no independent gradient (see `FINDINGS.md`, Section 2: The particle–hole
  penalty is redundant).
- `loss_pin`: $L_\mathrm{fsm} + L_\mathrm{var}$ is exactly invariant under
  $\psi \to \Xi\psi$ (which sends $E_R \to -E_R$), so the $\pm E$ branch is an
  unbroken global gauge. It is resolved at *evaluation* time by
  sign-alignment to the reference, not by a training penalty. The reported
  `lam_mean` is therefore $\mathrm{mean}\,|E_R|$.

`epoch` is accepted for the `Loss` contract but unused: this loss has no
schedule.

### SemiSupervisedFSMLoss

The single-head, Rayleigh-quotient counterpart of the exploration's
`SemiSupervisedLoss`. Where that loss drives a dual-head model (a softplus
energy head plus an eigenvector head), this loss drives a bare `SirenPINN`:
the model returns only a `(batch_size, 2N)` unit-norm Nambu eigenvector
$\psi_\mathrm{pred}$, and the energy is the Rayleigh quotient
$E_R = \psi_\mathrm{pred}^T H(\mu)\, \psi_\mathrm{pred}$, exactly the energy
mechanism of `NambuFSMLoss`, `PinnedFSMLoss` and `ChiralFSMLoss`.

The model input is expected to be the concatenation of a labelled block
followed by a label-free block: the first `energy.shape[0]` rows carry exact
$(E, \psi)$ targets, the rest do not. The two physics residual terms are
evaluated over the *whole* batch; the two data terms are restricted to the
labelled rows:

$$
L = L_E + L_\psi + w_\mathrm{phys}(\text{epoch}) \left( L_\mathrm{fsm} + L_\mathrm{var} \right).
$$

| Term | Definition | Role |
|---|---|---|
| $L_\mathrm{fsm}$ | $\mathrm{mean}\, \lVert H(\mu)\psi_\mathrm{pred} \rVert^2$ over all rows | The folded-spectrum residual. Identical to `NambuFSMLoss`'s `loss_fsm`. |
| $L_\mathrm{var}$ | $\mathrm{mean}\, \lVert H(\mu)\psi_\mathrm{pred} - E_R \psi_\mathrm{pred} \rVert^2$ over all rows | Forces $\psi_\mathrm{pred}$ to be a genuine eigenvector, so $E_R$ is a meaningful energy. Identical to `NambuFSMLoss`'s `loss_var`. |
| $L_E$ | $\mathrm{mse}(E_R, E_\mathrm{exact})$ on the labelled rows | Anchors $E_R$ to the exact lowest non-negative eigenvalue, so on those rows it also pins the $+E$ branch exactly, the job `PinnedFSMLoss` does softly with its annealed `loss_pin` term. |
| $L_\psi$ | $\mathrm{mse}(\psi_\mathrm{pred}, \psi_\mathrm{exact})$ on the labelled rows, with $\psi_\mathrm{exact}$'s sign matched to $\psi_\mathrm{pred}$ per row before the comparison | Identical to the `loss_psi` of `SemiSupervisedLoss`. An eigenvector is defined only up to an overall sign and nothing else here breaks that, so this term must. It breaks the *global* $\psi$ sign only; it does not resolve the 2D near-zero Majorana manifold in the topological phase, which is under-determined with or without labels. |

Early in training $\psi_\mathrm{pred}$ is close to random, so the physics
residual terms (computed *from that prediction*, not from ground truth) are
an unreliable signal. $w_\mathrm{phys}$ therefore anneals from 0.01 up to 1.0
over `anneal_duration` epochs (the mirror image of `PinnedFSMLoss`'s
`pin_weight` schedule, and identical to that of `SemiSupervisedLoss`), so the
model first locks onto the labelled data before the physics constraints reach
full strength. $L_E$ and $L_\psi$ are left unweighted throughout, being exact
ground truth wherever they are available at all.

A batch without labels, `(mu,)`, drops the two data terms, leaving a pure
label-free $w_\mathrm{phys} (L_\mathrm{fsm} + L_\mathrm{var})$ physics loss
usable on an unsupervised-only batch.

Dropped relative to `SemiSupervisedLoss`:

- the energy head and its softplus: the energy is the Rayleigh quotient, and
  its non-negativity is a branch gauge fixed at evaluation, not a structural
  head output.
- `loss_ph`: with $\Xi$ orthogonal and $\Xi H \Xi = -H$ the particle-hole
  residual is numerically equal to $L_\mathrm{var}$ term by term, so it
  carries no independent gradient (see `FINDINGS.md`, Section 2: The
  particle–hole penalty is redundant).

### ChiralFSMLoss

Intended for `SirenPINNChiral`, which returns the left and right singular
vectors $(u, v)$ of the smallest singular value of the real $N \times N$
tridiagonal operator $h(\mu)$ (see `kitaev.analytical.chiral_block`). Since the
singular values of $h(\mu)$ are exactly the non-negative BdG eigenvalues,
and the model normalises $u$ and $v$ by construction, this loss needs
neither a normalisation term, an energy-non-negativity term, nor a
particle-hole residual: those are all structural. What remains is the pair

$$
L = L_\mathrm{fsm} + L_\mathrm{var},
$$

with no relative weight and no annealing schedule:

| Term | Definition | Role |
|---|---|---|
| $L_\mathrm{fsm}$ | $\mathrm{mean}\, \lVert h v \rVert^2 + \mathrm{mean}\, \lVert h^T u \rVert^2$ | The folded-spectrum residual: driving both to zero pushes $(u, v)$ onto the directions of the *smallest* singular value of $h(\mu)$, the near-null space in the topological phase and the smallest bulk gap otherwise. Directly analogous to `PinnedFSMLoss`'s $\mathrm{mean}\, \lVert H\psi \rVert^2$. |
| $L_\mathrm{var}$ | $\mathrm{mean}\, \lVert h v - \lambda_R u \rVert^2 + \mathrm{mean}\, \lVert h^T u - \lambda_R v \rVert^2$, with $\lambda_R = u^T h v$ | Forces $(u, v)$ to be a genuine matched singular pair, so that the Rayleigh-quotient singular value $\lambda_R$ is a meaningful energy. Analogous to `PinnedFSMLoss`'s `loss_var`. |

The reported `lam_mean` metric is the batch mean of $|\lambda_R|$, the
model's energy estimate. The absolute value is taken because the loss is
invariant under $(u, v) \to (u, -v)$, which negates $\lambda_R$; the sign
carries no information, and `kitaev.analytical.resolve_singular_branch`
fixes the branch at reconstruction time.

`epoch` is accepted for the `Loss` contract but unused: this loss has no
schedule.
