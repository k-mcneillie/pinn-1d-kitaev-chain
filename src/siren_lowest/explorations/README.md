# siren_lowest.explorations

Approaches the study tried and set aside. Nothing in the four-model
comparison uses this package; it is kept so that the negative results the
study reports stay reproducible.

## Public API

| Name | What it is | File |
|---|---|---|
| `SirenPINNDualHead` | A SIREN with separate energy and eigenvector heads | `dual_head.py` |
| `SemiSupervisedLoss` | Its semi-supervised loss: exact-label data terms with FSM and particle-hole residuals | `semi_supervised_loss.py` |

Both are superseded. The energy is now the Rayleigh quotient of the predicted
state (`siren_lowest.models.SirenPINN`), and `SemiSupervisedLoss` gave way to
`siren_lowest.losses.SemiSupervisedFSMLoss`.

## How it fits

- Imports: `torch`, `kitaev`, `trainkit` and the Nambu losses' shared
  operators (`siren_lowest.losses.bdg`).
- Imported by: `notebooks/siren_lowest/dual-head-experiement.ipynb` and the
  tests. Not exported from `siren_lowest`'s root.

## Run

```bash
python -m siren_lowest.explorations.dual_head              # the two heads' outputs
python -m siren_lowest.explorations.semi_supervised_loss   # the loss on a labelled batch
```

## Design notes

### SirenPINNDualHead

This model represents a continuous surrogate for the spectral properties
of the Kitaev-chain Bogoliubov-de Gennes (BdG) Hamiltonian. Rather than
diagonalising the Hamiltonian explicitly for every value of the chemical
potential, the network learns a mapping from the scalar control parameter
`mu` to the corresponding spectral quantities.

The architecture consists of a shared SIREN feature extractor followed
by two independent prediction heads:

```text
mu -> SIREN backbone -> shared features
                      |-> energy head -> E(mu)
                      |-> eigenvector head -> Psi(mu)
```

The shared backbone allows the two predictions to be represented using
a common latent representation of the underlying spectral problem,
while the separate heads allow the scalar energy and vector-valued
eigenstate to be learned as distinct quantities.

#### SIREN backbone
The backbone uses sinusoidal representation layers rather than the
conventional ReLU or tanh activations. A SIREN layer has the form

$$
y = \sin\!\big(\omega_0 (W x + b)\big),
$$

where $\omega_0$ controls the frequency of the sinusoidal activation.

The losses here are algebraic eigen-residuals; none of them
differentiates the network with respect to `mu`. The SIREN is chosen for
its representation instead: a sine network is a smooth function of `mu`,
and with a large first-layer frequency it is less subject than a ReLU or
tanh network to spectral bias, the tendency to fit low frequencies first.

The first layer uses `omega_0 = 30`. This follows the standard SIREN
construction, where a relatively large first-layer frequency allows the
network to represent high-frequency structure in the input-to-feature
mapping.

The subsequent hidden layers use `omega_0 = hidden_omega_0`, a
constructor argument defaulting to `2.0`. This is deliberately
different from the first layer's fixed `30.0` and, being an
ordinary argument rather than a hardcoded constant, can be swept in
an ablation study.

#### Input scaling
The standard SIREN initialisation (see `SineLayer`) is
calibrated for roughly unit-scale inputs: the first layer's weights
are drawn from `[-1/in_features, 1/in_features]`, which combined
with `omega_0=30` assumes the pre-activation `Wx` stays of
order 1. This project's `mu` domain is `[-4t, 4t]` rather than
`[-1, 1]`, so `x` is divided by `input_scale` (default
`4.0`) before it reaches the first SIREN layer, bringing it back
into the scale the initialisation expects. Without this rescaling, an input
domain of `mu` in `[-4, 4]` combined with the first layer's `omega_0 = 30`
drives the first sine activation through dozens of oscillation cycles at
initialisation, well outside the regime the SIREN scheme was designed for.

#### Dual prediction heads
After the shared SIREN backbone produces a feature vector of dimension
`hidden_features`, two independent linear projections produce the
required spectral quantities.

The energy head maps

$$
\mathbb{R}^{\texttt{hidden\_features}} \to \mathbb{R},
$$

producing a scalar prediction `E_pred` for the target energy.

The eigenvector head maps

$$
\mathbb{R}^{\texttt{hidden\_features}} \to \mathbb{R}^{2N},
$$

producing the predicted BdG eigenvector `Psi_pred`. For the default
Kitaev-chain configuration of N = 20 sites, the BdG Hamiltonian has
dimension 2N = 40, which is why the current implementation uses an
output dimension of 40.

#### Eigenvector normalisation
Eigenvectors have an arbitrary overall scale, so a predicted
eigenvector must be constrained before it can be compared with the
normalised eigenvectors obtained from exact diagonalisation.

The model therefore applies an explicit L2 normalisation:

$$
\Psi_\mathrm{pred} \to \Psi_\mathrm{pred} / \lVert \Psi_\mathrm{pred} \rVert_2 .
$$

This constrains the predicted eigenvector to unit Euclidean norm and
removes the arbitrary amplitude degree of freedom. It does not,
however, remove the sign ambiguity of an eigenvector: both `Psi` and
`-Psi` represent the same physical eigenstate.

The normalisation is therefore a constraint on the representation of
the eigenvector rather than an additional physical assumption.

#### Energy non-negativity
The target quantity, the lowest non-negative eigenvalue of the BdG
Hamiltonian, is by construction non-negative (see
`kitaev.analytical.KitaevChainHamiltonian.build`). Unlike
`PinnedFSMLoss`, which only *softly* encourages a non-negative
Rayleigh quotient via an annealed penalty, this model enforces
non-negativity architecturally: the raw energy-head output is
passed through a softplus,

$$
E_\mathrm{pred} = \mathrm{softplus}_\beta(\text{raw output}), \qquad \beta = \texttt{energy\_softplus\_beta},
$$

so `E_pred` can never be negative regardless of what the network
has learned so far. Softplus rather than ReLU specifically, because
a large fraction of this domain (the entire topological phase) has
a true target of `E == 0`: ReLU's derivative is exactly zero for
every negative pre-activation, so once the raw output drifts
negative in that region (which is most of the time, since zero is
the target) gradient descent would have no signal to correct it.
Softplus remains smooth and keeps a non-vanishing gradient
(`sigmoid(raw_output)`) throughout, consistent with the rest of
this architecture's preference for smooth, differentiable
constraints over ones with dead zones or kinks. A higher
`energy_softplus_beta` approaches ReLU more closely (a sharper transition
near zero) while remaining smooth everywhere.

#### Initialisation
The SIREN backbone is assumed to perform its own layer-specific
initialisation following the SIREN prescription.

The two output heads are ordinary linear layers. Their weights are
initialised using

$$
b = \sqrt{6 / \texttt{hidden\_features}} \,/\, \texttt{hidden\_omega\_0},
$$

i.e. the same frequency used by the hidden SIREN layers. This
preserves the SIREN-style scaling associated with the hidden-layer
frequency, while the heads themselves remain linear prediction layers.

### SirenPINNDualHead.forward

The input is first transformed by the shared SIREN backbone. The
resulting feature representation is then passed independently to
the energy and eigenvector heads.

The energy head produces a scalar prediction for each input sample,
while the eigenvector head produces a 40-dimensional prediction
corresponding to the 40-dimensional BdG eigenvector of the default
20-site Kitaev chain.

The eigenvector prediction is subsequently normalised to unit L2
norm:

$$
\Psi_\mathrm{pred} = \Psi_\mathrm{pred} / \lVert \Psi_\mathrm{pred} \rVert_2 .
$$

This ensures that the predicted eigenvector has the same norm
convention as a conventionally normalised eigenvector obtained
from exact diagonalisation.

The energy prediction is passed through a softplus so it can
never be negative (see Energy non-negativity above), and, before reaching the SIREN backbone, `x` is
divided by `self.input_scale` to bring it to the roughly
unit scale the SIREN initialisation is calibrated for (see
`input_scale` in `__init__`).

### SemiSupervisedLoss

Intended for a dual-head model (e.g. `SirenPINNDualHead`) that
predicts both an energy `E_pred` and an eigenvector `psi_pred`
for each mu. `mu` is expected to be the concatenation of a
labelled block followed by a label-free block: the first
`energy.shape[0]` rows have known `(E, psi)` targets, and
any remaining rows do not. The physics residual terms are evaluated
over the *entire* batch, since they require no ground truth, while
the data terms are restricted to the labelled rows only.

The four terms, following the semi-supervised formulation this
project's exploratory notebooks converged on, are:

$$
L = L_E + L_\psi + w_\mathrm{phys} \left( L_\mathrm{res} + L_\mathrm{ph} \right).
$$

| Term | Definition |
|---|---|
| $L_E$ | MSE between the predicted and exact energy, on the labelled rows. |
| $L_\psi$ | MSE between the predicted and exact eigenvector, on the labelled rows, with $\psi$'s sign aligned to $\psi_\mathrm{pred}$'s per row before the comparison. An eigenvector is only defined up to an overall sign, and nothing else in this loss breaks that ambiguity, so this term must. |
| $L_\mathrm{res}$ | Mean squared Schrödinger residual, $H(\mu)\psi_\mathrm{pred} - E_\mathrm{pred}\psi_\mathrm{pred}$, over all rows. |
| $L_\mathrm{ph}$ | Mean squared particle-hole symmetry residual: the same residual re-evaluated on $\Xi\psi_\mathrm{pred}$ at energy $-E_\mathrm{pred}$, over all rows. |

Early in training, the dual-head model's own $E_\mathrm{pred}$ and
$\psi_\mathrm{pred}$ are close to random, so the physics residual terms
(which are computed *from those predictions*, not from ground truth) are an
unreliable, potentially actively misleading signal. `physics_weight`
therefore anneals from 0.01 up to 1.0 over `anneal_duration` epochs (the
mirror image of `PinnedFSMLoss`'s `pin_weight` schedule), so the model first
locks onto the labelled data before the physics constraints are weighted at
full strength. $L_E$ and $L_\psi$ are left unweighted throughout, since they
are exact ground truth wherever they are available at all.

A batch without labels, `(mu,)`, drops the two data terms, leaving a pure
label-free physics loss usable on an unsupervised-only batch.
