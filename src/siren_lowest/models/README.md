# siren_lowest.models

The SIREN models of the four-model study, each predicting the lowest
non-negative BdG eigenpair of the Kitaev chain at a chemical potential `mu`,
and the adapters that present them as `kitaev.EigenpairModel`s.

## Public API

| Name | What it is | File |
|---|---|---|
| `SirenPINN` | SIREN returning a unit-norm `2N` Nambu eigenvector (models 1 and 2) | `siren_single.py` |
| `RayleighEnergyAdapter` | Presents a `psi`-only model as an `EigenpairModel`, with the Rayleigh-quotient energy | `siren_single.py` |
| `SirenPINNNambuFolded` | `SirenPINN` with the `mu`-parity folded into the architecture (model 3) | `siren_folded.py` |
| `SirenPINNChiral` | SIREN returning the smallest singular pair `(u, v)` of the chiral block (model 4) | `siren_chiral.py` |
| `ChiralToBdGAdapter` | Presents a `SirenPINNChiral` as an `EigenpairModel` | `siren_chiral.py` |
| `SirenPINNChiralSymmetrised` | `SirenPINNChiral` with the structural model's symmetrised fold; an ablation control, not a study model | `siren_chiral_symmetrised.py` |

## How it fits

- Imports: `torch`, `kitaev` (`Problem`, `EigenpairModel`,
  `kitaev.analytical`) and `trainkit.nn` (the SIREN layers).
- Imported by: the losses' tests, `siren_lowest`'s root, the experiment
  recipes and the notebooks. A model returns raw network outputs; its
  matched loss in `siren_lowest.losses` and its adapter turn them into
  physics.

## Run

```bash
python -m siren_lowest.models.siren_single   # SirenPINN and its Rayleigh-quotient adapter
python -m siren_lowest.models.siren_folded   # the structural fold: psi(-mu) from psi(mu)
python -m siren_lowest.models.siren_chiral   # SirenPINNChiral and its BdG adapter
python -m siren_lowest.models.siren_chiral_symmetrised  # the fold-matched chiral control
```

## Design notes

### Output widths

`SirenPINN` and `SirenPINNNambuFolded` take `n_sites` as their output width,
the full BdG dimension $2N$ (even, for the folded model). `SirenPINNChiral`
and `SirenPINNChiralSymmetrised` take the physical site count $N$, since
their heads produce two $N$-vectors $(u, v)$. A `Problem`'s `n_sites` is
always $N$.

### SirenPINN

This model represents a continuous surrogate for the eigenvector
structure of the Kitaev-chain Bogoliubov-de Gennes (BdG) Hamiltonian.
Rather than diagonalising the Hamiltonian explicitly for every value
of the chemical potential, the network learns a mapping from the
scalar control parameter `mu` to the corresponding BdG eigenvector.

The architecture consists of a shared SIREN feature extractor followed
by a single prediction head:

```text
mu -> SIREN backbone -> shared features -> eigenvector head -> Psi(mu)
```

The SIREN backbone learns a continuous latent representation of the
underlying spectral problem, while the eigenvector head maps this
representation directly into the BdG vector space.

#### SIREN backbone
The backbone uses sinusoidal representation layers rather than the
conventional ReLU or tanh activations. A SIREN layer has the form

$$
y = \sin\!\big(\omega_0 (W x + b)\big),
$$

where $\omega_0$ controls the frequency of the sinusoidal activation.

The losses of this thread are algebraic eigen-residuals; none of them
differentiates the network with respect to `mu`. The SIREN is chosen for
its representation instead. A sine network is a smooth function of `mu`,
and with a large first-layer frequency it is less subject than a ReLU or
tanh network to spectral bias, the tendency to fit low frequencies first,
so it can represent the sharp change of the eigenvector near
`|mu| = 2t`.

The first layer uses `omega_0 = 30`. This follows the standard SIREN
construction, where a relatively large first-layer frequency allows the
network to represent high-frequency structure in the input-to-feature
mapping.

The subsequent hidden layers use `omega_0 = hidden_omega_0`, a
constructor argument defaulting to `1.0`. This is deliberately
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
into the scale the initialisation expects.

Without this rescaling, an input domain of `mu` in `[-4, 4]` combined with
the first layer's `omega_0 = 30` drives the first sine activation through
dozens of oscillation cycles at initialisation, well outside the regime the
SIREN scheme was designed for. Override `input_scale` if a different physical
domain is used.

#### Eigenvector prediction head
After the shared SIREN backbone produces a feature vector of dimension
`hidden_features`, a single linear projection maps this representation
into the BdG eigenvector space.

The eigenvector head maps

$$
\mathbb{R}^{\texttt{hidden\_features}} \to \mathbb{R}^{\texttt{n\_sites}},
$$

producing the predicted BdG eigenvector `Psi_pred`.

The value of `n_sites` determines the output dimensionality supplied
to the model. For the default Kitaev-chain configuration of N = 20
sites, the BdG Hamiltonian has dimension 2N = 40, so the model should
be instantiated with `n_sites=40` when predicting the full BdG
eigenvector.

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

#### Initialisation
The SIREN backbone is assumed to perform its own layer-specific
initialisation following the SIREN prescription.

The output head is an ordinary linear layer. Its weights are
initialised using

$$
b = \sqrt{6 / \texttt{hidden\_features}} \,/\, \texttt{hidden\_omega\_0},
$$

i.e. the same frequency used by the hidden SIREN layers. This
preserves the SIREN-style scaling associated with the hidden-layer
frequency, while the head itself remains a linear prediction layer.

### SirenPINN.forward

The input is first transformed by the shared SIREN backbone. The
resulting feature representation is then passed to the eigenvector
prediction head.

The eigenvector head produces an `n_sites`-dimensional prediction
corresponding to the target BdG eigenvector.

The eigenvector prediction is subsequently normalised to unit L2
norm:

$$
\Psi_\mathrm{pred} = \Psi_\mathrm{pred} / \lVert \Psi_\mathrm{pred} \rVert_2 .
$$

This ensures that the predicted eigenvector has the same norm
convention as a conventionally normalised eigenvector obtained
from exact diagonalisation.

Before reaching the SIREN backbone, `x` is divided by
`self.input_scale` to bring it to the roughly unit scale the
SIREN initialisation is calibrated for (see `input_scale` in
`__init__`).

### RayleighEnergyAdapter

`SirenPINN` returns a single `2N`-component Nambu-basis
eigenvector; the project's evaluation and plotting utilities
(`analysis.visualisation`) and `BdGEvaluationProbe`
expect a model that returns `(E_pred, psi_pred)`. This wrapper
bridges the two, the Nambu-basis analogue of
`siren_lowest.models.ChiralToBdGAdapter`:

- `psi_pred` is `model(mu)` unchanged, already unit norm.
- `E_pred` is the Rayleigh quotient
  `E_R = psi^T H(mu) psi` with `H(mu)` from
  `kitaev.analytical.bdg_block_batched`, the same energy estimate
  `siren_lowest.losses.PinnedFSMLoss` forms internally.

Unlike `ChiralToBdGAdapter`, `E_R` is returned **signed** and
no branch canonicalisation is applied: `SirenPINN` +
`PinnedFSMLoss` has only the soft
`loss_pin` term selecting `E_R >= 0`, not an architectural
guarantee, so a sign flip or a particle/hole swap in the trivial phase
is a genuine property of the baseline model rather than a gauge to be
removed here. Consumers that want a non-negative energy (the probe, the
energy sweep) take the absolute value themselves.

### SirenPINNNambuFolded

This model works in the full `2N` Nambu basis, exactly like
`siren_lowest.models.SirenPINN`, but bakes the Kitaev chain's
`mu -> -mu` reflection symmetry into the forward pass so that the
predicted spectrum is even in `mu` by construction rather than by
training. It is the middle rung of the project's unsupervised study,
between the soft-constraint baseline (`SirenPINN` +
`PinnedFSMLoss`) and the chiral reduction
(`SirenPINNChiral` + `ChiralFSMLoss`).

```text
mu -> SIREN backbone -> shared features -> psi head -> psi(mu) in R^2N
```

#### The reflection operator
Let `D = diag((-1)^n)` act on an `N`-vector and, for a Nambu vector
`psi = (p, h)` (particle block `p`, hole block `h`, each `R^N`),
define

$$
\Gamma \psi = (-D h,\ -D p).
$$

`Gamma = -(tau_x (x) D)` is real, symmetric, orthogonal and involutory
(`Gamma^2 = I`), and it implements the exact BDI reflection

$$
\Gamma H(\mu) \Gamma = H(-\mu)
$$

of the batched BdG Hamiltonian (the Nambu-basis form of the chiral
block's `h(-mu) = -D h(mu) D`). It depends on neither `t` nor
`Delta`, so this model takes no `hopping` / `pairing` arguments.

#### The symmetrised backbone
With `g` the raw backbone-plus-head map, the forward pass returns

$$
\psi(\mu) = \mathrm{normalise}\!\left( \tfrac12 \left[ g(\mu) + \Gamma g(-\mu) \right] \right).
$$

Since $\Gamma^2 = I$ and `F.normalize` commutes with the orthogonal
`Gamma`, this satisfies `psi(-mu) = Gamma psi(mu)` **exactly**, and
hence

$$
E_R(-\mu) = \psi(-\mu)^T H(-\mu)\, \psi(-\mu)
           = \psi(\mu)^T \Gamma H(-\mu) \Gamma\, \psi(\mu)
           = \psi(\mu)^T H(\mu)\, \psi(\mu) = E_R(\mu)
$$

for the Rayleigh-quotient energy. Training therefore only needs to cover
`mu >= 0`; the negative half is a fixed linear image. The cost is two
backbone evaluations per forward pass, negligible at `N = 20`.

#### Structural guarantees
- `||psi|| = 1` (explicit L2 normalisation of the symmetrised output).
- `psi(-mu) = Gamma psi(mu)` and hence `E_R(-mu) = E_R(mu)`, exactly.

Left to the loss (`NambuFSMLoss`): that
`psi` is an eigenvector at all; the `+-E` branch (a global gauge
under `psi -> Xi psi`, fixed at evaluation by sign-alignment to the
reference, not by a penalty); and, in the topological phase, which
vector of the two-dimensional near-zero Majorana manifold is returned.

#### The `mu = 0` point
`SirenPINNChiral` folds by feeding `|mu|` to its backbone, which puts a
kink in its input at `mu = 0`. The backbone here sees `mu` itself, so
`psi` is smooth through `mu = 0`, and the fold forces
`psi(0) = normalise( 0.5 (I + Gamma) g(0) )`, the projection onto the
`+1` eigenspace of the orthogonal `Gamma`. Sampling `mu` down to `0.0` is
therefore valid; no epsilon exclusion is needed. The only degenerate
case is the measure-zero event that `g(0)` lands entirely in
`ker(Gamma + I)`, guarded by the `eps` in `F.normalize`.

#### SIREN backbone
Sinusoidal representation layers `y = sin(omega_0 (W x + b))` give a
map that is smooth in `mu` and less subject to spectral bias than a ReLU
or tanh network (see SirenPINN, SIREN backbone); no loss differentiates
with respect to `mu`. The first layer uses `omega_0 = 30` (standard
SIREN); hidden layers use `hidden_omega_0`.

#### Input scaling
`x` is divided by `input_scale` (default `4.0`, matching
`|mu| <= 4 t`) before the first SIREN layer, bringing it to the
roughly unit scale the SIREN initialisation expects.

### SirenPINNChiral

This model works in the Majorana basis, where the chiral (BDI) symmetry
of the real Kitaev chain block-diagonalises the `2N`-dimensional
Bogoliubov-de Gennes (BdG) problem into a single real `N x N`
tridiagonal operator `h(mu)` (see
`kitaev.analytical.chiral_block`). The BdG single-particle
spectrum is exactly `{+-lambda_k}`, the singular values of `h(mu)`,
so the `+-E` pairing, the particle-hole partner relation, and unit
normalisation are all structural rather than penalised.

The network maps the chemical potential to the left/right singular
vectors of the *smallest* singular value of `h(mu)`:

```text
mu -> SIREN backbone -> shared features -> psi head -> (u(mu), v(mu))
```

with `u, v` in `R^N`. The associated energy is not an output: it is
the Rayleigh quotient `lambda_R(mu) = u(mu)^T h(mu) v(mu)`, evaluated
by the loss, exactly as `siren_lowest.losses.PinnedFSMLoss`
computes a Rayleigh quotient in place of an energy head.

#### Structural guarantees
- `||u|| = ||v|| = 1` (explicit L2 normalisation of each head half), so
  the reconstructed BdG eigenvector `psi = ((u + v) / 2, (u - v) / 2)`
  is automatically unit-norm and its `-E` partner is the particle/hole
  block swap `Xi psi`.
- The energy is a singular value, the Rayleigh quotient
  `lambda_R = u^T h(mu) v`, not a network output, so no softplus and
  no pinning penalty are needed. The training loss is invariant under
  `(u, v) -> (u, -v)`, which negates `lambda_R` and swaps `psi`
  with its `-E` partner, so the raw model may sit on either branch;
  `kitaev.analytical.resolve_singular_branch` (applied by
  `ChiralToBdGAdapter`) selects the `E >= 0` branch at
  reconstruction time.

#### Chemical-potential reflection
The chiral block obeys `h(-mu) = -D h(mu) D` with
`D = diag((-1)^n)`, so the spectrum is even in `mu` and the singular
vectors transform as `u(-mu) = -D u(mu)`, `v(-mu) = D v(mu)`. The
forward pass exploits this: only `|mu|` is fed to the backbone and the
fixed transform is applied for `mu < 0`. Training therefore only needs
to cover `mu >= 0`.

#### The `mu = 0` point
What happens at `mu = 0` depends on the parity of `N`. The code's `D`
is `(-1)^n` with `n` counted from 0, so `D = -1` on the odd indices.
At `mu = 0` the block has a zero diagonal and couples only neighbouring
sites, so it maps even-index components to odd-index ones and back.

- Even `N`: `h(0)` is non-singular and `sigma_1(0) > 0`. At `N = 20`,
  `t = 1`, `Delta = 0.5`, `sigma_1(0) = 2.26e-5`, a local maximum of
  the oscillating envelope (`sigma_1(0.1) = 7.9e-6`). The exact `u(0)`
  lies entirely on the odd indices and `v(0)` on the even ones, so
  `-D u(0) = u(0)` and `D v(0) = v(0)`: the fold is continuous at
  `mu = 0`.
- Odd `N`: there are `(N + 1) / 2` even indices and `(N - 1) / 2` odd
  ones, so `h(0)` is singular and `sigma_1(0) = 0`. Both `u(0)` and
  `v(0)` lie on the even indices, so the fold flips the sign of `u`
  across `mu = 0`. The flip is harmless: `(u, v) -> (-u, v)` swaps
  `psi` with `-Xi psi`, the other member of a pair that is exactly
  degenerate there, and leaves `|E(mu)|` and the pair density unchanged.

The folded-spectrum gradient vanishes where `sigma_1` does. For even `N`
these points are in the interior: at `N = 20` they lie near
`mu = 0.129, 0.385, 0.633, 0.866, 1.08, 1.27, 1.43, 1.56, 1.66` and
`1.71` (in units of `t`), and none is at `mu = 0`. Every default `N` of
the system-size sweep is even.
`tests/kitaev/analytical/test_mu_zero_parity.py` pins the parity facts,
and `tests/siren_lowest/models/test_siren_chiral.py` checks them
against the model's own `D`.

Feeding `|mu|` to the backbone makes the network's features non-smooth
at `mu = 0`, even where the exact singular vectors are smooth. This is a
plausible cause of a residual bump near `mu = 0`; it is a hypothesis and
has not been tested. `SirenPINNNambuFolded` has no such kink, because it
symmetrises `g(mu) + Gamma g(-mu)` with the backbone fed `mu` itself. A
symmetrised backbone `f_sym(mu) = 0.5 (f(mu) + T[f(-mu)])` would remove
the kink here and is out of scope for this model.

#### SIREN backbone
Sinusoidal representation layers `y = sin(omega_0 (W x + b))` give a
map that is smooth in `mu` and less subject to spectral bias than a ReLU
or tanh network (see SirenPINN, SIREN backbone); no loss differentiates
with respect to `mu`. The first layer uses `omega_0 = 30` (standard
SIREN); hidden layers use `hidden_omega_0`.

#### Input scaling
The SIREN initialisation is calibrated for roughly unit-scale inputs.
The absolute chemical potential `|mu|` is divided by `input_scale`
(default `4.0`, matching the `mu` in `[0, 4 t]` training domain)
before it reaches the first SIREN layer.

### ChiralToBdGAdapter

`SirenPINNChiral` returns a singular pair `(u, v)` of the
`N x N` chiral block `h(mu)`. The project's evaluation and plotting
utilities (`analysis.visualisation`) instead expect a model that
returns `(E_pred, psi_pred)` with `psi_pred` a `2N` BdG
eigenvector in the Nambu basis. This wrapper bridges the two so the
existing sweeps work unchanged:

- `E_pred` is the Rayleigh-quotient singular value
  `lambda_R = u^T h(mu) v`, canonicalised onto the `+lambda` branch
  by `kitaev.analytical.resolve_singular_branch` so that it is
  non-negative wherever the branch is well defined. This also fixes the
  particle/hole assignment of `psi_pred`, which is otherwise free to
  flip with `mu` because the training loss is invariant under
  `(u, v) -> (u, -v)`.
- `psi_pred = ((u + v) / 2, (u - v) / 2)` (particle block, hole
  block), which is unit-norm by construction (see
  `kitaev.analytical.reconstruct_bdg_eigenvector`).

### SirenPINNChiralSymmetrised

An ablation control for the four-model study, not a study model. The
structural Nambu model (`SirenPINNNambuFolded`) and the chiral model
(`SirenPINNChiral`) differ in more than the basis: the chiral model folds
`mu -> -mu` by feeding `|mu|` to the backbone and switching the output with
`torch.where`, the structural model by a smooth symmetrised projection.
This class keeps the chiral basis, heads, normalisation and loss
(`ChiralFSMLoss`) and swaps in the structural model's fold, so a comparison
against `SirenPINNNambuFolded` changes the basis alone. It subclasses
`SirenPINNChiral` and overrides only `forward`, so `ChiralToBdGAdapter`
presents it unchanged.

#### The reflection and its sign
The chiral block obeys $h(-\mu) = -D\,h(\mu)\,D$ with
$D = \mathrm{diag}((-1)^n)$. If $h(\mu) v = \sigma u$, then
$h(-\mu)(D v) = -D h(\mu) v = \sigma (-D u)$, so $(-D u, D v)$ is a singular
pair of $h(-\mu)$ with the same non-negative $\sigma$. The reflection is
therefore

$$
R(u, v) = (-D u,\ D v),
$$

the sign convention of `SirenPINNChiral`'s fold ($u(-\mu) = -D u(\mu)$,
$v(-\mu) = D v(\mu)$). $R$ is real, orthogonal and involutory, and acts on
each half separately. Under the Nambu reconstruction
$\psi = ((u + v)/2,\ (u - v)/2)$ it is exactly the structural model's
$\Gamma \psi = (-D h,\ -D p)$, $\Gamma = -(\tau_x \otimes D)$, so the two
models impose the same reflection.

#### The symmetrised forward pass
With $g = (g_u, g_v)$ the raw backbone-plus-head map, evaluated at the
signed $\mu / s$ ($s$ = `input_scale`),

$$
(u, v)(\mu) = \mathrm{normalise}_{u, v}\!\left( \tfrac12 \left[ g(\mu) + R\, g(-\mu) \right] \right),
$$

with each half L2-normalised on its own. Since $R^2 = I$ and $R$ commutes
with the per-half normalisation, $(u, v)(-\mu) = R\,(u, v)(\mu)$ exactly,
so the Rayleigh quotient $u^\top h(\mu) v$ is even in $\mu$. Unlike the
`|mu|` fold, $u$ and $v$ are continuous through $\mu = 0$, where they are
projected onto the $+1$ eigenspace of $R$: $u(0)$ onto the odd sites and
$v(0)$ onto the even sites.

#### Even `N` only
At $\mu = 0$, $h(0)$ maps each sublattice onto the other. For even $N$ the
true smallest singular pair lies in the $+1$ eigenspace of $R$ ($u$ on the
odd sites, $v$ on the even ones; checked numerically for every even
$N \le 58$ and $\Delta / t \in \{0.1, 0.3, 0.5, 0.8, 1.0, 1.5\}$), so the
projection keeps it. For odd $N$, $\sigma_1(0) = 0$ and the pair has
$D u = u$, $D v = v$, so $R(u, v) = (-u, v)$: the pair is in neither
eigenspace, and the projection removes $u$ entirely, since $u$ sits on the
even sites where $-D = -1$. The per-half normalisation then has nothing
left to normalise, and $u(0)$ is forced onto the wrong sublattice. The
structural model escapes through the $\Gamma$-even zero mode
$(v, -v)/\sqrt{2}$, a mixture of the two degenerate zero modes, but in the
chiral basis that mode has $u = 0$, which the per-half normalisation
forbids. The constructor therefore rejects odd `n_sites`. The study and both
experiment scripts run at even $N$.

#### What still differs from `SirenPINNNambuFolded`
The basis and what comes with it: two $N$-vector halves normalised
separately ($\lVert u \rVert = \lVert v \rVert = 1$) against one normalised
$2N$-vector, and `ChiralFSMLoss` against `NambuFSMLoss`. The SIREN width and
depth, the sampling (`HALF_REGIONS`, from $0.01t$) and the schedule are
shared; the preset `ChiralSymmetrised` takes `Structural`'s AdamW budget.
