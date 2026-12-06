# operators.models

The operator models, each mapping a batch of parameter rows `(mu, pairing, N)`
to the unit-norm smallest singular pair `(u, v)` of the chiral block, and the
adapter that scores one as a `kitaev.EigenpairModel`.

## Public API

| Name | What it is | File |
|---|---|---|
| `ChiralDeepONet` | Branch over the parameters, trunk over the sites | `deeponet.py` |
| `ModifiedMLP` | The DeepONet's gated trunk network | `deeponet.py` |
| `ChiralFNO1d` | Fourier neural operator over the site axis | `fno.py` |
| `TwoScaleFNO1d` | A chain-scale and a site-scale FNO path, summed | `two_scale_fno.py` |
| `OperatorToBdGAdapter` | The operator's `(E, psi)` on one chain | `adapter.py` |
| `apply_mu_fold` | The exact `mu -> -mu` reflection of a pair | `fold.py` |

`fields.py` holds what the two FNOs share: their per-site input channels and
the map from an output field to a unit-norm pair.

## How it fits

- Imports: `torch`, `kitaev` (`EigenpairModel`, `kitaev.analytical`),
  `trainkit.nn` (the DeepONet branch) and the package's `layers`, `spectral`
  and `params`.
- Imported by: `operators.evaluation` (through the adapter), the package
  root, the notebooks and the tests.

## Run

```bash
python -m operators.models.deeponet       # unit-norm (u, v) for two chain lengths
python -m operators.models.fno
python -m operators.models.two_scale_fno
python -m operators.models.adapter        # the (E, psi) of an operator on one chain
python -m operators.models.fold           # the reflection is an involution
```

## Design notes

### The operator models

The models learn the map `(mu, pairing, N) -> (u, v)`, the left and right
singular vectors of the smallest singular value of the `N x N` chiral
block `h(mu; pairing, N)` (see `kitaev.analytical.chiral_block`). This
is the target of `siren_lowest.SirenPINNChiral`, extended from one
fixed chain to a family of chains. The architectures differ in how they
treat the chain length:

- `ChiralDeepONet` takes `N` as an input to its branch network and
  evaluates a learned continuous basis (its trunk) at the `N` sites. A new
  `N` is a new input value.
- `ChiralFNO1d` treats the site axis as the grid it operates on, so
  `N` is never an input. A new `N` is a new grid length.
- `TwoScaleFNO1d` does the same with two branches, one working in
  the normalised coordinate `n / (N - 1)` and one in site units, so that
  each of the target's two length scales is represented in the coordinate
  in which a longer chain is no extrapolation.

The chain's reflection `R : n -> N - 1 - n` gives `R h R = h^T`, so the
smallest pair satisfies `u = +-R v` exactly. The FNOs can impose it
(`tie_reflection`): they then predict `v` alone and set `u = R v`.
The sign is immaterial, since the losses, the energy `|u^T h v|` and the
reconstructed state are invariant under `u -> -u` up to the branch choice
that `kitaev.analytical.resolve_singular_branch` fixes.

Shared structure, as in `SirenPINNChiral`: `u` and
`v` are L2-normalised in the forward pass, the energy is the Rayleigh
quotient `u^T h v` (formed by the loss and by
`OperatorToBdGAdapter`, never by a network head), and the exact
reflection `h(-mu) = -D h(mu) D`, `D = diag((-1)^n)`, is applied in the
forward pass, so the network sees only `|mu|`.

Which half the network represents is a choice (`represent`). The bulk
symbol of `h`, `-mu - 2t cos k - 2i delta sin k`, has its smallest
modulus at `k = pi` for `mu > 0` and at `k = 0` for `mu < 0`. The
`mu > 0` pair therefore alternates in sign from site to site, while the
`mu < 0` pair is smooth (its dominant wavenumber is at most `pi / 2`).
`represent="negative"` lets the network produce the smooth pair and
obtains `mu > 0` by the reflection, which suits a network biased towards
low frequencies along the chain (a Fourier layer with truncated modes, a
smooth trunk). `"positive"` is the original convention of
`SirenPINNChiral`.

### ModifiedMLP

Two encoders $U = \tanh(X W_u + b_u)$ and $V = \tanh(X W_v + b_v)$ are
mixed into every hidden layer,
$H_{k+1} = (1 - Z_k) \odot U + Z_k \odot V$ with $Z_k = \tanh(H_k W_k + b_k)$.
The authors report it is markedly more accurate than a plain MLP for
physics-informed DeepONets, which they attribute to its resilience to
vanishing gradients. Glorot-normal weights, zero biases.

### ChiralDeepONet

An unstacked DeepONet with the split-branch treatment of several outputs
(Lu et al. 2022; DeepXDE's `split_branch`): one branch network maps
the parameters to `2p` coefficients, one trunk network maps a site to
`p` basis values, and each output is a coefficient-weighted sum of the
shared basis plus a learned bias,

$$
u_n = \sum_k b^u_k(\mu, \Delta, N)\, \tau_k(n; N) + b^u_0,
$$

and likewise `v` with the second half of the coefficients.

- **Branch:** a SIREN on `(|mu| / mu_scale, pairing, N / n_ref)`, the
  backbone of `SirenPINNChiral`. At a single
  `(N, pairing)` with a one-hot trunk (`p = N`, `tau_k(n) = [k = n]`)
  this model is exactly that chiral PINN, so the operator strictly
  generalises it.
- **Trunk:** a `ModifiedMLP` on per-site features
  `(n / (N - 1), n / n_ref, (N - 1 - n) / n_ref)`: the relative
  position and the distances to the two ends in units of `n_ref`
  sites. The Majorana end modes decay over a fixed number of sites, the
  trivial-phase mode over a fixed fraction of the chain, and these
  features expose both scales.

### ChiralFNO1d

The input is a field over the `N` sites with channels
`(|mu| / mu_scale, pairing, left-end indicator, right-end indicator)`,
plus the grid coordinate `n / (N - 1)` when `grid_embedding` is set
(the reference library's default positional embedding). The chain
length enters only as the length of this field.

The network is the reference FNO layout, an
`FNOStack1d`: a channel-MLP lift,
`n_layers` Fourier blocks with the optional local path, and a
channel-MLP projection to the output channels, `(u, v)`, or `v`
alone when `tie_reflection` is set.

Open boundaries. The FFT treats the latent field as periodic, which
would couple the chain's two ends and so the two Majorana end modes.
The latent field is therefore zero-padded symmetrically after the lift,
as the reference library's domain padding does, by
`max(ceil(padding_fraction * N), min_padding)` sites per side, and
cropped back before the projection. The padding is a buffer against
wrap-around, not a boundary condition: after the first block, biases and
skips make the padded region non-zero. The boundary information comes
from the two end-indicator channels.

Spectral basis. `mode_basis="index"` is the reference FNO, whose
weights are indexed by FFT bin; `"wavenumber"` defines them on
physical wavenumbers so that a weight means the same thing at every
chain length (see `SpectralConv1d`).
For operators applied across chain lengths, the wavenumber basis with
`grid_embedding=False` is translation-equivariant in site units away
from the ends.

### TwoScaleFNO1d

The smallest singular pair of `h` is exactly a sum of four
exponentials `z^n` at every `N`, and the exponentials come in two
kinds (post-v2 analysis in the findings record, a local note, not published):

- **site scale:** the Majorana end modes, and the sub-site boundary
  layers of the trivial phase, decay from each end over a fixed number
  of sites;
- **chain scale:** the trivial-phase standing wave has the wavenumber
  `~ pi / (N + 1)`, a fixed shape in `x = n / (N - 1)`.

Each kind has a coordinate in which a longer chain is no extrapolation,
and each branch works in one of them:

- the **chain branch** sees `(|mu|, pairing, x)` and uses the reference
  FNO's bin-indexed weights with padding proportional to `N` and no
  local path. In `x` a longer chain is a finer grid on the same
  domain, the refinement under which an FNO is discretisation-invariant
  (up to aliasing and the rounding of the padding to whole sites);
- the **site branch** sees `(|mu|, pairing, end indicators)` and uses
  wavenumber-basis weights, a kernel-3 local path and a fixed padding in
  sites. It is translation-equivariant in site units away from the
  ends. With `M` wavenumber nodes each spectral kernel is concentrated
  within about `2 (M - 1)` sites, a locality bias rather than a
  guarantee, since stacked blocks widen the receptive field.

No channel carries `N`, and the branches exchange no features, so
neither inherits the other's dependence on the chain length. Their
output fields are summed before normalisation. Either branch can be
switched off for ablations.
