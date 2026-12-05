# trainkit.nn

The SIREN layers that every model in the project builds on.

## Public API

| Name | What it is | File |
|---|---|---|
| `SineLayer` | One sinusoidal-activation layer, `sin(omega_0 * (W x + b))` | `sine.py` |
| `siren_backbone` | The trunk: a first `SineLayer` at `omega_0 = 30`, then hidden layers | `sine.py` |
| `init_siren_head_` | Re-draws a linear output head with the hidden-layer bound, in place | `sine.py` |

## How it fits

- Imports: `torch` and `numpy` only.
- Imported by: the lowest-eigenpair models and the dual-head exploration
  (`siren_lowest`), the full-SVD model (`siren_spectrum`) and the DeepONet
  branch (`operators`). Kept outside the threads so that they share no code
  besides `kitaev` and `trainkit`.

## Run

```bash
python -m trainkit.nn.sine   # a trunk and a head: shapes, sine range, head bound
```

## Design notes

### SineLayer

A SIREN (SInusoidal REpresentation Network) replaces the usual ReLU or
tanh-style activation with a sine, $\sin(\omega_0 (W x + b))$. Unlike ReLU
networks, whose derivatives are piecewise constant, a sine activation is
infinitely differentiable and every derivative is itself a sinusoid. The
project's residual losses ($\lVert H\psi - E\psi \rVert^2$ and related
terms) are algebraic: none differentiates the network with respect to its
input $\mu$. What the project uses is the representation. A sine network is
a smooth function of its input, and with a large first-layer $\omega_0$ it
is less subject than a ReLU or tanh network to spectral bias, the tendency
to fit low frequencies first, so it can represent sharp features in $\mu$.

The frequency parameter $\omega_0$ scales the pre-activation before the sine
is applied. It controls how rapidly the layer's output can oscillate as a
function of its input, which in turn controls how sharp a feature the network
can represent (for example the steep, near-discontinuous change in edge-mode
localisation near the Kitaev chain's topological transition).

Standard SIREN design (Sitzmann et al., 2020) recommends a *high* $\omega_0$
(commonly 30) on the first layer only, with a lower $\omega_0$ (commonly close
to 1) on subsequent hidden layers. The first-layer value sets the frequency
spectrum available to the whole network, since a low first-layer $\omega_0$
restricts the range of frequencies later layers can compose into sharper
features. `siren_backbone` follows this: $\omega_0 = 30$ on the first layer
and `hidden_omega_0` on the rest.

The initialisation scheme differs for the first layer and later layers
precisely because of this $\omega_0$ scaling:

| Layer | Weights drawn from | Reason |
|---|---|---|
| first (`is_first=True`) | $U\left(-\tfrac{1}{n_\mathrm{in}},\ \tfrac{1}{n_\mathrm{in}}\right)$ | It sees the raw, un-rescaled input directly, so its initialisation does not need to account for $\omega_0$. |
| later (`is_first=False`) | $U\left(-\tfrac{\sqrt{6/n_\mathrm{in}}}{\omega_0},\ \tfrac{\sqrt{6/n_\mathrm{in}}}{\omega_0}\right)$ | A Kaiming/Glorot-style bound rescaled by $1/\omega_0$, compensating for $\omega_0$ multiplying the pre-activation. This keeps the distribution of activations stable across layers and stops the sine's output being driven into its saturating regions at initialisation. |

`init_weights` applies the bound in place under `torch.no_grad()`, since it
is a direct weight initialisation, not part of the autograd-tracked forward
pass.

### Output heads

`init_siren_head_` gives a model's linear output head the later-layer bound,
$b = \sqrt{6 / n_\mathrm{in}} / \omega_0$. It works in place, so a model with
several heads creates them all before initialising any, which fixes the order
of random draws for a seed.
