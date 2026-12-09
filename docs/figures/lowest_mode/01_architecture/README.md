# General architecture

## Notation

| Term | Definition |
| --- | --- |
| $\mu$, $B$ | Chemical potential and batch size. The input has shape $B\times1$. |
| $x$, $s$ | Routed potential and input scale. Each network evaluation receives $x/s$. |
| $T_{\mathrm{in}}$ | Model-specific routing from $\mu$ to the potential used for a network evaluation. |
| $N$, $d$, $L$ | Chain length, SIREN feature width and number of sine layers after the first layer. |
| $t$, $\Delta$ | Fixed hopping and pairing amplitudes of the chain. |
| SIREN | Sinusoidal representation network. |
| $W$, $b$, $z$, $\omega$ | Layer weights, bias, input features and sine frequency multiplier. |
| $\omega_0$, $\omega_{\mathrm{h}}$ | First-layer and hidden-layer frequency multipliers. |
| $(E,\psi)$ | Energy and Bogoliubov–de Gennes (BdG) candidate state returned by the evaluation adapter. |

## Implementation

- The input routing uses both signs for the symmetrised models and the
  absolute value for the one-evaluation chiral model. The study scale is
  $s=4$ in units where $t=1$.
- The study presets use $d=64$, $L=2$, $\omega_0=30$ and
  $\omega_{\mathrm{h}}=1$. The sine layers use SIREN initialisation.
  The affine amplitude head produces $2N$ real values.
- The models apply a chemical-potential reflection and use
  $\mathcal N_2(z)=z/\max(\lVert z\rVert_2,10^{-12})$.
  The representation determines the normalisation axis and the order
  of reflection and normalisation.
- The dashed box denotes a deterministic BdG evaluation adapter. It
  obtains energy from the predicted state and the physical operator.

[Backbone and head initialisation](../../../../src/trainkit/nn/sine.py) ·
[Architecture defaults](../../../../src/siren_lowest/presets/interface.py)
