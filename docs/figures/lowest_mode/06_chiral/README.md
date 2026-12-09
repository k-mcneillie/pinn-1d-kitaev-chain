# Chiral

## Notation

| Term | Definition |
| --- | --- |
| $\mu$, $s$ | Chemical potential and input scale. The network evaluates $\lvert\mu\rvert/s$ once. |
| $(\widetilde u,\widetilde v)$ | Raw split head output. |
| $(u_0,v_0)$ | Independently normalised vectors before reflection, using $\mathcal N_2(z)=z/\max(\lVert z\rVert_2,10^{-12})$. |
| $D$, $R$ | $D_{nn}=(-1)^n$ for zero-based site index $n$ and chiral reflection $R(u,v)=(-Du,Dv)$. |
| $(u,v)$ | Final native chiral pair after conditional reflection. |
| $h(\mu)$, $v_\star$ | Chiral block at the original potential and the right vector after branch resolution. |
| $(E,\psi)$ | Energy and reconstructed BdG candidate returned by the adapter. |

## Implementation

- The original sign of $\mu$ bypasses the network and selects reflection
  after normalisation. At $\mu=0$, the pair follows the unreflected path.
  Continuity at zero requires the pair there to be invariant under $R$.
- The dashed box uses the same branch rule, reconstruction and chiral
  notation as the [symmetrised model](../05_chiral_symmetrised/README.md).

[Chiral forward pass](../../../../src/siren_lowest/models/siren_chiral.py) ·
[BdG adapter](../../../../src/siren_lowest/models/chiral_adapter.py)
