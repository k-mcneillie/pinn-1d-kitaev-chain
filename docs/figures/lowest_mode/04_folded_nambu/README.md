# Folded Nambu

## Notation

| Term | Definition |
| --- | --- |
| $\mu$, $s$, $N$ | Chemical potential, input scale and number of lattice sites. |
| $a_+$, $a_-$ | Raw $2N$-component outputs of the same SIREN backbone and head at $+\mu/s$ and $-\mu/s$. |
| $p,q$ | Particle and hole blocks of a Nambu vector, each of length $N$. |
| $D$, $\Gamma$ | Alternating sign matrix $D_{nn}=(-1)^n$ for $n=0,\ldots,N-1$ and Nambu reflection $\Gamma(p,q)=(-Dq,-Dp)$, which maps $H_{\mathrm{BdG}}(\mu)$ to $H_{\mathrm{BdG}}(-\mu)$. |
| $R_N$ | Reflection used by the fold: $R_N=\Gamma$ for even $N$ and $R_N=D\oplus D$, $(p,q)\mapsto(Dp,Dq)$, for odd $N$. $D\oplus D=-\Gamma\tau_x$ maps $H_{\mathrm{BdG}}(\mu)$ to $-H_{\mathrm{BdG}}(-\mu)$. |
| $\widetilde\psi$, $\psi$ | Projected spinor and normalised native model output. |
| $\mathcal N_2(z)$ | $z/\max(\lVert z\rVert_2,10^{-12})$, applied across all $2N$ components. |
| $H_{\mathrm{BdG}}(\mu)$, $E$ | Bogoliubov–de Gennes Hamiltonian at the original potential and signed Rayleigh readout. |

## Implementation

- The forward pass starts at $\mu$ and ends at $\psi$. The two
  evaluations reuse the exact same weights.
- Reflecting the opposite-sign prediction before averaging enforces
  $\psi(-\mu)=R_N\psi(\mu)$. The parity of $N$ selects $R_N$ because
  $\det h(-\mu)=(-1)^N\det h(\mu)$ (footnote of the figure).
- The dashed evaluation adapter returns $(E,\psi)$. The training
  objective uses the squared $H_{\mathrm{BdG}}\psi$ and
  $H_{\mathrm{BdG}}\psi-E\psi$ residuals.

[Folded forward pass](../../../../src/siren_lowest/models/siren_folded.py) ·
[Rayleigh adapter](../../../../src/siren_lowest/models/siren_single.py) ·
[Loss](../../../../src/siren_lowest/losses/nambu.py)
