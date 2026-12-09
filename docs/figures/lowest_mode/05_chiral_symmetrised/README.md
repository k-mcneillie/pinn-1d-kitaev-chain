# Chiral symmetrised

## Notation

| Term | Definition |
| --- | --- |
| $\mu$, $s$, $N$ | Chemical potential, input scale and number of lattice sites. |
| $a_+$, $a_-$ | Raw concatenated pairs from the same backbone and head at $+\mu/s$ and $-\mu/s$. |
| $D$, $R_N$ | $D_{nn}=(-1)^n$ for $n=0,\ldots,N-1$ and chiral reflection $R_N(u,v)=((-1)^{N+1}Du,Dv)$: $(-Du,Dv)$ for even $N$, $(Du,Dv)$ for odd $N$. It is the chiral form of the folded Nambu model's $R_N$. |
| $(\widetilde u,\widetilde v)$, $(u,v)$ | Projected and normalised pairs. Each vector has $N$ components. |
| $\mathcal N_2(z)$ | $z/\max(\lVert z\rVert_2,10^{-12})$, applied separately to the two projected vectors. |
| $h(\mu)$, $\lambda_R$ | Chiral block at the original potential and bilinear readout $\lambda_R=u^{\mathsf T}h(\mu)v$. |
| $v_\star$ | Right vector used by the adapter. It equals $-v$ if $\lambda_R<-10^{-3}$ and $v$ otherwise. |
| $(E,\psi)$ | Reconstructed BdG eigenpair estimate. |

## Implementation

- The model averages the direct and reflected branches before
  normalising each vector. This enforces $(u,v)(-\mu)=R_N(u,v)(\mu)$,
  so that $\lambda_R(-\mu)=(-1)^N\lambda_R(\mu)$.
- The native forward pass returns $(u,v)$. The dashed adapter resolves
  the energy branch and reconstructs the BdG spinor.
- The chiral objective uses $hv$ and $h^{\mathsf T}u$ for spectral
  selection and $hv-\lambda_Ru$, $h^{\mathsf T}u-\lambda_Rv$ for
  singular-pair consistency.

[Symmetrised forward pass](../../../../src/siren_lowest/models/siren_chiral_symmetrised.py) ·
[BdG adapter](../../../../src/siren_lowest/models/chiral_adapter.py) ·
[Loss](../../../../src/siren_lowest/losses/chiral.py)
