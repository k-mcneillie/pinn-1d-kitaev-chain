# Two-phase optimisation

## Notation

| Term | Definition |
| --- | --- |
| $\theta_0$, $\theta_\star$ | Initial and final values of the trainable backbone and head parameters. |
| $\mathcal L$ | Batch-averaged physics loss with folded-spectrum selection and a representation-specific consistency residual. |
| $\nabla_\theta\mathcal L$ | Gradient of the batch loss with respect to the network parameters. |
| AdamW | Adam with decoupled weight decay. |
| L-BFGS | Limited-memory BFGS, a quasi-Newton optimiser. |
| Collocation batch | A batch of chemical potentials at which the physical operator and loss are evaluated. |

## Implementation

- AdamW evaluates the loss and gradient once per fresh batch. The
  study clips the gradient norm at 1 and steps the cosine learning-rate
  scheduler each epoch.
- L-BFGS starts from the AdamW weights. Its closure recomputes the
  loss and gradient on a fixed pool during the strong-Wolfe line search.
- The study presets use 9,000 AdamW epochs for folded Nambu and chiral
  symmetrised and 12,000 for chiral. The L-BFGS phase uses 300 epochs.
- The validation pool measures held-out physics loss. An independent
  exact-diagonalisation probe uses a 240-point grid over $\mu/t\in[-4,4]$.

[Optimiser schedule](../../../../src/trainkit/two_phase.py) ·
[Gradient evaluation](../../../../src/trainkit/trainer.py) ·
[Study settings](../../../../src/siren_lowest/presets/defaults.py)
