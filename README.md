# Physics-Informed Neural Eigensolvers for the 1-D Kitaev Chain

[![CI](https://github.com/k-mcneillie/pinn-1d-kitaev-chain/actions/workflows/ci.yml/badge.svg)](https://github.com/k-mcneillie/pinn-1d-kitaev-chain/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/types-mypy-blue)](https://mypy-lang.org/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

A physics-informed neural network (PINN) [3, 4] learns the map from the chemical
potential $\mu$ to the lowest Bogoliubov–de Gennes (BdG) eigenpair of the
Kitaev chain [1], across its topological transition at $|\mu| = 2t$, from
physics residuals. The chain is exactly solvable, so every prediction is
checked against exact diagonalisation. The question is methodological: where
should a symmetry constraint live (in the loss, in the architecture, or in the
choice of basis) for a PINN to resolve a symmetry-protected degeneracy? The
project follows earlier numerical work on Majorana states in superconductors
[5].

![Predicted particle and hole site density of the lowest BdG mode versus mu, for five independently seeded runs of the chiral model, overlaid on exact diagonalisation](https://github.com/user-attachments/assets/da0dde8e-2331-4866-a426-8c4e05977a27)

*Site density of the lowest BdG mode against $\mu$: five independently seeded
runs of the chiral model overlaid on exact diagonalisation ($N = 20$,
$\Delta = 0.5t$). The seeds agree with the reference in both phases and
through the transition.*

## Key results

- **The degeneracy, not the network, is the obstacle.** In the topological
  phase the two Majorana end modes are nearly degenerate, and the
  folded-spectrum objective is flat across that two-dimensional subspace. The
  energy and the subspace are recovered by every model; the per-site
  eigenvector is not, and more sampling or a larger network does not help.
- **A symmetry-adapted basis resolves it.** A fixed rotation to the chiral
  basis of class BDI reduces the $2N \times 2N$ eigenproblem to the singular
  value decomposition of an $N \times N$ tridiagonal block. The degeneracy
  becomes a simple singular value, the eigenvector becomes determined, and the
  loss drops from four scheduled terms to two unweighted ones.
- **A common penalty is redundant.** The particle–hole penalty often added to
  BdG PINN losses equals the eigenvector residual it accompanies, in value and
  in gradient.

**Read more:** the [write-up](docs/Basis-Adapted%20Physics-Informed%20Neural%20Eigensolver%20for%20the%20Topological%201D%20Kitaev%20Chain.pdf)
(draft, December 2026) and the
[informal presentation](docs/Basis-Adapted%20Physics-Informed%20Neural%20Eigensolver%20for%20the%20Topological%201D%20Kitaev%20Chain%20-%20Informal%20Presentation.pdf)
(October 2026) give the derivations, the four-model comparison and the
quantitative results.

## Quick start

```bash
conda env create -f environment.yml   # Python 3.12, editable install, dev tools
conda activate pinn-ml-py3.12
just check-all                        # lint, types, import contracts, tests
```

Train a model with the study's defaults, overriding only what differs:

```python
from analysis import save_figures
from kitaev import Problem
from siren_lowest import Chiral  # or SemiSupervised, Nambu, Structural
from trainkit import train

run = train(Chiral())                                    # seed 0, study defaults
run = train(Chiral(Problem(n_sites=40)), seed=3, adam_epochs=500)
save_figures(run)                                        # the standard figures
```

Reproduce the studies (each run logs to its own folder under `results/logs/`):

```bash
python experiments/siren_lowest/four_model_comparison.py   # four models, five seeds
python experiments/siren_lowest/chiral_n_sweep.py          # system-size sweep
python experiments/siren_spectrum/chiral_svd_spectrum.py   # full-spectrum model
```

Every script takes `--journal prb` or `--journal ieee` for journal-sized
figures, the comparison and full-spectrum scripts take `--smoke` for a quick
check, and `--help` lists the rest.

## The four models

All four share a small sinusoidal representation network (SIREN) [2] backbone.
The energy is never a network output: it is the Rayleigh quotient of the
predicted state. The physics constraints move from the loss into the
architecture and then into the basis.

| # | Model | Preset | Notebook |
|---|---|---|---|
| 1 | Semi-supervised: a few exact labels plus physics residuals | `SemiSupervised` | [semi-supervised-fsm](notebooks/siren_lowest/semi-supervised-fsm.ipynb) |
| 2 | Nambu baseline: label-free, four-term penalty loss | `Nambu` | [nambu-fsm-baseline](notebooks/siren_lowest/nambu-fsm-baseline.ipynb) |
| 3 | Structural Nambu: redundant terms removed, $\mu$-parity in the architecture | `Structural` | [structural-nambu](notebooks/siren_lowest/structural-nambu.ipynb) |
| 4 | Chiral: SVD of the tridiagonal chiral block, two-term loss | `Chiral` | [chiral-pinn-experiment](notebooks/siren_lowest/chiral-pinn-experiment.ipynb) |

[`1d-kitaev-analytical.ipynb`](notebooks/kitaev/1d-kitaev-analytical.ipynb)
walks through the exact solution and the phase diagram.

## Repository layout

| Path | Contents |
|---|---|
| `src/kitaev/` | The chain: Hamiltonian, chiral reduction, exact reference, residuals |
| `src/trainkit/` | Generic two-phase trainer, samplers, SIREN layers, presets |
| `src/siren_lowest/` | The four models, their losses and presets |
| `src/siren_spectrum/` | The full-spectrum (all singular pairs) chiral model |
| `src/operators/` | Neural operators (FNO, DeepONet) over $(\mu, \Delta, N)$ |
| `src/analysis/` | Evaluation against exact diagonalisation, figures, interpretability |
| `experiments/` | The scripted studies |
| `notebooks/` | One notebook per model, plus analysis and animations |
| `tests/` | Mirrors `src/` and `experiments/`; run in CI |

Each package has its own README with the design rationale. `.importlinter`
enforces the layering: the physics core imports nothing above it, and nothing
imports `analysis`.

## Licence

The code is released under the [MIT licence](LICENSE). The write-up and the
presentation in `docs/` are not covered by it; all rights reserved.

## Citation

```text
McNeillie, K. (2026). Physics-Informed Neural Eigensolvers for the 1-D Kitaev
Chain. GitHub repository. https://github.com/k-mcneillie/pinn-1d-kitaev-chain
```

## References

[1] A. Yu. Kitaev, "Unpaired Majorana fermions in quantum wires",
Phys.-Usp. **44**, 131 (2001). [arXiv:cond-mat/0010440](https://arxiv.org/abs/cond-mat/0010440)

[2] V. Sitzmann *et al.*, "Implicit Neural Representations with Periodic
Activation Functions", NeurIPS 2020. [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)

[3] M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural
networks", J. Comput. Phys. **378**, 686 (2019).

[4] H. Jin, M. Mattheakis and P. Protopapas, "Physics-Informed Neural Networks
for Quantum Eigenvalue Problems", [arXiv:2203.00451](https://arxiv.org/abs/2203.00451) (2022).

[5] K. McNeillie and B. Braunecker, "Numerical investigation of topological
states near magnetic structures on a superconductor", dissertation, University
of St Andrews (2023). [PDF](docs/papers/Numerical%20investigation%20of%20topological%20states%20near%20magnetic%20structures%20on%20a%20superconductor.pdf)
