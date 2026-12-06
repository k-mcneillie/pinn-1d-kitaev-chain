# kitaev.data

Labelled datasets for the supervised and semi-supervised models, built by
exact diagonalisation.

## Public API

| Name | What it is | File |
|---|---|---|
| `SupervisedKitaevDataset` | Labelled `(mu, energy, psi)` triples with gauge-fixed eigenvectors | `supervised.py` |

## How it fits

- Imports: `numpy`, `torch` and `kitaev.analytical`.
- Imported by: the semi-supervised experiment recipe and notebooks, and the
  trainer tests. It takes its `mu` values from any object with a
  `sample(n)` method (the `MuSource` protocol), so it accepts a
  `trainkit.sampling.MuSampler` without importing `trainkit`.

## Run

```bash
python -m kitaev.data.supervised   # labels a mu grid; neighbouring eigenvectors keep one sign
```

## Design notes

### SupervisedKitaevDataset

Unlike the label-free loaders, this class carries real numerical
responsibility: for every sampled $\mu$ it must diagonalise the BdG
Hamiltonian and apply sign-continuity gauge fixing across neighbouring $\mu$
values. Gauge fixing is required because the eigensolver returns an
eigenvector defined only up to an overall sign; without fixing that sign
consistently, $\psi$ would flip unpredictably between adjacent $\mu$ samples,
which would corrupt any downstream loss (for example a $\psi$-continuity
penalty) that assumes $\psi$ varies smoothly with $\mu$.

Gauge fixing requires the eigenvectors to be labelled in $\mu$-sorted order:
sign continuity is only meaningful relative to the *previous* $\mu$, not
relative to an arbitrary batch order. Samples are therefore sorted before
labelling and restored to their original order afterwards, which is
precisely the subtlety that a single-shared-method design (branching on a
`supervised` flag) makes easy to break: it is not obvious from a shared
method's signature that its unsupervised branch has no such ordering
constraint while its supervised branch does.

### MuSource

`SupervisedKitaevDataset` types its sampler with the `MuSource` protocol
rather than `trainkit.sampling.Sampler`. `MuSampler` cannot inherit from a
class in `kitaev`, and `kitaev` may not import `trainkit` (the
`.importlinter` contract `core-imports-nothing-above-it`), so a structural
type is the one place in the project where an interface is a `Protocol`.
