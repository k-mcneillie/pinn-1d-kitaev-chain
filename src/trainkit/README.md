# trainkit

Generic machine-learning and training building blocks, with no imports from
the Kitaev-chain physics, so that a second problem could reuse them.

## Public API

`trainkit` itself exports nothing yet. Its sub-packages:

| Package | What it is |
|---|---|
| `trainkit.sampling` | Samplers of training inputs and the `frozen` and `stream` loaders; see [sampling/README.md](sampling/README.md) |

## How it fits

The re-organisation plan (`docs/markdown/plans/re-organisation-plan.md`)
moves the trainer, its configs, callbacks, training history, `BaseLoss` and
the SIREN layers here in phase 4. Until then `trainkit.sampling` takes
`TrainingCallback` and `TrainingHistory` from `kitaev.training`; that is the
only project import in the package.

## Run

```bash
python -m trainkit.sampling.fixed       # and the other sampler demos, see sampling/README.md
pytest tests/trainkit
```

## Design notes

What belongs here: anything a second, unrelated physics problem would reuse
unchanged. What does not: anything that names a Hamiltonian, a loss term of
this study, or a figure.
