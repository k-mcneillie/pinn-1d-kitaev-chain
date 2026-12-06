# trainkit.sampling

Samplers that draw training inputs, and the two loaders that batch them for
the trainer.

## Public API

| Name | What it is | File |
|---|---|---|
| `Sampler` | Abstract base class: `sample(n)` returns a batch of `n` rows | `interface.py` |
| `SamplingRegion` | One weighted interval `[low, high)` of a mixture | `model.py` |
| `AdaptiveConfig` | Refinement settings of `AdaptiveSampler` | `config.py` |
| `MuSampler` | Fixed, weighted mixture of uniform intervals | `fixed.py` |
| `CurriculumSampler` | Mixture that switches at given epochs; also a trainer callback | `curriculum.py` |
| `AdaptiveSampler` | Mixture refined towards the largest residual; also a trainer callback | `adaptive.py` |
| `frozen` | Loader over a pool drawn once and reshuffled every epoch | `loaders.py` |
| `stream` | Loader that draws a fresh batch at every step | `loaders.py` |

## How it fits

```
SamplingRegion ──> MuSampler ──┬──> frozen(sampler, ...) ──> UnifiedTrainer.fit
                               └──> stream(sampler, ...) ──┘
CurriculumSampler, AdaptiveSampler: Samplers built on MuSampler, also passed in callbacks=[...]
```

- Imports: `torch`, and `Callback` and `TrainingHistory` from `trainkit`
  (for `curriculum.py` and `adaptive.py`).
- Imported by: the experiment harness and scripts, the SIREN and operator
  notebooks, `operators` (`OperatorParamSampler` subclasses `Sampler`), and
  the tests. `kitaev.data.SupervisedKitaevDataset` accepts a
  `MuSampler` through a structural type, so the physics core does not import
  this package.

A minimal label-free set-up:

```python
from trainkit.sampling import MuSampler, SamplingRegion, frozen, stream

regions = [SamplingRegion(0.05, 4.0, 1.0), SamplingRegion(1.7, 2.6, 1.5)]
train_loader = stream(MuSampler(regions), batch_size=1024, steps_per_epoch=8)
val_loader = frozen(MuSampler(regions), total_samples=1024, batch_size=1024)
```

## Run

Each implementation file ends with a short demo that asserts its own output:

```bash
python -m trainkit.sampling.fixed
python -m trainkit.sampling.curriculum
python -m trainkit.sampling.adaptive
python -m trainkit.sampling.loaders
```

Run them as modules, never by file path, since they use relative imports.
Python prints a `RuntimeWarning` that the module was already in
`sys.modules`, because the package `__init__` imports it before `-m`
executes it; the warning is harmless. `tests/trainkit/sampling/test_demos.py`
runs all four.

## Design notes

### Sampler

Every sampler subclasses `Sampler` and implements `sample(n)`, so any of them
can be handed to `frozen` or `stream`, and a loader never needs to know which
one it has. A sampler returns either one tensor or a tuple of tensors with
`n` rows each (the operators' labelled sampler returns
`(params, sigma, uv)`); both loaders always yield a tuple, which is what
`UnifiedTrainer` unpacks.

A sampler is a source of inputs only. The two samplers that change what they
draw as training progresses (`CurriculumSampler`, `AdaptiveSampler`) also
subclass `Callback`. The caller passes the same object to the loader
(which calls `sample`) and to `callbacks=[...]` (which calls the epoch hooks),
so the state the hooks change is the state the loader reads.

### SamplingRegion

A sampling scheme is a list of `SamplingRegion` objects, which keeps the
breakdown configurable: widening the transition window, adding a shoulder or
dropping a region is a change to the list passed in, with no change to the
sampler's code.

A region's weight is relative. Its share of a batch is its own weight divided
by the sum of the weights of every region in the same scheme, so weights need
not sum to one, and a region can be added without rebalancing the others.

The study's region mixtures live with their callers (`HALF_REGIONS` and
`FULL_REGIONS` in `siren_lowest/presets/loaders.py`, and `SVD_REGIONS` in the
`siren_spectrum` preset).
The training domain of the study is $-4t < \mu < 4t$.

### MuSampler

`MuSampler` has one responsibility: producing $\mu$ values from a weighted
mixture. It knows nothing about Hamiltonians, labels or datasets, which is why
the same class serves the label-free loaders, `SupervisedKitaevDataset` and
the operators' `OperatorParamSampler`.

For a batch of $n$ values and regions with weights $w_i$, region $i$
contributes

$$
n_i = \left\lfloor \frac{n\, w_i}{\sum_j w_j} \right\rfloor ,
$$

and the last region also takes the remainder $n - \sum_i n_i$, so the batch
always has exactly $n$ rows. Each region is sampled uniformly, and the
concatenated batch is shuffled so that a consumer sees a mixed batch rather
than one ordered by region. Tensors are created on the CPU in the default
dtype (`trainkit.preset.default_dtype` relies on that for float64 runs).
`span` is `(min low, max high)` over the regions, the smallest interval
holding the mixture; the adaptive sampler clamps to it, and the experiment cards print it as the
training domain.

### frozen and stream

| | `frozen(sampler, *, total_samples, batch_size)` | `stream(sampler, *, batch_size, steps_per_epoch)` |
|---|---|---|
| Draws | once, `total_samples` rows, at construction | a fresh batch at every step |
| Epoch | one pass over the pool, reshuffled | `steps_per_epoch` batches |
| Residual sees | a fixed point set | new points every step |
| Use | validation curves, the L-BFGS phase, label-free pools for semi-supervised runs | AdamW training |

L-BFGS estimates curvature from the change in gradient between steps, which
is only meaningful when successive steps see the same objective, so its
collocation set comes from `frozen` with `batch_size = total_samples` (see
`run_two_phase`'s `lbfgs_train_loader`).

`stream` wraps an `IterableDataset` in `DataLoader(batch_size=None)`, since
the sampler has already batched. Both loaders keep `torch.utils.data` in the
path because `UnifiedTrainer` prepares its loaders through `accelerate`, and
because changing how the loaders consume the random stream would change
every seeded result.

`frozen` keeps `DataLoader(shuffle=True)` but holds the pool in a private
`_Pool` dataset rather than a `TensorDataset`. `_Pool.__getitems__` indexes
each field once per batch (`field[rows]`), and the pass-through `collate_fn`
returns that tuple as the batch. A `TensorDataset` was indexed row by row and
then stacked, which made about 1.9 million Python calls in a 200-epoch chiral
run and took roughly 16% of its wall time. The `RandomSampler` is unchanged,
so the loader makes the same two draws from the global generator per epoch
(the iterator's base seed and the permutation's seed). Every batch is
`torch.equal` to the old one, so seeded results stay identical
(`test_frozen_matches_the_tensor_dataset_loader_bit_for_bit`).

The batch shape (`batch_size`, `steps_per_epoch`, `total_samples`) is an
argument of the loader that uses it. The sampler configuration it replaced,
one `SamplingConfig` whose `mode` string chose which of its fourteen fields
were read, has no equivalent: each sampler is its own class, and only
`AdaptiveSampler` has enough settings to need a config dataclass.

### CurriculumSampler

`stages` is a list of `(start_epoch, regions)` pairs. When the trainer starts
an epoch $e$, the active mixture becomes that of the latest stage with
`start_epoch` $\le e$. The stages are sorted on construction, and the first
should start at epoch 1 so that a mixture is always active (the earliest
stage is active until the first hook call).

A typical schedule for the Kitaev chain trains the topological interior
first, where the near-zero mode converges fastest and the $(u, v)$ gauge
settles cleanly, before admitting the dense trivial-phase spectrum.

### AdaptiveSampler

Residual-adaptive refinement (RAR/RAD). Every `refine_every` epochs, at the
end of the epoch, `residual_fn(model, mu)` is evaluated without gradients on
a fresh pool of `candidate_pool` points drawn from the base mixture, and the
`keep_fraction` of candidates with the largest residual are kept as hot
points. Between refinements a batch of $n$ values consists of

- $n_a = \mathrm{round}(n \cdot \texttt{adaptive\_fraction})$ hot points,
  each chosen uniformly at random, perturbed by $\mathcal{N}(0,
  \texttt{jitter}^2)$ noise and clamped to `domain`, and
- $n - n_a$ draws from the base mixture,

shuffled together. Before the first refinement, or with
`adaptive_fraction = 0`, it draws from the base mixture alone, exactly as a
`MuSampler` over the same regions.

The residual is passed in as a function rather than imported, so this
package stays free of the physics. For the chiral SIREN:

```python
from functools import partial
from kitaev import Problem, chiral_pointwise_residual

sampler = AdaptiveSampler(
    regions, partial(chiral_pointwise_residual, problem=Problem())
)
```

| Setting | Default | Meaning |
|---|---|---|
| `refine_every` | 200 | epochs between refinements |
| `candidate_pool` | 4096 | candidates scored per refinement |
| `keep_fraction` | 0.25 | share of candidates kept as hot points, in $(0, 1]$ |
| `adaptive_fraction` | 0.5 | share of each batch drawn near hot points, in $[0, 1]$ |
| `jitter` | 0.05 | standard deviation of the noise on a resampled hot point |
| `domain` | `None` | clamp for jittered hot points; `None` is the span of `regions` |

The clamp keeps a jittered hot point inside the mixture it was drawn from,
so by default it is `MuSampler.span`, the least `low` and greatest `high` of
the regions: `[0.01, 4]` for the folded models' `HALF_REGIONS` and
`[-4, 4]` for the two-sided `FULL_REGIONS`. A fixed default, such as the
earlier `(0.05, 4.0)`, would clamp every negative `mu` of a two-sided mixture
onto `0.05` and pile half the hot points there. Pass an explicit `domain`
only to clamp more tightly than the regions.
