# Collocation sampling

## Notation

| Term | Definition |
| --- | --- |
| $\mu$ | Chemical potential. The horizontal axis sketches the sampled domain. |
| $t$ | Hopping amplitude, used as the unit for the study’s intervals. |
| $I_i=[a_i,b_i)$ | Sampling interval with inclusive lower and exclusive upper bound. |
| $w_i$ | Relative allocation weight of interval $I_i$. |
| $B$ | Number of rows to draw for a batch or pool. |
| Frozen pool | An independently drawn set of chemical potentials reused across epochs. |

## Implementation

The sampler allocates $\lfloor B w_i/\sum_j w_j\rfloor$ rows per
interval and assigns the remainder to the last interval. It draws
uniformly within each interval, concatenates the draws and shuffles
the rows. Overlapping intervals contribute independently.

| Study interval in $\mu/t$ | Weight | Draws per 1,024-row AdamW batch |
| --- | ---: | ---: |
| $[0.01,4)$ | 1.0 | 341 |
| $[1.7,2.6)$ | 1.5 | 512 |
| $[2,4)$ | 0.5 | 171 |

The narrower interval increases coverage near the transition at
$\mu/t=2$. AdamW draws eight fresh batches per epoch. The loader
draws 2,048 rows for the frozen L-BFGS pool and 1,024 for the
independent validation pool at setup.

[Sampling rule](../../../../src/trainkit/sampling/fixed.py) ·
[Study intervals](../../../../src/siren_lowest/presets/loaders.py) ·
[Loader construction](../../../../src/trainkit/preset/model.py)
