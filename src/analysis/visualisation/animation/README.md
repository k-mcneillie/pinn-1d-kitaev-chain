# analysis.visualisation.animation

Animations over a grid of `mu` frames: a model's wavefunctions beside its
physics residual, a seed ensemble's densities, and the lowest singular
values.

## Public API

| Name | What it is | File |
|---|---|---|
| `MovieModel`, `WavefunctionMovie` | One model's two handles for the movie; the precomputed frames | `movie.py` |
| `build_wavefunction_movie` | Evaluates every model and exact diagonalisation over the frames | `movie.py` |
| `animate_wavefunction_residual` | Animates the densities beside the residual, with a playhead | `movie.py` |
| `animate_seed_fan` | A seed ensemble's densities over `mu` | `fans.py` |
| `animate_spectrum` | The lowest exact levels `sigma_k(mu)`, drawn out as `mu` sweeps | `fans.py` |
| `save_animation` | Writes an animation as a gif | `common.py` |

## How it fits

- Imports: `torch`, `numpy`, `matplotlib`, `kitaev` (`Problem`, the
  pointwise residuals, `kitaev.analytical`) and, from this package,
  `model_dtype` and the style.
- Imported by: `notebooks/analysis/model-animations.ipynb` and the tests.

## Run

```bash
pytest tests/analysis/visualisation/test_animation.py
```

## Design notes

### Wavefunction animations

These builders return a `FuncAnimation` over a
grid of chemical-potential frames. Render one inline in a notebook with
`HTML(anim.to_jshtml())` (needs only matplotlib, no ffmpeg) or write a
gif with `save_animation`.

The numerics reuse the same sweeps and pointwise-residual functions the
static figures and the interpretability pipeline already use, so an
animation never says anything a still figure could not.

### Frame resolution

`to_jshtml` stores one PNG per frame, so dropping the figure dpi to
72 or so roughly halves a long animation's embedded size without
hurting a screen-resolution view.
