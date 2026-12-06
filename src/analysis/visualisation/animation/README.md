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

### The house style

Animations are always drawn in the house style, whatever style is active,
and they leave the active style as they found it. Each builder runs inside
`style_context(HOUSE)` (the `_in_house_style` decorator), so its figure,
axes and artists are created under the house `rcParams` and the previous
style is reactivated on return. Some `rcParams` are read only when a frame
is drawn (`savefig.dpi`, `mathtext.fontset`, lazily created tick labels),
and an animation returned without a `save_path` is drawn later. The
builders therefore return a `_HouseAnimation`, a `FuncAnimation` whose
`save` (and so `to_jshtml` and `to_html5_video`) renders inside
`style_context(HOUSE)` too. A journal run that also renders animations
keeps the journal style for its later static figures.

Until phase 9 the builders called `use_house_style()` and left the house
style active, so a static figure drawn after an animation lost a journal
style chosen earlier. A frame drawn by an interactive backend's own redraw
(not through `save`) uses the active style's draw-time `rcParams`; the
notebooks render through `to_jshtml`.
