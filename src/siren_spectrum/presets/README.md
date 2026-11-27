# siren_spectrum.presets

The full-SVD model as a `trainkit.Preset`, so `train(ChiralSVD())` trains it
under the protocol of `experiments/siren_spectrum/chiral_svd_spectrum.py`.

## Public API

| Name | What it is | File |
|---|---|---|
| `ChiralSVD` | `SirenPINNChiralFull` + `ChiralSVDLoss` on $[0.05t, 4t]$, 3k AdamW epochs, with the spectrum probe and a smoke copy | `chiral_svd.py` |

`siren_spectrum` re-exports it. The module also holds its defaults
(`SVD_REGIONS`, `MU_GRID`, `svd_trainer()`, `svd_two_phase()`), which are
not exported: the preset is how they are used.

## How it fits

```
kitaev (Problem, FigureSpec) ──────────────────────┐
trainkit (Preset, LoaderConfig, sampling) ─────────┤
siren_spectrum (model, adapter, loss, probe) ──────┴──> presets ──> trainkit.train ──> analysis.save_figures
```

- Imports: `kitaev`, `trainkit` and the rest of `siren_spectrum`. It does
  not import `siren_lowest` (the `threads-are-independent` contract).
- Imported by: the experiment script and the notebook of the thread,
  through `siren_spectrum`.

## Run

```bash
python -m siren_spectrum.presets.chiral_svd   # trains a tiny budget on the CPU
pytest tests/siren_spectrum/presets
```

## Design notes

### ChiralSVD

The fields mirror the experiment script's command-line options, so each
flag sets one field and the defaults are the script's defaults:

| Field | Default | Meaning |
|---|---|---|
| `problem` | `Problem()` | The chain; the one positional field |
| `figures` | `"chiral full SVD"`, components `("svd",)` | The `kitaev.FigureSpec` that `analysis.save_figures` reads |
| `regions` | `SVD_REGIONS` | The `mu` mixture of the collocation points |
| `mu_grid` | 240 points on $[-4t, 4t]$ | Both probes' and the figures' grid |
| `probe_every` | 50 | Epochs between probe evaluations |
| `hidden_features`, `hidden_layers`, `input_scale` | 64, 2, 4.0 | The SIREN's architecture |
| `sigma_source` | `"head"` | `--sigma-source`: the model's singular-value readout |
| `gauge_weight` | 0.0 | `--gauge-weight`: the loss's frame-smoothness term |
| `reweight_eps` | `None` | `--reweight-eps`: the loss's per-column reweighting |
| `curriculum_triples`, `curriculum_hold`, `curriculum_ramp` | 0, 500, 1000 | The loss's smallest-triple curriculum |
| `trainer`, `two_phase`, `loaders` | see below | The schedule |

`sigma_source` forwards the model's own constructor argument unchanged; it
selects the readout inside `SirenPINNChiralFull`, so it is not a preset mode.

`build_callbacks` returns the `SpectrumEvaluationProbe`. The lowest-pair
`siren_lowest.BdGEvaluationProbe` lives in the other thread, so a caller
that wants both passes it to `train`:

```python
probe = BdGEvaluationProbe(
    preset.problem, mu_grid=preset.mu_grid, every=preset.probe_every, adapt=preset.adapt
)
run = train(preset, callbacks=[probe])
```

`train` runs it after the preset's own probe. The two probes read the model
under `torch.no_grad` and draw no random numbers, so their order changes
only the order of their log lines.

`adapt(model)` returns the `ChiralFullToBdGAdapter`, so callers also reach
`full_spectrum` and `det_sign`.

### The schedule

The full-SVD run is not one of the four-model study's presets and keeps the
script's own settings:

- `svd_two_phase()`: 3000 AdamW epochs at $8 \times 10^{-4}$ with weight
  decay $10^{-6}$, then 300 L-BFGS epochs of 25 strong-Wolfe iterations with
  a history of 20.
- `svd_trainer()`: no early stopping, gradient clipping at norm 1, a log
  line every 2000 epochs and `restore_best=True`, the `TrainerConfig`
  default, which the script never overrode. Unlike the study presets, the
  model returned is therefore the one with the lowest validation loss;
  pass `restore_best=False` to `train` for the final-epoch state.
- `loaders`: the `LoaderConfig` defaults (batches of 1024, 8 steps per
  epoch, a validation pool of 1024 and an L-BFGS pool of 2048).

### Sampling regions

`SVD_REGIONS` is the study's half-domain mixture with the lower edge at
$0.05t$, where the study uses $0.01t$. The $-D$ factor of the
$\mu \to -\mu$ fold makes `U` sign-discontinuous at $\mu = 0$, a
measure-zero gauge artefact; the full-SVD runs keep clear of it.

### Device

`torch.matrix_exp` has no MPS kernel. `cpu_only` is `True` on a machine
whose only GPU is MPS, so `train` runs there on the CPU; on CUDA it stays
on the GPU. A float64 run is on the CPU in any case.

### Figures

`fsm_floor_factor` is 0.0: the Frobenius residual has no folded-spectrum
floor, so the loss figure's floor line sits at zero, as the script drew
it. `structural_fold` is `True` and `basis` is `"chiral"`.

### Smoke runs

`smoke()` is the script's `--smoke` budget: 40 AdamW and 5 L-BFGS epochs,
the curriculum held for 5 and ramped over 10 epochs (the default hold and
ramp do not fit in 40 epochs), and the probe every 2 epochs. The batch
shape is unchanged, so it takes about a minute. The `__main__` demo
shrinks it further with `train` keywords.
