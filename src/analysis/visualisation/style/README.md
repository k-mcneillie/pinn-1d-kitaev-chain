# analysis.visualisation.style

The figure styles the standard figures are drawn in (the house style and
the Physical Review B and IEEE journal styles), the shared palette, and the
axis decorations for the phase transition and the optimiser split.

## Public API

| Name | What it is | File |
|---|---|---|
| `FigureStyle` | One style: `rcParams`, column widths, text size, resolution, vector formats, titles | `model.py` |
| `FONT_SIZE_KEYS` | The `rcParams` keys a style's `font_pt` sets | `model.py` |
| `HOUSE`, `PHYS_REV_B`, `IEEE`, `STYLES` | The three styles, and all of them in order | `profiles.py` |
| `add_journal_flag` | Adds the scripts' `--journal {house,prb,ieee}` flag, parsed to a `FigureStyle` | `profiles.py` |
| `use_style`, `use_house_style`, `active_style` | Activate a style (or re-apply the active one); read the active one | `active.py` |
| `style_context` | Activates a style for a `with` block or a decorated call, then reactivates the previous one | `active.py` |
| `style_dir` | Where the active style's figures go under a figure directory: itself for the house style, `<name>/` below it otherwise | `active.py` |
| `figure_size`, `MIN_HEIGHT`, `MAX_HEIGHT` | A figure's size in the active style, and the height bounds of a column-sized figure | `active.py` |
| `font_size` | A piece of text's size in the active style | `active.py` |
| `finish_figure` | Lays a figure out for the active style and saves it | `active.py` |
| `mark_transition`, `annotate_phases`, `mark_phase_split` | Axis markers for the phase transition and the training phases | `decorations.py` |
| `INK`, `CORAL`, `TEAL`, `SLATE`, `GOLD`, `PALETTE` | The named colours | `palette.py` |
| `LEVEL_COLOURS`, `SERIES_COLOURS`, `seed_colours` | Colour ramps for spectral levels, series and seeds | `palette.py` |

## How it fits

```
palette ──> profiles ──> active ──> decorations
model ────┘
```

- Imports: `matplotlib` only.
- Imported by: `analysis.visualisation.figures`, `.animation`
  (`style_context`), `.run_figures` (`style_dir`), `analysis.xai.figures`,
  the experiment scripts (`add_journal_flag`, `use_style`, `style_dir`) and
  the notebooks (`use_house_style`, the palette).

## Run

```bash
pytest tests/analysis/visualisation/test_style.py
python -m analysis.visualisation.style.active
```

## Design notes

The specification table, its sources and the reasoning behind the
journal styles are in [../README.md](../README.md), Design notes: Journal
styles; the origin of the house style is in Design notes: The house style.
