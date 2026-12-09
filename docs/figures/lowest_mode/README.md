# Lowest-mode SIREN figures

The first three figures use the PRB two-column width. The three model
figures use the single-column width. Each folder contains a vector PDF,
a 600 dpi PNG and a notation reference.

| Figure | Files |
| --- | --- |
| General architecture | [PDF](01_architecture/architecture.pdf) · [PNG](01_architecture/architecture.png) · [Notation](01_architecture/README.md) |
| Two-phase optimisation | [PDF](02_optimisation/optimisation.pdf) · [PNG](02_optimisation/optimisation.png) · [Notation](02_optimisation/README.md) |
| Collocation sampling | [PDF](03_sampling/sampling.pdf) · [PNG](03_sampling/sampling.png) · [Notation](03_sampling/README.md) |
| Folded Nambu | [PDF](04_folded_nambu/folded_nambu.pdf) · [PNG](04_folded_nambu/folded_nambu.png) · [Notation](04_folded_nambu/README.md) |
| Chiral symmetrised | [PDF](05_chiral_symmetrised/chiral_symmetrised.pdf) · [PNG](05_chiral_symmetrised/chiral_symmetrised.png) · [Notation](05_chiral_symmetrised/README.md) |
| Chiral | [PDF](06_chiral/chiral.pdf) · [PNG](06_chiral/chiral.png) · [Notation](06_chiral/README.md) |

## Regenerate

Run from the repository root in the project environment.

```bash
python experiments/siren_lowest/methods_diagrams.py
```

Use `--output-dir PATH` to write the six figure folders under another path.
