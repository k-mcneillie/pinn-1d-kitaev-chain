"""The full-SVD figures of ``chiral_svd_spectrum.py`` and their re-rendering."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from _spectrum_history import read_spectrum_histories, save_spectrum_convergence

from analysis.visualisation import (
    frame_dispersions,
    plot_det_sign,
    plot_frame_reproducibility,
    plot_full_spectrum,
    plot_majorana_densities,
    save_run_figures,
    style_dir,
    sweep_majorana_densities,
    sweep_svd_spectrum,
)
from siren_spectrum import (
    ChiralSVD,
    ChiralSVDSymmetrised,
    SigmaSource,
    SirenPINNChiralFull,
)
from trainkit import load_checkpoint

# The preset the figures-only path re-renders with.
DEFAULT = ChiralSVD()

#: The presets the script can train and re-render, by name. A checkpoint's
#: directory, ``checkpoints/<name>``, records which one produced it.
PRESETS: dict[str, type[ChiralSVD]] = {
    "chiral_svd": ChiralSVD,
    "chiral_svd_symmetrised": ChiralSVDSymmetrised,
}

# mu values (topological phase) for the Majorana-density figure.
MAJORANA_MUS = (0.3, 0.9, 1.5, 1.9)
SIGMA_SOURCE_FILE = "sigma_source.txt"


def save_svd_figures(
    model: SirenPINNChiralFull,
    out_dir: Path,
    preset: ChiralSVD = DEFAULT,
    device: torch.device | str = "cpu",
) -> list[Path]:
    """Save one seed's full-spectrum, Majorana-density and sign(det h) figures.

    Args:
        model: A trained full-SVD model.
        out_dir: The seed's figure directory.
        preset: The preset the model was trained with.
        device: Device for the sweeps.

    Returns:
        The three figure paths.
    """
    hamiltonian = preset.problem.hamiltonian()
    sweep = sweep_svd_spectrum(model, hamiltonian, preset.mu_grid, device=device)
    mus = [mu * abs(hamiltonian.hopping) for mu in MAJORANA_MUS]
    majoranas = sweep_majorana_densities(model, hamiltonian, mus, device=device)
    paths = [
        out_dir / "full_spectrum_vs_eigh.png",
        out_dir / "majorana_left_right_densities.png",
        out_dir / "det_sign_invariant.png",
    ]
    figures = (
        plot_full_spectrum(sweep, save_path=paths[0]),
        plot_majorana_densities(majoranas, save_path=paths[1]),
        plot_det_sign(sweep, save_path=paths[2]),
    )
    for fig in figures:
        plt.close(fig)
    return paths


def save_frame_reproducibility(
    models: Sequence[SirenPINNChiralFull],
    out_dir: Path,
    mu_grid: np.ndarray = DEFAULT.mu_grid,
    device: torch.device | str = "cpu",
) -> Path:
    """Write the inter-seed frame-reproducibility CSV and figure.

    Args:
        models: One trained full-SVD model per seed.
        out_dir: The model's figure directory.
        mu_grid: The mu values the frames are compared on.
        device: Device for the sweeps.

    Returns:
        The figure path.
    """
    density_std, frame_std = frame_dispersions(models, mu_grid, device=device)
    _, raw_std = frame_dispersions(models, mu_grid, device=device, align_signs=False)
    with open(out_dir / "frame_reproducibility.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerow(["frame_density_dispersion", density_std])
        writer.writerow(["frame_vector_dispersion", frame_std])
        writer.writerow(["frame_vector_dispersion_raw", raw_std])
        writer.writerow(["frame_sign_alignment_reduction", raw_std - frame_std])
    out_png = out_dir / "frame_reproducibility.png"
    fig = plot_frame_reproducibility(
        density_std,
        frame_std,
        n_seeds=len(models),
        raw_frame=raw_std,
        save_path=out_png,
    )
    plt.close(fig)
    return out_png


def load_model(checkpoint: Path) -> SirenPINNChiralFull:
    """Rebuild a seed's model from its checkpoint and recorded readout.

    Args:
        checkpoint: A ``seed_<n>.pt`` state dict inside
            ``checkpoints/<preset name>/``. The readout is read from the
            ``sigma_source.txt`` beside it; a checkpoint without one is a
            ``HEAD`` model if it holds ``head_s.weight``, else ``RAYLEIGH``.

    Returns:
        The model in eval mode, on the CPU, of the class the directory's
        preset builds.

    Raises:
        ValueError: If the sidecar names an unsupported readout or the
            directory is not a known preset's.
    """
    if checkpoint.parent.name not in PRESETS:
        raise ValueError(
            f"Unknown preset directory {checkpoint.parent.name!r}; "
            f"expected one of {sorted(PRESETS)}."
        )
    source_path = checkpoint.with_name(SIGMA_SOURCE_FILE)
    if source_path.exists():
        sigma_source = SigmaSource(source_path.read_text().strip())
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        sigma_source = (
            SigmaSource.HEAD if "head_s.weight" in state else SigmaSource.RAYLEIGH
        )
    preset = PRESETS[checkpoint.parent.name](sigma_source=sigma_source)
    return cast(SirenPINNChiralFull, load_checkpoint(preset, checkpoint))


def render_figures_only(session_dir: Path) -> list[Path]:
    """Re-render a finished run's checkpoint figures and logged spectrum probes.

    Args:
        session_dir: The run's session directory.

    Returns:
        Every figure path written, the standard per-seed figures
        (``save_run_figures``) before the full-SVD ones, under
        ``<preset name>/`` in the active style's ``figures/`` directory
        (``style_dir``), with the reproducibility figure last when there are
        two or more checkpoints.
    """
    written: list[Path] = []
    histories = read_spectrum_histories(session_dir / "run.log")
    for name, preset_class in PRESETS.items():
        checkpoints = sorted((session_dir / "checkpoints" / name).glob("seed_*.pt"))
        figures = style_dir(session_dir / "figures") / name
        models: list[SirenPINNChiralFull] = []
        for ckpt in checkpoints:
            out_dir = figures / ckpt.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            model = load_model(ckpt)
            models.append(model)
            preset = preset_class()
            spec = preset.figures
            standard = save_run_figures(
                adapter=preset.adapt(model),
                hamiltonian=preset.problem.hamiltonian(),
                mu_grid=preset.mu_grid,
                out_dir=out_dir,
                model_label=spec.plot_label,
                structural_fold=spec.structural_fold,
            )
            written.extend(standard.values())
            written.extend(save_svd_figures(model, out_dir, preset))
            if (name, ckpt.stem) in histories:
                history, split_epoch = histories[name, ckpt.stem]
                written.extend(save_spectrum_convergence(history, split_epoch, out_dir))
        if len(models) >= 2:
            written.append(save_frame_reproducibility(models, figures))
    return written
