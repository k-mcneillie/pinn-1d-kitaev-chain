"""The full-SVD figures of ``chiral_svd_spectrum.py`` and their re-rendering."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis.visualisation import (
    frame_dispersions,
    plot_det_sign,
    plot_frame_reproducibility,
    plot_full_spectrum,
    plot_majorana_densities,
    style_dir,
    sweep_majorana_densities,
    sweep_svd_spectrum,
)
from siren_spectrum import ChiralSVD
from trainkit.preset import default_dtype

# The preset the figures-only path re-renders with.
DEFAULT = ChiralSVD()

# mu values (topological phase) for the Majorana-density figure.
MAJORANA_MUS = (0.3, 0.9, 1.5, 1.9)


def save_svd_figures(
    model: torch.nn.Module,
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
    majoranas = sweep_majorana_densities(
        model, hamiltonian, MAJORANA_MUS, device=device
    )
    paths = [
        out_dir / "full_spectrum_vs_eigh.png",
        out_dir / "majorana_left_right_densities.png",
        out_dir / "det_sign_invariant.png",
    ]
    figures = (
        plot_full_spectrum(sweep, hopping=hamiltonian.hopping, save_path=paths[0]),
        plot_majorana_densities(majoranas, save_path=paths[1]),
        plot_det_sign(sweep, hopping=hamiltonian.hopping, save_path=paths[2]),
    )
    for fig in figures:
        plt.close(fig)
    return paths


def save_frame_reproducibility(
    models: list[torch.nn.Module],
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
    with open(out_dir / "frame_reproducibility.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerow(["frame_density_dispersion", density_std])
        writer.writerow(["frame_vector_dispersion", frame_std])
        writer.writerow(["gauge_gap", frame_std - density_std])
    out_png = out_dir / "frame_reproducibility.png"
    fig = plot_frame_reproducibility(
        density_std, frame_std, n_seeds=len(models), save_path=out_png
    )
    plt.close(fig)
    return out_png


def load_checkpoint(checkpoint: Path) -> torch.nn.Module:
    """Rebuild a seed's model from its checkpoint, inferring sigma_source and dtype.

    Args:
        checkpoint: A ``seed_<n>.pt`` state dict.

    Returns:
        The model in eval mode, on the CPU.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sigma_source: Literal["head", "rayleigh"] = (
        "head" if "head_s.weight" in state else "rayleigh"
    )
    with default_dtype(next(iter(state.values())).dtype):
        model = ChiralSVD(sigma_source=sigma_source).build_model()
    model.load_state_dict(state)
    model.eval()
    return model


def render_figures_only(session_dir: Path) -> list[Path]:
    """Re-render the custom per-seed figures from a finished run's checkpoints.

    Args:
        session_dir: The run's session directory.

    Returns:
        Every figure path written, under ``chiral_svd/`` in the active style's
        ``figures/`` directory (``style_dir``), with the reproducibility
        figure last when there are two or more checkpoints.
    """
    written: list[Path] = []
    checkpoints = sorted((session_dir / "checkpoints" / "chiral_svd").glob("seed_*.pt"))
    figures = style_dir(session_dir / "figures") / "chiral_svd"
    models: list[torch.nn.Module] = []
    for ckpt in checkpoints:
        out_dir = figures / ckpt.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        model = load_checkpoint(ckpt)
        models.append(model)
        written.extend(save_svd_figures(model, out_dir))
    if len(models) >= 2:
        written.append(save_frame_reproducibility(models, figures))
    return written
