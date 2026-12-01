"""One-call rendering of the cross-model figures for a finished multi-seed comparison.

See README.md, Design notes: The comparison report.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
from matplotlib.figure import Figure

from kitaev.analytical import KitaevChainHamiltonian

from .evaluation import (
    SpectralSweep,
    build_model_error_band,
    sweep_low_spectrum,
    sweep_seed_densities,
    sweep_spectrum,
    sweep_wavefunctions,
)
from .figures import (
    plot_model_comparison,
    plot_pair_density_waterfall,
    plot_seed_density_dispersion_maps,
    plot_seed_density_slices,
    plot_seed_edge_weight_envelope,
    plot_spectral_fan,
    plot_wavefunction_waterfall,
)


def save_comparison_figures(
    adapters: Mapping[str, Mapping[int, torch.nn.Module]],
    *,
    labels: Mapping[str, str],
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.NDArray[np.float64],
    out_dir: str | Path,
    fan_model: str | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Path]:
    """Render and save the cross-model figures of a seed ensemble per model.

    See README.md, Design notes: The comparison report.

    Args:
        adapters: Per model name, in plot order, the ``(E, psi)`` model of
            each seed, keyed by seed in seed order; a model with no seeds is
            skipped.
        labels: The legend label of every model in ``adapters``.
        hamiltonian: The exact Hamiltonian the models were trained against.
        mu_grid: The ``mu`` grid of the energy sweeps, shape ``(n_mu,)``; the
            density figures use 160 points over the same span.
        out_dir: Directory to write the PNGs into; created if absent.
        fan_model: The model drawn over the spectral fan; the first model
            when ``None`` or absent.
        device: Device for the model forward passes.

    Returns:
        A mapping from figure name to the path it was written to.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hopping = hamiltonian.hopping
    models = {name: dict(seeds) for name, seeds in adapters.items() if seeds}

    bands = []
    representative: dict[str, tuple[SpectralSweep, int]] = {}
    for name, seeds in models.items():
        sweeps = [
            sweep_spectrum(adapter, hamiltonian, mu_grid, device=device)
            for adapter in seeds.values()
        ]
        bands.append(build_model_error_band(labels[name], sweeps))
        # One seed per waterfall: the one nearest the seed-wise median error.
        seed_error = np.array([float(np.mean(s.abs_error)) for s in sweeps])
        idx = int(np.argmin(np.abs(seed_error - np.median(seed_error))))
        representative[name] = (sweeps[idx], list(seeds)[idx])

    paths: dict[str, Path] = {}
    figures: list[Figure] = []
    if bands:
        paths["comparison"] = out_dir / "energy_error.png"
        figures.append(
            plot_model_comparison(bands, hopping=hopping, save_path=paths["comparison"])
        )
        fan = fan_model if fan_model in representative else next(iter(representative))
        paths["spectral_fan"] = out_dir / "spectral_fan.png"
        figures.append(
            plot_spectral_fan(
                sweep_low_spectrum(hamiltonian, mu_grid, n_levels=4),
                hopping=hopping,
                predicted=representative[fan][0],
                model_label=labels[fan],
                save_path=paths["spectral_fan"],
            )
        )

    dense_mu = np.linspace(float(mu_grid.min()), float(mu_grid.max()), 160)
    for name, (_, seed) in representative.items():
        wf = sweep_wavefunctions(
            models[name][seed], hamiltonian, list(dense_mu), device=device
        )
        label = f"{labels[name]} (seed {seed})"
        for key, plot in (
            (f"waterfall_{name}", plot_wavefunction_waterfall),
            (f"pair_density_{name}", plot_pair_density_waterfall),
        ):
            paths[key] = out_dir / f"{key}.png"
            figures.append(
                plot(wf, hopping=hopping, model_label=label, save_path=paths[key])
            )

    seed_fans = [
        sweep_seed_densities(
            list(seeds.values()),
            hamiltonian,
            dense_mu,
            model_label=labels[name],
            device=device,
        )
        for name, seeds in models.items()
        if len(seeds) >= 2
    ]
    for fan_sweep in seed_fans:
        stem = fan_sweep.model_label.lower().replace(" ", "_").replace("/", "_")
        maps_key = f"seed_density_maps_{stem}"
        slices_key = f"seed_density_slices_{stem}"
        paths[maps_key] = out_dir / f"{maps_key}.png"
        paths[slices_key] = out_dir / f"{slices_key}.png"
        figures += [
            plot_seed_density_dispersion_maps(
                fan_sweep, hopping=hopping, save_path=paths[maps_key]
            ),
            plot_seed_density_slices(
                fan_sweep, hopping=hopping, save_path=paths[slices_key]
            ),
        ]
    if seed_fans:
        paths["seed_edge_weight_envelope"] = out_dir / "seed_edge_weight_envelope.png"
        figures.append(
            plot_seed_edge_weight_envelope(
                seed_fans, hopping=hopping, save_path=paths["seed_edge_weight_envelope"]
            )
        )
    for fig in figures:
        plt.close(fig)
    return paths
