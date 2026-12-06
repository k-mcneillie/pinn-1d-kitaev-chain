"""Animations over ``mu`` of a seed ensemble's densities and of the spectrum."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from matplotlib.animation import FuncAnimation

from kitaev.analytical import KitaevChainHamiltonian, exact_spectrum

from ..style import (
    CORAL,
    INK,
    LEVEL_COLOURS,
    mark_transition,
    seed_colours,
)
from .common import _finish, _HouseAnimation, _in_house_style, _subplots


@_in_house_style
def animate_seed_fan(
    particle_by_seed: Sequence[npt.NDArray[np.float64]],
    hole_by_seed: Sequence[npt.NDArray[np.float64]],
    mu_frames: npt.NDArray[np.float64],
    *,
    model_label: str,
    transition: float,
    particle_exact: npt.NDArray[np.float64] | None = None,
    hole_exact: npt.NDArray[np.float64] | None = None,
    fps: int = 15,
    dpi: int | None = None,
    save_path: str | Path | None = None,
) -> FuncAnimation:
    """Animate every seed's particle and hole densities for one model.

    Two panels, particle and hole. Where the model is under-determined the
    seed curves fan apart and jitter between frames; where it is pinned
    they collapse onto one line. Each seed has its own colour. Drawn in the
    house style; the previous style is reactivated on return.

    Args:
        particle_by_seed: One ``(n_frames, n_sites)`` particle-sector
            density per seed.
        hole_by_seed: The hole-sector counterpart, same shapes.
        mu_frames: 1D array of chemical-potential values, one per frame.
        model_label: Name for the title.
        transition: The topological transition, ``2 * hopping``.
        particle_exact: Optional ``(n_frames, n_sites)`` exact
            particle-sector density drawn as a filled reference.
        hole_exact: The hole-sector exact reference.
        fps: Frames per second, used when saving.
        dpi: Figure dpi; pass ~72 to shrink an inline ``to_jshtml`` embed.
        save_path: If given, a gif is written here.

    Returns:
        The :class:`~matplotlib.animation.FuncAnimation`.
    """
    fig, axes = _subplots(1, 2, figsize=(13, 4.9), dpi=dpi)
    fig.subplots_adjust(top=0.80, bottom=0.13, wspace=0.22)
    mu_frames = np.asarray(mu_frames, dtype=float)
    p_stack = np.stack([np.asarray(d, dtype=float) for d in particle_by_seed])
    h_stack = np.stack([np.asarray(d, dtype=float) for d in hole_by_seed])
    n_seeds = p_stack.shape[0]
    sites = np.arange(p_stack.shape[2])
    colours = seed_colours(n_seeds)

    sectors = (
        (axes[0], p_stack, particle_exact, r"particle $|\psi^p_n|^2$"),
        (axes[1], h_stack, hole_exact, r"hole $|\psi^h_n|^2$"),
    )
    exacts: list[npt.NDArray[np.float64] | None] = []
    fills: list[Any] = []
    seed_line_sets: list[list[Any]] = []
    for ax, stack, exact_arr, sector_title in sectors:
        exact_arr = None if exact_arr is None else np.asarray(exact_arr, dtype=float)
        exacts.append(exact_arr)
        fills.append(
            None
            if exact_arr is None
            else ax.fill_between(
                sites, exact_arr[0], color=INK, alpha=0.14, lw=0, label="exact"
            )
        )
        seed_line_sets.append(
            [
                ax.plot(
                    sites, stack[s, 0], color=colours[s], lw=1.2, label=f"seed {s}"
                )[0]
                for s in range(n_seeds)
            ]
        )
        # Robust ceiling: a single pathological gauge spike (e.g. right at
        # mu = 0) must not flatten the rest of the sweep to the axis floor.
        ceiling = float(np.percentile(stack, 99.5))
        if exact_arr is not None:
            ceiling = max(ceiling, float(exact_arr.max()))
        ax.set_ylim(0.0, ceiling * 1.3 + 1e-9)
        ax.set_xlabel("site $n$")
        ax.set_title(sector_title)
    axes[0].set_ylabel(r"$|\psi_n(\mu)|^2$")
    axes[0].legend(loc="upper right", fontsize=7, ncol=2, framealpha=0.9)

    title = fig.suptitle("", y=0.98, fontsize=13, weight="bold")

    def update(frame: int) -> None:
        """Redraw every artist for one frame.

        Args:
            frame: Index into the ``mu`` frames.
        """
        mu = mu_frames[frame]
        for j, (ax, stack, _exact, _t) in enumerate(sectors):
            for s, line in enumerate(seed_line_sets[j]):
                line.set_ydata(stack[s, frame])
            exact_arr = exacts[j]
            if exact_arr is not None:
                fills[j].remove()
                fills[j] = ax.fill_between(
                    sites, exact_arr[frame], color=INK, alpha=0.14, lw=0
                )
        phase = "topological" if abs(mu) < transition else "trivial"
        title.set_text(
            rf"{model_label}: {n_seeds} seeds, $\mu = {mu:+.2f}\,t$  ({phase})"
        )

    anim = _HouseAnimation(
        fig, update, frames=mu_frames.size, interval=1000 / fps, blit=False
    )
    _finish(anim, save_path, fps)
    return anim


@_in_house_style
def animate_spectrum(
    hamiltonian: KitaevChainHamiltonian,
    mu_frames: npt.NDArray[np.float64],
    *,
    n_levels: int = 4,
    fps: int = 15,
    dpi: int | None = None,
    save_path: str | Path | None = None,
) -> FuncAnimation:
    """Draw the lowest distinct exact levels ``sigma_k(mu)`` out as ``mu`` sweeps.

    ``sigma_1`` collapsing towards zero for ``|mu| < 2t`` and the bulk gap
    closing at ``|mu| = 2t`` become something you watch happen. The
    ``+-`` pairing of the BdG spectrum is folded out, so each ``sigma_k``
    is a distinct curve. Drawn in the house style; the previous style is
    reactivated on return.

    Args:
        hamiltonian: The exact Hamiltonian to diagonalise at each frame.
        mu_frames: 1D array of chemical-potential values, one per frame.
        n_levels: How many of the smallest distinct levels to track.
        fps: Frames per second, used when saving.
        dpi: Figure dpi; pass ~72 to shrink an inline ``to_jshtml`` embed.
        save_path: If given, a gif is written here.

    Returns:
        The :class:`~matplotlib.animation.FuncAnimation`.
    """
    mu_frames = np.asarray(mu_frames, dtype=float)
    split = hamiltonian.n_sites
    levels = exact_spectrum(hamiltonian, mu_frames)[:, split : split + n_levels]

    fig, ax = _subplots(1, 1, figsize=(9, 4.6), dpi=dpi)
    transition = 2.0 * hamiltonian.hopping
    mark_transition(
        ax,
        hopping=hamiltonian.hopping,
        mu_max=float(np.abs(mu_frames).max()),
        two_sided=True,
    )
    trails = [
        ax.plot(
            [],
            [],
            color=LEVEL_COLOURS[k % len(LEVEL_COLOURS)],
            lw=1.8 if k == 0 else 1.1,
            label=rf"$\sigma_{{{k + 1}}}$",
        )[0]
        for k in range(n_levels)
    ]
    (head,) = ax.plot([], [], "o", color=CORAL, ms=5, zorder=5)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    ax.set_yscale("log")
    ax.set_xlim(float(mu_frames.min()), float(mu_frames.max()))
    ax.set_ylim(max(levels.min() * 0.5, 1e-6), levels.max() * 1.5)
    ax.set_xlabel(r"$\mu / t$")
    ax.set_ylabel(r"$\sigma_k$")
    title = ax.set_title("")

    def update(frame: int) -> None:
        """Redraw every artist for one frame.

        Args:
            frame: Index into the ``mu`` frames.
        """
        for k, line in enumerate(trails):
            line.set_data(mu_frames[: frame + 1], levels[: frame + 1, k])
        head.set_data([mu_frames[frame]] * n_levels, levels[frame])
        mu = mu_frames[frame]
        phase = "topological" if abs(mu) < transition else "trivial"
        title.set_text(rf"lowest $\sigma_k$,  $\mu = {mu:+.2f}\,t$  ({phase})")

    anim = _HouseAnimation(
        fig, update, frames=mu_frames.size, interval=1000 / fps, blit=False
    )
    _finish(anim, save_path, fps)
    return anim
