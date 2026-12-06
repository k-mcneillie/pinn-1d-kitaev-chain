"""The wavefunction movie: build its frames, then animate density and residual."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from matplotlib.animation import FuncAnimation

from kitaev import Problem, chiral_pointwise_residual, nambu_pointwise_residual
from kitaev.analytical import KitaevChainHamiltonian, exact_spectrum

from ..evaluation import model_dtype
from ..style import (
    INK,
    SERIES_COLOURS,
    SLATE,
    mark_transition,
)
from .common import _finish, _HouseAnimation, _in_house_style, _subplots

_VALID_BASES = ("nambu", "chiral")


@dataclass(frozen=True)
class MovieModel:
    """One model's two handles for the wavefunction movie.

    Attributes:
        label: Short name for the legend.
        adapter: A model or adapter returning ``(E, psi)`` with ``psi`` a
            ``(batch, 2N)`` Nambu-basis vector -- drives the density
            panel.
        residual_model: The raw model in its own basis (``psi`` for a
            Nambu model, ``(u, v)`` for a chiral one) -- drives the
            pointwise residual. For an ``(E, psi)`` model wrap it so
            ``forward`` returns only ``psi`` (see
            :func:`analysis.xai.loading.psi_only`).
        basis: ``"nambu"`` or ``"chiral"``, selects the residual function.
    """

    label: str
    adapter: torch.nn.Module
    residual_model: torch.nn.Module
    basis: str


@dataclass
class WavefunctionMovie:
    """Precomputed frames for :func:`animate_wavefunction_residual`.

    The particle and hole sectors are kept apart -- their balance is
    physical (a good Majorana end mode has ``|psi^p_n|^2 = |psi^h_n|^2``
    site by site), so the animations show both rather than the sum.

    Attributes:
        mu_frames: The chemical-potential values, one per animation frame,
            shape ``(n_frames,)``.
        particle_exact: Exact particle-sector density ``|psi^p_n(mu)|^2``
            of the lowest non-negative state, shape ``(n_frames,
            n_sites)``.
        hole_exact: Exact hole-sector density ``|psi^h_n(mu)|^2``, same
            shape.
        particle: Per-model predicted particle-sector density, same shape
            each.
        hole: Per-model predicted hole-sector density, same shape each.
        residuals: Per-model pointwise physics residual at each frame,
            shape ``(n_frames,)`` each.
        transition: The topological transition, ``2 * hopping``.
    """

    mu_frames: npt.NDArray[np.float64]
    particle_exact: npt.NDArray[np.float64]
    hole_exact: npt.NDArray[np.float64]
    particle: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)
    hole: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)
    residuals: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)
    transition: float = 4.0


def _sector_densities(
    psi: npt.NDArray[np.float64], n_sites: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """``(particle, hole)`` site densities of a unit-normalised ``(B, 2N)`` psi.

    Returns:
        Two arrays of shape ``(B, N)``.
    """
    norm = np.linalg.norm(psi, axis=1, keepdims=True)
    unit = psi / np.clip(norm, 1e-12, None)
    return unit[:, :n_sites] ** 2, unit[:, n_sites:] ** 2


def build_wavefunction_movie(
    models: Sequence[MovieModel],
    hamiltonian: KitaevChainHamiltonian,
    mu_frames: npt.NDArray[np.float64],
    *,
    device: torch.device | str = "cpu",
) -> WavefunctionMovie:
    """Evaluate every model and exact diagonalisation over the frame grid.

    Args:
        models: The models to animate.
        hamiltonian: The exact Hamiltonian to diagonalise at each frame.
        mu_frames: 1D array of chemical-potential values, one per frame.
        device: Device for the model forward passes.

    Returns:
        The populated :class:`WavefunctionMovie`.

    Raises:
        ValueError: If any model carries an unknown ``basis``.
    """
    for model in models:
        if model.basis not in _VALID_BASES:
            raise ValueError(
                f"{model.label!r} basis must be one of {_VALID_BASES}, "
                f"got {model.basis!r}"
            )

    mu_frames = np.asarray(mu_frames, dtype=float)
    n_sites = hamiltonian.n_sites
    problem = Problem(n_sites, hamiltonian.hopping, hamiltonian.pairing)
    split = n_sites

    _, eigenvectors = exact_spectrum(hamiltonian, mu_frames, eigenvectors=True)
    psi_exact = eigenvectors[:, :, split]
    particle_exact = psi_exact[:, :n_sites] ** 2
    hole_exact = psi_exact[:, n_sites:] ** 2

    particle: dict[str, npt.NDArray[np.float64]] = {}
    hole: dict[str, npt.NDArray[np.float64]] = {}
    residuals: dict[str, npt.NDArray[np.float64]] = {}
    for model in models:
        model.adapter.to(device).eval()
        model.residual_model.to(device).eval()
        mu_tensor = torch.tensor(
            mu_frames[:, None], dtype=model_dtype(model.adapter), device=device
        )
        with torch.no_grad():
            psi_pred = model.adapter(mu_tensor)[1].detach().cpu().numpy()
            residual_fn = (
                chiral_pointwise_residual
                if model.basis == "chiral"
                else nambu_pointwise_residual
            )
            residual = residual_fn(model.residual_model, mu_tensor, problem)
        p_density, h_density = _sector_densities(psi_pred, n_sites)
        particle[model.label] = p_density
        hole[model.label] = h_density
        residuals[model.label] = residual.detach().cpu().numpy()

    return WavefunctionMovie(
        mu_frames=mu_frames,
        particle_exact=particle_exact,
        hole_exact=hole_exact,
        particle=particle,
        hole=hole,
        residuals=residuals,
        transition=problem.transition,
    )


@_in_house_style
def animate_wavefunction_residual(
    movie: WavefunctionMovie,
    *,
    hopping: float,
    fps: int = 15,
    dpi: int | None = None,
    save_path: str | Path | None = None,
) -> FuncAnimation:
    """Animate the particle and hole densities with the residual and a playhead.

    Three panels: particle-sector density, hole-sector density, and the
    per-model pointwise residual with a playhead at the current ``mu``. A
    good Majorana end mode has the particle and hole panels agreeing site
    by site; a model that only gets the combined density right will not.
    Drawn in the house style; the previous style is reactivated on return.

    Args:
        movie: The result of :func:`build_wavefunction_movie`.
        hopping: The hopping amplitude ``t``, for the transition markers.
        fps: Frames per second, used when saving.
        dpi: Figure dpi. Leave ``None`` for the house default; pass ~72
            to shrink an inline ``to_jshtml`` embed.
        save_path: If given, a gif is written here (see
            :func:`save_animation`).

    Returns:
        The :class:`~matplotlib.animation.FuncAnimation`. Keep a reference
        to it alive until it is rendered or saved.
    """
    fig, (ax_p, ax_h, ax_r) = _subplots(1, 3, figsize=(16, 4.8), dpi=dpi)
    fig.subplots_adjust(top=0.82, bottom=0.14, wspace=0.28)
    labels = list(movie.particle)
    colours = SERIES_COLOURS
    sites = np.arange(movie.particle_exact.shape[1])

    ceiling = max(
        float(movie.particle_exact.max()),
        float(movie.hole_exact.max()),
        *(float(a.max()) for a in (*movie.particle.values(), *movie.hole.values())),
    )
    sectors = (
        (ax_p, movie.particle_exact, movie.particle, r"particle $|\psi^p_n|^2$"),
        (ax_h, movie.hole_exact, movie.hole, r"hole $|\psi^h_n|^2$"),
    )
    exact_lines: list[Any] = []
    model_line_sets: list[list[Any]] = []
    fills: list[Any] = []
    for ax, exact_arr, model_map, sector_title in sectors:
        fills.append(ax.fill_between(sites, exact_arr[0], color=INK, alpha=0.12, lw=0))
        (exact_line,) = ax.plot(sites, exact_arr[0], color=INK, lw=1.8, label="exact")
        exact_lines.append(exact_line)
        model_line_sets.append(
            [
                ax.plot(
                    sites,
                    model_map[label][0],
                    color=colours[i % len(colours)],
                    lw=1.4,
                    ls=(0, (3, 2)),
                    label=label,
                )[0]
                for i, label in enumerate(labels)
            ]
        )
        ax.set_ylim(0.0, ceiling * 1.15 + 1e-9)
        ax.set_xlabel("site $n$")
        ax.set_title(sector_title)
    ax_p.set_ylabel(r"$|\psi_n(\mu)|^2$")
    ax_p.legend(loc="upper right", fontsize=7, ncol=2, framealpha=0.9)

    mu_max = float(np.abs(movie.mu_frames).max())
    mark_transition(ax_r, hopping=hopping, mu_max=mu_max, two_sided=True)
    for i, label in enumerate(labels):
        ax_r.plot(
            movie.mu_frames,
            movie.residuals[label],
            color=colours[i % len(colours)],
            lw=1.6,
            label=label,
        )
    ax_r.set_yscale("log")
    ax_r.set_xlabel(r"$\mu / t$")
    ax_r.set_ylabel("pointwise residual")
    ax_r.set_title("physics residual")
    ax_r.legend(fontsize=8)
    playhead = ax_r.axvline(movie.mu_frames[0], color=SLATE, lw=1.4)

    title = fig.suptitle("", y=0.98, fontsize=13, weight="bold")

    def update(frame: int) -> None:
        """Redraw every artist for one frame.

        Args:
            frame: Index into the ``mu`` frames.
        """
        mu = movie.mu_frames[frame]
        for j, (ax, exact_arr, model_map, _t) in enumerate(sectors):
            exact_lines[j].set_ydata(exact_arr[frame])
            fills[j].remove()
            fills[j] = ax.fill_between(
                sites, exact_arr[frame], color=INK, alpha=0.12, lw=0
            )
            for line, label in zip(model_line_sets[j], labels, strict=True):
                line.set_ydata(model_map[label][frame])
        playhead.set_xdata([mu, mu])
        phase = "topological" if abs(mu) < movie.transition else "trivial"
        title.set_text(rf"$\mu = {mu:+.2f}\,t$  ({phase})")

    anim = _HouseAnimation(
        fig, update, frames=movie.mu_frames.size, interval=1000 / fps, blit=False
    )
    _finish(anim, save_path, fps)
    return anim
