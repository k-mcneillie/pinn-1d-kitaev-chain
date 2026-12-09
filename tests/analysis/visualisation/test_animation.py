"""Tests for analysis.visualisation.animation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib.animation import FuncAnimation, PillowWriter

from analysis.visualisation import (
    HOUSE,
    PHYS_REV_B,
    use_house_style,
    use_style,
)
from analysis.visualisation.animation import (
    MovieModel,
    animate_seed_fan,
    animate_spectrum,
    animate_wavefunction_residual,
    build_wavefunction_movie,
    save_animation,
)
from analysis.visualisation.style import active_style
from kitaev import Problem
from kitaev.analytical import KitaevChainHamiltonian
from siren_lowest import (
    ChiralToBdGAdapter,
    RayleighEnergyAdapter,
    SirenPINN,
    SirenPINNChiral,
)

from .test_evaluation import _ExactModel

matplotlib.use("Agg")  # headless backend, must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

N_SITES = 6
FRAMES = 5


@pytest.fixture(autouse=True)
def _close_figures_after_test():
    yield
    plt.close("all")


@pytest.fixture
def hamiltonian() -> KitaevChainHamiltonian:
    return KitaevChainHamiltonian(n_sites=N_SITES, hopping=1.0, pairing=0.5)


@pytest.fixture
def mu_frames() -> np.ndarray:
    return np.linspace(-3.0, 3.0, FRAMES)


@pytest.fixture
def movie_models() -> list[MovieModel]:
    nambu = SirenPINN(n_sites=N_SITES, hidden_features=8, hidden_layers=1)
    chiral = SirenPINNChiral(n_sites=N_SITES, hidden_features=8, hidden_layers=1)
    return [
        MovieModel(
            "nambu", RayleighEnergyAdapter(nambu, Problem(n_sites=N_SITES)), "nambu"
        ),
        MovieModel(
            "chiral",
            ChiralToBdGAdapter(chiral, Problem(n_sites=chiral.n_sites)),
            "chiral",
        ),
    ]


def test_build_wavefunction_movie_shapes(hamiltonian, mu_frames, movie_models) -> None:
    movie = build_wavefunction_movie(movie_models, hamiltonian, mu_frames)

    assert movie.mu_frames.shape == (FRAMES,)
    assert movie.particle_exact.shape == movie.hole_exact.shape == (FRAMES, N_SITES)
    assert set(movie.particle) == set(movie.hole) == {"nambu", "chiral"}
    for label in ("nambu", "chiral"):
        assert movie.particle[label].shape == (FRAMES, N_SITES)
        assert movie.hole[label].shape == (FRAMES, N_SITES)
        assert movie.residuals[label].shape == (FRAMES,)
        assert np.all(movie.residuals[label] >= 0.0)
    # particle + hole is a genuine probability profile
    total = movie.particle_exact.sum(axis=1) + movie.hole_exact.sum(axis=1)
    assert total == pytest.approx(np.ones(FRAMES), abs=1e-6)
    assert movie.transition == pytest.approx(2.0)


def test_animate_wavefunction_residual_saves_gif(
    hamiltonian, mu_frames, movie_models, tmp_path: Path
) -> None:
    movie = build_wavefunction_movie(movie_models, hamiltonian, mu_frames)
    gif = tmp_path / "wave.gif"

    anim = animate_wavefunction_residual(movie, fps=5, save_path=gif)

    assert isinstance(anim, FuncAnimation)
    assert gif.exists() and gif.stat().st_size > 0


def test_animate_seed_fan_runs_with_and_without_exact(
    mu_frames, tmp_path: Path
) -> None:
    rng = np.random.default_rng(0)
    particle = [np.abs(rng.normal(size=(FRAMES, N_SITES))) for _ in range(3)]
    hole = [np.abs(rng.normal(size=(FRAMES, N_SITES))) for _ in range(3)]
    exact = np.full((FRAMES, N_SITES), 1.0 / N_SITES)

    with_exact = animate_seed_fan(
        particle,
        hole,
        mu_frames,
        model_label="chiral",
        transition=2.0,
        particle_exact=exact,
        hole_exact=exact,
        fps=5,
        save_path=tmp_path / "fan_exact.gif",
    )
    without = animate_seed_fan(
        particle,
        hole,
        mu_frames,
        model_label="chiral",
        transition=2.0,
        fps=5,
        save_path=tmp_path / "fan_plain.gif",
    )

    assert isinstance(with_exact, FuncAnimation)
    assert isinstance(without, FuncAnimation)
    assert (tmp_path / "fan_exact.gif").stat().st_size > 0
    assert (tmp_path / "fan_plain.gif").stat().st_size > 0


def test_animate_spectrum_runs_and_saves(
    hamiltonian, mu_frames, tmp_path: Path
) -> None:
    gif = tmp_path / "spectrum.gif"
    anim = animate_spectrum(hamiltonian, mu_frames, n_levels=4, fps=5, save_path=gif)
    assert isinstance(anim, FuncAnimation)
    assert gif.exists() and gif.stat().st_size > 0


def test_save_animation_rejects_non_gif(hamiltonian, mu_frames, tmp_path: Path) -> None:
    anim = animate_spectrum(hamiltonian, mu_frames, n_levels=3)
    with pytest.raises(ValueError, match="must be a .gif"):
        save_animation(anim, tmp_path / "spectrum.mp4")


def test_an_animation_reactivates_the_style_active_before_it(
    hamiltonian, mu_frames
) -> None:
    use_style(PHYS_REV_B)
    try:
        animate_spectrum(hamiltonian, mu_frames, n_levels=3)
        # Drawn in the house style ...
        title = plt.gcf().axes[0].title
        assert title.get_fontweight() == HOUSE.rc["axes.titleweight"]
        # ... and the journal style is active again for later static figures.
        assert active_style() is PHYS_REV_B
        assert matplotlib.rcParams["font.family"] == ["serif"]
        assert matplotlib.rcParams["savefig.dpi"] == PHYS_REV_B.dpi
    finally:
        use_house_style()


def test_an_animation_rendered_later_is_rendered_in_the_house_style(
    hamiltonian, mu_frames, tmp_path: Path
) -> None:
    styles = []

    class Recording(PillowWriter):
        def grab_frame(self, **savefig_kwargs) -> None:
            styles.append(active_style())
            super().grab_frame(**savefig_kwargs)

    use_style(PHYS_REV_B)
    try:
        anim = animate_spectrum(hamiltonian, mu_frames, n_levels=3)
        anim.save(tmp_path / "later.gif", writer=Recording(fps=5))
        assert styles and all(style is HOUSE for style in styles)
        assert active_style() is PHYS_REV_B
    finally:
        use_house_style()


def test_movie_densities_take_the_positive_branch_without_labels(hamiltonian) -> None:
    mu_frames = np.array([-3.0, 3.0])  # trivial phase, where the branch is a choice
    swapped = MovieModel("swapped", _ExactModel(hamiltonian, swapped=True), "nambu")

    movie = build_wavefunction_movie([swapped], hamiltonian, mu_frames)

    np.testing.assert_allclose(
        movie.particle["swapped"], movie.particle_exact, atol=1e-6
    )
    np.testing.assert_allclose(movie.hole["swapped"], movie.hole_exact, atol=1e-6)
