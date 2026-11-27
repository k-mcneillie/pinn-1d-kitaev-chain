"""Tests for the full-SVD sweeps and figures of analysis.visualisation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest
import torch
from matplotlib.figure import Figure

from analysis.visualisation import (
    frame_dispersions,
    plot_det_sign,
    plot_frame_reproducibility,
    plot_full_spectrum,
    plot_majorana_densities,
    sweep_majorana_densities,
    sweep_svd_spectrum,
)
from kitaev import Problem
from kitaev.analytical import chiral_block_batched

matplotlib.use("Agg")  # headless backend, must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

PROBLEM = Problem(n_sites=6)
MU = np.linspace(-3.5, 3.5, 15)


class ExactFrame(torch.nn.Module):
    """Return the exact SVD ``(U, sigma, V)`` of ``h(mu)``, in float64."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = chiral_block_batched(
            x, PROBLEM.n_sites, PROBLEM.hopping, PROBLEM.pairing
        ).to(torch.float64)
        u, s, vt = torch.linalg.svd(h)
        return u, s, vt.transpose(1, 2)


@pytest.fixture(autouse=True)
def _close_figures_after_test():
    yield
    plt.close("all")


def test_exact_frame_reproduces_the_spectrum_and_the_det_sign() -> None:
    sweep = sweep_svd_spectrum(ExactFrame(), PROBLEM.hamiltonian(), MU)
    assert sweep.spectrum_pred.shape == sweep.spectrum_exact.shape == (15, 12)
    np.testing.assert_allclose(sweep.spectrum_pred, sweep.spectrum_exact, atol=1e-10)
    np.testing.assert_array_equal(sweep.det_sign_pred, sweep.det_sign_exact)
    np.testing.assert_allclose(sweep.sigma_min_pred, sweep.sigma_min_exact, atol=1e-10)


def test_exact_frame_reproduces_the_end_mode_densities() -> None:
    sweep = sweep_majorana_densities(ExactFrame(), PROBLEM.hamiltonian(), (0.3, 1.2))
    assert sweep.left_pred.shape == (2, 6)
    np.testing.assert_allclose(sweep.left_pred, sweep.left_exact, atol=1e-10)
    np.testing.assert_allclose(sweep.right_pred, sweep.right_exact, atol=1e-10)
    half = PROBLEM.n_sites // 2
    assert (sweep.left_exact[:, :half].sum(1) > sweep.left_exact[:, half:].sum(1)).all()


class SignFlippedFrame(ExactFrame):
    """The exact frame under the pure sign gauge ``(u_k, v_k) -> (-u_k, -v_k)``."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        u, s, v = super().forward(x)
        return -u, s, -v


def test_frame_dispersions_vanish_for_frames_equal_up_to_sign() -> None:
    density, frame = frame_dispersions([ExactFrame(), SignFlippedFrame()], MU)
    assert density == pytest.approx(0.0, abs=1e-12)
    assert frame == pytest.approx(0.0, abs=1e-8)
    assert frame_dispersions([ExactFrame()], MU)[1] == 0.0


def test_figures_render_and_save(tmp_path: Path) -> None:
    hamiltonian = PROBLEM.hamiltonian()
    spectrum = sweep_svd_spectrum(ExactFrame(), hamiltonian, MU)
    majoranas = sweep_majorana_densities(ExactFrame(), hamiltonian, (0.3,))
    figures = {
        "full": plot_full_spectrum(spectrum, hopping=1.0, save_path=tmp_path / "a.png"),
        "majorana": plot_majorana_densities(majoranas, save_path=tmp_path / "b.png"),
        "det": plot_det_sign(spectrum, hopping=1.0, save_path=tmp_path / "c.png"),
        "frame": plot_frame_reproducibility(
            0.01, 0.5, n_seeds=3, save_path=tmp_path / "d.png"
        ),
    }
    assert all(isinstance(fig, Figure) for fig in figures.values())
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "a.png",
        "b.png",
        "c.png",
        "d.png",
    ]
