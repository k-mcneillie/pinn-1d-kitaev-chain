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
from analysis.visualisation.evaluation.svd import _majorana_pair
from kitaev import Problem
from kitaev.analytical import chiral_block_batched
from siren_spectrum import ChiralSVDLoss, SigmaSource

matplotlib.use("Agg")  # headless backend, must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402

PROBLEM = Problem(n_sites=6)
MU = np.linspace(-3.5, 3.5, 15)


class ExactFrame(torch.nn.Module):
    """Return the exact SVD ``(U, sigma, V)`` of ``h(mu)``, in float64."""

    sigma_source = SigmaSource.HEAD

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


class SignedFrame(ExactFrame):
    """Place the sign of the largest singular triple in its diagonal entry."""

    sigma_source = SigmaSource.SIGNED_RAYLEIGH

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        u, s, v = super().forward(x)
        s[:, 0].neg_()
        v[:, :, 0].neg_()
        return u, s, v


class RightFrameFlipped(ExactFrame):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        u, s, v = super().forward(x)
        return u, s, -v


def test_sweeps_use_the_physical_spectrum_of_a_signed_frame() -> None:
    hamiltonian = PROBLEM.hamiltonian()
    model = SignedFrame()
    spectrum = sweep_svd_spectrum(model, hamiltonian, MU)
    np.testing.assert_allclose(
        spectrum.spectrum_pred, spectrum.spectrum_exact, atol=1e-12
    )
    np.testing.assert_allclose(
        spectrum.sigma_min_pred, spectrum.sigma_min_exact, atol=1e-12
    )
    np.testing.assert_array_equal(spectrum.det_sign_pred, spectrum.det_sign_exact)
    end_modes = sweep_majorana_densities(model, hamiltonian, (0.3, 1.2))
    np.testing.assert_allclose(end_modes.left_pred, end_modes.left_exact, atol=1e-10)
    np.testing.assert_allclose(end_modes.right_pred, end_modes.right_exact, atol=1e-10)


def test_frame_dispersions_vanish_for_frames_equal_up_to_sign() -> None:
    pair = [ExactFrame(), SignFlippedFrame()]
    density, frame = frame_dispersions(pair, MU)
    assert density == pytest.approx(0.0, abs=1e-12)
    assert frame == pytest.approx(0.0, abs=1e-8)
    assert frame_dispersions([ExactFrame()], MU)[1] == 0.0
    raw_density, raw_frame = frame_dispersions(pair, MU, align_signs=False)
    assert raw_density == density
    assert raw_frame == pytest.approx(2 * np.sqrt(PROBLEM.n_sites))

    mu = torch.tensor(MU[:, None])
    loss = ChiralSVDLoss(PROBLEM, gauge_weight=1e-3)
    _, reference = loss(pair[0], (mu,), 1)
    _, flipped = loss(pair[1], (mu,), 1)
    assert reference["gauge"] > 0
    torch.testing.assert_close(reference["gauge"], flipped["gauge"])


def test_frame_dispersion_includes_both_frames_and_handles_diagonal_signs() -> None:
    reference = ExactFrame()
    _, changed_right = frame_dispersions([reference, RightFrameFlipped()], MU)
    _, equivalent_signed = frame_dispersions([reference, SignedFrame()], MU)

    assert changed_right == pytest.approx(np.sqrt(2 * PROBLEM.n_sites))
    assert equivalent_signed == pytest.approx(0.0, abs=1e-12)


def test_figures_render_and_save(tmp_path: Path) -> None:
    hamiltonian = PROBLEM.hamiltonian()
    spectrum = sweep_svd_spectrum(ExactFrame(), hamiltonian, MU)
    majoranas = sweep_majorana_densities(ExactFrame(), hamiltonian, (0.3,))
    figures = {
        "full": plot_full_spectrum(spectrum, save_path=tmp_path / "a.png"),
        "majorana": plot_majorana_densities(majoranas, save_path=tmp_path / "b.png"),
        "det": plot_det_sign(spectrum, save_path=tmp_path / "c.png"),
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


def test_predicted_pair_is_ordered_by_its_own_left_weight() -> None:
    left = np.array([0.4, 0.3, 0.2, 0.05, 0.03, 0.02])
    right = left[::-1].copy()
    exact_left, exact_right = np.roll(left, 1), np.roll(right, -1)

    first = _majorana_pair(left, right, exact_left, exact_right)
    swapped = _majorana_pair(right, left, exact_left, exact_right)

    for a, b in zip(first, swapped, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(first[0], left)
    np.testing.assert_array_equal(first[1], right)
    # An exact pair in the opposite order does not change the predicted order.
    reversed_exact = _majorana_pair(left, right, exact_right, exact_left)
    np.testing.assert_array_equal(reversed_exact[0], left)


def test_pair_order_is_stable_when_both_predicted_modes_are_on_the_same_end() -> None:
    outer, inner = np.array([0.9, 0.0, 0.1]), np.array([0.6, 0.3, 0.1])
    exact_left, exact_right = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])

    ordered = _majorana_pair(outer, inner, exact_left, exact_right)
    swapped = _majorana_pair(inner, outer, exact_left, exact_right)

    np.testing.assert_array_equal(ordered[0], outer)
    for density, other in zip(ordered, swapped, strict=True):
        np.testing.assert_array_equal(density, other)


def test_svd_plots_keep_zero_errors_and_identify_built_in_determinant_sign() -> None:
    sweep = sweep_svd_spectrum(ExactFrame(), PROBLEM.hamiltonian(), MU)
    sweep.spectrum_pred = sweep.spectrum_exact.copy()
    sweep.spectrum_pred[0, 0] += 0.1
    sweep.sigma_min_pred[0] = 0.0

    spectrum = plot_full_spectrum(sweep)
    determinant = plot_det_sign(sweep)

    assert spectrum.axes[1].get_yscale() == "symlog"
    assert determinant.axes[1].get_yscale() == "symlog"
    assert "Built into model" in determinant.axes[0].get_legend_handles_labels()[1]
