"""Tests for the full-SVD pass criteria of analysis.visualisation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from analysis.visualisation import (
    SVDSpectrumSweep,
    det_sign_agreement,
    lowest_pair_metrics,
    near_zero_criteria,
    sweep_svd_spectrum,
)
from kitaev import Problem
from kitaev.analytical import chiral_block_batched
from siren_spectrum import SigmaSource

PROBLEM = Problem(n_sites=8)
TOPOLOGICAL_MU = np.array([0.2, 0.7, 1.2, 1.6])


class ExactFrame(torch.nn.Module):
    """Return the exact SVD ``(U, sigma, V)`` of ``h(mu)``, in float64."""

    sigma_source = SigmaSource.HEAD

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = chiral_block_batched(x, PROBLEM.n_sites, PROBLEM.hopping, PROBLEM.pairing)
        u, s, vt = torch.linalg.svd(h.to(torch.float64))
        return u, s, vt.transpose(1, 2)


class ExactPair(torch.nn.Module):
    """Return a fixed rotation of the exact near-zero pair, unnormalised."""

    def __init__(self, angle: float = 0.4, scale: float = 3.0) -> None:
        super().__init__()
        self.angle, self.scale = angle, scale
        self.hamiltonian = PROBLEM.hamiltonian()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        psi = []
        for mu in x.reshape(-1).tolist():
            w, vecs = np.linalg.eigh(self.hamiltonian.build(mu))
            a, b = vecs[:, np.argsort(np.abs(w))[:2]].T
            psi.append(self.scale * (np.cos(self.angle) * a + np.sin(self.angle) * b))
        return x.reshape(-1), torch.tensor(np.array(psi), dtype=x.dtype)


class ExactLowest(torch.nn.Module):
    """Return the exact lowest non-negative eigenpair, with ``psi`` scaled."""

    def __init__(self, scale: float = 3.0) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.scale = scale
        self.hamiltonian = PROBLEM.hamiltonian()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        energy, psi = [], []
        for mu in x.reshape(-1).tolist():
            w, vecs = np.linalg.eigh(self.hamiltonian.build(mu))
            energy.append(w[PROBLEM.n_sites])
            psi.append(self.scale * vecs[:, PROBLEM.n_sites])
        return (
            torch.tensor(energy, dtype=x.dtype),
            torch.tensor(np.array(psi), dtype=x.dtype),
        )


class FixedVector(ExactPair):
    """Return the same uniform vector at every ``mu``."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        psi = torch.ones(x.shape[0], 2 * PROBLEM.n_sites, dtype=x.dtype)
        return x.reshape(-1), psi


def test_exact_frame_and_pair_pass_every_criterion() -> None:
    scores = near_zero_criteria(
        ExactPair(), ExactFrame(), PROBLEM.hamiltonian(), TOPOLOGICAL_MU
    )
    assert list(scores) == [
        "infidelity_topological",
        "sigma_gap_ratio",
        "majorana_localisation",
    ]
    assert scores["infidelity_topological"] == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < scores["sigma_gap_ratio"] < 0.1
    assert 0.9 < scores["majorana_localisation"] <= 1.0


def test_a_vector_outside_the_near_zero_pair_scores_high_infidelity() -> None:
    scores = near_zero_criteria(
        FixedVector(), ExactFrame(), PROBLEM.hamiltonian(), TOPOLOGICAL_MU
    )
    assert scores["infidelity_topological"] > 0.1


class Float32Pair(ExactPair):
    """Return the exact near-zero pair, rounded to float32."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        energy, psi = super().forward(x)
        return energy, psi.to(torch.float32)


@pytest.mark.parametrize("angle", [0.0, 1.0, 2.5])
def test_float32_rounding_never_gives_a_negative_infidelity(angle: float) -> None:
    # Unclamped, these angles score between -5e-8 and -1e-8 (seen in phase 9).
    scores = near_zero_criteria(
        Float32Pair(angle=angle, scale=1.0),
        ExactFrame(),
        PROBLEM.hamiltonian(),
        TOPOLOGICAL_MU,
    )
    assert 0.0 <= scores["infidelity_topological"] < 1e-7


@pytest.mark.parametrize("mus", [0.5, np.array([])])
def test_near_zero_criteria_rejects_a_scalar_or_empty_grid(mus: object) -> None:
    with pytest.raises(ValueError, match="non-empty 1-D"):
        near_zero_criteria(ExactPair(), ExactFrame(), PROBLEM.hamiltonian(), mus)


def test_det_sign_agreement_counts_matching_points() -> None:
    sweep = sweep_svd_spectrum(ExactFrame(), PROBLEM.hamiltonian(), TOPOLOGICAL_MU)
    assert det_sign_agreement(sweep) == 1.0
    n = 4
    partial = SVDSpectrumSweep(
        mu=np.zeros(n),
        spectrum_pred=np.zeros((n, 2)),
        spectrum_exact=np.zeros((n, 2)),
        det_sign_pred=np.array([1.0, -1.0, 1.0, 1.0]),
        det_sign_exact=np.ones(n),
        sigma_min_pred=np.zeros(n),
        sigma_min_exact=np.zeros(n),
        transition=2.0,
    )
    assert det_sign_agreement(partial) == 0.75


def test_lowest_pair_metrics_score_an_exact_pair_as_perfect() -> None:
    mu_grid = np.linspace(-3.0, 3.0, 25)

    row = lowest_pair_metrics(ExactLowest(), PROBLEM, mu_grid)

    assert list(row) == [
        "e_mae_full",
        "e_mae_topological",
        "e_mae_trivial",
        "subspace_infidelity_mean",
        "subspace_infidelity_max",
        "edge_mae",
        "psi_norm",
        "reflection_residual",
    ]
    for key in row:
        if key != "psi_norm":
            assert row[key] < 1e-5, key
    assert row["psi_norm"] == pytest.approx(3.0, rel=1e-5)


def test_lowest_pair_metrics_split_the_phases_on_the_magnitude_of_mu() -> None:
    topological_only = np.linspace(-1.0, 1.0, 9)

    row = lowest_pair_metrics(FixedVector(), PROBLEM, topological_only)

    assert np.isnan(row["e_mae_trivial"])
    assert row["e_mae_topological"] == pytest.approx(row["e_mae_full"])
