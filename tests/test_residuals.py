"""Tests for kitaev.residuals: the per-mu residuals and their losses agree."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kitaev import Problem, chiral_pointwise_residual, nambu_pointwise_residual
from kitaev.analytical import chiral_block
from kitaev.models import SirenPINN, SirenPINNChiral
from kitaev.training.loss import ChiralFSMLoss, NambuFSMLoss

PROBLEM = Problem(n_sites=6, hopping=0.9, pairing=0.4)
MU = torch.linspace(0.1, 3.5, 9, dtype=torch.float64).unsqueeze(-1)


class _ExactChiralPair(torch.nn.Module):
    """The exact smallest singular pair ``(u, v)`` of ``h(mu)``."""

    def forward(self, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        us, vs = [], []
        for value in mu.reshape(-1).tolist():
            block = chiral_block(
                value, PROBLEM.n_sites, PROBLEM.hopping, PROBLEM.pairing
            )
            left, _, right_t = np.linalg.svd(block)
            us.append(left[:, -1])
            vs.append(right_t[-1])
        return torch.tensor(np.array(us)), torch.tensor(np.array(vs))


class _ExactNambuVector(torch.nn.Module):
    """The exact lowest non-negative BdG eigenvector."""

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        hamiltonian = PROBLEM.hamiltonian()
        vectors = [
            np.linalg.eigh(hamiltonian.build(value))[1][:, PROBLEM.n_sites]
            for value in mu.reshape(-1).tolist()
        ]
        return torch.tensor(np.array(vectors))


def test_chiral_residual_averages_to_the_chiral_loss() -> None:
    torch.manual_seed(0)
    model = SirenPINNChiral(n_sites=PROBLEM.n_sites).double()
    with torch.no_grad():
        residual = chiral_pointwise_residual(model, MU, PROBLEM)
        loss, _ = ChiralFSMLoss(PROBLEM)(model, (MU,), 1)
    # The loss averages over the sites too, the residual sums over them.
    assert residual.shape == (9,)
    assert residual.mean().item() / PROBLEM.n_sites == pytest.approx(loss.item())


def test_nambu_residual_averages_to_the_nambu_loss() -> None:
    torch.manual_seed(0)
    model = SirenPINN(n_sites=2 * PROBLEM.n_sites).double()
    with torch.no_grad():
        residual = nambu_pointwise_residual(model, MU, PROBLEM)
        loss, _ = NambuFSMLoss(PROBLEM)(model, (MU,), 1)
    assert residual.shape == (9,)
    assert residual.mean().item() / (2 * PROBLEM.n_sites) == pytest.approx(loss.item())


def test_exact_states_leave_only_the_energy_floor() -> None:
    sigma = np.array(
        [
            np.linalg.svd(
                chiral_block(m, PROBLEM.n_sites, PROBLEM.hopping, PROBLEM.pairing),
                compute_uv=False,
            ).min()
            for m in MU.reshape(-1).tolist()
        ]
    )
    chiral = chiral_pointwise_residual(_ExactChiralPair(), MU, PROBLEM).numpy()
    nambu = nambu_pointwise_residual(_ExactNambuVector(), MU, PROBLEM).numpy()
    assert np.allclose(chiral, 2.0 * sigma**2, atol=1e-12)
    assert np.allclose(nambu, sigma**2, atol=1e-12)
