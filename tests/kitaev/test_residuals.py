"""Tests for kitaev.residuals: the per-mu residual and its loss agree."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kitaev import RESIDUAL_TERMS, EigenpairModel, Problem, pointwise_residual
from kitaev.analytical import chiral_block, chiral_block_batched, chiral_pair_to_bdg
from kitaev.residuals import chiral_rayleigh_terms
from siren_lowest import (
    ChiralFSMLoss,
    ChiralToBdGAdapter,
    NambuFSMLoss,
    RayleighEnergyAdapter,
    SirenPINN,
    SirenPINNChiral,
    SirenPINNChiralSymmetrised,
)

PROBLEM = Problem(n_sites=6, hopping=0.9, pairing=0.4)
MU = torch.linspace(0.1, 3.5, 9, dtype=torch.float64).unsqueeze(-1)


class _ExactChiralPair(EigenpairModel):
    """The exact smallest singular pair of ``h(mu)``, as ``(E, psi)``."""

    def forward(self, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = chiral_block_batched(mu, PROBLEM.n_sites, PROBLEM.hopping, PROBLEM.pairing)
        left, _, right_t = torch.linalg.svd(h)
        return chiral_pair_to_bdg(left[..., -1], right_t[..., -1, :], h)


class _ExactNambuVector(EigenpairModel):
    """The exact lowest non-negative BdG eigenpair."""

    def forward(self, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hamiltonian = PROBLEM.hamiltonian()
        values, vectors = [], []
        for value in mu.reshape(-1).tolist():
            eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian.build(value))
            values.append(eigenvalues[PROBLEM.n_sites])
            vectors.append(eigenvectors[:, PROBLEM.n_sites])
        return (
            torch.tensor(np.array(values)).unsqueeze(-1),
            torch.tensor(np.array(vectors)),
        )


def _chiral_residual(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The chiral folded-spectrum residual of a raw ``(u, v)`` pair."""
    h_v, ht_u, lam = chiral_rayleigh_terms(
        MU, u, v, hopping=PROBLEM.hopping, pairing=PROBLEM.pairing
    )
    fsm = (h_v**2).sum(dim=1) + (ht_u**2).sum(dim=1)
    var = ((h_v - lam * u) ** 2).sum(dim=1) + ((ht_u - lam * v) ** 2).sum(dim=1)
    return fsm + var


def test_chiral_residual_is_the_basis_factor_times_the_nambu_residual() -> None:
    torch.manual_seed(0)
    for model_class, adapter_class in (
        (SirenPINNChiral, ChiralToBdGAdapter),
        (SirenPINNChiralSymmetrised, ChiralToBdGAdapter),
    ):
        model = model_class(n_sites=PROBLEM.n_sites).double()
        with torch.no_grad():
            u, v = model(MU)
            chiral = _chiral_residual(u, v)
            nambu = pointwise_residual(adapter_class(model, PROBLEM), MU, PROBLEM)
        torch.testing.assert_close(
            chiral, RESIDUAL_TERMS["chiral"] * nambu, rtol=1e-10, atol=0.0
        )


def test_residual_averages_to_the_nambu_loss() -> None:
    torch.manual_seed(0)
    model = SirenPINN(n_sites=PROBLEM.n_sites).double()
    adapter = RayleighEnergyAdapter(model, PROBLEM)
    with torch.no_grad():
        residual = pointwise_residual(adapter, MU, PROBLEM)
        loss, _ = NambuFSMLoss(PROBLEM)(model, (MU,), 1)
    assert residual.shape == (9,)
    assert residual.mean().item() / (2 * PROBLEM.n_sites) == pytest.approx(loss.item())


def test_residual_of_a_chiral_model_averages_to_the_chiral_loss() -> None:
    torch.manual_seed(0)
    model = SirenPINNChiral(n_sites=PROBLEM.n_sites).double()
    adapter = ChiralToBdGAdapter(model, PROBLEM)
    with torch.no_grad():
        residual = RESIDUAL_TERMS["chiral"] * pointwise_residual(adapter, MU, PROBLEM)
        loss, _ = ChiralFSMLoss(PROBLEM)(model, (MU,), 1)
    # The loss averages over the sites too, the residual sums over them.
    assert residual.mean().item() / PROBLEM.n_sites == pytest.approx(loss.item())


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
    chiral = pointwise_residual(_ExactChiralPair(), MU, PROBLEM).numpy()
    nambu = pointwise_residual(_ExactNambuVector(), MU, PROBLEM).numpy()
    assert np.allclose(chiral, sigma**2, atol=1e-12)
    assert np.allclose(nambu, sigma**2, atol=1e-12)
