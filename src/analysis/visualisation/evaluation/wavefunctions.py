"""Wavefunction and pair-density sweeps, for one model or a seed ensemble."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from kitaev.analytical import KitaevChainHamiltonian, exact_reference, exact_spectrum

from .model import (
    SeedDensitySweep,
    WavefunctionSweep,
)
from .spectral import predict_eigenpair


def near_zero_pair_density(
    near_zero: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the particle/hole projector diagonals of the near-zero eigenspace.

    Reads the subspace chosen by :func:`kitaev.analytical.exact_reference`.

    Args:
        near_zero: The two eigenvectors of smallest ``|E|`` at each ``mu`` as
            columns, shape ``(n_mu, 2 * n_sites, 2)``.

    Returns:
        ``(particle, hole)``, each of shape ``(n_mu, n_sites)``.
    """
    n_sites = near_zero.shape[1] // 2
    squared = near_zero**2
    return squared[:, :n_sites].sum(axis=-1), squared[:, n_sites:].sum(axis=-1)


def predicted_pair_density(
    psi_pred: npt.NDArray[np.float64], n_sites: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the model counterpart of :func:`near_zero_pair_density`.

    Args:
        psi_pred: One predicted eigenvector, shape ``(2 * n_sites,)``.
        n_sites: Number of chain sites.

    Returns:
        ``(particle, hole)``, each of shape ``(n_sites,)``.
    """
    u1 = psi_pred / (np.linalg.norm(psi_pred) + 1e-30)
    u2 = np.concatenate([u1[n_sites:], u1[:n_sites]])
    u2 = u2 - (u1 @ u2) * u1
    norm = np.linalg.norm(u2)
    u2 = u2 / norm if norm > 1e-9 else np.zeros_like(u2)
    return u1[:n_sites] ** 2 + u2[:n_sites] ** 2, u1[n_sites:] ** 2 + u2[n_sites:] ** 2


def positive_branch(
    psi: npt.NDArray[np.floating[Any]],
    hamiltonian: KitaevChainHamiltonian,
    mu: float,
) -> tuple[npt.NDArray[np.floating[Any]], bool]:
    """Pick the trivial-phase branch of ``psi`` from the Hamiltonian alone.

    ``psi`` and its chiral partner ``Xi psi`` (particle and hole halves
    swapped) are eigenvectors at ``+E`` and ``-E``. Inside the topological
    phase ``psi`` is returned unchanged. Outside it, the branch with a
    non-negative Rayleigh quotient ``psi^T H psi`` is kept. No exact
    eigenpair is consulted.

    Args:
        psi: One predicted eigenvector, shape ``(2 * n_sites,)``.
        hamiltonian: The Hamiltonian the model was trained against.
        mu: The chemical potential ``psi`` was predicted at.

    Returns:
        ``(psi_branch, flipped)``: the vector to plot and whether the
        halves were swapped.
    """
    if abs(mu) < hamiltonian.transition:
        return psi, False
    if psi @ hamiltonian.build(mu) @ psi >= 0.0:
        return psi, False
    n_sites = hamiltonian.n_sites
    return np.concatenate([psi[n_sites:], psi[:n_sites]]), True


def sweep_seed_densities(
    models: Sequence[torch.nn.Module],
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.NDArray[np.float64],
    *,
    model_label: str = "model",
    device: torch.device | str = "cpu",
) -> SeedDensitySweep:
    """Stack one model's site densities over its seeds, raw and gauge-invariant.

    Args:
        models: One trained model (or adapter) per seed, same
            architecture. At least one; two or more for a meaningful
            spread.
        hamiltonian: The Hamiltonian the models were trained against.
        mu_grid: 1D array of chemical-potential values.
        model_label: Name of the model, kept on the result for titles.
        device: Device for the forward passes.

    Returns:
        The populated :class:`SeedDensitySweep`.

    Raises:
        ValueError: If ``models`` is empty.
    """
    if len(models) == 0:
        raise ValueError("need at least one seed model")

    mu_grid = np.asarray(mu_grid, dtype=float)
    n_sites = hamiltonian.n_sites
    n_mu = mu_grid.size
    sites = np.arange(n_sites)
    transition = hamiltonian.transition

    frames = exact_spectrum(hamiltonian, mu_grid, eigenvectors=True)[1]
    psi_exact = frames[:, :, n_sites]
    raw_particle_exact = psi_exact[:, :n_sites] ** 2
    raw_hole_exact = psi_exact[:, n_sites:] ** 2
    near_zero = exact_reference(hamiltonian, mu_grid).near_zero
    pair_particle_exact, pair_hole_exact = (
        rho / 2.0 for rho in near_zero_pair_density(near_zero)
    )

    n_seeds = len(models)
    raw_particle = np.zeros((n_seeds, n_mu, n_sites))
    raw_hole = np.zeros((n_seeds, n_mu, n_sites))
    pair_particle = np.zeros((n_seeds, n_mu, n_sites))
    pair_hole = np.zeros((n_seeds, n_mu, n_sites))
    for s, model in enumerate(models):
        psi_pred = predict_eigenpair(model, mu_grid, device=device)[1]
        for i in range(n_mu):
            psi_row, _ = positive_branch(psi_pred[i], hamiltonian, float(mu_grid[i]))
            raw_particle[s, i] = psi_row[:n_sites] ** 2
            raw_hole[s, i] = psi_row[n_sites:] ** 2
            pred_p, pred_h = predicted_pair_density(psi_pred[i], n_sites)
            pair_particle[s, i] = pred_p / 2.0
            pair_hole[s, i] = pred_h / 2.0

    return SeedDensitySweep(
        mu=mu_grid,
        sites=sites,
        transition=transition,
        model_label=model_label,
        n_seeds=n_seeds,
        raw_particle=raw_particle,
        raw_hole=raw_hole,
        raw_particle_exact=raw_particle_exact,
        raw_hole_exact=raw_hole_exact,
        pair_particle=pair_particle,
        pair_hole=pair_hole,
        pair_particle_exact=pair_particle_exact,
        pair_hole_exact=pair_hole_exact,
    )


def sweep_wavefunction_grid(
    model: torch.nn.Module,
    hamiltonian: KitaevChainHamiltonian,
    probe_mus: Sequence[float],
    *,
    device: torch.device | str = "cpu",
) -> WavefunctionSweep:
    """Probe wavefunctions at chosen mu values, with the trivial-phase branch rule.

    Args:
        model: A trained model (or adapter) returning ``(E_pred,
            psi_pred)``.
        hamiltonian: The exact Hamiltonian to diagonalise at each probe mu.
        probe_mus: The mu values to probe.
        device: Device for the model forward pass.

    Returns:
        A :class:`WavefunctionSweep` with ``branch`` populated.
    """
    n_sites = hamiltonian.n_sites
    split_index = n_sites
    sites = np.arange(n_sites)
    transition = hamiltonian.transition

    particle_exact = np.zeros((len(probe_mus), n_sites))
    hole_exact = np.zeros((len(probe_mus), n_sites))
    particle_pred = np.zeros((len(probe_mus), n_sites))
    hole_pred = np.zeros((len(probe_mus), n_sites))
    branch: list[str] = []

    psi_pred_all = predict_eigenpair(model, np.asarray(probe_mus), device=device)[1]

    frames = exact_spectrum(hamiltonian, probe_mus, eigenvectors=True)[1]
    pair_p, pair_h = near_zero_pair_density(
        exact_reference(hamiltonian, np.asarray(probe_mus, dtype=float)).near_zero
    )
    for col, mu in enumerate(probe_mus):
        eigenvectors = frames[col]
        psi = psi_pred_all[col]

        if abs(mu) < transition:
            particle_exact[col] = pair_p[col] / 2.0
            hole_exact[col] = pair_h[col] / 2.0
            pred_p, pred_h = predicted_pair_density(psi, n_sites)
            particle_pred[col] = pred_p / 2.0
            hole_pred[col] = pred_h / 2.0
            branch.append("keep")
            continue

        psi_ref = eigenvectors[:, split_index]
        particle_exact[col] = psi_ref[:n_sites] ** 2
        hole_exact[col] = psi_ref[n_sites:] ** 2
        psi, flipped = positive_branch(psi, hamiltonian, mu)
        branch.append("Xi-flip" if flipped else "keep")
        particle_pred[col] = psi[:n_sites] ** 2
        hole_pred[col] = psi[n_sites:] ** 2

    return WavefunctionSweep(
        probe_mus=list(probe_mus),
        sites=sites,
        particle_exact=particle_exact,
        hole_exact=hole_exact,
        particle_pred=particle_pred,
        hole_pred=hole_pred,
        transition=transition,
        branch=branch,
    )
