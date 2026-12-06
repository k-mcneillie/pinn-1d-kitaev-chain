"""Wavefunction and pair-density sweeps, for one model or a seed ensemble."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import torch

from kitaev.analytical import KitaevChainHamiltonian, exact_spectrum

from .model import (
    SeedDensitySweep,
    WavefunctionSweep,
)
from .spectral import model_dtype


def near_zero_pair_density(
    eigenvalues: npt.NDArray[np.float64],
    eigenvectors: npt.NDArray[np.float64],
    n_sites: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the particle/hole projector diagonals of the 2D near-zero eigenspace.

    See README.md, Design notes: near_zero_pair_density.

    Args:
        eigenvalues: Exact BdG eigenvalues, shape ``(2 * n_sites,)``.
        eigenvectors: The matching eigenvectors as columns.
        n_sites: Number of chain sites.

    Returns:
        ``(particle, hole)``, each of shape ``(n_sites,)``.
    """
    near = eigenvectors[:, np.argsort(np.abs(eigenvalues))[:2]]
    return (near[:n_sites, :] ** 2).sum(axis=1), (near[n_sites:, :] ** 2).sum(axis=1)


def predicted_pair_density(
    psi_pred: npt.NDArray[np.float64], n_sites: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the model counterpart of :func:`near_zero_pair_density`.

    See README.md, Design notes: predicted_pair_density.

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


def sweep_wavefunctions(
    model: torch.nn.Module,
    hamiltonian: KitaevChainHamiltonian,
    probe_mus: Sequence[float],
    *,
    device: torch.device | str = "cpu",
) -> WavefunctionSweep:
    """Compare particle/hole probability density profiles at chosen mu values.

    See README.md, Design notes: sweep_wavefunctions.

    Args:
        model: A trained model or adapter returning ``(E_pred, psi_pred)``.
        hamiltonian: The exact Hamiltonian to diagonalise at each probe
            mu.
        probe_mus: The mu values to probe.
        device: Device to run the model's forward pass on.

    Returns:
        The populated sweep result.
    """
    return sweep_wavefunction_grid(
        model, hamiltonian, probe_mus, device=device, branch_align=False
    )


def sweep_seed_densities(
    models: Sequence[torch.nn.Module],
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.NDArray[np.float64],
    *,
    model_label: str = "model",
    device: torch.device | str = "cpu",
) -> SeedDensitySweep:
    """Stack one model's site densities over its seeds, raw and gauge-invariant.

    See README.md, Design notes: sweep_seed_densities.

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
    transition = 2.0 * hamiltonian.hopping

    raw_particle_exact = np.zeros((n_mu, n_sites))
    raw_hole_exact = np.zeros((n_mu, n_sites))
    pair_particle_exact = np.zeros((n_mu, n_sites))
    pair_hole_exact = np.zeros((n_mu, n_sites))
    spectra, frames = exact_spectrum(hamiltonian, mu_grid, eigenvectors=True)
    for i, (eigenvalues, eigenvectors) in enumerate(zip(spectra, frames, strict=True)):
        psi = eigenvectors[:, n_sites]
        raw_particle_exact[i] = psi[:n_sites] ** 2
        raw_hole_exact[i] = psi[n_sites:] ** 2
        rho_p, rho_h = near_zero_pair_density(eigenvalues, eigenvectors, n_sites)
        pair_particle_exact[i] = rho_p / 2.0
        pair_hole_exact[i] = rho_h / 2.0

    n_seeds = len(models)
    raw_particle = np.zeros((n_seeds, n_mu, n_sites))
    raw_hole = np.zeros((n_seeds, n_mu, n_sites))
    pair_particle = np.zeros((n_seeds, n_mu, n_sites))
    pair_hole = np.zeros((n_seeds, n_mu, n_sites))
    mu_tensor = torch.tensor(
        mu_grid[:, None], dtype=model_dtype(models[0]), device=device
    )
    for s, model in enumerate(models):
        model.eval()
        with torch.no_grad():
            psi_pred = model(mu_tensor)[1].detach().cpu().numpy()
        psi_pred = psi_pred / np.clip(
            np.linalg.norm(psi_pred, axis=1, keepdims=True), 1e-12, None
        )
        raw_particle[s] = psi_pred[:, :n_sites] ** 2
        raw_hole[s] = psi_pred[:, n_sites:] ** 2
        for i in range(n_mu):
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
    branch_align: bool = True,
) -> WavefunctionSweep:
    """Probe wavefunctions at chosen mu values, with branch alignment and rho.

    See README.md, Design notes: sweep_wavefunction_grid.

    Args:
        model: A trained model (or adapter) returning ``(E_pred,
            psi_pred)``.
        hamiltonian: The exact Hamiltonian to diagonalise at each probe mu.
        probe_mus: The mu values to probe.
        device: Device for the model forward pass.
        branch_align: When ``True`` (default) apply the trivial-phase
            branch alignment described above; when ``False`` every column
            is left raw and ``branch`` is all ``"keep"``.

    Returns:
        A :class:`WavefunctionSweep` with ``manifold_density`` and
        ``branch`` populated.
    """
    n_sites = hamiltonian.n_sites
    split_index = n_sites
    sites = np.arange(n_sites)
    transition = 2.0 * hamiltonian.hopping

    particle_exact = np.zeros((len(probe_mus), n_sites))
    hole_exact = np.zeros((len(probe_mus), n_sites))
    particle_pred = np.zeros((len(probe_mus), n_sites))
    hole_pred = np.zeros((len(probe_mus), n_sites))
    manifold_density = np.full((len(probe_mus), 2, n_sites), np.nan)
    branch: list[str] = []

    model.eval()
    with torch.no_grad():
        mu_tensor = torch.tensor(
            [[mu] for mu in probe_mus],
            dtype=model_dtype(model),
            device=device,
        )
        psi_pred_all = model(mu_tensor)[1].detach().cpu().numpy()

    spectra, frames = exact_spectrum(hamiltonian, probe_mus, eigenvectors=True)
    for col, mu in enumerate(probe_mus):
        eigenvalues, eigenvectors = spectra[col], frames[col]
        psi = psi_pred_all[col]

        if abs(mu) < transition:
            rho_p, rho_h = near_zero_pair_density(eigenvalues, eigenvectors, n_sites)
            manifold_density[col, 0] = rho_p
            manifold_density[col, 1] = rho_h
            particle_exact[col] = rho_p / 2.0
            hole_exact[col] = rho_h / 2.0
            pred_p, pred_h = predicted_pair_density(psi, n_sites)
            particle_pred[col] = pred_p / 2.0
            hole_pred[col] = pred_h / 2.0
            branch.append("keep")
            continue

        psi_ref = eigenvectors[:, split_index]
        particle_exact[col] = psi_ref[:n_sites] ** 2
        hole_exact[col] = psi_ref[n_sites:] ** 2
        psi_xi = np.concatenate([psi[n_sites:], psi[:n_sites]])
        if branch_align and abs(psi_xi @ psi_ref) > abs(psi @ psi_ref):
            psi = psi_xi
            branch.append("Xi-flip")
        else:
            branch.append("keep")
        particle_pred[col] = psi[:n_sites] ** 2
        hole_pred[col] = psi[n_sites:] ** 2

    return WavefunctionSweep(
        probe_mus=list(probe_mus),
        sites=sites,
        particle_exact=particle_exact,
        hole_exact=hole_exact,
        particle_pred=particle_pred,
        hole_pred=hole_pred,
        manifold_density=manifold_density,
        branch=branch,
    )
