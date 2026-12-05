"""The metric columns both scripts score a trained run on, convergence included.

See README.md, Design notes: The CSV columns and Convergence read-out.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
from _energy_bands import energy_band_columns
from _harness import MU_GRID, PROBLEM

from analysis.visualisation import (
    model_dtype,
    near_zero_pair_density,
    predicted_pair_density,
    sweep_mu_reflection,
    sweep_spectrum,
)
from kitaev import EigenpairModel, Problem
from kitaev.analytical import exact_spectrum
from trainkit import Run

__all__ = [
    "CONVERGENCE_DECADE_TOL",
    "comparison_columns",
    "ladder_columns",
    "provenance",
    "state_dict_sha256",
    "tail_decades",
    "topo_density_maes",
]

#: A run is converged when its residual and its subspace infidelity each fell
#: by less than this many base-10 decades over the final quarter of training.
CONVERGENCE_DECADE_TOL = 0.3


def topo_density_maes(
    adapter: Any,
    *,
    problem: Problem = PROBLEM,
    device: Any = "cpu",
) -> tuple[float, float]:
    """Return the topological-phase site-density errors, gauge-invariant and raw.

    Both are MAEs over the ``|mu| < 2t`` points of ``MU_GRID`` with each
    state unit-normalised: the projector diagonal onto ``span{psi, Xi psi}``
    against the two smallest-``|E|`` exact eigenvectors, and the raw sector
    densities against one ``eigh`` representative. See
    ``src/siren_lowest/README.md``, Design notes.

    Args:
        adapter: An eigenpair model returning ``(energy, psi)``, ``psi`` of
            shape ``(batch, 2 * n_sites)``.
        problem: The chain the adapter was trained for.
        device: Device of the adapter.

    Returns:
        ``(pair_density_mae, raw_density_mae)``.
    """
    adapter.eval()
    n_sites = problem.n_sites
    hamiltonian = problem.hamiltonian()
    mu = MU_GRID[np.abs(MU_GRID) < problem.transition]
    with torch.no_grad():
        mu_tensor = torch.tensor(mu[:, None], dtype=model_dtype(adapter), device=device)
        psi = adapter(mu_tensor)[1].detach().cpu().numpy()
    psi = psi / np.linalg.norm(psi, axis=1, keepdims=True)

    raw_gap = np.empty((mu.size, n_sites))
    pair_gap = np.empty((mu.size, n_sites))
    spectra, frames = exact_spectrum(hamiltonian, mu, eigenvectors=True)
    for i, (w, vecs) in enumerate(zip(spectra, frames, strict=True)):
        # projector diagonal (particle sector) vs one eigh representative
        p_exact, _ = near_zero_pair_density(w, vecs, n_sites)
        ref = vecs[:, n_sites] ** 2
        p_pred, _ = predicted_pair_density(psi[i], n_sites)
        pair_gap[i] = np.abs(p_pred - p_exact)
        raw_gap[i] = np.abs(psi[i, :n_sites] ** 2 - ref[:n_sites]) + np.abs(
            psi[i, n_sites:] ** 2 - ref[n_sites:]
        )
    return float(np.mean(pair_gap)), float(np.mean(raw_gap))


def state_dict_sha256(model: torch.nn.Module) -> str:
    """Hash a model's parameters and buffers, key by key in sorted order.

    Args:
        model: The model whose ``state_dict`` is hashed.

    Returns:
        The SHA-256 hex digest, matching the weights of its checkpoint.
    """
    digest = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tail_decades(series: list[float], frac: float = 0.25) -> float:
    """Return the base-10 decades a positive series fell across its final ``frac``.

    See README.md, Design notes: Convergence read-out.

    Args:
        series: The per-epoch values.
        frac: The share of the series counted as its tail.

    Returns:
        The decades of descent, or 0.0 for a series shorter than 8 points or
        an endpoint that is not positive.
    """
    if len(series) < 8:
        return 0.0
    tail = series[-max(4, int(len(series) * frac)) :]
    window = max(1, len(tail) // 4)
    start = float(np.mean(tail[:window]))
    end = float(np.mean(tail[-window:]))
    if start <= 0.0 or end <= 0.0:
        return 0.0
    return math.log10(start) - math.log10(end)


def provenance(run: Run[Any], residual_key: str) -> dict[str, Any]:
    """Return the provenance and convergence columns of one run's metric row.

    See README.md, Design notes: Convergence read-out.

    Args:
        run: The trained run, in its final-epoch state.
        residual_key: The loss term whose ``train_`` series is the residual.

    Returns:
        ``restore_best``, ``completed``, ``final_epoch``, ``best_val_epoch``,
        ``best_val_loss``, ``state_dict_sha256``, ``var_tail_decades``,
        ``infidelity_tail_decades`` and ``converged``, in that order.
    """
    history, two_phase = run.history, run.two_phase
    final_epoch = len(history["train_loss"])
    val_loss = history.get("val_loss", [])
    residual = history.get(f"train_{residual_key}", history["train_loss"])
    var_tail = tail_decades(residual)
    infidelity_tail = tail_decades(history["probe_subspace_infidelity"])
    expected_epochs = two_phase.adam_epochs + max(0, two_phase.lbfgs_epochs)
    return {
        "restore_best": run.trainer.restore_best,
        "completed": final_epoch >= expected_epochs,
        "final_epoch": final_epoch,
        "best_val_epoch": (
            min(range(len(val_loss)), key=val_loss.__getitem__) + 1
            if val_loss
            else None
        ),
        "best_val_loss": min(val_loss) if val_loss else None,
        "state_dict_sha256": state_dict_sha256(run.model),
        "var_tail_decades": round(var_tail, 3),
        "infidelity_tail_decades": round(infidelity_tail, 3),
        "converged": var_tail < CONVERGENCE_DECADE_TOL
        and infidelity_tail < CONVERGENCE_DECADE_TOL,
    }


def comparison_columns(
    run: Run[Any], adapter: EigenpairModel, residual_key: str
) -> dict[str, Any]:
    """Return a comparison row's columns after ``model`` and ``seed``.

    See README.md, Design notes: The CSV columns.

    Args:
        run: The trained run; its history carries the final probe metrics.
        adapter: The run's eigenpair model, on ``run.device``.
        residual_key: The loss term whose ``train_`` series is the residual.

    Returns:
        The final probe metrics, the topological density errors, the
        reflection residual, the final loss, the epoch count and wall time,
        then :func:`provenance`, then :func:`energy_band_columns` on the
        probe's grid, in CSV column order.
    """
    history, device, problem = run.history, run.device, run.preset.problem
    pair_density_mae_topo, raw_density_mae_topo = topo_density_maes(
        adapter, problem=problem, device=device
    )
    sweep = sweep_spectrum(
        adapter, problem.hamiltonian(), run.preset.mu_grid, device=device
    )
    return {
        "e_mae_full": history["probe_e_mae"][-1],
        "e_mae_topological": history["probe_e_mae_topological"][-1],
        "e_mae_trivial": history["probe_e_mae_trivial"][-1],
        "subspace_infidelity_mean": history["probe_subspace_infidelity"][-1],
        "subspace_infidelity_max": history["probe_subspace_infidelity_max"][-1],
        "edge_mae": history["probe_edge_mae"][-1],
        "pair_density_mae_topo": pair_density_mae_topo,
        "raw_density_mae_topo": raw_density_mae_topo,
        "psi_norm": history["probe_psi_norm"][-1],
        "reflection_residual": sweep_mu_reflection(
            adapter, device=device, n_points=200
        ).max_abs_diff,
        "train_loss_final": history["train_loss"][-1],
        "epochs": len(history["train_loss"]),
        "wall_seconds": round(run.wall_seconds, 1),
        **provenance(run, residual_key),
        **energy_band_columns(sweep, problem),
    }


def ladder_columns(
    adapter: EigenpairModel, problem: Problem, device: Any
) -> dict[str, float]:
    """Return a size-ladder row's error columns, scored on ``MU_GRID``.

    See README.md, Design notes: The CSV columns.

    Args:
        adapter: The run's eigenpair model.
        problem: The chain the adapter was trained for.
        device: Device of the adapter.

    Returns:
        ``e_mae_topological``, ``subspace_infidelity_mean``,
        ``subspace_infidelity_max``, ``pair_density_mae_topo``,
        ``raw_density_mae_topo`` and ``gauge_gap``, then
        :func:`energy_band_columns`, in that order.
    """
    sweep = sweep_spectrum(adapter, problem.hamiltonian(), MU_GRID, device=device)
    topo = np.abs(MU_GRID) < problem.transition
    infidelity = 1.0 - sweep.subspace_fidelity
    pair_mae, raw_mae = topo_density_maes(adapter, problem=problem, device=device)
    return {
        "e_mae_topological": float(sweep.abs_error[topo].mean()),
        "subspace_infidelity_mean": float(infidelity.mean()),
        "subspace_infidelity_max": float(infidelity.max()),
        "pair_density_mae_topo": pair_mae,
        "raw_density_mae_topo": raw_mae,
        "gauge_gap": raw_mae - pair_mae,
        **energy_band_columns(sweep, problem),
    }
