"""The metric columns both scripts score a trained run on, convergence included."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
from _energy_bands import energy_band_columns

from analysis.visualisation import (
    lowest_pair_metrics,
    near_zero_pair_density,
    predict_eigenpair,
    predicted_pair_density,
    sweep_spectrum,
)
from kitaev import MU_GRID, EigenpairModel, Problem
from kitaev.analytical import exact_reference, exact_spectrum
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
#: The lowest-pair columns a ladder row keeps.
LADDER_PAIR_COLUMNS = (
    "e_mae_topological",
    "subspace_infidelity_mean",
    "subspace_infidelity_max",
)


def topo_density_maes(
    adapter: Any,
    *,
    problem: Problem,
    device: Any = "cpu",
) -> tuple[float, float]:
    """Return the topological-phase site-density errors, gauge-invariant and raw.

    Both are MAEs over the ``|mu| < 2t`` points of ``MU_GRID`` with each
    state unit-normalised: the projector diagonal onto ``span{psi, Xi psi}``
    against the two smallest-``|E|`` exact eigenvectors, and the raw sector
    densities against one ``eigh`` representative.

    Args:
        adapter: An eigenpair model returning ``(energy, psi)``, ``psi`` of
            shape ``(batch, 2 * n_sites)``.
        problem: The chain the adapter was trained for.
        device: Device of the adapter.

    Returns:
        ``(pair_density_mae, raw_density_mae)``.
    """
    n_sites = problem.n_sites
    hamiltonian = problem.hamiltonian()
    mu = MU_GRID[np.abs(MU_GRID) < problem.transition]
    psi = predict_eigenpair(adapter, mu, device=device)[1]

    raw_gap = np.empty((mu.size, n_sites))
    pair_gap = np.empty((mu.size, n_sites))
    frames = exact_spectrum(hamiltonian, mu, eigenvectors=True)[1]
    # projector diagonal (particle sector) vs one eigh representative
    p_exact = near_zero_pair_density(exact_reference(hamiltonian, mu).near_zero)[0]
    for i, vecs in enumerate(frames):
        ref = vecs[:, n_sites] ** 2
        p_pred, _ = predicted_pair_density(psi[i], n_sites)
        pair_gap[i] = np.abs(p_pred - p_exact[i])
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

    Args:
        run: The trained run, in its final-epoch state.
        adapter: The run's eigenpair model, on ``run.device``.
        residual_key: The loss term whose ``train_`` series is the residual.

    Returns:
        The lowest-pair metrics on the preset's ``mu`` grid, the topological
        density errors, the final loss, the epoch count and wall time, then
        :func:`provenance`, then :func:`energy_band_columns`, in CSV column
        order.
    """
    history, device, problem = run.history, run.device, run.preset.problem
    mu_grid = run.preset.mu_grid
    pair_density_mae_topo, raw_density_mae_topo = topo_density_maes(
        adapter, problem=problem, device=device
    )
    sweep = sweep_spectrum(adapter, problem.hamiltonian(), mu_grid, device=device)
    return {
        **lowest_pair_metrics(adapter, problem, mu_grid, device=device, sweep=sweep),
        "pair_density_mae_topo": pair_density_mae_topo,
        "raw_density_mae_topo": raw_density_mae_topo,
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
    pair = lowest_pair_metrics(adapter, problem, MU_GRID, device=device, sweep=sweep)
    pair_mae, raw_mae = topo_density_maes(adapter, problem=problem, device=device)
    return {
        **{k: pair[k] for k in LADDER_PAIR_COLUMNS},
        "pair_density_mae_topo": pair_mae,
        "raw_density_mae_topo": raw_mae,
        "gauge_gap": raw_mae - pair_mae,
        **energy_band_columns(sweep, problem),
    }
