"""The per-seed CSV columns of ``chiral_svd_spectrum.py`` and their writer."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from analysis.visualisation import (
    det_sign_agreement,
    near_zero_criteria,
    sweep_mu_reflection,
    sweep_svd_spectrum,
)
from siren_spectrum import ChiralFullToBdGAdapter, ChiralSVD
from trainkit import Run, TrainingHistory

# mu points of the reflection residual over [0, 4].
REFLECTION_POINTS = 200


def lowest_pair_metrics(
    history: TrainingHistory,
    adapter: torch.nn.Module,
    device: torch.device | str,
) -> dict[str, float]:
    """Return the columns shared with ``four_model_comparison.csv``.

    Args:
        history: The run history, holding the ``BdGEvaluationProbe`` series.
        adapter: The model as a dual-head ``(E, psi)`` module.
        device: Device for the reflection sweep.

    Returns:
        The last probe values plus ``reflection_residual``, the largest
        ``| |E(mu)| - |E(-mu)| |`` over ``mu`` in ``[0, 4]``.
    """
    reflection = sweep_mu_reflection(adapter, device=device, n_points=REFLECTION_POINTS)
    return {
        "e_mae_full": history["probe_e_mae"][-1],
        "e_mae_topological": history["probe_e_mae_topological"][-1],
        "e_mae_trivial": history["probe_e_mae_trivial"][-1],
        "subspace_infidelity_mean": history["probe_subspace_infidelity"][-1],
        "subspace_infidelity_max": history["probe_subspace_infidelity_max"][-1],
        "edge_mae": history["probe_edge_mae"][-1],
        "reflection_residual": reflection.max_abs_diff,
        "psi_norm": history["probe_psi_norm"][-1],
    }


def spectrum_metrics(run: Run[ChiralSVD]) -> dict[str, float]:
    """Return the whole-spectrum columns, from the ``SpectrumEvaluationProbe`` history.

    Args:
        run: A finished ``ChiralSVD`` run.

    Returns:
        The last spectrum-probe values plus ``det_sign_agreement`` over the
        preset's ``mu_grid``.
    """
    history, problem = run.history, run.preset.problem
    sweep = sweep_svd_spectrum(
        run.model, problem.hamiltonian(), run.preset.mu_grid, device=run.device
    )
    return {
        "spectrum_mae": history["probe_spectrum_mae"][-1],
        "spectrum_mae_bulk": history["probe_spectrum_mae_bulk"][-1],
        "spectrum_mae_nearzero": history["probe_spectrum_mae_nearzero"][-1],
        "spectrum_max_abs": history["probe_spectrum_max_abs"][-1],
        "det_sign_agreement": det_sign_agreement(sweep),
    }


def physical_criteria(
    adapter: ChiralFullToBdGAdapter,
    mu_grid: np.ndarray,
    device: torch.device | str,
) -> dict[str, float]:
    """Return the gauge-robust near-zero criteria on the topological part of the grid.

    Args:
        adapter: The trained model's ``ChiralFullToBdGAdapter``.
        mu_grid: The evaluation grid, shape ``(n_mu,)``.
        device: Device for the forward passes.

    Returns:
        The columns of ``analysis.visualisation.near_zero_criteria`` over the
        points with ``|mu|`` below the transition.
    """
    problem = adapter.problem
    mus = mu_grid[np.abs(mu_grid) < problem.transition]
    return near_zero_criteria(
        adapter, adapter.model, problem.hamiltonian(), mus, device=device
    )


def write_rows(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Write the per-seed rows as a CSV, columns in the first row's order.

    Args:
        rows: One mapping per seed, all with the same keys.
        path: The CSV file to write.
    """
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
