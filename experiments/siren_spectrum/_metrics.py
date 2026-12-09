"""The whole-spectrum CSV columns of ``chiral_svd_spectrum.py``."""

from __future__ import annotations

import statistics
from typing import Any, cast

import numpy as np
import torch

from analysis.visualisation import (
    det_sign_agreement,
    near_zero_criteria,
    sweep_svd_spectrum,
)
from siren_spectrum import ChiralFullToBdGAdapter, ChiralSVD, SirenPINNChiralFull
from trainkit import Run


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
        cast(SirenPINNChiralFull, run.model),
        problem.hamiltonian(),
        run.preset.mu_grid,
        device=run.device,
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


def summarise(rows: list[dict[str, Any]]) -> str:
    """Return the median over seeds of the headline columns as a table.

    The physical near-zero criteria (topological subspace infidelity,
    ``sigma_1 / sigma_2``, Majorana localisation) lead; the raw spectrum
    MAE and its near-zero split follow as reference, since below the
    finite-size splitting the latter measures precision rather than physics.

    Args:
        rows: One CSV row per seed.

    Returns:
        A two-line table: column names, then medians.
    """
    keys = (
        "infidelity_topological",
        "sigma_gap_ratio",
        "majorana_localisation",
        "det_sign_agreement",
        "spectrum_mae_bulk",
        "spectrum_mae",
        "spectrum_mae_nearzero",
        "e_mae_full",
    )
    head = "  ".join(f"{k:>22}" for k in keys)
    cells = [f"{statistics.median(r[k] for r in rows):.3e}" for k in keys]
    return head + "\n" + "  ".join(f"{c:>22}" for c in cells)


def given(**values: Any) -> dict[str, Any]:
    """Return the keyword arguments that are not ``None``."""
    return {k: v for k, v in values.items() if v is not None}
