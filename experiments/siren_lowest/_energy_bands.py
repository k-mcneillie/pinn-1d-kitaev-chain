"""The energy MAE per topological band, beside the MAE of predicting E = 0.

See README.md, Design notes: The energy baseline.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from analysis.visualisation import SpectralSweep
from kitaev import Problem

__all__ = [
    "DEEP_EDGE",
    "ENERGY_BANDS",
    "band_masks",
    "baseline_key",
    "energy_band_columns",
]

#: The deep/shoulder split of the topological phase, in units of ``|t|``.
DEEP_EDGE = 1.8

#: The bands the energy MAE and its baseline are reported over, in column order.
ENERGY_BANDS = ("full", "topological", "topo_deep", "topo_shoulder")


def band_masks(
    problem: Problem, mu_grid: npt.NDArray[np.float64]
) -> dict[str, npt.NDArray[np.bool_]]:
    """Return the grid mask of each energy band, keyed as in ``ENERGY_BANDS``.

    Args:
        problem: The chain; its hopping sets the band edges.
        mu_grid: The chemical-potential grid, shape ``(n_mu,)``.

    Returns:
        Boolean masks of shape ``(n_mu,)``: every point, ``|mu| < 2|t|``,
        ``|mu| < DEEP_EDGE |t|`` and ``DEEP_EDGE |t| <= |mu| < 2|t|``.
    """
    magnitude = np.abs(np.asarray(mu_grid, dtype=float))
    topological = magnitude < problem.transition
    deep = topological & (magnitude < DEEP_EDGE * abs(problem.hopping))
    return {
        "full": np.ones_like(topological),
        "topological": topological,
        "topo_deep": deep,
        "topo_shoulder": topological & ~deep,
    }


def baseline_key(key: str) -> str:
    """Return the E = 0 baseline column of an energy MAE column.

    Args:
        key: An energy MAE column, ``e_mae_<band>``.

    Returns:
        Its baseline column, ``e_zero_mae_<band>``.

    Raises:
        ValueError: If ``key`` is not an ``e_mae_`` column.
    """
    if not key.startswith("e_mae_"):
        raise ValueError(f"not an energy MAE column: {key!r}")
    return "e_zero_" + key.removeprefix("e_")


def _masked_mean(values: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_]) -> float:
    """Return the mean of ``values[mask]``, or NaN if the mask selects nothing."""
    return float(values[mask].mean()) if mask.any() else float("nan")


def energy_band_columns(sweep: SpectralSweep, problem: Problem) -> dict[str, float]:
    """Return the deep and shoulder energy MAEs and the E = 0 baseline per band.

    The baseline is the MAE of predicting ``E = 0`` at every point, that is the
    mean ``|E_exact|`` over the band.

    Args:
        sweep: The model's sweep; its ``mu``, ``abs_error`` and
            ``energy_exact`` are read.
        problem: The chain the sweep was diagonalised for.

    Returns:
        ``e_mae_topo_deep``, ``e_mae_topo_shoulder``, then ``e_zero_mae_<band>``
        for each band of ``ENERGY_BANDS``, in that order; NaN for an empty band.
    """
    masks = band_masks(problem, sweep.mu)
    zero_error = np.abs(sweep.energy_exact)
    columns = {
        f"e_mae_{band}": _masked_mean(sweep.abs_error, masks[band])
        for band in ("topo_deep", "topo_shoulder")
    }
    for band in ENERGY_BANDS:
        columns[baseline_key(f"e_mae_{band}")] = _masked_mean(zero_error, masks[band])
    return columns
