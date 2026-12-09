"""The data a scored operator case carries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class OperatorCase:
    """One chain the operator is scored on.

    Attributes:
        n_sites: Number of sites, ``N``.
        pairing: Pairing amplitude, ``delta``.
        band: Label grouping cases in reports.
    """

    n_sites: int
    pairing: float
    band: str = "train"


@dataclass(frozen=True)
class OperatorCaseScore:
    """Per-``mu`` errors of one operator on one :class:`OperatorCase`.

    Attributes:
        case: The chain scored.
        mu_grid: The ``mu`` values, shape ``(n_mu,)``.
        e_pred: Predicted energy.
        e_exact: Exact lowest non-negative eigenvalue.
        infidelity: ``1 - ||P psi_pred||``, in ``[0, 1]``.
        rel_l2: Sign-free relative L2 error of ``(u, v)``.
        edge_pred: Predicted edge weight.
        edge_exact: Exact edge weight.
        psi_pred: Predicted Nambu-basis eigenvector, shape ``(n_mu, 2N)``.
        rel_l2_refined: Relative L2 error after the scorer's
            Rayleigh-quotient steps.
        reaches_smallest: Whether those steps end on the smallest pair (the
            refined ``|lambda|`` is nearer ``sigma_1`` than ``sigma_2``).
        residual: Residual norm of the predicted pair.
        wedin_bound: Wedin's bound on the angle to the exact pair, ``inf``
            where ``|lambda| >= sigma_2``.
        sin_theta: The true sine of the larger of the two angles between
            ``u``, ``v`` and the exact pair.
        transition: The topological transition ``|mu| = 2 |t|`` of the case's
            chain.
        transition_halfwidth: Half-width ``w`` of the transition window, in
            the units of ``mu``.
    """

    case: OperatorCase
    mu_grid: FloatArray
    e_pred: FloatArray
    e_exact: FloatArray
    infidelity: FloatArray
    rel_l2: FloatArray
    edge_pred: FloatArray
    edge_exact: FloatArray
    psi_pred: FloatArray
    rel_l2_refined: FloatArray
    reaches_smallest: npt.NDArray[np.bool_]
    residual: FloatArray
    wedin_bound: FloatArray
    sin_theta: FloatArray
    transition: float
    transition_halfwidth: float

    @property
    def below_transition(self) -> npt.NDArray[np.bool_]:
        """Mask of the grid points with ``|mu| < transition``."""
        mask: npt.NDArray[np.bool_] = np.abs(self.mu_grid) < self.transition
        return mask

    @property
    def phase_regions(self) -> dict[str, npt.NDArray[np.bool_]]:
        """Disjoint masks ``topological``, ``transition`` and ``trivial``.

        With ``T`` the transition and ``w`` its half-width:
        ``|mu| < T - w``, ``|(|mu| - T)| <= w`` and ``|mu| > T + w``.
        """
        distance = np.abs(self.mu_grid) - self.transition
        width = self.transition_halfwidth
        return {
            "topological": distance < -width,
            "transition": np.abs(distance) <= width,
            "trivial": distance > width,
        }

    @property
    def summary(self) -> dict[str, float]:
        """Scalar summary: energy MAE (overall, below and above the transition).

        Also the infidelity and the relative L2 errors, the latter overall and
        per phase region.
        """
        abs_err = np.abs(self.e_pred - self.e_exact)
        below = self.below_transition
        summary = {
            "e_mae": float(abs_err.mean()),
            "e_mae_below_transition": _masked_mean(abs_err, below),
            "e_mae_above_transition": _masked_mean(abs_err, ~below),
            "infidelity": float(self.infidelity.mean()),
            "infidelity_max": float(self.infidelity.max()),
            "rel_l2": float(self.rel_l2.mean()),
            "edge_mae": float(np.abs(self.edge_pred - self.edge_exact).mean()),
        }
        for region, mask in self.phase_regions.items():
            summary[f"rel_l2_{region}"] = _masked_mean(self.rel_l2, mask)
        summary["rel_l2_refined"] = float(self.rel_l2_refined.mean())
        summary["basin_rate"] = float(self.reaches_smallest.mean())
        summary["wedin_valid"] = float(np.mean(self.wedin_bound >= self.sin_theta))
        summary["wedin_bound_median"] = float(np.median(self.wedin_bound))
        return summary


def _masked_mean(values: FloatArray, mask: npt.NDArray[np.bool_]) -> float:
    """Return the mean of ``values[mask]``, or NaN if the mask is empty."""
    return float(values[mask].mean()) if mask.any() else float("nan")
