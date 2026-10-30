"""Scoring a chiral neural operator against exact diagonalisation.

An operator is scored on a set of chains, each an :class:`OperatorCase`
``(N, delta)`` tagged with a band (for example ``"train"``,
``"held-out"``, ``"extrapolation"``), over a common ``mu`` grid. Per case
and per ``mu`` the scorer records:

- the energy, the branch-resolved Rayleigh quotient, against the lowest
  non-negative BdG eigenvalue;
- the subspace infidelity ``1 - ||P psi||``, with ``P`` the projector on the
  two exact eigenvectors of smallest ``|E|`` (as
  :class:`kitaev.training.BdGEvaluationProbe` defines it);
- the relative L2 error of the singular pair,
  ``sqrt((min_s ||u - s u*||^2 + min_s ||v - s v*||^2) / 2)``, the standard
  neural-operator metric, made sign-free over the chiral gauges;
- the edge weight of ``psi`` against exact;
- the relative L2 error after ``refine_steps`` Rayleigh-quotient iterations
  from the prediction (:func:`kitaev.operators.rqi_refine`), and whether
  they reach the smallest singular pair: the operator's value as a warm
  start for an iterative solver;
- the residual ``sqrt(||h v - lambda u||^2 + ||h^T u - lambda v||^2)`` of
  the prediction, ``lambda = u^T h v``, and Wedin's bound
  ``sin(theta) <= residual / (sigma_2 - |lambda|)`` on its angle to the
  exact pair, with the true angle for comparison. The bound needs a lower
  bound on ``sigma_2``; the scorer uses the exact value. In use, an
  estimate of the bulk gap would take its place.

Phase means are reported over three disjoint regions of ``|mu|``: the
topological region below ``2t - w``, the trivial region above ``2t + w`` and
the transition window between, of half-width ``w``. Near the transition the
decay length is comparable to ``N``, and no coordinate makes the solution
independent of the chain length, so mixing the window into either phase
would hide what each phase does. The energy errors keep the plain split at
``|mu| = 2t``.

The exact references are computed once per case at construction, so
:class:`OperatorScorer` can run every few epochs inside
:class:`OperatorEvaluationProbe` as well as once on the final model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch

from kitaev.analytical import (
    KitaevChainHamiltonian,
    chiral_block,
    chiral_block_batched,
    edge_weight,
    exact_reference,
)
from kitaev.training.callbacks import TrainingCallback
from kitaev.training.utils import TrainingHistory

from .models import OperatorToBdGAdapter
from .params import make_params
from .refinement import rqi_refine

if TYPE_CHECKING:
    from sesh import Session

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
        infidelity: ``1 - ||P psi_pred||``.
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
        transition_halfwidth: Half-width ``w`` of the transition window, in
            units of ``t``.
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
    transition_halfwidth: float = 0.2

    @property
    def topological(self) -> npt.NDArray[np.bool_]:
        """Mask of the grid points with ``|mu| < 2t`` (at ``t = 1``)."""
        mask: npt.NDArray[np.bool_] = np.abs(self.mu_grid) < 2.0
        return mask

    @property
    def phase_regions(self) -> dict[str, npt.NDArray[np.bool_]]:
        """Disjoint masks ``topological``, ``transition`` and ``trivial``.

        At ``t = 1``: ``|mu| < 2 - w``, ``|(|mu| - 2)| <= w`` and
        ``|mu| > 2 + w``, with ``w`` the transition half-width.
        """
        distance = np.abs(self.mu_grid) - 2.0
        width = self.transition_halfwidth
        return {
            "topological": distance < -width,
            "transition": np.abs(distance) <= width,
            "trivial": distance > width,
        }

    @property
    def summary(self) -> dict[str, float]:
        """Scalar summary: energy MAE (overall, per phase), infidelity, rel L2."""
        abs_err = np.abs(self.e_pred - self.e_exact)
        topo = self.topological
        summary = {
            "e_mae": float(abs_err.mean()),
            "e_mae_topological": _masked_mean(abs_err, topo),
            "e_mae_trivial": _masked_mean(abs_err, ~topo),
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


_WORST_CASE_MINIMUM = ("basin_rate", "wedin_valid")


def _masked_mean(values: FloatArray, mask: npt.NDArray[np.bool_]) -> float:
    """Mean of ``values[mask]``, or NaN if the mask is empty."""
    return float(values[mask].mean()) if mask.any() else float("nan")


@dataclass(frozen=True)
class _CaseReference:
    """Exact quantities cached for one case."""

    energy: FloatArray
    edge_weight: FloatArray
    near_zero: FloatArray
    u_star: FloatArray
    v_star: FloatArray
    sigma_1: FloatArray
    sigma_2: FloatArray


@dataclass(frozen=True)
class _RefinedMetrics:
    """Refinement, residual and Wedin metrics of one case.

    The fields are those of :class:`OperatorCaseScore` with the same names
    (``rel_l2`` there is ``rel_l2_refined``).
    """

    rel_l2: FloatArray
    reaches_smallest: npt.NDArray[np.bool_]
    residual: FloatArray
    wedin_bound: FloatArray
    sin_theta: FloatArray


class OperatorScorer:
    """Scores an operator on fixed cases against cached exact references.

    Attributes:
        cases: The chains scored, in order.
        mu_grid: The common ``mu`` grid.
        hopping: Hopping ``t``.
        n_edge_sites: Sites per end counted in the edge weight.
        refine_steps: Rayleigh-quotient iterations behind the refined
            metrics.
        transition_halfwidth: Half-width of the transition window, in units
            of ``t``.
    """

    def __init__(
        self,
        cases: Sequence[OperatorCase],
        *,
        mu_grid: FloatArray | None = None,
        hopping: float = 1.0,
        n_edge_sites: int = 2,
        refine_steps: int = 2,
        transition_halfwidth: float = 0.2,
    ) -> None:
        """Diagonalise every case once on the grid.

        Args:
            cases: The chains to score.
            mu_grid: The ``mu`` grid; 200 points over ``[0.05, 4t]`` by
                default.
            hopping: Hopping ``t``.
            n_edge_sites: Sites per end for the edge weight.
            refine_steps: Rayleigh-quotient iterations behind the refined
                metrics.
            transition_halfwidth: Half-width of the transition window, in
                units of ``t``.
        """
        self.cases = tuple(cases)
        if mu_grid is None:
            mu_grid = np.linspace(0.05, 4.0 * hopping, 200)
        self.mu_grid = np.asarray(mu_grid, dtype=float)
        self.hopping = hopping
        self.n_edge_sites = n_edge_sites
        self.refine_steps = refine_steps
        self.transition_halfwidth = transition_halfwidth
        self._references = [self._reference(case) for case in self.cases]

    def _reference(self, case: OperatorCase) -> _CaseReference:
        """Exact BdG and singular-pair references for one case."""
        hamiltonian = KitaevChainHamiltonian(
            n_sites=case.n_sites, hopping=self.hopping, pairing=case.pairing
        )
        exact = exact_reference(hamiltonian, self.mu_grid, self.n_edge_sites)
        u_star = np.empty((len(self.mu_grid), case.n_sites))
        v_star = np.empty_like(u_star)
        sigmas = np.empty((len(self.mu_grid), 2))
        for i, mu in enumerate(self.mu_grid):
            left, singular, right_t = np.linalg.svd(
                chiral_block(float(mu), case.n_sites, self.hopping, case.pairing)
            )
            u_star[i] = left[:, -1]
            v_star[i] = right_t[-1]
            sigmas[i] = singular[-1], singular[-2]
        return _CaseReference(
            exact.energy,
            exact.edge_weight,
            exact.near_zero,
            u_star,
            v_star,
            sigmas[:, 0],
            sigmas[:, 1],
        )

    def score(self, model: torch.nn.Module) -> list[OperatorCaseScore]:
        """Score ``model`` on every case.

        Args:
            model: A chiral operator returning ``(u, v)`` for a parameter
                batch. It is put in eval mode for the sweep and restored.

        Returns:
            One :class:`OperatorCaseScore` per case, in order.
        """
        adapter = OperatorToBdGAdapter(model, hopping=self.hopping)
        param = next(model.parameters())
        was_training = model.training
        model.eval()
        scores = []
        with torch.no_grad():
            mu = torch.tensor(self.mu_grid, dtype=param.dtype, device=param.device)
            for case, ref in zip(self.cases, self._references, strict=True):
                energy, psi = adapter(make_params(mu, case.pairing, case.n_sites))
                scores.append(self._case_score(case, ref, energy, psi))
        model.train(was_training)
        return scores

    def _case_score(
        self,
        case: OperatorCase,
        ref: _CaseReference,
        energy: torch.Tensor,
        psi: torch.Tensor,
    ) -> OperatorCaseScore:
        """Turn one case's predictions into an :class:`OperatorCaseScore`."""
        n_sites = case.n_sites
        psi_np = psi.detach().cpu().double().numpy()
        # psi = ((u + v) / 2, (u - v) / 2), so u and v are its sum and difference.
        u = psi_np[:, :n_sites] + psi_np[:, n_sites:]
        v = psi_np[:, :n_sites] - psi_np[:, n_sites:]

        rel_l2 = _pair_rel_l2(u, v, ref)
        refined = self._refined_metrics(case, ref, u, v)
        projection = np.einsum("gij,gi->gj", ref.near_zero, psi_np)
        return OperatorCaseScore(
            case=case,
            mu_grid=self.mu_grid,
            # |E|: the adapter leaves the branch unresolved where |lambda_R| is
            # below its tolerance, and E and -E are the same physical state.
            e_pred=np.abs(energy.detach().cpu().double().numpy().reshape(-1)),
            e_exact=ref.energy,
            infidelity=1.0 - np.linalg.norm(projection, axis=1),
            rel_l2=rel_l2,
            edge_pred=edge_weight(psi_np, self.n_edge_sites),
            edge_exact=ref.edge_weight,
            psi_pred=psi_np,
            transition_halfwidth=self.transition_halfwidth,
            rel_l2_refined=refined.rel_l2,
            reaches_smallest=refined.reaches_smallest,
            residual=refined.residual,
            wedin_bound=refined.wedin_bound,
            sin_theta=refined.sin_theta,
        )

    def _refined_metrics(
        self, case: OperatorCase, ref: _CaseReference, u: FloatArray, v: FloatArray
    ) -> _RefinedMetrics:
        """Refinement, residual and Wedin metrics of one case's prediction."""
        mu = torch.tensor(self.mu_grid, dtype=torch.float64).reshape(-1, 1)
        h_batch = chiral_block_batched(mu, case.n_sites, self.hopping, case.pairing)
        h_np = h_batch.numpy()
        # u and v are unit norm up to float32 rounding; renormalise in float64.
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        u_ref, v_ref = rqi_refine(
            torch.from_numpy(u), torch.from_numpy(v), h_batch, steps=self.refine_steps
        )
        u_ref_np, v_ref_np = u_ref.numpy(), v_ref.numpy()
        lam_ref = np.abs(np.einsum("gi,gij,gj->g", u_ref_np, h_np, v_ref_np))
        h_v = np.einsum("gij,gj->gi", h_np, v)
        ht_u = np.einsum("gji,gj->gi", h_np, u)
        lam = np.einsum("gi,gi->g", u, h_v)
        residual = np.sqrt(
            ((h_v - lam[:, None] * u) ** 2).sum(axis=1)
            + ((ht_u - lam[:, None] * v) ** 2).sum(axis=1)
        )
        gap = ref.sigma_2 - np.abs(lam)
        safe_gap = np.where(gap > 0.0, gap, 1.0)
        wedin = np.where(gap > 0.0, residual / safe_gap, np.inf)
        cos_u = np.abs(np.einsum("gi,gi->g", u, ref.u_star)).clip(max=1.0)
        cos_v = np.abs(np.einsum("gi,gi->g", v, ref.v_star)).clip(max=1.0)
        return _RefinedMetrics(
            rel_l2=_pair_rel_l2(u_ref_np, v_ref_np, ref),
            reaches_smallest=np.abs(lam_ref - ref.sigma_1)
            < 0.5 * (ref.sigma_2 - ref.sigma_1),
            residual=residual,
            wedin_bound=wedin,
            sin_theta=np.sqrt(1.0 - np.minimum(cos_u, cos_v) ** 2),
        )


def _pair_rel_l2(u: FloatArray, v: FloatArray, ref: _CaseReference) -> FloatArray:
    """Sign-free relative L2 error of ``(u, v)`` against the exact pair."""

    def sign_free_sq(x: FloatArray, target: FloatArray) -> FloatArray:
        plus = ((x - target) ** 2).sum(axis=1)
        minus = ((x + target) ** 2).sum(axis=1)
        result: FloatArray = np.minimum(plus, minus)
        return result

    result: FloatArray = np.sqrt(
        0.5 * (sign_free_sq(u, ref.u_star) + sign_free_sq(v, ref.v_star))
    )
    return result


def summarise_by_band(
    scores: Sequence[OperatorCaseScore],
) -> dict[str, dict[str, float]]:
    """Aggregate case summaries per band.

    Means are taken over the cases of a band, except ``infidelity_max``,
    which is the worst case, and ``basin_rate`` and ``wedin_valid``, which
    are the worst case as well: a band passes only if every chain does.
    Cases where a metric is undefined (a per-phase energy MAE on a grid
    without that phase) are skipped, and a metric no case defines is NaN.

    Args:
        scores: Case scores from :meth:`OperatorScorer.score`.

    Returns:
        ``{band: {metric: value}}`` in order of first appearance.
    """
    grouped: dict[str, list[dict[str, float]]] = {}
    for score in scores:
        grouped.setdefault(score.case.band, []).append(score.summary)
    result: dict[str, dict[str, float]] = {}
    for band, summaries in grouped.items():
        result[band] = {}
        for key in summaries[0]:
            values = np.array([s[key] for s in summaries])
            if key == "infidelity_max":
                result[band][key] = float(values.max())
            elif key in _WORST_CASE_MINIMUM:
                result[band][key] = float(values.min())
            else:
                result[band][key] = _masked_mean(values, ~np.isnan(values))
    return result


class OperatorEvaluationProbe(TrainingCallback):
    """Records per-band operator errors into the training history.

    The operator counterpart of :class:`kitaev.training.BdGEvaluationProbe`:
    every ``every`` epochs (and on the first) it scores the model with an
    :class:`OperatorScorer` and appends ``probe_<band>_<metric>`` for each
    band and metric of :func:`summarise_by_band`, plus ``probe_epoch``.

    Attributes:
        scorer: The scorer run at each evaluation.
        every: Epoch interval between evaluations.
    """

    def __init__(
        self,
        scorer: OperatorScorer,
        *,
        every: int = 100,
        session: Session | None = None,
    ) -> None:
        """Initialise the probe.

        Args:
            scorer: The scorer, with its cases and references prepared.
            every: Epoch interval between evaluations.
            session: Optional :class:`sesh.Session` to log each evaluation.
        """
        self.scorer = scorer
        self.every = every
        self.session = session
        self._calls = 0

    def on_epoch_end(
        self,
        epoch: int,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Evaluate on the first epoch and every ``every`` after."""
        del epoch
        self._calls += 1
        if self._calls != 1 and self._calls % self.every != 0:
            return
        bands = summarise_by_band(self.scorer.score(model))
        history.record("probe_epoch", float(self._calls))
        for band, metrics in bands.items():
            for key, value in metrics.items():
                history.record(f"probe_{band}_{key}", value)
        if self.session is not None:
            parts = [
                f"{band}: E MAE {m['e_mae']:.2e}, rel L2 {m['rel_l2']:.2e}, "
                f"infid max {m['infidelity_max']:.2e}, basin {m['basin_rate']:.0%}"
                for band, m in bands.items()
            ]
            self.session.info(f"probe | epoch {self._calls:>5d} | " + " | ".join(parts))
