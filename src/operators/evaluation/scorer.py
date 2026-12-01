"""Scoring an operator against exact diagonalisation, case by case."""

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

from ..models import OperatorToBdGAdapter
from ..params import make_params
from ..refinement import rqi_refine

if TYPE_CHECKING:
    pass
from .model import FloatArray, OperatorCase, OperatorCaseScore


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
        """Return the exact BdG and singular-pair references for one case."""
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
        """Return one case's predictions scored as an :class:`OperatorCaseScore`."""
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
        """Return the refinement, residual and Wedin metrics of one case's output."""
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
    """Return the sign-free relative L2 error of ``(u, v)`` against the exact pair."""

    def _sign_free_sq(x: FloatArray, target: FloatArray) -> FloatArray:
        plus = ((x - target) ** 2).sum(axis=1)
        minus = ((x + target) ** 2).sum(axis=1)
        result: FloatArray = np.minimum(plus, minus)
        return result

    result: FloatArray = np.sqrt(
        0.5 * (_sign_free_sq(u, ref.u_star) + _sign_free_sq(v, ref.v_star))
    )
    return result


if __name__ == "__main__":
    from ..params import split_params

    class ExactPair(torch.nn.Module):
        """An "operator" returning the exact smallest singular pair."""

        def __init__(self) -> None:
            """Hold one parameter, which the scorer reads its dtype from."""
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

        def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Return ``(u, v)``, each of shape ``(B, N)``.

            Args:
                params: Parameter rows ``(mu, pairing, N)``, one shared ``N``.

            Returns:
                The exact pair at each row.
            """
            mu, pairing, n_sites = split_params(params)
            h = chiral_block_batched(mu, n_sites, 1.0, pairing)
            left, _, right_t = torch.linalg.svd(h)
            return left[..., -1], right_t[..., -1, :]

    cases = [OperatorCase(8, 0.5, "train"), OperatorCase(12, 0.3, "held-out")]
    scorer = OperatorScorer(cases, mu_grid=np.linspace(0.05, 4.0, 30))
    for score in scorer.score(ExactPair()):
        summary = score.summary
        print(score.case, {k: f"{summary[k]:.1e}" for k in ("e_mae", "infidelity")})
        assert summary["e_mae"] < 1e-10 and summary["infidelity"] < 1e-10
