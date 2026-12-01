"""The lowest-eigenpair probe: scores a model against ``eigh`` during training.

See README.md, Design notes: BdGEvaluationProbe.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch

from kitaev import EigenpairModel, Problem
from kitaev.analytical import edge_weight, exact_reference
from trainkit import Callback, TrainingHistory

if TYPE_CHECKING:
    from sesh import Session

#: A callable turning the model under training into an eigenpair model.
ModelAdapter = Callable[[torch.nn.Module], EigenpairModel]


class BdGEvaluationProbe(Callback):
    """Record energy, edge-weight and eigenvector errors against ``eigh``.

    Evaluates the model on a fixed ``mu`` grid on the first epoch and every
    ``every`` epochs after, and appends the ``probe_*`` metrics to the run's
    history. See README.md, Design notes: BdGEvaluationProbe.

    Attributes:
        problem: The chain the exact references are diagonalised for.
        mu_grid: The chemical-potential grid the probe evaluates on.
        every: Evaluate once every this many epochs (plus the first).
    """

    def __init__(
        self,
        problem: Problem = Problem(),
        *,
        mu_grid: npt.NDArray[np.float64] | None = None,
        every: int = 100,
        n_edge_sites: int = 2,
        session: Session | None = None,
        adapt: ModelAdapter | None = None,
    ) -> None:
        """Diagonalise the exact references once and cache them.

        Args:
            problem: The chain the model was trained on.
            mu_grid: Grid to evaluate on. Defaults to 200 points spanning
                ``[0.05, 4 t]``.
            every: Epoch interval between evaluations. The first epoch is
                always evaluated so there is a baseline point.
            n_edge_sites: Sites counted at each end of the chain for the edge
                weight.
            session: Optional :class:`sesh.Session`; when given, each
                evaluation is also written to the run log.
            adapt: Optional callable mapping the model under training to an
                :class:`kitaev.EigenpairModel` sharing its parameters. Pass
                ``None`` (the default) when the model already returns
                ``(E_pred, psi_pred)``. For the chiral model pass
                ``lambda m: ChiralToBdGAdapter(m, problem)``.
        """
        self.problem = problem
        self.every = every
        self.n_edge_sites = n_edge_sites
        self.session = session
        self.adapt = adapt

        if mu_grid is None:
            mu_grid = np.linspace(0.05, 4.0 * problem.hopping, 200)
        self.mu_grid = np.asarray(mu_grid, dtype=float)

        self._e_exact, self._edge_exact, self._near_zero = exact_reference(
            problem.hamiltonian(), self.mu_grid, n_edge_sites
        )

        self._calls = 0

    def on_epoch_end(
        self,
        epoch: int,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Evaluate and record on the first epoch and every ``every`` after.

        Args:
            epoch: The current epoch (unused; the probe counts its own calls).
            model: The model under training, as the trainer passes it.
            history: The run's history, which receives the metrics.
        """
        del epoch
        self._calls += 1
        if self._calls != 1 and self._calls % self.every != 0:
            return
        self._evaluate(model, history)

    def _evaluate(
        self,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Run one forward sweep and append the ``probe_*`` metrics."""
        eval_model = self.adapt(model) if self.adapt is not None else model

        was_training = model.training
        eval_model.eval()
        param = next(model.parameters())
        with torch.no_grad():
            mu_tensor = torch.tensor(
                self.mu_grid[:, None], dtype=param.dtype, device=param.device
            )
            e_pred_t, psi_pred_t = eval_model(mu_tensor)
        if was_training:
            model.train()

        # |E|: E and -E are the same physical state; models that do not
        # branch-resolve their Rayleigh quotient may return either sign.
        e_pred = np.abs(e_pred_t.detach().cpu().numpy().reshape(-1))
        psi_pred = psi_pred_t.detach().cpu().numpy()

        # Normalise psi for the density / subspace metrics; report the raw
        # norm separately so a non-normalising model is still visible.
        psi_norm = np.linalg.norm(psi_pred, axis=1)
        psi_unit = psi_pred / np.clip(psi_norm, 1e-12, None)[:, None]

        abs_err = np.abs(e_pred - self._e_exact)
        # The transition sits at |mu| = 2t, so the phase split is on the
        # magnitude: this stays correct for a two-sided grid (e.g. the full
        # [-4t, 4t] domain), where mu < -2t is trivial too.
        topological = np.abs(self.mu_grid) < self.problem.transition
        trivial = ~topological

        edge_pred = edge_weight(psi_unit, self.n_edge_sites)
        edge_err = np.abs(edge_pred - self._edge_exact)

        projection = np.einsum("gij,gi->gj", self._near_zero, psi_unit)
        infidelity = 1.0 - np.linalg.norm(projection, axis=1)

        metrics = {
            "probe_epoch": float(self._calls),
            "probe_e_mae": float(abs_err.mean()),
            "probe_e_mae_topological": _safe_mean(abs_err, topological),
            "probe_e_mae_trivial": _safe_mean(abs_err, trivial),
            "probe_edge_mae": float(edge_err.mean()),
            "probe_subspace_infidelity": float(infidelity.mean()),
            "probe_subspace_infidelity_max": float(infidelity.max()),
            "probe_psi_norm": float(psi_norm.mean()),
        }
        for key, value in metrics.items():
            history.record(key, value)

        if self.session is not None:
            self.session.info(
                f"probe | step {self._calls:>5d} | "
                f"E MAE {metrics['probe_e_mae']:.3e} "
                f"(topo {metrics['probe_e_mae_topological']:.3e}, "
                f"triv {metrics['probe_e_mae_trivial']:.3e}) | "
                f"edge MAE {metrics['probe_edge_mae']:.3e} | "
                f"infidelity {metrics['probe_subspace_infidelity']:.3e} "
                f"(max {metrics['probe_subspace_infidelity_max']:.3e})"
            )


def _safe_mean(values: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_]) -> float:
    """Return the mean of ``values[mask]``, or NaN if the mask selects nothing."""
    if not mask.any():
        return float("nan")
    return float(values[mask].mean())


if __name__ == "__main__":
    from kitaev.analytical import bdg_block_batched

    problem = Problem(n_sites=8)

    class Exact(EigenpairModel):
        """The exact lowest non-negative eigenpair, by ``eigh`` per batch."""

        def __init__(self) -> None:
            """Hold one parameter, which the probe reads its device from."""
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Return ``(E, psi)`` of shapes ``(B, 1)`` and ``(B, 2N)``.

            Args:
                x: Chemical-potential values, shape ``(B, 1)``.

            Returns:
                The exact eigenpair at each ``mu``.
            """
            h = bdg_block_batched(x, problem.n_sites, problem.hopping, problem.pairing)
            energies, vectors = torch.linalg.eigh(h)
            n = problem.n_sites
            return energies[:, n : n + 1], vectors[:, :, n]

    history = TrainingHistory()
    probe = BdGEvaluationProbe(problem, mu_grid=np.linspace(0.05, 4.0, 40))
    probe.on_epoch_end(1, Exact(), history)
    print({key: f"{history[key][-1]:.1e}" for key in ("probe_e_mae", "probe_edge_mae")})
    assert history["probe_e_mae"][-1] < 1e-10  # an exact model scores zero
    assert history["probe_subspace_infidelity_max"][-1] < 1e-10
