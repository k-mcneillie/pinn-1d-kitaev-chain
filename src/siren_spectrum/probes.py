"""Full-spectrum probe for the full-SVD model, hooked into the epoch loop."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch

from kitaev import MU_GRID, Problem
from kitaev.analytical import exact_spectrum
from trainkit import Callback, TrainingHistory

if TYPE_CHECKING:
    from sesh import Session

#: A callable mapping ``(model, mu_grid_tensor)`` to the model's predicted
#: full BdG spectrum, shape ``(n_mu, 2 * n_sites)``.
SpectrumMap = Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]


def spectrum_errors(
    predicted: npt.NDArray[np.floating], exact: npt.NDArray[np.float64]
) -> dict[str, float]:
    """Score paired levels sorted by energy at each grid point.

    Args:
        predicted: The sorted predicted BdG levels, of shape ``(n_mu, 2N)``.
        exact: The sorted reference levels of the same shape.

    Returns:
        Mean and maximum absolute error, with separate means for the middle
        pair and the remaining levels.
    """
    error = np.abs(predicted - exact)
    middle = error.shape[1] // 2
    pair = error[:, middle - 1 : middle + 1]
    other = np.concatenate((error[:, : middle - 1], error[:, middle + 1 :]), axis=1)
    return {
        "spectrum_mae": float(error.mean()),
        "spectrum_mae_bulk": float(other.mean()),
        "spectrum_mae_nearzero": float(pair.mean()),
        "spectrum_max_abs": float(error.max()),
    }


def record_spectrum_probe(
    history: TrainingHistory,
    errors: Mapping[str, float],
    epoch: int,
    *,
    session: Session | None,
) -> None:
    """Record a spectrum measurement and log it for figure re-rendering.

    Args:
        history: The run's metric history.
        errors: Metrics returned by :func:`spectrum_errors`.
        epoch: The epoch of the model scored.
        session: Session receiving the probe log line, if available.
    """
    history.record("probe_spectrum_epoch", float(epoch))
    for key in (
        "spectrum_mae",
        "spectrum_mae_bulk",
        "spectrum_mae_nearzero",
        "spectrum_max_abs",
    ):
        history.record(f"probe_{key}", errors[key])
    if session is not None:
        session.info(
            f"spectrum probe | step {epoch:>5d} | "
            f"MAE {errors['spectrum_mae']:.3e} "
            f"(near-zero {errors['spectrum_mae_nearzero']:.3e}, "
            f"bulk {errors['spectrum_mae_bulk']:.3e}) | "
            f"max {errors['spectrum_max_abs']:.3e}"
        )


class SpectrumEvaluationProbe(Callback):
    """Records the whole predicted BdG spectrum against ``eigvalsh``."""

    def __init__(
        self,
        spectrum: SpectrumMap,
        problem: Problem = Problem(),
        *,
        mu_grid: npt.NDArray[np.float64] | None = None,
        every: int,
        session: Session | None = None,
    ) -> None:
        """Diagonalise the exact spectrum once and cache it.

        Args:
            spectrum: Callable mapping ``(model, mu_grid_tensor)`` to the
                predicted spectrum, shape ``(n_mu, 2 * n_sites)``. For the
                full-SVD model pass ``lambda m, x: ChiralFullToBdGAdapter(
                m, problem).full_spectrum(x)``.
            problem: The chain the model was trained on.
            mu_grid: Grid to evaluate on. Defaults to :data:`kitaev.MU_GRID`.
            every: Epoch interval between evaluations. The first epoch is always
                evaluated.
            session: Optional :class:`sesh.Session`; each evaluation is also
                written to the run log when given.
        """
        self.spectrum = spectrum
        self.problem = problem
        self.every = every
        self.session = session

        self.mu_grid = np.asarray(MU_GRID if mu_grid is None else mu_grid, dtype=float)

        hamiltonian = problem.hamiltonian()
        self._spectrum_exact = exact_spectrum(hamiltonian, self.mu_grid)

    def on_epoch_end(
        self,
        epoch: int,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Evaluate and record on the first epoch and every ``every`` after.

        Args:
            epoch: The trainer's 1-based epoch.
            model: The model under training, as the trainer passes it.
            history: The run's history, which receives the metrics.
        """
        if epoch != 1 and epoch % self.every != 0:
            return
        self._evaluate(model, history, epoch)

    def _evaluate(
        self,
        model: torch.nn.Module,
        history: TrainingHistory,
        epoch: int,
    ) -> None:
        """Run one forward sweep at ``epoch``, appending ``probe_spectrum_*``."""
        was_training = model.training
        model.eval()
        param = next(model.parameters())
        with torch.no_grad():
            mu_tensor = torch.tensor(
                self.mu_grid[:, None], dtype=param.dtype, device=param.device
            )
            spectrum_pred_t = self.spectrum(model, mu_tensor)
        if was_training:
            model.train()

        spectrum_pred = np.sort(spectrum_pred_t.detach().cpu().numpy(), axis=1)
        errors = spectrum_errors(spectrum_pred, self._spectrum_exact)
        record_spectrum_probe(history, errors, epoch, session=self.session)


if __name__ == "__main__":
    problem = Problem(n_sites=6)
    hamiltonian = problem.hamiltonian()

    def exact_model(model: torch.nn.Module, mu: torch.Tensor) -> torch.Tensor:
        """Return the exact sorted ``2N`` spectrum per ``mu``, ignoring ``model``.

        Args:
            model: Unused.
            mu: Chemical-potential values, shape ``(n_mu, 1)``.

        Returns:
            The spectra, shape ``(n_mu, 2N)``.
        """
        del model
        return torch.tensor(exact_spectrum(hamiltonian, mu.reshape(-1).tolist()))

    history = TrainingHistory()
    probe = SpectrumEvaluationProbe(
        exact_model, problem, mu_grid=np.linspace(0.1, 4, 20), every=1
    )
    probe.on_epoch_end(1, torch.nn.Linear(1, 1, dtype=torch.float64), history)
    print(f"probe_spectrum_mae = {history['probe_spectrum_mae'][-1]:.1e}")
    assert history["probe_spectrum_mae"][-1] < 1e-12  # the exact spectrum scores zero
