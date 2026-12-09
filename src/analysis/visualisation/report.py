"""One-call rendering of the full standard figure set for a finished run."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch

from kitaev.analytical import KitaevChainHamiltonian
from trainkit import TrainingHistory

from .evaluation import (
    sweep_mu_reflection,
    sweep_spectrum,
    sweep_wavefunction_grid,
)
from .figures import (
    plot_eigenvector_agreement,
    plot_energy_sweep,
    plot_loss_history,
    plot_mu_reflection,
    plot_probe_history,
    plot_wavefunction_grid,
)

#: The figures drawn from a run's history.
TRAINING_FIGURES = ("loss_history", "probe_history")
#: The figures drawn from the trained model alone.
SWEEP_FIGURES = (
    "energy_sweep",
    "eigenvector_agreement",
    "wavefunctions",
    "mu_reflection",
)
#: Every figure of the standard set, as ``<name>.png`` in a run's directory.
STANDARD_FIGURES = (*TRAINING_FIGURES, *SWEEP_FIGURES)

#: Default probe-mu columns for the density grid, chosen to straddle the
#: transition; the two-sided set mirrors across ``mu = 0``.
_TWO_SIDED_PROBE_MUS = (-3.4, -1.0, 0.0, 1.0, 3.4)
_FOLDED_PROBE_MUS = (0.3, 1.0, 1.9, 2.6, 3.4)


def save_run_figures(
    *,
    adapter: torch.nn.Module,
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.NDArray[np.float64],
    out_dir: str | Path,
    model_label: str,
    history: TrainingHistory | None = None,
    component_keys: Sequence[str] = (),
    weight_key: str | None = None,
    split_epoch: int | None = None,
    floor_value: float | None = None,
    structural_fold: bool = False,
    probe_mus: Sequence[float] | None = None,
    device: torch.device | str = "cpu",
    dpi: int = 300,
) -> dict[str, Path]:
    """Render and save the standard figure set for one trained model.

    Draws ``energy_sweep``, ``eigenvector_agreement``, ``wavefunctions`` and
    ``mu_reflection`` from the model alone. With a ``history`` it also draws
    ``loss_history`` and, if the history holds the ``probe_*`` series,
    ``probe_history``. Without one, as when re-rendering from a checkpoint,
    those two are skipped.

    Args:
        adapter: A model or adapter returning ``(E_pred, psi_pred)`` with
            ``psi_pred`` a ``(batch, 2N)`` Nambu-basis vector, that is an
            ``(E, psi)`` model directly, or a chiral or bare-eigenvector model
            wrapped in its adapter. Moved to ``device`` internally.
        hamiltonian: The exact Hamiltonian the model was trained against.
        mu_grid: The ``mu`` grid for the energy, eigenvector and reflection
            sweeps. A grid crossing ``0`` is drawn two-sided (both
            transitions shaded); a non-negative grid as the folded
            half-domain.
        out_dir: Directory to write the PNGs into; created if absent.
        model_label: Legend label for the predicted curves.
        history: The run's :class:`~trainkit.TrainingHistory`, or ``None`` to
            skip the two training figures.
        component_keys: Loss-component names for
            :func:`~analysis.visualisation.figures.plot_loss_history`; read
            only with a ``history``.
        weight_key: Optional annealing-weight series name (e.g.
            ``"pin_wt"``), drawn on a secondary axis of the loss figure.
        split_epoch: AdamW -> L-BFGS hand-over epoch, marked on the loss
            and probe figures when given.
        floor_value: Analytic folded-spectrum floor for the loss figure's
            components panel (see
            :func:`analysis.visualisation.evaluation.fsm_convergence_floor`);
            omitted for losses without such a floor.
        structural_fold: Whether the model enforces evenness in ``mu`` by
            construction (changes only the reflection figure's title).
        probe_mus: Override the density-grid ``mu`` columns; defaults to a
            transition-straddling set matched to the grid's sidedness.
        device: Device for the model forward passes.
        dpi: Resolution used when saving.

    Returns:
        A mapping from figure name to the path it was written to.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    if history is not None:
        paths.update(
            _save_training_figures(
                history,
                out_dir=out_dir,
                component_keys=component_keys,
                weight_key=weight_key,
                split_epoch=split_epoch,
                floor_value=floor_value,
                dpi=dpi,
            )
        )
    paths.update(
        _save_sweep_figures(
            adapter=adapter,
            hamiltonian=hamiltonian,
            mu_grid=mu_grid,
            out_dir=out_dir,
            model_label=model_label,
            structural_fold=structural_fold,
            probe_mus=probe_mus,
            device=device,
            dpi=dpi,
        )
    )
    return paths


def _save_training_figures(
    history: TrainingHistory,
    *,
    out_dir: Path,
    component_keys: Sequence[str],
    weight_key: str | None,
    split_epoch: int | None,
    floor_value: float | None,
    dpi: int,
) -> dict[str, Path]:
    """Draw ``loss_history`` and, if probed, ``probe_history`` into ``out_dir``.

    Args:
        history: The run's training history.
        out_dir: Existing directory to write the PNGs into.
        component_keys: Loss-component names for the loss figure.
        weight_key: Optional annealing-weight series name.
        split_epoch: AdamW -> L-BFGS hand-over epoch, marked when given.
        floor_value: Optional analytic floor for the components panel.
        dpi: Resolution used when saving.

    Returns:
        A mapping from figure name to the path it was written to.
    """
    loss_name, probe_name = TRAINING_FIGURES
    paths = {loss_name: out_dir / f"{loss_name}.png"}
    loss_figure = plot_loss_history(
        history,
        component_keys=component_keys,
        weight_key=weight_key,
        split_epoch=split_epoch,
        floor_value=floor_value,
        save_path=paths[loss_name],
        dpi=dpi,
    )
    plt.close(loss_figure)
    if "probe_epoch" in history:
        paths[probe_name] = out_dir / f"{probe_name}.png"
        probe_figure = plot_probe_history(
            history,
            split_epoch=split_epoch,
            save_path=paths[probe_name],
            dpi=dpi,
        )
        plt.close(probe_figure)
    return paths


def _save_sweep_figures(
    *,
    adapter: torch.nn.Module,
    hamiltonian: KitaevChainHamiltonian,
    mu_grid: npt.NDArray[np.float64],
    out_dir: Path,
    model_label: str,
    structural_fold: bool,
    probe_mus: Sequence[float] | None,
    device: torch.device | str,
    dpi: int,
) -> dict[str, Path]:
    """Draw the four figures that need only the trained model into ``out_dir``.

    Args:
        adapter: A model or adapter returning ``(E_pred, psi_pred)``.
        hamiltonian: The exact Hamiltonian the model was trained against.
        mu_grid: The ``mu`` grid for the sweeps; its sign picks the sidedness.
        out_dir: Existing directory to write the PNGs into.
        model_label: Legend label for the predicted curves.
        structural_fold: Whether the model enforces evenness in ``mu``.
        probe_mus: Density-grid ``mu`` columns, or ``None`` for the default set.
        device: Device for the model forward passes.
        dpi: Resolution used when saving.

    Returns:
        A mapping from figure name to the path it was written to.
    """
    mu_grid = np.asarray(mu_grid, dtype=float)
    two_sided = bool(mu_grid.min() < 0)
    adapter = adapter.to(device)
    if probe_mus is None:
        probe_mus = _TWO_SIDED_PROBE_MUS if two_sided else _FOLDED_PROBE_MUS

    spectrum = sweep_spectrum(adapter, hamiltonian, mu_grid, device=device)
    wavefunctions = sweep_wavefunction_grid(
        adapter, hamiltonian, probe_mus, device=device
    )
    reflection = sweep_mu_reflection(
        adapter, hamiltonian, device=device, mu_max=float(np.abs(mu_grid).max())
    )
    paths = {name: out_dir / f"{name}.png" for name in SWEEP_FIGURES}
    figures = [
        plot_energy_sweep(
            spectrum,
            model_label=model_label,
            save_path=paths["energy_sweep"],
            dpi=dpi,
        ),
        plot_eigenvector_agreement(
            spectrum,
            model_label=model_label,
            save_path=paths["eigenvector_agreement"],
            dpi=dpi,
        ),
        plot_wavefunction_grid(
            wavefunctions, save_path=paths["wavefunctions"], dpi=dpi
        ),
        plot_mu_reflection(
            reflection,
            structural_fold=structural_fold,
            save_path=paths["mu_reflection"],
            dpi=dpi,
        ),
    ]
    for fig in figures:
        plt.close(fig)
    return paths
