"""The standard figures of a run returned by ``trainkit.train``.

See README.md, Design notes: save_figures.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch

from kitaev import EigenpairModel, FigureSpec, Problem
from trainkit import TrainingHistory
from trainkit.sampling import SamplingRegion

from .evaluation import fsm_convergence_floor
from .report import save_run_figures
from .style import style_dir

#: Midpoints per region when averaging over the training mixture.
_POINTS_PER_REGION = 200


class FigurePreset(Protocol):
    """What :func:`save_figures` reads from a run's preset.

    Attributes:
        name: The model's name; the figures' default directory.
        problem: The chain the model was trained on.
        figures: The figures' labels and annotations.
        mu_grid: The ``mu`` grid of the sweeps.
        regions: The training ``mu`` mixture, for the loss figure's floor.
    """

    @property
    def name(self) -> str:
        """The model's name."""
        ...

    @property
    def problem(self) -> Problem:
        """The chain the model was trained on."""
        ...

    @property
    def figures(self) -> FigureSpec:
        """The figures' labels and annotations."""
        ...

    @property
    def mu_grid(self) -> npt.NDArray[np.float64]:
        """The sweeps' ``mu`` grid."""
        ...

    @property
    def regions(self) -> Sequence[SamplingRegion]:
        """The training ``mu`` mixture."""
        ...

    def adapt(self, model: torch.nn.Module) -> EigenpairModel:
        """Present the trained model as an eigenpair model.

        Args:
            model: The trained model.

        Returns:
            An :class:`~kitaev.EigenpairModel` sharing its weights.
        """
        ...


class FigureRun(Protocol):
    """What :func:`save_figures` reads from a run, such as a ``trainkit.Run``.

    Attributes:
        preset: The preset the run was built from.
        model: The trained model.
        history: The run's metric history.
        session: The run's session; its ``path`` places the default directory.
        device: The device the model is on.
        seed: The run's seed.
        split_epoch: The number of AdamW epochs that ran.
    """

    @property
    def preset(self) -> FigurePreset:
        """The preset the run was built from."""
        ...

    @property
    def model(self) -> torch.nn.Module:
        """The trained model."""
        ...

    @property
    def history(self) -> TrainingHistory:
        """The run's metric history."""
        ...

    @property
    def session(self) -> Any:
        """The run's session."""
        ...

    @property
    def device(self) -> torch.device:
        """The device the model is on."""
        ...

    @property
    def seed(self) -> int:
        """The run's seed."""
        ...

    @property
    def split_epoch(self) -> int:
        """The number of AdamW epochs that ran."""
        ...


def save_figures(
    run: FigureRun,
    out_dir: str | Path | None = None,
    *,
    model_label: str | None = None,
) -> dict[str, Path]:
    """Render and save the standard figures of a trained run.

    Args:
        run: The run, as returned by ``trainkit.train`` for a preset that
            carries ``problem``, ``figures``, ``mu_grid`` and ``adapt``.
        out_dir: Directory for the PNGs. Defaults to
            ``<preset name>/seed_<seed>`` in the active style's directory
            (:func:`style_dir`) of the session's ``figures/``.
        model_label: Legend label. Defaults to ``run.preset.figures.plot_label``.

    Returns:
        A mapping from figure name to the path it was written to.
    """
    preset = run.preset
    spec = preset.figures
    if out_dir is None:
        figures = style_dir(run.session.path("figures"))
        out_dir = figures / preset.name / f"seed_{run.seed}"
    hamiltonian = preset.problem.hamiltonian()
    floor = None
    if spec.fsm_floor_factor is not None:
        mu, weights = _mixture_quadrature(preset.regions)
        per_site = 2 if spec.basis == "nambu" else 1
        floor = fsm_convergence_floor(
            hamiltonian,
            mu,
            factor=spec.fsm_floor_factor,
            components=per_site * preset.problem.n_sites,
            weights=weights,
        )
    return save_run_figures(
        adapter=preset.adapt(run.model).to(run.device),
        history=run.history,
        hamiltonian=hamiltonian,
        mu_grid=preset.mu_grid,
        out_dir=out_dir,
        model_label=spec.plot_label if model_label is None else model_label,
        component_keys=spec.component_keys,
        weight_key=spec.weight_key,
        split_epoch=run.split_epoch,
        floor_value=floor,
        structural_fold=spec.structural_fold,
        device=run.device,
    )


def _mixture_quadrature(
    regions: Sequence[SamplingRegion],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return midpoints and weights, summing to one, for a mixture of intervals."""
    total = sum(region.weight for region in regions)
    fraction = (np.arange(_POINTS_PER_REGION) + 0.5) / _POINTS_PER_REGION
    mu = np.concatenate([r.low + (r.high - r.low) * fraction for r in regions])
    share = [r.weight / (total * _POINTS_PER_REGION) for r in regions]
    weights = np.repeat(share, _POINTS_PER_REGION)
    return mu, weights
