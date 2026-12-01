"""The base of the four presets: a lowest-eigenpair model scored against ``eigh``."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np
import numpy.typing as npt
import torch

from kitaev import EigenpairModel, FigureSpec, Problem
from trainkit import (
    Callback,
    LoaderConfig,
    Loaders,
    Preset,
    TrainerConfig,
    TwoPhaseConfig,
)
from trainkit.sampling import SamplingRegion

from ..probes import BdGEvaluationProbe
from .defaults import (
    MU_GRID,
    PROBE_EVERY,
    SMOKE_PROBE_EVERY,
    SMOKE_STEPS_PER_EPOCH,
    SMOKE_TWO_PHASE,
    study_trainer,
    study_two_phase,
)
from .loaders import HALF_REGIONS, unsupervised_loaders

if TYPE_CHECKING:
    from sesh import Session


@dataclass(frozen=True, kw_only=True)
class EigenpairPreset(Preset):
    """A preset whose model is scored as a lowest BdG eigenpair.

    Adds the chain, the figure metadata and the probe to :class:`~trainkit.Preset`,
    and builds label-free loaders over ``regions``. ``problem`` is the one
    positional field, so ``Chiral(Problem(n_sites=40))`` reads naturally. See
    README.md, Design notes: EigenpairPreset.

    Attributes:
        residual_key: Class attribute; the history key, without ``train_``,
            of the loss's eigenvector-consistency term.
        problem: The chain the model, loss, probe and adapter are built for.
        figures: The labels and annotations of the standard run figures.
        regions: The ``mu`` mixture the collocation points are drawn from.
        mu_grid: The probe's and the figures' ``mu`` grid.
        probe_every: Epoch interval between probe evaluations.
        hidden_features: Width of each hidden SIREN layer.
        hidden_layers: Number of hidden SIREN layers after the first.
        input_scale: Factor the SIREN divides ``mu`` by before its first layer.
    """

    residual_key: ClassVar[str] = "var"

    problem: Problem = field(default=Problem(), kw_only=False)
    figures: FigureSpec
    regions: tuple[SamplingRegion, ...] = HALF_REGIONS
    mu_grid: npt.NDArray[np.float64] = field(
        default_factory=MU_GRID.copy, compare=False
    )
    probe_every: int = PROBE_EVERY
    hidden_features: int = 64
    hidden_layers: int = 2
    input_scale: float = 4.0
    trainer: TrainerConfig = field(default_factory=study_trainer)
    two_phase: TwoPhaseConfig = field(default_factory=study_two_phase)

    @abstractmethod
    def adapt(self, model: torch.nn.Module) -> EigenpairModel:
        """Present the trained model as an eigenpair model sharing its weights.

        Args:
            model: A model built by :meth:`build_model`.

        Returns:
            An :class:`~kitaev.EigenpairModel` returning ``(energy, psi)`` of
            shapes ``(batch, 1)`` and ``(batch, 2 * n_sites)``.
        """

    def build_loaders(self, config: LoaderConfig) -> Loaders:
        """Build a streaming collocation loader and frozen pools over ``regions``.

        Args:
            config: The resolved batch shape and pool sizes.

        Returns:
            Label-free loaders yielding ``(mu,)``, ``mu`` of shape ``(rows, 1)``.
        """
        return unsupervised_loaders(self.regions, config)

    def build_callbacks(self, session: Session) -> list[Callback]:
        """Build the probe that scores the model against ``eigh`` on ``mu_grid``.

        Args:
            session: The run's session, which receives the probe's log lines.

        Returns:
            A single :class:`~siren_lowest.BdGEvaluationProbe`.
        """
        return [
            BdGEvaluationProbe(
                self.problem,
                mu_grid=self.mu_grid,
                every=self.probe_every,
                session=session,
                adapt=self.adapt,
            )
        ]

    def smoke(self) -> Self:
        """Return this preset at the smoke budget, a wiring check of a few seconds.

        See README.md, Design notes: Smoke runs.

        Returns:
            A copy with the smoke schedule, steps per epoch and probe interval.
        """
        return replace(
            self,
            two_phase=replace(self.two_phase, **SMOKE_TWO_PHASE),
            loaders=replace(self.loaders, steps_per_epoch=SMOKE_STEPS_PER_EPOCH),
            probe_every=SMOKE_PROBE_EVERY,
        )

    def _siren(
        self, cls: Callable[..., torch.nn.Module], n_outputs: int
    ) -> torch.nn.Module:
        """Return one of the thread's SIRENs built at this preset's architecture."""
        return cls(
            n_sites=n_outputs,
            hidden_features=self.hidden_features,
            hidden_layers=self.hidden_layers,
            input_scale=self.input_scale,
        )
