"""The base of the operator presets: one network over the chain family."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader, TensorDataset

from trainkit import (
    Callback,
    LoaderConfig,
    Loaders,
    Loss,
    Preset,
    TrainerConfig,
    TwoPhaseConfig,
)
from trainkit.sampling import Sampler, SamplingRegion, frozen, stream

from ..evaluation import OperatorCase, OperatorEvaluationProbe, OperatorScorer
from ..models.fold import Representation
from .config import Functional, Objective
from .defaults import (
    MU_REGIONS,
    N_TRAIN,
    PAIRING_RANGE,
    PROBE_CASES,
    PROBE_EVERY,
    PROBE_MU_GRID,
    study_loaders,
    study_trainer,
    study_two_phase,
)

if TYPE_CHECKING:
    from sesh import Session


@dataclass(frozen=True, kw_only=True)
class OperatorPreset(Preset):
    """A neural operator over ``(mu, pairing, N)``, scored per band during training.

    Adds the chain family, the objective, the probe and an optional warm
    start to :class:`~trainkit.Preset`. See README.md, Design notes:
    OperatorPreset.

    Attributes:
        hopping: Nearest-neighbour hopping ``t`` of every chain.
        objective: The loss and the sampler that feeds it.
        mu_regions: The ``mu`` mixture the training rows are drawn from.
        n_train: The training chain lengths, one drawn per batch.
        pairing_range: ``(low, high)`` of the uniform training pairing draw.
        represent: The half of the ``mu`` axis the network represents.
        probe_cases: The chains the probe scores, grouped by their band.
        probe_mu_grid: The probe's ``mu`` grid.
        transition_halfwidth: Half-width of the probe's transition window.
        probe_every: Epoch interval between probe evaluations.
        start: A trained model whose weights the run starts from.
    """

    hopping: float = 1.0
    objective: Objective = Functional()
    mu_regions: tuple[SamplingRegion, ...] = MU_REGIONS
    n_train: tuple[int, ...] = N_TRAIN
    pairing_range: tuple[float, float] = PAIRING_RANGE
    represent: Representation = "negative"
    probe_cases: tuple[OperatorCase, ...] = PROBE_CASES
    probe_mu_grid: npt.NDArray[np.float64] = field(
        default_factory=PROBE_MU_GRID.copy, compare=False
    )
    transition_halfwidth: float = 0.2
    probe_every: int = PROBE_EVERY
    start: torch.nn.Module | None = field(default=None, compare=False, repr=False)
    trainer: TrainerConfig = field(default_factory=study_trainer)
    two_phase: TwoPhaseConfig = field(default_factory=study_two_phase)
    loaders: LoaderConfig = field(default_factory=study_loaders)

    @abstractmethod
    def build_operator(self) -> torch.nn.Module:
        """Build a freshly initialised operator at this preset's architecture.

        Returns:
            A module mapping parameter rows ``(batch, 3)`` to ``(u, v)``,
            each ``(batch, N)``.
        """

    def build_model(self) -> torch.nn.Module:
        """Build a fresh operator, holding a copy of ``start``'s weights if set.

        With ``start`` the global random state is left as it was. See
        README.md, Design notes: Fine-tuning.

        Returns:
            The model to train, on the CPU in the default dtype.

        Raises:
            RuntimeError: If ``start``'s weights do not fit this preset's
                architecture.
        """
        if self.start is None:
            return self.build_operator()
        with torch.random.fork_rng(devices=[]):
            model = self.build_operator()
        model.load_state_dict(self.start.state_dict())
        return model

    def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
        """Build the objective's loss.

        Args:
            two_phase: The resolved schedule (unused).

        Returns:
            The loss of ``objective`` at ``hopping``.
        """
        del two_phase
        return self.objective.build_loss(self.hopping)

    def build_loaders(self, config: LoaderConfig) -> Loaders:
        """Build a streaming loader and, for non-zero sizes, the frozen pools.

        Args:
            config: The resolved batch shape and pool sizes; a size of zero
                builds no pool.

        Returns:
            :class:`~trainkit.Loaders` with ``train``, and ``val`` and
            ``lbfgs_train`` or ``None``, each batch a tuple led by
            ``params`` of shape ``(rows, 3)``.
        """
        sampler = self.objective.build_sampler(
            self.mu_regions, self.n_train, self.pairing_range, self.hopping
        )
        val = None
        if config.val_size > 0:
            val = frozen(
                sampler, total_samples=config.val_size, batch_size=config.val_size
            )
        return Loaders(
            train=stream(
                sampler,
                batch_size=config.batch_size,
                steps_per_epoch=config.steps_per_epoch,
            ),
            val=val,
            lbfgs_train=_one_batch(sampler, config.lbfgs_size),
        )

    def build_callbacks(self, session: Session) -> list[Callback]:
        """Build the probe that scores the model on ``probe_cases``.

        Args:
            session: The run's session, which receives the probe's log lines.

        Returns:
            A single :class:`~operators.OperatorEvaluationProbe`.
        """
        scorer = OperatorScorer(
            self.probe_cases,
            mu_grid=self.probe_mu_grid,
            hopping=self.hopping,
            transition_halfwidth=self.transition_halfwidth,
        )
        return [
            OperatorEvaluationProbe(scorer, every=self.probe_every, session=session)
        ]


def _one_batch(sampler: Sampler, size: int) -> DataLoader | None:
    """Return one unshuffled batch of ``size`` rows drawn once, or None if size <= 0."""
    if size <= 0:
        return None
    batch = sampler.sample(size)
    fields = batch if isinstance(batch, tuple) else (batch,)
    return DataLoader(TensorDataset(*fields), batch_size=size)
