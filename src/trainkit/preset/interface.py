"""The contract every preset follows: build the matched parts of one model's run."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import torch

from ..callbacks import Callback
from ..config import TrainerConfig, TwoPhaseConfig
from ..loss import Loss
from .config import LoaderConfig
from .model import Loaders

if TYPE_CHECKING:
    from sesh import Session


@dataclass(frozen=True, kw_only=True)
class Preset(ABC):
    """The matched model, loss, loaders and callbacks of one model, with its configs.

    :func:`~trainkit.preset.train` calls the builders in a fixed order after
    seeding, and applies the caller's overrides to the three default configs.
    A subclass is a frozen dataclass; vary one with ``dataclasses.replace``.
    See README.md, Design notes: Preset.

    Attributes:
        name: Names the run's session and its artefact paths.
        trainer: Default trainer settings for both phases.
        two_phase: Default AdamW-then-L-BFGS schedule.
        loaders: Default batch shape and pool sizes.
        cpu_only: Class attribute; ``True`` when the model uses an operation
            with no GPU kernel, so :func:`~trainkit.preset.train` runs it on
            the CPU.
    """

    cpu_only: ClassVar[bool] = False

    name: str
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    two_phase: TwoPhaseConfig = field(default_factory=TwoPhaseConfig)
    loaders: LoaderConfig = field(default_factory=LoaderConfig)

    @abstractmethod
    def build_model(self) -> torch.nn.Module:
        """Build the untrained model.

        Returns:
            A freshly initialised module, on the CPU, in the default dtype.
        """

    @abstractmethod
    def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
        """Build the loss.

        Args:
            two_phase: The resolved schedule, for a loss whose weighting
                follows the epoch budget (for example an anneal over a
                fraction of ``adam_epochs``).

        Returns:
            The training loss.
        """

    @abstractmethod
    def build_loaders(self, config: LoaderConfig) -> Loaders:
        """Build the loaders, drawing any frozen pool now.

        Args:
            config: The resolved batch shape and pool sizes.

        Returns:
            The loaders for both phases.
        """

    def build_callbacks(self, session: Session) -> list[Callback]:
        """Build the callbacks that run in both phases, such as a probe.

        Args:
            session: The run's session, for callbacks that log.

        Returns:
            The callbacks, in call order; none by default.
        """
        del session
        return []
