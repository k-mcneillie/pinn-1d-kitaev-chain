"""The training objectives an operator preset chooses between, one config per loss."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from trainkit import Loss
from trainkit.sampling import SamplingRegion

from ..losses import (
    ChiralOperatorFSMLoss,
    ChiralOperatorRefinementLoss,
    ChiralOperatorSupervisedLoss,
)
from ..sampling import OperatorParamSampler


@dataclass(frozen=True)
class Objective(ABC):
    """The loss an operator trains on, with the sampler that feeds it.

    See README.md, Design notes: Objectives.
    """

    @abstractmethod
    def build_loss(self, hopping: float) -> Loss:
        """Build the loss.

        Args:
            hopping: Nearest-neighbour hopping ``t`` of every chain.

        Returns:
            The training loss.
        """

    def build_sampler(
        self,
        mu_regions: Sequence[SamplingRegion],
        n_values: Sequence[int],
        pairing_range: tuple[float, float],
        hopping: float,
    ) -> OperatorParamSampler:
        """Build the parameter sampler, label-free unless the loss needs labels.

        Args:
            mu_regions: The ``mu`` mixture.
            n_values: The chain lengths, one drawn per batch.
            pairing_range: ``(low, high)`` of the uniform pairing draw.
            hopping: Nearest-neighbour hopping ``t``.

        Returns:
            A sampler yielding ``(params,)``, ``params`` of shape ``(rows, 3)``.
        """
        return OperatorParamSampler(
            mu_regions, n_values, pairing_range, hopping=hopping
        )


@dataclass(frozen=True)
class Functional(Objective):
    """The label-free chiral functional, :class:`~operators.ChiralOperatorFSMLoss`."""

    def build_loss(self, hopping: float) -> Loss:
        """Build the chiral functional.

        Args:
            hopping: Nearest-neighbour hopping ``t``.

        Returns:
            A :class:`~operators.ChiralOperatorFSMLoss`.
        """
        return ChiralOperatorFSMLoss(hopping=hopping)


@dataclass(frozen=True)
class Supervised(Objective):
    """The supervised control, against exact pairs from a fixed labelled pool.

    See README.md, Design notes: Objectives.

    Attributes:
        label_pool_size: Labelled rows per chain length, diagonalised once.
        pool_seed: Seed the pool is drawn with, independent of the run's seed.
    """

    label_pool_size: int = 32768
    pool_seed: int = 0

    def build_loss(self, hopping: float) -> Loss:
        """Build the supervised loss.

        Args:
            hopping: Nearest-neighbour hopping ``t``.

        Returns:
            A :class:`~operators.ChiralOperatorSupervisedLoss`.
        """
        return ChiralOperatorSupervisedLoss(hopping=hopping)

    def build_sampler(
        self,
        mu_regions: Sequence[SamplingRegion],
        n_values: Sequence[int],
        pairing_range: tuple[float, float],
        hopping: float,
    ) -> OperatorParamSampler:
        """Build a labelled sampler, its pool drawn under ``pool_seed``.

        The global random state is restored afterwards, so the run's own
        draws are those it would make without the pool.

        Args:
            mu_regions: The ``mu`` mixture.
            n_values: The chain lengths, one drawn per batch.
            pairing_range: ``(low, high)`` of the uniform pairing draw.
            hopping: Nearest-neighbour hopping ``t``.

        Returns:
            A sampler yielding ``(params, sigma, uv)`` of shapes
            ``(rows, 3)``, ``(rows, 1)`` and ``(rows, 2N)``.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.pool_seed)
            return OperatorParamSampler(
                mu_regions,
                n_values,
                pairing_range,
                hopping=hopping,
                labels=True,
                label_pool_size=self.label_pool_size,
            )


@dataclass(frozen=True)
class Refinement(Objective):
    """The functional plus regression onto the operator's own RQI-refined output.

    Attributes:
        weight: Weight of the refinement term.
        steps: Rayleigh-quotient iterations per target.
        warmup_epochs: Epochs trained on the functional alone.
    """

    weight: float = 1.0
    steps: int = 1
    warmup_epochs: int = 200

    def build_loss(self, hopping: float) -> Loss:
        """Build the refinement-target loss.

        Args:
            hopping: Nearest-neighbour hopping ``t``.

        Returns:
            A :class:`~operators.ChiralOperatorRefinementLoss`.
        """
        return ChiralOperatorRefinementLoss(
            hopping=hopping,
            weight=self.weight,
            steps=self.steps,
            warmup_epochs=self.warmup_epochs,
        )
