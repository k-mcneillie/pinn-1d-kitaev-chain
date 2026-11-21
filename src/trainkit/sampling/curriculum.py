"""Region mixture that switches at fixed epochs."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from kitaev.training.callbacks import TrainingCallback
from kitaev.training.utils import TrainingHistory

from .fixed import MuSampler
from .interface import Sampler
from .model import SamplingRegion


class CurriculumSampler(Sampler, TrainingCallback):
    """Draw ``mu`` from the region mixture of the current curriculum stage.

    A trainer callback as well as a sampler: pass it to the loader and to
    ``callbacks=[...]``. See README.md, Design notes: CurriculumSampler.

    Attributes:
        stages: The ``(start_epoch, MuSampler)`` schedule, sorted by
            ``start_epoch``.
    """

    def __init__(self, stages: Sequence[tuple[int, Sequence[SamplingRegion]]]) -> None:
        """Initialise the curriculum, starting at its earliest stage.

        Args:
            stages: ``(start_epoch, regions)`` pairs, in any order. The
                earliest ``start_epoch`` should be ``1``.

        Raises:
            ValueError: If ``stages`` is empty.
        """
        if not stages:
            raise ValueError("CurriculumSampler requires at least one stage.")
        ordered = sorted(stages, key=lambda item: item[0])
        self.stages: list[tuple[int, MuSampler]] = [
            (start, MuSampler(regions)) for start, regions in ordered
        ]
        self._active = self.stages[0][1]

    def sample(self, n: int) -> Tensor:
        """Draw a batch from the active stage's mixture.

        Args:
            n: Number of values to draw.

        Returns:
            Shape ``(n, 1)``.
        """
        return self._active.sample(n)

    def on_epoch_start(
        self,
        epoch: int,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Activate the latest stage whose ``start_epoch`` is at most ``epoch``.

        Args:
            epoch: The 1-based epoch about to run.
            model: Unused.
            history: Unused.
        """
        del model, history
        for start, sampler in self.stages:
            if epoch >= start:
                self._active = sampler
            else:
                break


if __name__ == "__main__":
    torch.manual_seed(0)
    curriculum = CurriculumSampler(
        [(1, [SamplingRegion(0.0, 2.0, 1.0)]), (3, [SamplingRegion(0.0, 4.0, 1.0)])]
    )
    shares = []
    for epoch in (1, 2, 3):
        curriculum.on_epoch_start(epoch, torch.nn.Linear(1, 1), TrainingHistory())
        shares.append((curriculum.sample(500) >= 2.0).float().mean().item())
        print(f"epoch {epoch}: share of mu >= 2: {shares[-1]:.2f}")
    assert shares[0] == shares[1] == 0.0 and shares[2] > 0.4  # stage 2 admits [2, 4)
