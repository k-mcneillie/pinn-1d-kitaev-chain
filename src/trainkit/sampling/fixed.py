"""Fixed, weighted mixture of uniform intervals: the default sampler."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .interface import Sampler
from .model import SamplingRegion


class MuSampler(Sampler):
    """Draw ``mu`` from a fixed, weighted mixture of uniform intervals.

    Attributes:
        regions: The weighted intervals of the mixture.
    """

    def __init__(self, regions: Sequence[SamplingRegion]) -> None:
        """Initialise the sampler.

        Args:
            regions: Weighted intervals to sample from. Weights are relative
                and need not sum to one.

        Raises:
            ValueError: If ``regions`` is empty or their total weight is not
                strictly positive.
        """
        total_weight = sum(region.weight for region in regions)
        if not regions or total_weight <= 0:
            raise ValueError(
                "At least one region with a positive total weight is "
                f"required, got {len(regions)} region(s) with total "
                f"weight {total_weight!r}."
            )
        self.regions = tuple(regions)
        self._total_weight = total_weight

    @property
    def span(self) -> tuple[float, float]:
        """The mixture's bounds: the least region ``low`` and greatest ``high``."""
        return (
            min(region.low for region in self.regions),
            max(region.high for region in self.regions),
        )

    def sample(self, n: int) -> Tensor:
        """Draw a shuffled batch from the mixture.

        Args:
            n: Number of values to draw.

        Returns:
            Shape ``(n, 1)``, in the default dtype, on the CPU.
        """
        counts = self.allocate_counts(n)
        chunks = [
            self._sample_region(region, count)
            for region, count in zip(self.regions, counts, strict=True)
        ]
        mu = torch.cat(chunks, dim=0)
        return mu[torch.randperm(n)]

    def allocate_counts(self, n: int) -> list[int]:
        """Split ``n`` draws across the regions by weight.

        Each region gets ``floor(n * weight / total_weight)`` draws and the last
        one takes the remainder.

        Args:
            n: Number of values to draw.

        Returns:
            One count per region, in the order of ``regions``, summing to ``n``.
        """
        counts = [
            int(n * region.weight / self._total_weight) for region in self.regions
        ]
        counts[-1] += n - sum(counts)
        return counts

    def _sample_region(self, region: SamplingRegion, count: int) -> Tensor:
        """Return ``count`` uniform values from one region, shape ``(count, 1)``."""
        span = region.high - region.low
        return torch.rand(count, 1) * span + region.low


if __name__ == "__main__":
    torch.manual_seed(0)
    sampler = MuSampler(
        [SamplingRegion(-4.0, 4.0, weight=1.0), SamplingRegion(1.8, 2.2, weight=1.0)]
    )
    mu = sampler.sample(1000)
    in_window = ((mu >= 1.8) & (mu < 2.2)).float().mean().item()
    print(f"shape {tuple(mu.shape)}, range [{mu.min():.2f}, {mu.max():.2f})")
    print(f"share in [1.8, 2.2): {in_window:.3f} (expected 0.525)")
    assert mu.shape == (1000, 1) and sampler.span == (-4.0, 4.0)
    assert mu.min() >= -4.0 and mu.max() < 4.0
    assert 0.5 < in_window < 0.55  # half the batch, plus 0.4 / 8 of the other half
