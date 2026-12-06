"""Configuration of the samplers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AdaptiveConfig:
    """Refinement settings of :class:`~trainkit.sampling.AdaptiveSampler`.

    See README.md, Design notes: AdaptiveSampler.

    Attributes:
        refine_every: Epoch interval between refinements.
        candidate_pool: Candidate points scored per refinement.
        keep_fraction: Fraction of the candidate pool kept as hot points, in
            ``(0, 1]``.
        adaptive_fraction: Fraction of each batch drawn near the hot points,
            in ``[0, 1]``.
        jitter: Standard deviation of the Gaussian noise added to a hot point
            when it is resampled.
        domain: ``(low, high)`` clamp applied to the jittered hot points, or
            ``None`` to clamp to the span of the sampler's regions.
    """

    refine_every: int = 200
    candidate_pool: int = 4096
    keep_fraction: float = 0.25
    adaptive_fraction: float = 0.5
    jitter: float = 0.05
    domain: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Check that both fractions lie in their ranges.

        Raises:
            ValueError: If ``keep_fraction`` is outside ``(0, 1]`` or
                ``adaptive_fraction`` is outside ``[0, 1]``.
        """
        if not 0.0 < self.keep_fraction <= 1.0:
            raise ValueError(
                f"keep_fraction must be in (0, 1], got {self.keep_fraction}."
            )
        if not 0.0 <= self.adaptive_fraction <= 1.0:
            raise ValueError(
                f"adaptive_fraction must be in [0, 1], got {self.adaptive_fraction}."
            )
