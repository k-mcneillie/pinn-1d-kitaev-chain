"""A linear ramp between two weights, for loss-weight schedules."""

from __future__ import annotations


def linear_ramp(
    epoch: int,
    *,
    start: float,
    end: float,
    duration: int,
    hold: int = 0,
) -> float:
    """Return a weight held at ``start``, then moved linearly to ``end``.

    Args:
        epoch: The epoch to evaluate the weight at.
        start: The weight through epoch ``hold``.
        end: The weight from epoch ``hold + duration`` on.
        duration: Number of epochs the ramp takes after the hold; positive.
        hold: Number of epochs the weight stays at ``start`` before ramping.

    Returns:
        ``start`` for ``epoch <= hold``, ``end`` for
        ``epoch >= hold + duration``, and the linear interpolation between
        them in between.
    """
    if epoch <= hold:
        return start
    progress = (epoch - hold) / duration
    if progress >= 1.0:
        return end
    return start + (end - start) * progress
