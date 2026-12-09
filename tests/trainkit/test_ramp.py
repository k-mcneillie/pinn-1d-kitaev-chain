"""Tests for trainkit.linear_ramp."""

from __future__ import annotations

import pytest

from trainkit import linear_ramp

DURATIONS = (1, 2, 7, 10, 333, 1333, 2000, 6000)


@pytest.mark.parametrize("duration", DURATIONS)
def test_it_reproduces_the_pinned_anneal_bitwise(duration: int) -> None:
    for epoch in range(3 * duration + 1):
        old = 1.0 - 0.99 * (epoch / duration) if epoch < duration else 0.01
        assert linear_ramp(epoch, start=1.0, end=0.01, duration=duration) == old


@pytest.mark.parametrize("duration", DURATIONS)
def test_it_reproduces_the_physics_anneal_bitwise(duration: int) -> None:
    for epoch in range(3 * duration + 1):
        old = 0.01 + 0.99 * (epoch / duration) if epoch < duration else 1.0
        assert linear_ramp(epoch, start=0.01, end=1.0, duration=duration) == old


@pytest.mark.parametrize(("hold", "ramp", "start"), [(0, 5, 0.0), (4, 9, 0.25)])
def test_it_reproduces_the_curriculum_bitwise(
    hold: int, ramp: int, start: float
) -> None:
    for epoch in range(3 * (hold + ramp) + 1):
        if epoch <= hold:
            old = start
        else:
            progress = (epoch - hold) / ramp
            old = 1.0 if progress >= 1.0 else start + (1.0 - start) * progress
        got = linear_ramp(epoch, start=start, end=1.0, duration=ramp, hold=hold)
        assert got == old


def test_it_holds_ramps_and_saturates() -> None:
    assert linear_ramp(3, start=2.0, end=4.0, duration=4, hold=3) == 2.0
    assert linear_ramp(5, start=2.0, end=4.0, duration=4, hold=3) == 3.0
    assert linear_ramp(7, start=2.0, end=4.0, duration=4, hold=3) == 4.0
    assert linear_ramp(99, start=2.0, end=4.0, duration=4, hold=3) == 4.0
