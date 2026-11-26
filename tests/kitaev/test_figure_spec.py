"""Tests for kitaev.FigureSpec."""

from __future__ import annotations

import dataclasses

import pytest

from kitaev import FigureSpec


def test_figure_spec_needs_only_a_label_and_components() -> None:
    spec = FigureSpec("model", ("fsm", "var"))
    assert spec.weight_key is None and not spec.structural_fold
    assert spec.fsm_floor_factor == 1.0 and spec.basis == "nambu"


def test_figure_spec_is_frozen_and_hashable() -> None:
    spec = FigureSpec("model", ("fsm",))
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.plot_label = "other"  # type: ignore[misc]
    assert hash(spec) == hash(FigureSpec("model", ("fsm",)))
