"""Tests for kitaev.FigureSpec."""

from __future__ import annotations

import dataclasses

import pytest

from kitaev import FigureSpec


def test_figure_spec_needs_only_a_label_and_components() -> None:
    spec = FigureSpec("model", ("fsm", "var"))
    assert spec.weight_key is None and not spec.structural_fold
    assert spec.has_fsm_floor and spec.basis == "nambu"


def test_the_floor_factor_follows_the_basis() -> None:
    assert FigureSpec("m", ("fsm",)).fsm_residual_terms == 1.0
    assert FigureSpec("m", ("fsm",), basis="chiral").fsm_residual_terms == 2.0


def test_the_entries_per_site_follow_the_basis() -> None:
    assert FigureSpec("m", ("fsm",)).entries_per_site == 2
    assert FigureSpec("m", ("fsm",), basis="chiral").entries_per_site == 1


def test_figure_spec_is_frozen_and_hashable() -> None:
    spec = FigureSpec("model", ("fsm",))
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.plot_label = "other"  # type: ignore[misc]
    assert hash(spec) == hash(FigureSpec("model", ("fsm",)))
