"""Tests for kitaev.problem.Problem."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kitaev import Problem
from kitaev.analytical import KitaevChainHamiltonian


def test_defaults_are_the_study_chain() -> None:
    assert Problem() == Problem(n_sites=20, hopping=1.0, pairing=0.5)


def test_is_frozen_and_hashable() -> None:
    problem = Problem(n_sites=6)
    with pytest.raises(dataclasses.FrozenInstanceError):
        problem.n_sites = 8  # type: ignore[misc]
    assert {problem: 1}[Problem(n_sites=6)] == 1


def test_hamiltonian_matches_a_direct_build() -> None:
    problem = Problem(n_sites=6, hopping=0.9, pairing=0.4)
    direct = KitaevChainHamiltonian(n_sites=6, hopping=0.9, pairing=0.4)
    assert np.array_equal(problem.hamiltonian().build(1.3), direct.build(1.3))


def test_transition_is_twice_the_hopping_magnitude() -> None:
    assert Problem(hopping=1.0).transition == 2.0
    assert Problem(hopping=-0.75).transition == 1.5


def test_transition_is_the_hamiltonians() -> None:
    problem = Problem(hopping=-0.75)
    assert problem.transition == problem.hamiltonian().transition


def test_rejects_a_chain_without_a_bond() -> None:
    with pytest.raises(ValueError, match="n_sites"):
        Problem(n_sites=1)


def test_the_probe_grid_is_240_points_over_the_study_range() -> None:
    from kitaev import MU_GRID

    assert MU_GRID.shape == (240,)
    assert (MU_GRID[0], MU_GRID[-1]) == (-4.0, 4.0)
