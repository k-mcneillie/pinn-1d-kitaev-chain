"""Tests for analysis.xai.internalisation."""

from __future__ import annotations

from analysis.xai.internalisation import KITAEV_PROFILES


def test_all_four_profiles_present() -> None:
    assert set(KITAEV_PROFILES) == {
        "semi_supervised",
        "nambu_baseline",
        "structural_nambu",
        "chiral",
    }


def test_chiral_internalises_the_most_and_the_nambu_pair_the_least() -> None:
    by_name = {name: p.n_structural for name, p in KITAEV_PROFILES.items()}
    # chiral is the unique maximum.
    assert by_name["chiral"] == max(by_name.values())
    assert by_name["chiral"] > by_name["structural_nambu"]
    # semi_supervised and nambu_baseline share the minimum: only the unit
    # norm is structural for either (semi_supervised's energy is a signed
    # Rayleigh quotient, not a softplus head), so they differ by supervision
    # alone. structural_nambu sits one above, having folded evenness in mu in.
    least = min(by_name.values())
    assert by_name["semi_supervised"] == least
    assert by_name["nambu_baseline"] == least
    assert by_name["structural_nambu"] == least + 1


def test_structural_models_leave_the_least_to_the_loss() -> None:
    workload = {name: p.loss_workload for name, p in KITAEV_PROFILES.items()}
    # Both fsm + var, unweighted; the soft-penalty models balance more.
    assert workload["chiral"] == workload["structural_nambu"] == 2
    assert workload["nambu_baseline"] > workload["chiral"]
    assert workload["semi_supervised"] > workload["chiral"]
