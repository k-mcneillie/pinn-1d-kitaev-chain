"""Reconciles the hand-written model cards and xai profiles with the presets."""

from __future__ import annotations

import pytest
import torch
from _harness import PRESETS
from _recipe_cards import CARDS

from analysis.xai.internalisation import KITAEV_PROFILES


def test_every_preset_has_one_card_and_one_profile() -> None:
    assert set(CARDS) == set(PRESETS) == set(KITAEV_PROFILES)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_card_names_the_preset_loss_and_its_live_terms(name: str) -> None:
    preset, card = PRESETS[name].smoke(), CARDS[name]
    torch.manual_seed(0)
    loss_fn = preset.build_loss(preset.two_phase)
    _, metrics = loss_fn(preset.build_model(), (torch.rand(8, 1) * 4.0,), 0)

    assert card.loss["class"] == type(loss_fn).__name__
    assert set(card.loss["terms"]) <= set(metrics)
    # An annealed weight is a schedule on the card and a logged series in training.
    assert (card.loss["schedule"] is None) == (preset.figures.weight_key is None)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_profile_counts_match_the_preset_model_and_card(name: str) -> None:
    profile, preset, card = KITAEV_PROFILES[name], PRESETS[name], CARDS[name]

    assert profile.name == name
    assert profile.n_loss_terms == len(card.loss["terms"])
    assert profile.raw_output_dim == preset.build_model().psi_head.out_features
    unweighted = card.loss["schedule"] is None and card.loss["relative_weights"] is None
    assert (profile.n_tunable_weights == 0) == unweighted
