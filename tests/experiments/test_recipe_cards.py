"""Reconciles the hand-written model cards and xai profiles with the recipes."""

from __future__ import annotations

import pytest
import torch
from _harness import DELTA, RECIPES, SMOKE_TWO_PHASE, N, T
from _recipe_cards import CARDS

from kitaev.analytical import bdg_operator_split
from kitaev.xai.internalisation import KITAEV_PROFILES


def test_every_recipe_has_one_card_and_one_profile() -> None:
    assert set(CARDS) == set(RECIPES) == set(KITAEV_PROFILES)


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_card_names_the_recipe_loss_and_its_live_terms(name: str) -> None:
    recipe, card = RECIPES[name], CARDS[name]
    torch.manual_seed(0)
    loss_fn = recipe.build_loss(SMOKE_TWO_PHASE)
    H_base, H_mu_diag, Xi = bdg_operator_split(N, hopping=T, pairing=DELTA)

    _, metrics = loss_fn(
        recipe.build_model(), torch.rand(8, 1) * 4.0, H_base, H_mu_diag, Xi, 0
    )

    assert card.loss["class"] == recipe.loss_class == type(loss_fn).__name__
    assert set(card.loss["terms"]) <= set(metrics)
    # An annealed weight is a schedule on the card and a logged series in training.
    assert (card.loss["schedule"] is None) == (recipe.weight_key is None)


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_profile_counts_match_the_recipe_model_and_card(name: str) -> None:
    profile, recipe, card = KITAEV_PROFILES[name], RECIPES[name], CARDS[name]

    assert profile.name == name
    assert profile.n_loss_terms == len(card.loss["terms"])
    assert profile.raw_output_dim == recipe.build_model().psi_head.out_features
    unweighted = card.loss["schedule"] is None and card.loss["relative_weights"] is None
    assert (profile.n_tunable_weights == 0) == unweighted
