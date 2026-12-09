"""Tests for the computed blocks of the comparison's ``sesh`` cards."""

from __future__ import annotations

from dataclasses import replace

import _card_payloads as payloads
import pytest
import torch
from _cards import log_dataset_cards, log_model_card
from _harness import PRESETS

from kitaev import MU_GRID, Problem
from trainkit import smoke_scope
from trainkit.sampling import SamplingRegion

TRANSITION = Problem().transition

REGIONS = (
    SamplingRegion(0.05, 4.0, 1.0),
    SamplingRegion(1.7, 2.6, 1.5),
    SamplingRegion(2.0, 4.0, 0.5),
)


@pytest.mark.parametrize("batch_size", [7, 64, 128])
def test_sampling_metadata_splits_every_batch_over_the_regions(batch_size: int) -> None:
    meta = payloads.sampling_metadata(
        REGIONS, batch_size=batch_size, steps_per_epoch=3, transition=TRANSITION
    )

    counts = [r["samples_per_batch"] for r in meta["regions"]]
    assert sum(counts) == batch_size
    assert counts[:2] == [int(batch_size / 3), int(batch_size * 1.5 / 3)]
    assert meta["points_per_epoch"] == batch_size * 3
    assert "points_adam_phase" not in meta
    assert [r["phase"] for r in meta["regions"]] == [
        "transition/mixed",
        "transition/mixed",
        "trivial",
    ]


def test_a_region_inside_the_transition_is_topological() -> None:
    meta = payloads.sampling_metadata(
        (SamplingRegion(-1.0, 1.0, 1.0),),
        batch_size=4,
        steps_per_epoch=1,
        transition=TRANSITION,
    )

    assert meta["regions"][0]["phase"] == "topological"


def test_frozen_pool_metadata_counts_the_pool_by_region() -> None:
    meta = payloads.frozen_pool_metadata(REGIONS, 30, purpose="validation")

    assert meta["per_region_counts"] == {"[0.05,4]": 10, "[1.7,2.6]": 15, "[2,4]": 5}


def test_training_samples_follow_each_models_own_budget() -> None:
    semi, structural = PRESETS["semi_supervised"], PRESETS["structural_nambu"]

    meta = {p.name: payloads.training_samples_metadata(p) for p in (semi, structural)}

    for preset in (semi, structural):
        block = meta[preset.name]
        steps = preset.loaders.steps_per_epoch * preset.two_phase.adam_epochs
        assert block["adam_epochs"] == preset.two_phase.adam_epochs
        assert block["points_adam_phase"] == preset.loaders.batch_size * steps
        assert (
            sum(block["points_adam_phase_per_region"].values())
            == (block["points_adam_phase"])
        )
    assert (
        meta["semi_supervised"]["adam_epochs"]
        != meta["structural_nambu"]["adam_epochs"]
    )


def test_eval_grid_metadata_describes_the_probe_grid() -> None:
    meta = payloads.eval_grid_metadata(MU_GRID, TRANSITION)

    assert meta["n_points"] == MU_GRID.size
    assert meta["n_topological"] + meta["n_trivial"] == MU_GRID.size


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_model_metadata_lists_every_layer_and_counts_every_parameter(name: str) -> None:
    torch.manual_seed(0)
    model = PRESETS[name].build_model()

    meta = payloads.model_metadata(model)

    assert meta["param_count_total"] == sum(p.numel() for p in model.parameters())
    assert len(meta["layers"]) == len(model.net) + 1 + hasattr(model, "energy_head")
    assert meta["layers"][-1].endswith("[psi head]")


class _Recorder:
    """Stand in for a ``sesh`` session, keeping every card it is asked to log."""

    def __init__(self) -> None:
        self.cards: list[dict] = []

    def log_dataset_card(self, **card: object) -> None:
        self.cards.append(card)

    def log_model_card(self, **card: object) -> None:
        self.cards.append(card)


def test_every_card_gets_its_own_sub_folder() -> None:
    session = _Recorder()
    presets, _ = smoke_scope(PRESETS, [0], smoke=True)

    log_dataset_cards(session, presets)  # type: ignore[arg-type]
    for preset in presets.values():
        log_model_card(session, preset, [0, 1], smoke=True)  # type: ignore[arg-type]

    folders = [card["sub_folder"] for card in session.cards]
    assert len(folders) == len(set(folders)) == 3 + len(presets)
    model_cards = {
        card["name"]: card for card in session.cards if "architecture" in card
    }
    semi = model_cards["semi_supervised"]["training_metadata"]
    chiral = model_cards["chiral"]["training_metadata"]
    assert semi["dataset_card"][0] == "kitaev-labelled-full-domain"  # type: ignore[index]
    assert chiral["dataset_card"] == "kitaev-collocation-half-domain"  # type: ignore[index]


def test_the_collocation_cards_read_their_domain_off_the_regions() -> None:
    session = _Recorder()
    presets, _ = smoke_scope(PRESETS, [0], smoke=True)
    log_dataset_cards(session, presets)  # type: ignore[arg-type]
    shifted = {
        **presets,
        "structural_nambu": replace(presets["structural_nambu"], regions=REGIONS),
    }
    log_dataset_cards(session, shifted)  # type: ignore[arg-type]

    domains = [
        str(card["parameters"]["domain"]).split("  (")[0]  # type: ignore[index]
        for card in session.cards
        if str(card["name"]).startswith("kitaev-collocation")
    ]
    assert domains == ["[0.01, 4] t", "[-4, 4] t", "[0.05, 4] t", "[-4, 4] t"]


def test_optimiser_metadata_reads_the_schedule() -> None:
    preset = PRESETS["chiral"].smoke()
    tp = preset.two_phase

    meta = payloads.optimiser_metadata(preset.trainer, tp)

    assert meta["phase1_adamw"]["epochs"] == tp.adam_epochs
    assert meta["phase2_lbfgs"]["epochs"] == tp.lbfgs_epochs
    assert meta["phase1_adamw"]["lr_scheduler"] == (
        f"CosineAnnealingLR(T_max={max(1, tp.adam_epochs)})"
    )


def test_a_float64_model_card_records_the_run_dtype() -> None:
    session = _Recorder()
    preset = PRESETS["chiral_symmetrised"]

    for dtype in (torch.float32, torch.float64):
        log_model_card(session, preset, [0], smoke=True, dtype=dtype)

    params = [card["parameters"]["float_dtype"] for card in session.cards]
    meta = [card["training_metadata"]["environment"] for card in session.cards]
    assert params == ["torch.float32", "torch.float64"]
    assert meta[1]["device"] == "cpu" and meta[1]["dtype"] == "float64"
    assert torch.get_default_dtype() == torch.float32


def test_a_model_card_reads_its_facts_off_the_preset() -> None:
    session = _Recorder()
    preset = replace(PRESETS["structural_nambu"].smoke(), hidden_features=32)

    log_model_card(session, preset, [0, 1], smoke=True)  # type: ignore[arg-type]

    (card,) = session.cards
    params, meta = card["parameters"], card["training_metadata"]
    assert params["hidden_features"] == 32
    assert params["output_dim"] == 2 * preset.problem.n_sites
    assert params["train_domain"] == "[0.01, 4] t"
    assert meta["evaluation"]["probe"].endswith(f"every {preset.probe_every} epochs")
    assert meta["training_samples"]["adam_epochs"] == preset.two_phase.adam_epochs
    assert "loss_history.png" in meta["evaluation"]["figures_per_seed"]
