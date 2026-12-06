"""Tests for the computed blocks of the comparison's ``sesh`` cards."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import _card_payloads as payloads
import _cards
import pytest
import torch
from _cards import log_dataset_cards, log_model_card
from _harness import MU_GRID, PRESETS, base_schedule, study_presets

from trainkit.sampling import SamplingRegion

REGIONS = (
    SamplingRegion(0.05, 4.0, 1.0),
    SamplingRegion(1.7, 2.6, 1.5),
    SamplingRegion(2.0, 4.0, 0.5),
)


@pytest.mark.parametrize("batch_size", [7, 64, 128])
def test_sampling_metadata_splits_every_batch_over_the_regions(batch_size: int) -> None:
    meta = payloads.sampling_metadata(
        REGIONS, batch_size=batch_size, steps_per_epoch=3, adam_epochs=10
    )

    counts = [r["samples_per_batch"] for r in meta["regions"]]
    assert sum(counts) == batch_size
    assert counts[:2] == [int(batch_size / 3), int(batch_size * 1.5 / 3)]
    assert meta["points_adam_phase"] == batch_size * 3 * 10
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
        adam_epochs=1,
    )

    assert meta["regions"][0]["phase"] == "topological"


def test_frozen_pool_metadata_counts_the_pool_by_region() -> None:
    meta = payloads.frozen_pool_metadata(REGIONS, 30, purpose="validation")

    assert meta["per_region_counts"] == {"[0.05,4]": 10, "[1.7,2.6]": 15, "[2,4]": 5}


def test_eval_grid_metadata_describes_the_probe_grid() -> None:
    meta = payloads.eval_grid_metadata()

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


def test_every_card_gets_its_own_sub_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep accelerate's process-wide state out of it: only the device name is read.
    monkeypatch.setattr(_cards, "Accelerator", lambda: SimpleNamespace(device="cpu"))
    session = _Recorder()
    presets = study_presets(smoke=True)

    log_dataset_cards(session, presets, adam_epochs=6)  # type: ignore[arg-type]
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
    presets = study_presets(smoke=True)
    log_dataset_cards(session, presets, adam_epochs=6)  # type: ignore[arg-type]
    shifted = {
        **presets,
        "structural_nambu": replace(presets["structural_nambu"], regions=REGIONS),
    }
    log_dataset_cards(session, shifted, adam_epochs=6)  # type: ignore[arg-type]

    domains = [
        str(card["parameters"]["domain"]).split("  (")[0]  # type: ignore[index]
        for card in session.cards
        if str(card["name"]).startswith("kitaev-collocation")
    ]
    assert domains == ["[0.01, 4] t", "[-4, 4] t", "[0.05, 4] t", "[-4, 4] t"]


def test_optimiser_metadata_reads_the_schedule() -> None:
    preset = PRESETS["chiral"]
    tp = base_schedule(smoke=True)

    meta = payloads.optimiser_metadata(preset.trainer, tp)

    assert meta["phase1_adamw"]["epochs"] == tp.adam_epochs
    assert meta["phase2_lbfgs"]["epochs"] == tp.lbfgs_epochs
    assert meta["phase1_adamw"]["lr_scheduler"] == (
        f"CosineAnnealingLR(T_max={max(1, tp.adam_epochs)})"
    )


def test_a_float64_model_card_records_the_run_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_cards, "Accelerator", lambda: SimpleNamespace(device="mps"))
    session = _Recorder()
    preset = PRESETS["chiral_symmetrised"]

    for dtype in (torch.float32, torch.float64):
        log_model_card(session, preset, [0], smoke=True, dtype=dtype)

    params = [card["parameters"]["float_dtype"] for card in session.cards]
    meta = [card["training_metadata"]["environment"] for card in session.cards]
    assert params == ["torch.float32", "torch.float64"]
    assert [env["device"] for env in meta] == ["mps", "cpu"]
    assert torch.get_default_dtype() == torch.float32
