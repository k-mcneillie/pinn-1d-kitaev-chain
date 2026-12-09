"""Tests for siren_lowest.presets: the study presets, the control and smoke copies."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kitaev import EigenpairModel, FigureSpec, Problem
from siren_lowest import (
    BdGEvaluationProbe,
    Chiral,
    ChiralFSMLoss,
    ChiralSymmetrised,
    ChiralToBdGAdapter,
    EigenpairPreset,
    Nambu,
    NambuFSMLoss,
    PinnedFSMLoss,
    RayleighEnergyAdapter,
    SemiSupervised,
    SemiSupervisedFSMLoss,
    SirenPINN,
    SirenPINNChiral,
    SirenPINNChiralSymmetrised,
    SirenPINNNambuFolded,
    Structural,
)
from siren_lowest.presets.loaders import FULL_REGIONS, HALF_REGIONS
from trainkit import LoaderConfig, TwoPhaseConfig, train

#: (preset, name, model, loss, adapter, AdamW budget, batch)
CASES = [
    (Chiral, "chiral", SirenPINNChiral, ChiralFSMLoss, ChiralToBdGAdapter,
     12000, 1024),
    (Structural, "structural_nambu", SirenPINNNambuFolded, NambuFSMLoss,
     RayleighEnergyAdapter, 9000, 1024),
    (Nambu, "nambu_baseline", SirenPINN, PinnedFSMLoss, RayleighEnergyAdapter,
     9000, 2048),
    (SemiSupervised, "semi_supervised", SirenPINN, SemiSupervisedFSMLoss,
     RayleighEnergyAdapter, 4000, 2048),
    (ChiralSymmetrised, "chiral_symmetrised", SirenPINNChiralSymmetrised,
     ChiralFSMLoss, ChiralToBdGAdapter, 9000, 1024),
]  # fmt: skip


class _Quiet:
    def info(self, message: str) -> None:
        del message


@pytest.mark.parametrize(
    (
        "cls",
        "name",
        "model_cls",
        "loss_cls",
        "adapter_cls",
        "adam",
        "batch",
    ),
    CASES,
)
def test_each_preset_builds_its_matched_parts(
    cls, name, model_cls, loss_cls, adapter_cls, adam, batch
) -> None:
    problem = Problem(n_sites=6)
    preset = cls(problem)
    assert isinstance(preset, EigenpairPreset) and preset.name == name
    assert preset.problem is problem and isinstance(preset.figures, FigureSpec)
    assert preset.two_phase.adam_epochs == adam and preset.loaders.batch_size == batch
    assert preset.two_phase.lbfgs_max_iter == 25 and not preset.trainer.restore_best
    assert preset.residual_key == "var"

    model = preset.build_model()
    assert isinstance(model, model_cls) and model.n_sites == 6
    mu = torch.linspace(0.1, 3.0, 5)[:, None]
    raw = model(mu)
    if isinstance(raw, tuple):
        assert len(raw) == 2 and all(vector.shape == (5, 6) for vector in raw)
    else:
        assert raw.shape == (5, 12)
    loss = preset.build_loss(preset.two_phase)
    assert isinstance(loss, loss_cls) and loss.problem is problem
    adapter = preset.adapt(model)
    assert isinstance(adapter, adapter_cls) and isinstance(adapter, EigenpairModel)
    energy, psi = adapter(mu)
    assert energy.shape == (5, 1) and psi.shape == (5, 12)


def test_the_folded_models_sample_the_half_domain_and_the_others_the_full() -> None:
    assert Chiral().regions == HALF_REGIONS == Structural().regions
    assert Nambu().regions == FULL_REGIONS == SemiSupervised().regions


def test_the_label_free_loaders_follow_the_config() -> None:
    config = LoaderConfig(batch_size=32, steps_per_epoch=3, val_size=16, lbfgs_size=64)
    loaders = Nambu().build_loaders(config)
    batches = list(loaders.train)
    assert len(batches) == 3 and batches[0][0].shape == (32, 1)
    assert next(iter(loaders.val))[0].shape == (16, 1)
    assert next(iter(loaders.lbfgs_train))[0].shape == (64, 1)
    assert all(float(b[0].min()) >= -4.0 for b in batches)
    assert float(next(iter(Chiral().build_loaders(config).val))[0].min()) >= 0.01


def test_the_semi_supervised_loaders_top_labelled_batches_up_with_a_pool() -> None:
    preset = SemiSupervised(
        Problem(n_sites=4), n_labelled_train=12, n_labelled_val=6, labelled_batch_size=4
    )
    config = LoaderConfig(batch_size=8, steps_per_epoch=2, val_size=8, lbfgs_size=16)
    loaders = preset.build_loaders(config)
    assert loaders.val is not None and loaders.lbfgs_train is not None
    # Each batch is the labelled rows' mu, then a batch of label-free mu.
    batches = list(loaders.train)
    assert len(batches) == 3
    mu, energy, psi = batches[0]
    assert mu.shape == (4 + 8, 1) and energy.shape == (4, 1) and psi.shape == (4, 8)
    mu, energy, psi = next(iter(loaders.val))
    assert mu.shape == (6 + 8, 1) and energy.shape == (6, 1) and psi.shape == (6, 8)
    mu, energy, psi = next(iter(loaders.lbfgs_train))
    assert mu.shape == (12 + 16, 1) and energy.shape == (12, 1)
    # The labelled rows lead; one full epoch of them is the whole labelled set.
    assert sorted(float(m) for b in batches for m in b[0][:4]) == sorted(
        float(m) for m in loaders.lbfgs_train.dataset.labelled.mu
    )


def test_the_semi_supervised_pool_cycles_and_each_loader_keeps_its_own_place() -> None:
    preset = SemiSupervised(
        Problem(n_sites=4), n_labelled_train=8, n_labelled_val=4, labelled_batch_size=4
    )
    config = LoaderConfig(batch_size=8, steps_per_epoch=2, val_size=8, lbfgs_size=16)
    loaders = preset.build_loaders(config)
    assert loaders.val is not None
    # The pool holds two batches, so the third and fourth draws are second passes.
    tails = [float(next(iter(loaders.val))[0][4:].sum()) for _ in range(3)]
    train_tails = [b[0][4:].clone() for _ in range(2) for b in loaders.train]
    assert len(train_tails) == 4 and all(t.shape == (8, 1) for t in train_tails)
    assert len(set(tails)) >= 2  # the val cycle moved on, as the train one did
    first_pass = sorted(float(m) for t in train_tails[:2] for m in t)
    second_pass = sorted(float(m) for t in train_tails[2:] for m in t)
    assert first_pass == second_pass  # the same pool, reshuffled


@pytest.mark.parametrize(
    ("cls", "adam", "anneal"),
    [(Nambu, 9000, 6000), (Nambu, 6, 4), (SemiSupervised, 4000, 1333),
     (SemiSupervised, 6, 2), (SemiSupervised, 2, 1)],
)  # fmt: skip
def test_the_anneal_follows_the_resolved_adam_budget(cls, adam, anneal) -> None:
    loss = cls().build_loss(TwoPhaseConfig(adam_epochs=adam))
    assert loss.anneal_duration == anneal


def test_smoke_shrinks_only_the_budget() -> None:
    full = Nambu()
    smoke = full.smoke()
    assert (smoke.two_phase.adam_epochs, smoke.two_phase.lbfgs_epochs) == (6, 4)
    assert (smoke.two_phase.lbfgs_max_iter, smoke.two_phase.lbfgs_history_size) == (
        5,
        10,
    )
    assert smoke.two_phase.adam_lr == full.two_phase.adam_lr
    assert smoke.loaders.steps_per_epoch == 3 and smoke.loaders.batch_size == 2048
    assert smoke.probe_every == 2 and smoke.problem == full.problem
    assert full.two_phase.adam_epochs == 9000 and full.probe_every == 50


def test_semi_supervised_smoke_also_shrinks_the_labelled_set() -> None:
    smoke = SemiSupervised().smoke()
    assert (smoke.n_labelled_train, smoke.n_labelled_val) == (28, 14)
    assert smoke.labelled_batch_size == 14 and smoke.two_phase.adam_epochs == 6


def test_the_probe_scores_on_the_presets_grid() -> None:
    preset = Chiral(Problem(n_sites=4), probe_every=7)
    (probe,) = preset.build_callbacks(_Quiet())
    assert isinstance(probe, BdGEvaluationProbe)
    assert probe.every == 7 and probe.problem is preset.problem
    np.testing.assert_array_equal(probe.mu_grid, preset.mu_grid)
    assert isinstance(probe.adapt(preset.build_model()), ChiralToBdGAdapter)


def test_the_architecture_fields_reach_the_model() -> None:
    model = Structural(hidden_features=16, hidden_layers=1).build_model()
    widths = [m.out_features for m in model.modules() if hasattr(m, "out_features")]
    assert 16 in widths and 64 not in widths


def test_the_figure_specs_match_the_recipes() -> None:
    assert Chiral().figures.fsm_residual_terms == 2.0
    assert Chiral().figures.basis == "chiral" and Nambu().figures.basis == "nambu"
    assert Nambu().figures.weight_key == "pin_wt"
    assert SemiSupervised().figures.weight_key == "physics_wt"
    assert Structural().figures.structural_fold and not Nambu().figures.structural_fold


def test_the_fold_matched_control_differs_from_structural_only_in_the_basis() -> None:
    control, structural = ChiralSymmetrised(), Structural()
    assert control.regions == structural.regions
    assert control.two_phase == structural.two_phase
    assert control.loaders == structural.loaders
    assert (control.hidden_features, control.hidden_layers, control.input_scale) == (
        structural.hidden_features,
        structural.hidden_layers,
        structural.input_scale,
    )
    assert control.figures.basis == "chiral" and control.figures.structural_fold


def test_the_fold_matched_control_trains_two_epochs() -> None:
    preset = ChiralSymmetrised(Problem(n_sites=4)).smoke()
    run = train(preset, session=_Quiet(), cpu=True, adam_epochs=2, lbfgs_epochs=0)
    loss = run.history["train_loss"]
    assert len(loss) == 2 and all(np.isfinite(loss))
    assert isinstance(run.model, SirenPINNChiralSymmetrised)


def test_matched_capacity_and_seeded_chiral_initialisation() -> None:
    states = []
    for preset in (Chiral(), ChiralSymmetrised(), Structural()):
        torch.manual_seed(11)
        model = preset.build_model()
        assert model.n_sites == 20
        assert model.net[0].linear.out_features == 64
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 11_048
        states.append(model.state_dict())
    torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)


def test_the_nambu_anneal_spelling_matches_the_float_form_for_every_budget() -> None:
    for adam in range(50_001):
        assert 2 * adam // 3 == int(adam * 2 / 3)


def _semi_preset() -> SemiSupervised:
    return SemiSupervised(
        Problem(n_sites=4), n_labelled_train=8, n_labelled_val=4, labelled_batch_size=4
    )


def test_the_semi_supervised_preset_without_an_lbfgs_pool_reuses_train() -> None:
    config = LoaderConfig(batch_size=8, steps_per_epoch=2, val_size=8, lbfgs_size=0)
    loaders = _semi_preset().build_loaders(config)
    assert loaders.lbfgs_train is None and loaders.val is not None


def test_the_semi_supervised_preset_refuses_a_zero_val_size_and_negative_pools() -> (
    None
):
    zero_val = LoaderConfig(batch_size=8, steps_per_epoch=2, val_size=0, lbfgs_size=8)
    with pytest.raises(ValueError, match="val_size"):
        _semi_preset().build_loaders(zero_val)
    negative = LoaderConfig(batch_size=8, steps_per_epoch=2, val_size=8, lbfgs_size=-1)
    with pytest.raises(ValueError, match="lbfgs_size"):
        _semi_preset().build_loaders(negative)


def test_the_semi_supervised_dataset_is_served_in_batches_only() -> None:
    config = LoaderConfig(batch_size=8, steps_per_epoch=2, val_size=8, lbfgs_size=16)
    dataset = _semi_preset().build_loaders(config).train.dataset
    with pytest.raises(TypeError, match="batches only"):
        dataset[0]
