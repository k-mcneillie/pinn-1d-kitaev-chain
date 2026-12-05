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

#: (preset, name, model, outputs per site, loss, adapter, AdamW budget, batch)
CASES = [
    (Chiral, "chiral", SirenPINNChiral, 1, ChiralFSMLoss, ChiralToBdGAdapter,
     12000, 1024),
    (Structural, "structural_nambu", SirenPINNNambuFolded, 2, NambuFSMLoss,
     RayleighEnergyAdapter, 9000, 1024),
    (Nambu, "nambu_baseline", SirenPINN, 2, PinnedFSMLoss, RayleighEnergyAdapter,
     9000, 2048),
    (SemiSupervised, "semi_supervised", SirenPINN, 2, SemiSupervisedFSMLoss,
     RayleighEnergyAdapter, 4000, 2048),
    (ChiralSymmetrised, "chiral_symmetrised", SirenPINNChiralSymmetrised, 1,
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
        "per_site",
        "loss_cls",
        "adapter_cls",
        "adam",
        "batch",
    ),
    CASES,
)
def test_each_preset_builds_its_matched_parts(
    cls, name, model_cls, per_site, loss_cls, adapter_cls, adam, batch
) -> None:
    problem = Problem(n_sites=6)
    preset = cls(problem)
    assert isinstance(preset, EigenpairPreset) and preset.name == name
    assert preset.problem is problem and isinstance(preset.figures, FigureSpec)
    assert preset.two_phase.adam_epochs == adam and preset.loaders.batch_size == batch
    assert preset.two_phase.lbfgs_max_iter == 25 and not preset.trainer.restore_best
    assert preset.residual_key == "var"

    model = preset.build_model()
    assert isinstance(model, model_cls) and model.n_sites == per_site * 6
    loss = preset.build_loss(preset.two_phase)
    assert isinstance(loss, loss_cls) and loss.problem is problem
    adapter = preset.adapt(model)
    assert isinstance(adapter, adapter_cls) and isinstance(adapter, EigenpairModel)
    energy, psi = adapter(torch.linspace(0.1, 3.0, 5)[:, None])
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
    assert loaders.unlabeled is None and loaders.lbfgs_unlabeled is None
    assert all(float(b[0].min()) >= -4.0 for b in batches)
    assert float(next(iter(Chiral().build_loaders(config).val))[0].min()) >= 0.01


def test_the_semi_supervised_loaders_carry_labels_and_a_matched_pool() -> None:
    preset = SemiSupervised(
        Problem(n_sites=4), n_labelled_train=12, n_labelled_val=6, labelled_batch_size=4
    )
    config = LoaderConfig(batch_size=8, steps_per_epoch=2, val_size=8, lbfgs_size=16)
    loaders = preset.build_loaders(config)
    mu, energy, psi = next(iter(loaders.train))
    assert mu.shape == (4, 1) and energy.shape[0] == 4 and psi.shape == (4, 8)
    assert next(iter(loaders.val))[0].shape == (6, 1)
    assert next(iter(loaders.lbfgs_train))[0].shape == (12, 1)
    assert sum(b[0].shape[0] for b in loaders.unlabeled) == 16
    assert next(iter(loaders.lbfgs_unlabeled))[0].shape == (16, 1)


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
    assert Chiral().figures.fsm_floor_factor == 2.0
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
