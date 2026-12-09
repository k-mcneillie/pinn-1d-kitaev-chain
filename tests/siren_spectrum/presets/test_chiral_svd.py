"""Tests for siren_spectrum.presets: the full-SVD preset and its smoke copy."""

from __future__ import annotations

import numpy as np
import torch

from kitaev import EigenpairModel, FigureSpec, Problem
from siren_spectrum import (
    ChiralFullToBdGAdapter,
    ChiralSVD,
    ChiralSVDLoss,
    ChiralSVDSymmetrised,
    SigmaSource,
    SirenPINNChiralFull,
    SirenPINNChiralFullSymmetrised,
    SpectrumEvaluationProbe,
)
from trainkit import LoaderConfig, Preset, TwoPhaseConfig, train


class _Quiet:
    def info(self, message: str) -> None:
        del message


def test_the_preset_builds_its_matched_parts() -> None:
    problem = Problem(n_sites=6)
    preset = ChiralSVD(problem, sigma_source=SigmaSource.RAYLEIGH, hidden_features=16)
    assert isinstance(preset, Preset) and preset.name == "chiral_svd"
    assert preset.problem is problem and isinstance(preset.figures, FigureSpec)
    model = preset.build_model()
    assert isinstance(model, SirenPINNChiralFull) and model.n_sites == 6
    assert model.sigma_source is SigmaSource.RAYLEIGH and model.head_s is None
    adapter = preset.adapt(model)
    assert isinstance(adapter, ChiralFullToBdGAdapter)
    assert isinstance(adapter, EigenpairModel)
    energy, psi = adapter(torch.linspace(0.1, 3.0, 5)[:, None])
    assert energy.shape == (5, 1) and psi.shape == (5, 12)


def test_the_defaults_are_the_scripts() -> None:
    preset = ChiralSVD()
    two_phase, trainer = preset.two_phase, preset.trainer
    assert (two_phase.adam_epochs, two_phase.lbfgs_epochs) == (3000, 300)
    assert (two_phase.lbfgs_max_iter, two_phase.lbfgs_history_size) == (25, 20)
    assert two_phase.adam_lr == 8e-4 and two_phase.adam_weight_decay == 1e-6
    assert not trainer.restore_best and trainer.patience is None
    assert trainer.print_freq == 2000 and trainer.grad_clip_norm == 1.0
    assert preset.loaders == LoaderConfig()
    assert preset.regions[0].low == 0.05 and preset.probe_every == 50
    assert preset.figures.component_keys == ("svd",)
    assert not preset.figures.has_fsm_floor and preset.figures.structural_fold


def test_the_loss_carries_the_presets_options() -> None:
    preset = ChiralSVD(
        gauge_weight=1e-3,
        reweight_eps=1e-2,
        curriculum_triples=2,
        curriculum_hold=7,
        curriculum_ramp=9,
    )
    loss = preset.build_loss(TwoPhaseConfig())
    assert isinstance(loss, ChiralSVDLoss) and loss.problem is preset.problem
    assert (loss.gauge_weight, loss.reweight_eps) == (1e-3, 1e-2)
    assert (loss.curriculum_triples, loss.curriculum_hold) == (2, 7)
    assert loss.curriculum_ramp == 9


def test_every_optional_loss_term_is_off_by_default() -> None:
    preset = ChiralSVD()
    assert preset.sigma_source is SigmaSource.HEAD
    assert preset.gauge_weight is None and preset.reweight_eps is None
    assert preset.curriculum_triples is None
    loss = preset.build_loss(TwoPhaseConfig())
    assert isinstance(loss, ChiralSVDLoss)
    assert loss.gauge_weight is None and loss.reweight_eps is None
    assert loss.curriculum_triples is None


def test_the_loaders_sample_from_five_hundredths_of_t() -> None:
    config = LoaderConfig(batch_size=32, steps_per_epoch=3, val_size=16, lbfgs_size=64)
    loaders = ChiralSVD().build_loaders(config)
    batches = list(loaders.train)
    assert len(batches) == 3 and batches[0][0].shape == (32, 1)
    assert next(iter(loaders.val))[0].shape == (16, 1)
    lbfgs = next(iter(loaders.lbfgs_train))[0]
    assert lbfgs.shape == (64, 1) and float(lbfgs.min()) >= 0.05


def test_the_probe_scores_the_whole_spectrum_on_the_presets_grid() -> None:
    preset = ChiralSVD(Problem(n_sites=4), probe_every=7)
    (probe,) = preset.build_callbacks(_Quiet())
    assert isinstance(probe, SpectrumEvaluationProbe)
    assert probe.every == 7 and probe.problem is preset.problem
    np.testing.assert_array_equal(probe.mu_grid, preset.mu_grid)
    spectrum = probe.spectrum(preset.build_model(), torch.zeros(3, 1))
    assert spectrum.shape == (3, 8)


def test_smoke_matches_the_scripts_smoke_budget() -> None:
    full = ChiralSVD(gauge_weight=1e-3)
    smoke = full.smoke()
    assert (smoke.two_phase.adam_epochs, smoke.two_phase.lbfgs_epochs) == (40, 5)
    assert smoke.two_phase.lbfgs_max_iter == 25
    assert (smoke.curriculum_hold, smoke.curriculum_ramp) == (5, 10)
    assert smoke.probe_every == 2 and smoke.gauge_weight == 1e-3
    assert smoke.loaders == full.loaders and full.two_phase.adam_epochs == 3000


def test_the_symmetrised_preset_builds_and_trains() -> None:
    problem = Problem(n_sites=6)
    preset = ChiralSVDSymmetrised(problem, hidden_features=8, hidden_layers=1).smoke()
    assert preset.name == "chiral_svd_symmetrised"
    assert preset.figures.plot_label != ChiralSVD().figures.plot_label
    model = preset.build_model()
    assert isinstance(model, SirenPINNChiralFullSymmetrised)
    assert isinstance(preset.adapt(model), ChiralFullToBdGAdapter)
    run = train(
        preset,
        session=_Quiet(),
        cpu=True,
        adam_epochs=2,
        lbfgs_epochs=0,
        steps_per_epoch=1,
        batch_size=32,
        val_size=32,
        lbfgs_size=32,
    )
    assert len(run.history["train_loss"]) == 2
    assert torch.isfinite(torch.tensor(run.history["train_loss"])).all()


def test_the_symmetrised_preset_inherits_the_fixed_budget_trainer() -> None:
    assert ChiralSVDSymmetrised().trainer == ChiralSVD().trainer
    assert not ChiralSVDSymmetrised().trainer.restore_best
