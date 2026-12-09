"""Tests for operators.presets: the operator presets, objectives and loaders."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from operators import (
    FNO,
    ChainBranch,
    ChiralDeepONet,
    ChiralFNO1d,
    ChiralOperatorFSMLoss,
    ChiralOperatorRefinementLoss,
    ChiralOperatorSupervisedLoss,
    DeepONet,
    EdgeBranch,
    Functional,
    IndexBasis,
    OperatorCase,
    OperatorEvaluationProbe,
    OperatorParamSampler,
    OperatorPreset,
    Padding,
    Refinement,
    Supervised,
    TwoScaleFNO,
    TwoScaleFNO1d,
    WavenumberBasis,
    fold_from_negative,
)
from operators.presets.defaults import N_HELD_OUT, N_TRAIN, PROBE_CASES
from operators.presets.two_scale_fno import TWO_SCALE_PROBE_CASES
from trainkit import LoaderConfig, TrainerConfig, TwoPhaseConfig, train
from trainkit.sampling import SamplingRegion, stream

SMALL = {
    DeepONet: {"n_basis": 4, "branch_hidden": 8, "trunk_hidden": 8},
    FNO: {"width": 8, "n_layers": 2, "basis": IndexBasis(4)},
    TwoScaleFNO: {
        "width": 8,
        "n_layers": 2,
        "chain": ChainBranch(n_modes=4),
        "edge": EdgeBranch(n_modes=5),
    },
}
MODELS = {DeepONet: ChiralDeepONet, FNO: ChiralFNO1d, TwoScaleFNO: TwoScaleFNO1d}


class _Quiet:
    def info(self, message: str) -> None:
        del message


@pytest.mark.parametrize("cls", list(MODELS))
def test_each_preset_builds_its_operator_at_the_study_defaults(cls) -> None:
    preset = cls()
    assert isinstance(preset, OperatorPreset) and preset.fold is fold_from_negative
    assert preset.objective == Functional() and preset.hopping == 1.0
    assert preset.n_train == N_TRAIN and preset.pairing_range == (0.2, 0.8)
    assert not set(N_HELD_OUT) & set(N_TRAIN) and len(N_TRAIN) == 21
    assert preset.two_phase == TwoPhaseConfig(
        adam_epochs=2000, adam_lr=1e-3, adam_weight_decay=1e-4, lbfgs_epochs=0
    )
    assert preset.trainer == TrainerConfig(
        print_freq=200, patience=None, grad_clip_norm=1.0, restore_best=False
    )
    assert preset.loaders == LoaderConfig(val_size=0, lbfgs_size=0)
    assert preset.probe_every == 50 and len(preset.probe_mu_grid) == 120

    small = cls(**SMALL[cls])
    model = small.build_model()
    assert isinstance(model, MODELS[cls]) and model.fold is fold_from_negative
    u, v = model(torch.tensor([[0.5, 0.5, 10.0], [1.0, 0.3, 10.0]]))
    assert u.shape == v.shape == (2, 10)


def test_architecture_defaults_match_the_notebooks() -> None:
    deeponet = DeepONet()
    assert (deeponet.n_basis, deeponet.trunk_layers, deeponet.n_ref) == (64, 3, 32)
    fno = FNO()
    assert (fno.width, fno.basis, fno.local_kernel, fno.padding) == (
        64,
        IndexBasis(16),
        3,
        Padding(0.25, 8),
    )
    assert fno.tie_reflection is False
    two_scale = TwoScaleFNO()
    assert (two_scale.width, two_scale.tie_reflection) == (48, True)
    assert two_scale.chain == ChainBranch(16, Padding(0.25))
    assert two_scale.edge == EdgeBranch(13, 3, Padding(0.0, 24))
    assert deeponet.probe_cases == fno.probe_cases == PROBE_CASES
    assert two_scale.probe_cases == TWO_SCALE_PROBE_CASES
    assert {c.band for c in TWO_SCALE_PROBE_CASES} >= {"far"}


def test_two_scale_ablations_drop_one_path() -> None:
    chain_only = TwoScaleFNO(**{**SMALL[TwoScaleFNO], "edge": None}).build_model()
    site_only = TwoScaleFNO(**{**SMALL[TwoScaleFNO], "chain": None}).build_model()
    assert chain_only.edge is None and chain_only.chain is not None
    assert site_only.chain is None and site_only.edge is not None


@pytest.mark.parametrize(
    ("objective", "loss_cls", "labelled"),
    [
        (Functional(), ChiralOperatorFSMLoss, False),
        (Supervised(label_pool_size=16), ChiralOperatorSupervisedLoss, True),
        (Refinement(), ChiralOperatorRefinementLoss, False),
    ],
)
def test_objective_picks_loss_and_sampler(objective, loss_cls, labelled) -> None:
    preset = FNO(objective=objective, hopping=0.9, n_train=(6, 8))
    loss = preset.build_loss(preset.two_phase)
    assert isinstance(loss, loss_cls) and loss.hopping == 0.9
    loaders = preset.build_loaders(replace(preset.loaders, batch_size=5))
    batch = next(iter(loaders.train))
    assert len(batch) == (3 if labelled else 1) and batch[0].shape == (5, 3)
    assert loaders.val is None and loaders.lbfgs_train is None


def test_fno_k_is_a_wavenumber_basis_preset() -> None:
    preset = FNO(basis=WavenumberBasis(9), grid_embedding=False, width=8)
    model = preset.build_operator()
    assert model.stack.blocks[0].spectral.basis == WavenumberBasis(9)


def test_refinement_fields_reach_the_loss() -> None:
    loss = Refinement(weight=0.5, steps=2, warmup_epochs=7).build_loss(1.0)
    assert (loss.weight, loss.steps, loss.warmup_epochs) == (0.5, 2, 7)


def test_supervised_pool_is_seeded_and_leaves_the_global_state() -> None:
    regions = (SamplingRegion(low=0.05, high=4.0, weight=1.0),)
    objective = Supervised(label_pool_size=8, pool_seed=3)
    torch.manual_seed(11)
    before = torch.get_rng_state()
    sampler = objective.build_sampler(regions, (6,), (0.2, 0.8), 1.0)
    assert torch.equal(torch.get_rng_state(), before)

    torch.manual_seed(3)
    reference = OperatorParamSampler(regions, (6,), (0.2, 0.8), label_pool_size=8)
    assert torch.equal(sampler._pools[6][0], reference._pools[6][0])


def test_non_zero_pool_sizes_build_frozen_pools() -> None:
    preset = FNO(n_train=(6,))
    config = LoaderConfig(batch_size=4, val_size=6, lbfgs_size=10)
    loaders = preset.build_loaders(config)
    assert loaders.val is not None and loaders.lbfgs_train is not None
    (lbfgs_batch,) = list(loaders.lbfgs_train)
    assert lbfgs_batch[0].shape == (10, 3)
    first, again = next(iter(loaders.lbfgs_train)), next(iter(loaders.lbfgs_train))
    # One pool, reshuffled every epoch.
    assert torch.equal(first[0].sort(0).values, again[0].sort(0).values)


def test_callbacks_are_one_probe_over_the_probe_fields() -> None:
    cases = (OperatorCase(8, 0.5, "train"),)
    preset = FNO(probe_cases=cases, probe_mu_grid=np.linspace(0.1, 3.0, 7))
    (probe,) = preset.build_callbacks(_Quiet())
    assert isinstance(probe, OperatorEvaluationProbe) and probe.every == 50
    assert probe.scorer.cases == cases and len(probe.scorer.mu_grid) == 7


def test_start_weights_are_loaded_into_a_fresh_operator() -> None:
    trained = FNO(**SMALL[FNO]).build_model()
    trained._is_accelerate_prepared = True  # what accelerator.prepare leaves
    preset = FNO(**SMALL[FNO], start=trained)
    state = torch.get_rng_state()
    model = preset.build_model()
    assert torch.equal(torch.get_rng_state(), state)
    assert model is not trained and not hasattr(model, "_is_accelerate_prepared")
    for a, b in zip(model.parameters(), trained.parameters(), strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    double = FNO(**SMALL[FNO], start=trained.double())
    assert next(double.build_model().parameters()).dtype == torch.float32


def test_start_of_another_architecture_is_refused() -> None:
    other = FNO(width=4, n_layers=2, basis=IndexBasis(4)).build_model()
    with pytest.raises(RuntimeError):
        FNO(**SMALL[FNO], start=other).build_model()


def test_train_matches_the_direct_wiring_of_the_notebooks() -> None:
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    from trainkit import run_two_phase

    preset = FNO(**SMALL[FNO], probe_cases=(OperatorCase(8, 0.5),), n_train=(6, 8))
    run = train(
        preset,
        session=_Quiet(),
        cpu=True,
        adam_epochs=2,
        batch_size=16,
        steps_per_epoch=2,
    )

    torch.manual_seed(0)
    sampler = OperatorParamSampler(preset.mu_regions, (6, 8), (0.2, 0.8))
    AcceleratorState._reset_state(reset_partial_state=True)
    _, history = run_two_phase(
        _Quiet(),
        Accelerator(cpu=True),
        ChiralFNO1d(
            basis=IndexBasis(4),
            padding=Padding(0.25, 8),
            fold=fold_from_negative,
            tie_reflection=False,
            width=8,
            n_layers=2,
        ),
        ChiralOperatorFSMLoss(),
        stream(sampler, batch_size=16, steps_per_epoch=2),
        two_phase=replace(preset.two_phase, adam_epochs=2),
        base_config=preset.trainer,
        callbacks=preset.build_callbacks(_Quiet()),
    )
    AcceleratorState._reset_state(reset_partial_state=True)
    assert history.as_dict().keys() == run.history.as_dict().keys()
    np.testing.assert_allclose(run.history["train_loss"], history["train_loss"])
    np.testing.assert_allclose(
        run.history["probe_train_rel_l2"], history["probe_train_rel_l2"]
    )
