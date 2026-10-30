"""Tests for the operator losses, scorer and probe, and trainer integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from sesh import Session

from kitaev.analytical import bdg_operator_split, chiral_block_batched
from kitaev.data.sampling_region import SamplingRegion
from kitaev.models import SirenPINNChiral
from kitaev.operators import (
    ChiralDeepONet,
    ChiralOperatorFSMLoss,
    ChiralOperatorRefinementLoss,
    ChiralOperatorSupervisedLoss,
    OperatorCase,
    OperatorEvaluationProbe,
    OperatorParamSampler,
    OperatorScorer,
    exact_singular_pair,
    make_params,
    operator_dataloader,
    split_params,
    summarise_by_band,
)
from kitaev.training import TrainerConfig, UnifiedTrainer
from kitaev.training.loss import ChiralFSMLoss
from kitaev.training.utils import TrainingHistory


class _ExactOperator(torch.nn.Module):
    """Returns the exact singular pair, on the branch selected by ``branch``."""

    def __init__(self, branch: float = 1.0) -> None:
        super().__init__()
        self.branch = branch
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, uv = exact_singular_pair(params)
        n_sites = uv.shape[1] // 2
        return uv[:, :n_sites], self.branch * uv[:, n_sites:]


class _NoisyOperator(torch.nn.Module):
    """The exact pair plus a fixed perturbation of relative size ``scale``."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u, v = _ExactOperator()(params)
        generator = torch.Generator().manual_seed(0)
        noise = torch.randn((2, *u.shape), generator=generator, dtype=u.dtype)
        return (
            torch.nn.functional.normalize(u + self.scale * noise[0], dim=1),
            torch.nn.functional.normalize(v + self.scale * noise[1], dim=1),
        )


class _MixedOperator(torch.nn.Module):
    """``0.6`` of the smallest pair plus ``0.8`` of the second smallest."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, delta, n_sites = split_params(params)
        left, _, right_t = torch.linalg.svd(
            chiral_block_batched(mu, n_sites, 1.0, delta)
        )
        u = 0.6 * left[:, :, -1] + 0.8 * left[:, :, -2]
        v = 0.6 * right_t[:, -1] + 0.8 * right_t[:, -2]
        return u, v


class _FixedChainAdapter(torch.nn.Module):
    """Presents a fixed-N chiral PINN as an operator on its own (N, delta)."""

    def __init__(self, model: SirenPINNChiral) -> None:
        super().__init__()
        self.model = model

    def forward(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, _delta, _n = split_params(params)
        return self.model(mu)


def test_physics_loss_matches_chiral_fsm_loss_up_to_n():
    """At fixed (N, delta) the operator loss is N times ChiralFSMLoss."""
    torch.manual_seed(0)
    n_sites, delta = 7, 0.5
    model = SirenPINNChiral(n_sites=n_sites)
    mu = torch.rand(32, 1) * 4.0
    reference, _ = ChiralFSMLoss(n_sites=n_sites, pairing=delta)(
        model, mu, None, None, None, 1
    )
    operator, metrics = ChiralOperatorFSMLoss()(
        _FixedChainAdapter(model), make_params(mu, delta, n_sites), None, None, None, 1
    )
    assert operator.item() == pytest.approx(n_sites * reference.item(), rel=1e-5)
    assert set(metrics) == {"fsm", "var", "lam_mean"}


def test_physics_loss_floor_is_twice_sigma_squared():
    """At the exact pair loss_var vanishes and loss_fsm = 2 <sigma_1^2>."""
    params = make_params(torch.linspace(0.1, 3.9, 16), 0.35, 9)
    sigma, _ = exact_singular_pair(params)
    _, metrics = ChiralOperatorFSMLoss()(_ExactOperator(), params, None, None, None, 1)
    assert metrics["var"] < 1e-10
    assert metrics["fsm"] == pytest.approx(2.0 * (sigma**2).mean().item(), rel=1e-5)


@pytest.mark.parametrize("branch", [1.0, -1.0])
def test_supervised_loss_vanishes_at_labels_under_both_gauges(branch):
    """The supervised loss is zero at the labels on either chiral branch."""
    params = make_params(torch.linspace(0.1, 3.9, 12), 0.6, 8)
    sigma, uv = exact_singular_pair(params)
    loss, metrics = ChiralOperatorSupervisedLoss()(
        _ExactOperator(branch),
        params,
        None,
        None,
        None,
        1,
        energy_batch=sigma,
        psi_batch=-uv,
    )
    assert loss.item() < 1e-10
    assert metrics["sigma_mae"] < 1e-5


def test_supervised_loss_requires_labels():
    """Calling the supervised loss without labels is an error."""
    params = make_params(torch.tensor([1.0]), 0.5, 4)
    with pytest.raises(ValueError):
        ChiralOperatorSupervisedLoss()(_ExactOperator(), params, None, None, None, 1)


def test_scorer_is_exact_on_the_exact_operator():
    """The exact operator scores zero error in every band."""
    scorer = OperatorScorer(
        [OperatorCase(10, 0.5, "train"), OperatorCase(24, 0.3, "extrapolation")],
        mu_grid=np.linspace(0.05, 4.0, 40),
    )
    scores = scorer.score(_ExactOperator())
    for band in summarise_by_band(scores).values():
        assert band["e_mae"] < 1e-5
        assert band["rel_l2"] < 1e-5
        assert band["infidelity_max"] < 1e-5
        assert band["edge_mae"] < 1e-5


def test_probe_records_band_metrics_on_schedule():
    """The probe records probe_<band>_<metric> on the first and every k-th call."""
    scorer = OperatorScorer(
        [OperatorCase(6, 0.5, "train"), OperatorCase(9, 0.5, "held-out")],
        mu_grid=np.linspace(0.05, 4.0, 10),
    )
    probe = OperatorEvaluationProbe(scorer, every=2)
    history = TrainingHistory()
    model = ChiralDeepONet(n_basis=4, branch_hidden=8, trunk_hidden=8)
    for epoch in range(1, 5):
        probe.on_epoch_end(epoch, model, history)
    series = history.as_dict()
    assert series["probe_epoch"] == [1.0, 2.0, 4.0]
    for band in ("train", "held-out"):
        assert len(series[f"probe_{band}_rel_l2"]) == 3
        assert f"probe_{band}_e_mae_topological" in series


@pytest.mark.parametrize("supervised", [False, True])
def test_operator_trains_through_unified_trainer(tmp_path: Path, supervised: bool):
    """Both losses run through the study's trainer and record their metrics."""
    torch.manual_seed(0)
    accelerator = Accelerator()
    session = Session(name="operator-test", output_root=tmp_path, enable_mlflow=False)
    sampler = OperatorParamSampler(
        (SamplingRegion(0.05, 4.0, 1.0),),
        [5, 7],
        (0.2, 0.8),
        labels=supervised,
        label_pool_size=64,
    )
    loader = operator_dataloader(sampler, batch_size=16, steps_per_epoch=2)
    model = ChiralDeepONet(n_basis=4, branch_hidden=8, trunk_hidden=8)
    loss_fn = ChiralOperatorSupervisedLoss() if supervised else ChiralOperatorFSMLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = UnifiedTrainer(
        session,
        accelerator,
        model,
        loss_fn,
        optimiser,
        config=TrainerConfig(epochs=2, print_freq=1, restore_best=False),
    )
    operators = [op.to(accelerator.device) for op in bdg_operator_split(5, 1.0, 0.5)]
    trainer.fit(loader, *operators)
    series = trainer.history.as_dict()
    assert len(series["train_loss"]) == 2
    assert ("train_data" in series) is supervised


def test_probe_writes_each_evaluation_to_the_session_log(tmp_path: Path):
    """With a session, every evaluation is also logged."""
    session = Session(name="probe-log", output_root=tmp_path, enable_mlflow=False)
    scorer = OperatorScorer(
        [OperatorCase(6, 0.5, "train")], mu_grid=np.linspace(2.5, 4.0, 5)
    )
    probe = OperatorEvaluationProbe(scorer, every=1, session=session)
    probe.on_epoch_end(1, _ExactOperator(), TrainingHistory())
    log = (session.path() / "run.log").read_text()
    assert "probe | epoch     1 | train: E MAE" in log
    # mu > 2t only: the topological energy MAE is undefined, so NaN.
    bands = summarise_by_band(scorer.score(_ExactOperator()))
    assert np.isnan(bands["train"]["e_mae_topological"])


def test_scorer_default_grid_spans_the_half_domain():
    """Without a grid the scorer uses 200 points over [0.05, 4t]."""
    scorer = OperatorScorer([OperatorCase(4, 0.5)], hopping=0.5)
    assert scorer.mu_grid.shape == (200,)
    assert scorer.mu_grid[-1] == 2.0


def test_refinement_loss_is_the_functional_during_warm_up():
    """Before the warm-up ends the refinement term is off."""
    torch.manual_seed(0)
    model = ChiralDeepONet(n_basis=4, branch_hidden=8, trunk_hidden=8)
    params = make_params(torch.linspace(0.1, 3.9, 16), 0.5, 9)
    functional, _ = ChiralOperatorFSMLoss()(model, params, None, None, None, 1)
    loss_fn = ChiralOperatorRefinementLoss(warmup_epochs=3)
    total, metrics = loss_fn(model, params, None, None, None, 3)
    assert total.item() == pytest.approx(functional.item())
    assert metrics["ref"] == 0.0 and metrics["ref_accepted"] == 0.0


def test_refinement_loss_vanishes_at_the_exact_pair():
    """At the exact pair the refined target is the pair itself."""
    params = make_params(torch.linspace(0.1, 3.9, 16, dtype=torch.float64), 0.5, 9)
    _, metrics = ChiralOperatorRefinementLoss()(
        _ExactOperator(), params, None, None, None, 1
    )
    assert metrics["ref"] < 1e-20
    assert metrics["ref_accepted"] == 1.0


def test_refinement_loss_gives_a_gradient():
    """Away from the pair the refinement term is positive and trains the model."""
    torch.manual_seed(0)
    model = ChiralDeepONet(n_basis=4, branch_hidden=8, trunk_hidden=8)
    params = make_params(torch.linspace(0.1, 3.9, 16), 0.5, 9)
    total, metrics = ChiralOperatorRefinementLoss(weight=1.0)(
        model, params, None, None, None, 1
    )
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert metrics["ref"] > 0.0
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_refinement_guard_rejects_a_jump_to_a_larger_pair():
    """A prediction refined onto sigma_2 raises the folded energy and is dropped."""
    params = make_params(torch.tensor([3.0, 3.5], dtype=torch.float64), 0.5, 8)
    functional, _ = ChiralOperatorFSMLoss()(
        _MixedOperator(), params, None, None, None, 1
    )
    total, metrics = ChiralOperatorRefinementLoss(steps=3)(
        _MixedOperator(), params, None, None, None, 1
    )
    assert metrics["ref_accepted"] == 0.0
    assert total.item() == pytest.approx(functional.item())


def test_scorer_reports_refinement_and_certificate_metrics():
    """A perturbed exact pair refines back, and Wedin's bound holds."""
    scorer = OperatorScorer(
        [OperatorCase(12, 0.5, "train")], mu_grid=np.linspace(0.05, 4.0, 41)
    )
    (score,) = scorer.score(_NoisyOperator(1e-2))
    summary = score.summary
    assert summary["rel_l2"] > 1e-3
    assert summary["rel_l2_refined"] < 1e-6
    assert summary["basin_rate"] == 1.0
    assert summary["wedin_valid"] == 1.0
    for region in ("topological", "transition", "trivial"):
        assert summary[f"rel_l2_{region}"] > 0.0


def test_phase_regions_partition_the_grid():
    """Topological, transition and trivial masks are disjoint and complete."""
    scorer = OperatorScorer(
        [OperatorCase(6, 0.5)],
        mu_grid=np.linspace(0.05, 4.0, 80),
        transition_halfwidth=0.3,
    )
    (score,) = scorer.score(_ExactOperator())
    masks = np.stack(list(score.phase_regions.values()))
    assert np.array_equal(masks.sum(axis=0), np.ones(80, dtype=int))
    window = np.abs(np.abs(score.mu_grid) - 2.0) <= 0.3
    assert np.array_equal(score.phase_regions["transition"], window)


def test_band_summary_takes_the_worst_basin_rate():
    """A band's basin rate is that of its worst chain."""
    grid = np.linspace(0.05, 4.0, 30)
    exact = OperatorScorer([OperatorCase(8, 0.5, "x")], mu_grid=grid).score(
        _ExactOperator()
    )
    torch.manual_seed(0)
    random_model = ChiralDeepONet(n_basis=4, branch_hidden=8, trunk_hidden=8)
    poor = OperatorScorer([OperatorCase(10, 0.5, "x")], mu_grid=grid).score(
        random_model
    )
    rates = [exact[0].summary["basin_rate"], poor[0].summary["basin_rate"]]
    assert rates[1] < 1.0
    assert summarise_by_band(exact + poor)["x"]["basin_rate"] == min(rates)
