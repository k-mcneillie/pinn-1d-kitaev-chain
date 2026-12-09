"""Tests for the four-model comparison script's presets and shared harness."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import _harness
import four_model_comparison as fmc
import pytest
import torch

from siren_lowest.presets.defaults import SMOKE_TWO_PHASE
from trainkit import run_dtype, smoke_scope


def test_model_order_lists_the_study_presets_and_leaves_out_the_controls() -> None:
    assert list(fmc.MODEL_ORDER) == list(fmc.PRESETS)[: len(fmc.MODEL_ORDER)]
    assert all(fmc.PRESETS[name].name == name for name in fmc.PRESETS)
    assert fmc.MODEL_ORDER[-1] == "chiral_symmetrised"
    assert "chiral" in fmc.PRESETS
    assert "chiral" not in fmc.MODEL_ORDER
    assert "chiral_fsm_only" not in fmc.MODEL_ORDER


def test_models_default_to_the_study_unless_a_run_is_re_rendered() -> None:
    # None here: the script resolves it to MODEL_ORDER when training and to the
    # run's own checkpoints under --figures-only.
    assert fmc._parser().parse_args([]).models is None
    assert fmc._parser().parse_args(["--models", "chiral"]).models == ["chiral"]


@pytest.mark.parametrize("name", fmc.MODEL_ORDER)
def test_every_model_is_scored_at_the_final_epoch(name: str) -> None:
    # The fixed-budget protocol: no early stopping, no best-validation
    # rollback, for every preset alike (semi_supervised included).
    trainer = fmc.PRESETS[name].trainer
    assert trainer.restore_best is False
    assert trainer.patience is None


def test_each_model_trains_at_its_own_budget_and_smoke_at_the_shared_one() -> None:
    full, seeds = smoke_scope(_harness.PRESETS, [0, 1], smoke=False)
    smoke, smoke_seeds = smoke_scope(_harness.PRESETS, [0, 1], smoke=True)
    assert (seeds, smoke_seeds) == ([0, 1], [0])

    assert {n: p.two_phase.adam_epochs for n, p in full.items()} == {
        "semi_supervised": 4000,
        "nambu_baseline": 9000,
        "structural_nambu": 9000,
        "chiral": 12000,
        "chiral_symmetrised": 9000,
        "chiral_fsm_only": 12000,
    }
    assert all(
        p.two_phase == replace(full[n].two_phase, **SMOKE_TWO_PHASE)
        for n, p in smoke.items()
    )


@pytest.mark.parametrize("name", list(fmc.PRESETS))
def test_preset_builds_a_model_whose_adapter_returns_e_and_psi(name: str) -> None:
    preset = fmc.PRESETS[name]
    torch.manual_seed(0)
    adapter = preset.adapt(preset.build_model())

    energy, psi = adapter(torch.linspace(-4.0, 4.0, 5)[:, None])

    assert energy.reshape(-1).shape == (5,)
    assert psi.shape == (5, 2 * preset.problem.n_sites)
    assert torch.allclose(psi.norm(dim=1), torch.ones(5), atol=1e-5)


@pytest.mark.parametrize("name", list(fmc.PRESETS))
def test_preset_loss_gives_a_finite_scalar_on_its_model(name: str) -> None:
    preset = fmc.PRESETS[name].smoke()
    torch.manual_seed(0)
    model = preset.build_model()
    loss_fn = preset.build_loss(preset.two_phase)
    total, metrics = loss_fn(model, (torch.rand(8, 1) * 4.0,), 0)

    assert total.shape == ()
    assert torch.isfinite(total)
    assert set(preset.figures.component_keys) <= set(metrics)
    assert preset.residual_key in metrics


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_load_adapter_restores_the_weights_in_the_checkpoint_dtype(
    tmp_path: Path, dtype: torch.dtype
) -> None:
    preset = fmc.PRESETS["chiral"]
    torch.manual_seed(0)
    model = preset.build_model().to(dtype)
    checkpoint = tmp_path / "seed_0.pt"
    torch.save(model.state_dict(), checkpoint)

    adapter = _harness.load_adapter(preset, checkpoint)
    mu = torch.linspace(-4.0, 4.0, 5, dtype=dtype)[:, None]

    assert next(adapter.parameters()).dtype == dtype
    assert not any(m.training for m in adapter.children())
    assert torch.equal(adapter(mu)[1], preset.adapt(model)(mu)[1])


def test_the_float64_flag_selects_double_precision() -> None:
    assert fmc._parser().parse_args(["--float64"]).float64
    assert run_dtype(fmc._parser().parse_args([]).float64) == torch.float32
    assert run_dtype(True) == torch.float64


def test_a_float64_smoke_run_trains_and_saves_in_float64(tmp_path: Path) -> None:
    from sesh import Session

    from kitaev import Problem

    args = fmc._parser().parse_args(["--smoke", "--float64", "--seeds", "0"])
    preset = replace(fmc.PRESETS["structural_nambu"], problem=Problem(n_sites=4))
    session = Session(name="float64", output_root=tmp_path, enable_mlflow=False)
    run, adapter = _harness.train_and_save(
        preset.smoke(),
        0,
        session=session,
        path=(preset.name,),
        dtype=run_dtype(args.float64),
        adam_epochs=2,
        lbfgs_epochs=1,
    )

    assert all(p.dtype == torch.float64 for p in run.model.parameters())
    assert next(adapter.parameters()).dtype == torch.float64
    (checkpoint,) = session.path("checkpoints", preset.name).glob("seed_0.pt")
    state = torch.load(checkpoint, weights_only=True)
    assert all(t.dtype == torch.float64 for t in state.values())


def test_the_budget_sweep_branch_runs_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = ["--smoke", "--budget-sweep", "2", "--models", "structural_nambu"]
    monkeypatch.setattr(
        "sys.argv", ["four_model_comparison.py", *argv, "--output-root", str(tmp_path)]
    )

    rows = fmc.main()

    assert [(r["model"], r["adam_epochs"]) for r in rows] == [("structural_nambu", 2)]
    (session,) = tmp_path.iterdir()
    assert (session / "four_model_comparison_budget_sweep.csv").exists()


def test_the_harness_trains_bitwise_like_a_bare_train_call(tmp_path: Path) -> None:
    # What the harness did before phase 6: train(), nothing else touching the RNG.
    # The card logged first builds an accelerator, which must not move the weights.
    from dataclasses import replace

    from _cards import log_model_card
    from sesh import Session

    from kitaev import Problem
    from trainkit import train

    preset = replace(fmc.PRESETS["structural_nambu"], problem=Problem(n_sites=6))
    preset = preset.smoke()

    class _Cards:
        def log_model_card(self, **card: object) -> None: ...

    log_model_card(_Cards(), preset, [0], smoke=True)  # type: ignore[arg-type]
    session = Session(name="a", output_root=tmp_path, enable_mlflow=False)
    run, _ = _harness.train_and_save(
        preset, 0, session=session, path=(preset.name,), cpu=True
    )
    bare = train(preset, seed=0, session=session, cpu=True)

    for key, value in run.model.state_dict().items():
        assert torch.equal(value, bare.model.state_dict()[key]), key
