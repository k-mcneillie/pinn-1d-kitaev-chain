"""Tests for the four-model comparison script's presets and shared harness."""

from __future__ import annotations

from pathlib import Path

import _harness
import four_model_comparison as fmc
import pytest
import torch


def test_the_notebook_imports_resolve() -> None:
    # notebooks/analysis/{four-model-interpretability,model-animations}.ipynb
    for name in ("MODEL_ORDER", "MU_GRID", "PROBLEM", "N", "T", "DELTA"):
        assert hasattr(fmc, name)


def test_model_order_lists_the_study_presets_and_leaves_out_the_controls() -> None:
    assert list(fmc.MODEL_ORDER) == list(fmc.PRESETS)[: len(fmc.MODEL_ORDER)]
    assert all(fmc.PRESETS[name].name == name for name in fmc.PRESETS)
    assert "chiral_symmetrised" in fmc.PRESETS
    assert "chiral_symmetrised" not in fmc.MODEL_ORDER
    assert fmc._parser().parse_args([]).models == list(fmc.MODEL_ORDER)


@pytest.mark.parametrize("name", fmc.MODEL_ORDER)
def test_every_model_is_scored_at_the_final_epoch(name: str) -> None:
    # The fixed-budget protocol: no early stopping, no best-validation
    # rollback, for every preset alike (semi_supervised included).
    trainer = fmc.PRESETS[name].trainer
    assert trainer.restore_best is False
    assert trainer.patience is None


def test_each_model_trains_at_its_own_budget_and_smoke_at_the_shared_one() -> None:
    full = _harness.study_presets(smoke=False)
    smoke = _harness.study_presets(smoke=True)

    assert {n: p.two_phase.adam_epochs for n, p in full.items()} == {
        "semi_supervised": 4000,
        "nambu_baseline": 9000,
        "structural_nambu": 9000,
        "chiral": 12000,
        "chiral_symmetrised": 9000,
    }
    assert all(
        p.two_phase == _harness.base_schedule(smoke=True) for p in smoke.values()
    )
    assert _harness.base_schedule(smoke=False).adam_epochs == 9000


@pytest.mark.parametrize("name", list(fmc.PRESETS))
def test_preset_builds_a_model_whose_adapter_returns_e_and_psi(name: str) -> None:
    preset = fmc.PRESETS[name]
    torch.manual_seed(0)
    adapter = preset.adapt(preset.build_model())

    energy, psi = adapter(torch.linspace(-4.0, 4.0, 5)[:, None])

    assert energy.reshape(-1).shape == (5,)
    assert psi.shape == (5, 2 * fmc.N)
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
    assert _harness.run_dtype(fmc._parser().parse_args([]).float64) == torch.float32
    assert _harness.run_dtype(True) == torch.float64


def test_a_float64_smoke_run_trains_and_saves_in_float64(tmp_path: Path) -> None:
    from dataclasses import replace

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
        dtype=_harness.run_dtype(args.float64),
        adam_epochs=2,
        lbfgs_epochs=1,
    )

    assert all(p.dtype == torch.float64 for p in run.model.parameters())
    assert next(adapter.parameters()).dtype == torch.float64
    (checkpoint,) = session.path("checkpoints", preset.name).glob("seed_0.pt")
    state = torch.load(checkpoint, weights_only=True)
    assert all(t.dtype == torch.float64 for t in state.values())


def test_write_csv_keeps_the_column_order_of_the_first_row(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "rows.csv"
    _harness.write_csv([{"b": 1, "a": 2}, {"b": 3, "a": 4}], out)

    assert out.read_text().splitlines() == ["b,a", "1,2", "3,4"]
