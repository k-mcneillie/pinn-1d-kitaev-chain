"""Tests for trainkit.preset: the Preset contract, config routing and train()."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from trainkit import (
    Callback,
    LoaderConfig,
    Loaders,
    Loss,
    Preset,
    Run,
    TrainerConfig,
    TrainingHistory,
    TwoPhaseConfig,
    train,
)
from trainkit.preset import default_dtype, default_output_root, make_accelerator
from trainkit.preset.train import _resolve_configs


class _FitSquare(Loss):
    def __call__(self, model, batch, epoch):
        del epoch
        loss = (model(batch[0]) - batch[0] ** 2).pow(2).mean()
        return loss, {"mse": loss.detach()}


class _Recorder(Callback):
    def __init__(self, log: list[str], tag: str) -> None:
        self.log, self.tag = log, tag

    def on_epoch_end(self, epoch, model, history) -> None:  # noqa: ARG002
        self.log.append(f"{self.tag}{epoch}")


class _Quiet:
    def info(self, message: str) -> None:
        del message


@dataclass(frozen=True, kw_only=True)
class _Square(Preset):
    name: str = "square"
    two_phase: TwoPhaseConfig = field(
        default_factory=lambda: TwoPhaseConfig(adam_epochs=3, lbfgs_epochs=2)
    )
    log: list[str] | None = None
    seen: dict | None = None

    def build_model(self) -> torch.nn.Module:
        if self.seen is not None:
            self.seen["dtype"] = torch.get_default_dtype()
        return torch.nn.Sequential(
            torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
        )

    def build_loss(self, two_phase: TwoPhaseConfig) -> Loss:
        if self.seen is not None:
            self.seen["two_phase"] = two_phase
        return _FitSquare()

    def build_loaders(self, config: LoaderConfig) -> Loaders:
        if self.seen is not None:
            self.seen["loaders"] = config
        pool = TensorDataset(torch.rand(config.batch_size, 1))
        return Loaders(train=DataLoader(pool, batch_size=config.batch_size))

    def build_callbacks(self, session) -> list[Callback]:  # noqa: ARG002
        return [] if self.log is None else [_Recorder(self.log, "preset@")]


def _train(preset: Preset, **kwargs) -> Run:
    kwargs.setdefault("session", _Quiet())
    kwargs.setdefault("cpu", True)
    return train(preset, batch_size=16, **kwargs)


def test_config_field_names_are_disjoint() -> None:
    names = [
        {f.name for f in fields(cls)}
        for cls in (TrainerConfig, TwoPhaseConfig, LoaderConfig)
    ]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])


def test_each_override_reaches_the_config_that_owns_it() -> None:
    trainer, two_phase, loaders = _resolve_configs(
        _Square(), print_freq=7, adam_epochs=11, batch_size=5, lbfgs_max_iter=2
    )
    assert trainer.print_freq == 7
    assert (two_phase.adam_epochs, two_phase.lbfgs_max_iter) == (11, 2)
    assert two_phase.lbfgs_epochs == 2  # the preset's default, untouched
    assert loaders.batch_size == 5 and loaders.val_size == LoaderConfig().val_size


def test_a_full_config_replaces_the_default_and_keywords_apply_on_top() -> None:
    preset = _Square()
    full = TwoPhaseConfig(adam_epochs=50, adam_lr=1e-2)
    _, two_phase, _ = _resolve_configs(preset, two_phase=full, lbfgs_epochs=0)
    assert (two_phase.adam_epochs, two_phase.adam_lr, two_phase.lbfgs_epochs) == (
        50,
        1e-2,
        0,
    )
    assert full.lbfgs_epochs == 300 and preset.two_phase.adam_epochs == 3


@pytest.mark.parametrize("name", ["adam_epoch", "epochs", "seed_value"])
def test_an_unroutable_keyword_raises(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        _resolve_configs(_Square(), **{name: 1})


def test_train_returns_a_run_with_the_resolved_configs() -> None:
    seen: dict = {}
    run = _train(_Square(seen=seen), adam_epochs=4, print_freq=2)
    assert isinstance(run, Run) and isinstance(run.history, TrainingHistory)
    assert len(run.history["train_loss"]) == 6
    assert run.split_epoch == 4 and run.trainer.print_freq == 2
    assert run.loaders.batch_size == 16 and run.seed == 0
    assert seen["two_phase"] is run.two_phase and seen["loaders"] is run.loaders
    assert run.device.type == "cpu" and run.wall_seconds > 0


@dataclass(frozen=True, kw_only=True)
class _Validated(_Square):
    """``_Square`` with a validation pool, so ``patience`` can stop a phase."""

    def build_loaders(self, config: LoaderConfig) -> Loaders:
        train_loaders = super().build_loaders(config)
        pool = TensorDataset(torch.rand(config.batch_size, 1))
        val = DataLoader(pool, batch_size=config.batch_size)
        return Loaders(train=train_loaders.train, val=val)


def test_split_epoch_is_where_an_early_stopped_adamw_phase_ended() -> None:
    # adam_lr=0 leaves the weights, so the validation loss, fixed: patience=2
    # stops AdamW after epoch 3 of 10, and L-BFGS is numbered from epoch 11.
    run = _train(_Validated(), adam_epochs=10, adam_lr=0.0, lbfgs_epochs=2, patience=2)
    assert run.history["epoch"][:4] == [1.0, 2.0, 3.0, 11.0]
    assert run.split_epoch == 3
    assert len(run.history["train_loss"]) == 3 + len(run.history["epoch"][3:])


def test_split_epoch_is_the_planned_budget_without_early_stopping() -> None:
    run = _train(_Validated(), adam_epochs=4, lbfgs_epochs=2, patience=None)
    assert run.history["epoch"] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert run.split_epoch == 4


def test_the_same_seed_reproduces_the_run() -> None:
    a = _train(_Square(), seed=3)
    b = _train(_Square(), seed=3)
    c = _train(_Square(), seed=4)
    assert a.history["train_loss"] == b.history["train_loss"]
    assert a.history["train_loss"] != c.history["train_loss"]


def test_callbacks_run_after_the_presets_in_both_phases() -> None:
    log: list[str] = []
    _train(_Square(log=log), callbacks=[_Recorder(log, "extra@")])
    assert log[:2] == ["preset@1", "extra@1"]
    assert log[-2:] == ["preset@5", "extra@5"] and len(log) == 10


def test_dtype_applies_while_building_and_is_restored() -> None:
    seen: dict = {}
    before = torch.get_default_dtype()
    run = _train(_Square(seen=seen), dtype=torch.float64)
    assert seen["dtype"] == torch.float64
    assert next(run.model.parameters()).dtype == torch.float64
    assert torch.get_default_dtype() == before


def test_default_dtype_restores_on_error() -> None:
    before = torch.get_default_dtype()
    with pytest.raises(RuntimeError), default_dtype(torch.float64):
        raise RuntimeError
    assert torch.get_default_dtype() == before


def test_a_cpu_only_preset_rejects_a_gpu_accelerator() -> None:
    @dataclass(frozen=True, kw_only=True)
    class _CpuOnly(_Square):
        cpu_only: ClassVar[bool] = True

    gpu = SimpleNamespace(device=torch.device("cuda"))
    with pytest.raises(ValueError, match="CPU"):
        _train(_CpuOnly(), accelerator=gpu)
    assert _train(_CpuOnly(), cpu=False).device.type == "cpu"


def test_a_float64_run_rejects_a_gpu_accelerator() -> None:
    gpu = SimpleNamespace(device=torch.device("mps"))
    with pytest.raises(ValueError, match="float64"):
        _train(_Square(), accelerator=gpu, dtype=torch.float64)


def test_the_default_accelerator_follows_each_call() -> None:
    assert make_accelerator(cpu=True).device.type == "cpu"
    best = make_accelerator(cpu=False).device
    assert make_accelerator(cpu=True).device.type == "cpu"
    assert make_accelerator(cpu=False).device == best


def test_train_creates_a_session_under_output_root(tmp_path: Path) -> None:
    run = train(_Square(), output_root=tmp_path, cpu=True)
    (session_dir,) = tmp_path.iterdir()
    assert session_dir.name.endswith("_square")
    assert run.session.path() == session_dir.resolve()


def test_output_root_with_a_session_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="output_root"):
        train(_Square(), session=_Quiet(), output_root=tmp_path, cpu=True)
    assert not any(tmp_path.iterdir())


def test_default_output_root_is_under_the_nearest_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "notebooks" / "thread").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "notebooks" / "thread")
    assert default_output_root() == tmp_path.resolve() / "results" / "logs"


def test_default_output_root_falls_back_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "is_file", lambda _self: False)
    assert default_output_root() == tmp_path.resolve() / "results" / "logs"


def test_a_preset_without_its_builders_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        Preset(name="abstract")  # type: ignore[abstract]


def test_the_default_preset_has_no_callbacks() -> None:
    @dataclass(frozen=True, kw_only=True)
    class _Plain(_Square):
        def build_callbacks(self, session) -> list[Callback]:  # noqa: ARG002
            return Preset.build_callbacks(self, session)

    assert _Plain().build_callbacks(_Quiet()) == []
    assert replace(_Plain(), name="other").name == "other"


def test_the_device_rule_is_one_function() -> None:
    from trainkit.preset import needs_cpu, train_device

    @dataclass(frozen=True, kw_only=True)
    class _CpuOnly(_Square):
        cpu_only: ClassVar[bool] = True

    assert needs_cpu(_Square(), cpu=True)
    assert needs_cpu(_Square(), dtype=torch.float64)
    assert needs_cpu(_CpuOnly())
    assert not needs_cpu(_Square())
    assert train_device(_CpuOnly()).type == "cpu"
    assert train_device(_Square(), dtype=torch.float64).type == "cpu"
