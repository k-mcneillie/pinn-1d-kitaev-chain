"""Tests for the session, checkpoint and CSV helpers of ``trainkit``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from trainkit import (
    LoaderConfig,
    Loaders,
    Preset,
    TwoPhaseConfig,
    load_checkpoint,
    open_session,
    save_checkpoint,
    write_csv,
)
from trainkit.preset import default_output_root


@dataclass(frozen=True, kw_only=True)
class _Linear(Preset):
    name: str = "linear"

    def build_model(self) -> torch.nn.Module:
        return torch.nn.Linear(2, 1)

    def build_loss(self, two_phase: TwoPhaseConfig):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def build_loaders(self, config: LoaderConfig) -> Loaders:
        raise NotImplementedError


def test_open_session_creates_its_directory_under_the_given_root(
    tmp_path: Path,
) -> None:
    session = open_session("x", output_root=tmp_path)
    assert session.path().parent == tmp_path
    assert default_output_root().parts[-2:] == ("results", "logs")


def test_save_then_load_round_trips_the_weights_in_their_dtype(tmp_path: Path) -> None:
    session = open_session("ckpt", output_root=tmp_path)
    model = torch.nn.Linear(2, 1).double()
    run = SimpleNamespace(session=session, seed=3, model=model)

    checkpoint = save_checkpoint(run, "model", "N4")  # type: ignore[arg-type]

    assert checkpoint == session.path("checkpoints", "model", "N4") / "seed_3.pt"
    restored = load_checkpoint(_Linear(), checkpoint)
    assert next(restored.parameters()).dtype == torch.float64
    assert not restored.training
    x = torch.ones(1, 2, dtype=torch.float64)
    assert torch.equal(restored(x), model(x))
    assert torch.get_default_dtype() == torch.float32


def test_write_csv_keeps_the_column_order_of_the_first_row(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "rows.csv"

    write_csv([{"b": 1, "a": 2}, {"b": 3, "a": 4}], out)

    assert out.read_text().splitlines() == ["b,a", "1,2", "3,4"]


def test_load_checkpoint_rejects_a_mismatched_model(tmp_path: Path) -> None:
    checkpoint = tmp_path / "seed_0.pt"
    torch.save(torch.nn.Linear(3, 1).state_dict(), checkpoint)
    with pytest.raises(RuntimeError):
        load_checkpoint(_Linear(), checkpoint)


def test_write_csv_refuses_no_rows_and_names_the_file(tmp_path: Path) -> None:
    out = tmp_path / "rows.csv"

    with pytest.raises(ValueError, match="rows.csv"):
        write_csv([], out)

    assert not out.exists()
