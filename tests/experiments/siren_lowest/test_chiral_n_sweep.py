"""Tests for the N-scaling sweep script's settings and notebook imports."""

from __future__ import annotations

from pathlib import Path

import chiral_n_sweep
import pytest
from sesh import Session


def test_each_model_trains_at_its_presets_budget_unless_told_otherwise() -> None:
    args = chiral_n_sweep._parser().parse_args([])
    assert args.epochs is None
    assert chiral_n_sweep._parser().parse_args(["--epochs", "5"]).epochs == 5


def test_a_ladder_run_is_scored_at_the_final_epoch_with_the_presets_trainer(
    tmp_path: Path,
) -> None:
    # The study's fixed-budget protocol: restore_best=False, no early stopping.
    session = Session(name="ladder", output_root=tmp_path, enable_mlflow=False)
    preset = chiral_n_sweep.PRESETS["structural_nambu"].smoke()

    row = chiral_n_sweep.train_one(preset, 4, 0, session, delta=0.4)

    assert row["adam_epochs"] == preset.two_phase.adam_epochs
    assert (row["n_sites"], row["delta"]) == (4, 0.4)
    assert preset.trainer.restore_best is False and preset.trainer.patience is None
    assert (
        session.path("checkpoints", "structural_nambu", "N4") / "seed_0.pt"
    ).exists()


def test_both_ladder_models_train_on_the_folded_half_domain() -> None:
    for kind in chiral_n_sweep.MODELS:
        preset = chiral_n_sweep.PRESETS[kind]
        assert min(region.low for region in preset.regions) >= 0.0


def test_the_ladder_compares_the_symmetrised_chiral_model_with_structural_nambu() -> (
    None
):
    assert chiral_n_sweep.MODELS == ("chiral_symmetrised", "structural_nambu")


@pytest.mark.parametrize(
    ("flags", "sizes"),
    [
        (["--n-values", "4", "5"], {4, 5}),
        (["--budget-sweep", "1", "--budget-sweep-n", "5"], {5}),
    ],
)
def test_the_ladder_trains_both_models_at_odd_sizes(
    flags: list[str], sizes: set[int], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["chiral_n_sweep.py", *flags, "--smoke", "--output-root", str(tmp_path)],
    )

    rows = chiral_n_sweep.main()

    assert {(row["n_sites"], row["model"]) for row in rows} == {
        (n, model) for n in sizes for model in chiral_n_sweep.MODELS
    }


def test_epochs_together_with_a_budget_sweep_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["chiral_n_sweep.py", "--epochs", "5", "--budget-sweep"]
    )
    with pytest.raises(SystemExit):
        chiral_n_sweep.main()
    assert "--epochs does not apply" in capsys.readouterr().err
