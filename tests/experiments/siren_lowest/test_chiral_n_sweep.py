"""Tests for the N-scaling sweep script's settings and notebook imports."""

from __future__ import annotations

import chiral_n_sweep


def test_the_notebook_imports_resolve() -> None:
    # notebooks/analysis/n-sweep-analysis.ipynb
    for name in ("DELTA", "MU_GRID", "TRANSITION", "T", "load_adapter"):
        assert hasattr(chiral_n_sweep, name)


def test_runs_are_scored_at_the_final_epoch_not_the_best_validation_one() -> None:
    # The study's fixed-budget protocol. TrainerConfig defaults to
    # restore_best=True, which this script once inherited silently.
    assert chiral_n_sweep.TRAINER_CONFIG.restore_best is False
    assert chiral_n_sweep.TRAINER_CONFIG.patience is None


def test_both_ladder_models_train_on_the_folded_half_domain() -> None:
    for kind in chiral_n_sweep.MODELS:
        preset = chiral_n_sweep.PRESETS[kind]
        assert min(region.low for region in preset.regions) >= 0.0
