"""Tests for the Adam-then-L-BFGS two-phase runner."""

from __future__ import annotations

import pytest
import torch

from kitaev import Problem
from siren_lowest import (
    ChiralFSMLoss,
    SirenPINNChiral,
)
from trainkit import (
    Callback,
    TrainerConfig,
    TrainingHistory,
    TwoPhaseConfig,
    run_two_phase,
)
from trainkit.sampling import MuSampler, SamplingRegion, frozen, stream
from trainkit.two_phase import _concat_histories

N_SITES = 6
PROBLEM = Problem(n_sites=N_SITES)
HALF_REGIONS = (SamplingRegion(low=0.05, high=4.0, weight=1.0),)


@pytest.fixture
def streaming_loader():
    return stream(MuSampler(HALF_REGIONS), batch_size=64, steps_per_epoch=2)


def _model():
    return SirenPINNChiral(n_sites=N_SITES, hidden_features=8, hidden_layers=1)


def test_concat_histories_appends_series_end_to_end() -> None:
    first = TrainingHistory()
    second = TrainingHistory()
    for value in (1.0, 2.0):
        first.record("train_loss", value)
    for value in (3.0, 4.0, 5.0):
        second.record("train_loss", value)

    merged = _concat_histories(first, second)
    assert merged["train_loss"] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_run_two_phase_records_both_phases(
    accelerator, make_session, streaming_loader
) -> None:
    model = _model()

    trained, history = run_two_phase(
        session=make_session(),
        accelerator=accelerator,
        model=model,
        loss_fn=ChiralFSMLoss(PROBLEM),
        train_loader=streaming_loader,
        two_phase=TwoPhaseConfig(
            adam_epochs=4,
            lbfgs_epochs=3,
            lbfgs_max_iter=4,
            lbfgs_history_size=8,
        ),
        base_config=TrainerConfig(print_freq=100, patience=None),
    )

    assert isinstance(trained, torch.nn.Module)
    assert len(history["train_loss"]) == 7  # 4 AdamW + 3 L-BFGS


def test_run_two_phase_can_skip_lbfgs(
    accelerator, make_session, streaming_loader
) -> None:

    _, history = run_two_phase(
        session=make_session(),
        accelerator=accelerator,
        model=_model(),
        loss_fn=ChiralFSMLoss(PROBLEM),
        train_loader=streaming_loader,
        two_phase=TwoPhaseConfig(adam_epochs=3, lbfgs_epochs=0),
    )

    assert len(history["train_loss"]) == 3


def test_run_two_phase_uses_dedicated_lbfgs_loader_and_keeps_callbacks(
    accelerator, make_session, streaming_loader
) -> None:
    """A frozen L-BFGS loader is honoured and the callbacks span both phases."""
    lbfgs_loader = frozen(MuSampler(HALF_REGIONS), total_samples=128, batch_size=128)

    spy = _SpyEpochCounter()

    _, history = run_two_phase(
        session=make_session(),
        accelerator=accelerator,
        model=_model(),
        loss_fn=ChiralFSMLoss(PROBLEM),
        train_loader=streaming_loader,
        two_phase=TwoPhaseConfig(
            adam_epochs=3, lbfgs_epochs=2, lbfgs_max_iter=4, lbfgs_history_size=8
        ),
        base_config=TrainerConfig(print_freq=100, patience=None),
        callbacks=[spy],
        lbfgs_train_loader=lbfgs_loader,
    )

    assert len(history["train_loss"]) == 5  # 3 AdamW + 2 L-BFGS
    # The L-BFGS phase continues the epoch numbering from adam_epochs + 1.
    assert spy.epochs == [1, 2, 3, 4, 5]


def test_run_two_phase_continues_epoch_numbering_into_lbfgs(
    accelerator, make_session, streaming_loader
) -> None:
    """The L-BFGS phase counts from adam_epochs + 1, so an annealed loss
    schedule keeps the weight it had reached at the hand-over."""
    spy = _SpyEpochCounter()

    run_two_phase(
        session=make_session(),
        accelerator=accelerator,
        model=_model(),
        loss_fn=ChiralFSMLoss(PROBLEM),
        train_loader=streaming_loader,
        two_phase=TwoPhaseConfig(
            adam_epochs=4, lbfgs_epochs=3, lbfgs_max_iter=4, lbfgs_history_size=8
        ),
        base_config=TrainerConfig(print_freq=100, patience=None),
        callbacks=[spy],
    )

    assert spy.epochs == [1, 2, 3, 4, 5, 6, 7]


def test_an_early_stopped_adamw_phase_leaves_a_gap_in_the_epoch_series(
    accelerator, make_session, streaming_loader
) -> None:
    """Patience cuts AdamW short; L-BFGS still counts from adam_epochs + 1."""
    torch.manual_seed(0)
    val_loader = frozen(MuSampler(HALF_REGIONS), total_samples=64, batch_size=64)

    _, history = run_two_phase(
        session=make_session(),
        accelerator=accelerator,
        model=_model(),
        loss_fn=ChiralFSMLoss(PROBLEM),
        train_loader=streaming_loader,
        two_phase=TwoPhaseConfig(
            adam_epochs=10,
            adam_lr=0.0,  # a constant validation loss: stop after `patience`
            lbfgs_epochs=2,
            lbfgs_max_iter=4,
            lbfgs_history_size=8,
        ),
        base_config=TrainerConfig(print_freq=100, patience=2),
        val_loader=val_loader,
    )

    assert history["epoch"] == [1.0, 2.0, 3.0, 11.0, 12.0]
    assert len(history["train_loss"]) == 5


class _SpyEpochCounter(Callback):
    def __init__(self) -> None:
        self.epochs: list[int] = []

    def on_epoch_start(self, epoch, model, history) -> None:
        del model, history
        self.epochs.append(epoch)

    def on_epoch_end(self, epoch, model, history) -> None:
        del epoch, model, history


def test_run_two_phase_actually_updates_parameters(
    accelerator, make_session, streaming_loader
) -> None:
    model = _model()
    before = [p.detach().clone() for p in model.parameters()]

    trained, _ = run_two_phase(
        session=make_session(),
        accelerator=accelerator,
        model=model,
        loss_fn=ChiralFSMLoss(PROBLEM),
        train_loader=streaming_loader,
        two_phase=TwoPhaseConfig(
            adam_epochs=3, lbfgs_epochs=2, lbfgs_max_iter=4, lbfgs_history_size=8
        ),
    )

    after = [p.detach().cpu() for p in trained.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))


if __name__ == "__main__":
    pytest.main()
