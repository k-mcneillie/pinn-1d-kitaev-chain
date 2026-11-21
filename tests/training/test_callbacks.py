"""Tests for the trainer's epoch-boundary callback hooks."""

from __future__ import annotations

import torch

from kitaev.analytical import bdg_operator_split
from kitaev.models import SirenPINNChiral
from kitaev.training.callbacks import TrainingCallback
from kitaev.training.config import TrainerConfig
from kitaev.training.loss import ChiralFSMLoss
from kitaev.training.trainer import UnifiedTrainer
from trainkit.sampling import CurriculumSampler, MuSampler, SamplingRegion, stream

N_SITES = 4
REGIONS = (
    SamplingRegion(low=0.05, high=4.0, weight=1.0),
    SamplingRegion(low=1.8, high=2.2, weight=1.0),
)


class _SpyCallback(TrainingCallback):
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def on_epoch_start(self, epoch, model, history) -> None:
        del model, history
        self.calls.append(("start", epoch))

    def on_epoch_end(self, epoch, model, history) -> None:
        del model, history
        self.calls.append(("end", epoch))


def _trainer(accelerator, make_session, callbacks, epochs: int = 3) -> UnifiedTrainer:
    model = SirenPINNChiral(n_sites=N_SITES, hidden_features=8, hidden_layers=1)
    return UnifiedTrainer(
        session=make_session(),
        accelerator=accelerator,
        model=model,
        loss_fn=ChiralFSMLoss(n_sites=N_SITES),
        optimiser=torch.optim.AdamW(model.parameters(), lr=1e-3),
        config=TrainerConfig(epochs=epochs, print_freq=100, patience=None),
        callbacks=callbacks,
    )


def test_trainer_invokes_callbacks_each_epoch_in_order(
    accelerator, make_session
) -> None:
    spy = _SpyCallback()
    trainer = _trainer(accelerator, make_session, [spy])
    loader = stream(MuSampler(REGIONS), batch_size=32, steps_per_epoch=2)
    trainer.fit(loader, *bdg_operator_split(N_SITES, 1.0, 0.5))

    assert spy.calls == [
        ("start", 1),
        ("end", 1),
        ("start", 2),
        ("end", 2),
        ("start", 3),
        ("end", 3),
    ]


def test_trainer_advances_a_curriculum_sampler(accelerator, make_session) -> None:
    curriculum = CurriculumSampler(
        [(1, (SamplingRegion(low=0.0, high=1.0, weight=1.0),)), (2, REGIONS)]
    )
    trainer = _trainer(accelerator, make_session, [curriculum], epochs=2)
    loader = stream(curriculum, batch_size=32, steps_per_epoch=2)
    trainer.fit(loader, *bdg_operator_split(N_SITES, 1.0, 0.5))

    assert curriculum._active is curriculum.stages[1][1]
