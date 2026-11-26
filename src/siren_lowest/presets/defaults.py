"""The study's shared defaults: schedule, trainer settings, probe grid and smoke budget.

See README.md, Design notes: The study defaults and Smoke runs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from trainkit import TrainerConfig, TwoPhaseConfig

#: The ``mu`` grid the probe and the standard figures evaluate on.
MU_GRID = np.linspace(-4.0, 4.0, 240)

#: Probe interval of a full run, in epochs.
PROBE_EVERY = 50

#: The fields of a preset's schedule that :meth:`EigenpairPreset.smoke` replaces.
SMOKE_TWO_PHASE: dict[str, Any] = {
    "adam_epochs": 6,
    "lbfgs_epochs": 4,
    "lbfgs_max_iter": 5,
    "lbfgs_history_size": 10,
}
#: Training batches per epoch of a smoke run.
SMOKE_STEPS_PER_EPOCH = 3
#: Probe interval of a smoke run, in epochs.
SMOKE_PROBE_EVERY = 2


def study_trainer() -> TrainerConfig:
    """Return the study's trainer settings: fixed budget, final-epoch state kept.

    Returns:
        A :class:`~trainkit.TrainerConfig` with no early stopping, gradient
        clipping at norm 1 and ``restore_best=False``.
    """
    return TrainerConfig(
        print_freq=1000, patience=None, grad_clip_norm=1.0, restore_best=False
    )


def study_two_phase(adam_epochs: int = 9000) -> TwoPhaseConfig:
    """Return the study's two-phase schedule with the given AdamW budget.

    Args:
        adam_epochs: The model's own AdamW epoch budget.

    Returns:
        A :class:`~trainkit.TwoPhaseConfig`: AdamW at ``8e-4`` with weight
        decay ``1e-6``, then 300 L-BFGS epochs of 25 strong-Wolfe iterations
        with a history of 20.
    """
    return TwoPhaseConfig(
        adam_epochs=adam_epochs,
        adam_lr=8e-4,
        adam_weight_decay=1e-6,
        lbfgs_epochs=300,
        lbfgs_max_iter=25,
        lbfgs_history_size=20,
        lbfgs_line_search_fn="strong_wolfe",
    )
