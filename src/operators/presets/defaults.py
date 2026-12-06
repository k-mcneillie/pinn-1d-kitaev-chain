"""The operator study's shared defaults: chain family, probe cases and schedule.

See README.md, Design notes: The study defaults.
"""

from __future__ import annotations

import numpy as np

from trainkit import LoaderConfig, TrainerConfig, TwoPhaseConfig
from trainkit.sampling import SamplingRegion

from ..evaluation import OperatorCase

#: The ``mu`` mixture on ``[0.05 t, 4 t]``, denser across the transition.
MU_REGIONS = (
    SamplingRegion(low=0.05, high=4.0, weight=1.0),
    SamplingRegion(low=1.8, high=2.2, weight=1.0),
)
#: Lengths held out of training, one per residue class mod 4.
N_HELD_OUT = (13, 20, 22, 27)
#: The training lengths: 8 to 32 except the held-out four, both parities.
N_TRAIN = tuple(n for n in range(8, 33) if n not in N_HELD_OUT)
#: The ``(low, high)`` interval the training pairing is drawn from, in ``t``.
PAIRING_RANGE = (0.2, 0.8)

#: The probe's ``mu`` grid.
PROBE_MU_GRID = np.linspace(0.05, 4.0, 120)
#: The probe's chains at ``pairing = 0.5 t``, three per band.
PROBE_CASES = (
    *(OperatorCase(n, 0.5, "train") for n in (12, 24, 32)),
    *(OperatorCase(n, 0.5, "held-out") for n in N_HELD_OUT),
    *(OperatorCase(n, 0.5, "extrapolation") for n in (40, 47, 64)),
)
#: Probe interval, in epochs.
PROBE_EVERY = 50


def study_trainer() -> TrainerConfig:
    """Return the study's trainer settings: fixed budget, final-epoch state kept.

    Returns:
        A :class:`~trainkit.TrainerConfig` logging every 200 epochs, with no
        early stopping, gradient clipping at norm 1 and ``restore_best=False``.
    """
    return TrainerConfig(
        print_freq=200, patience=None, grad_clip_norm=1.0, restore_best=False
    )


def study_two_phase() -> TwoPhaseConfig:
    """Return the study's schedule: AdamW only, no L-BFGS phase.

    Returns:
        A :class:`~trainkit.TwoPhaseConfig` of 2000 AdamW epochs at ``1e-3``
        with weight decay ``1e-4`` and ``lbfgs_epochs=0``.
    """
    return TwoPhaseConfig(
        adam_epochs=2000, adam_lr=1e-3, adam_weight_decay=1e-4, lbfgs_epochs=0
    )


def study_loaders() -> LoaderConfig:
    """Return the study's loader sizes: 8 streamed batches of 1024, no frozen pools.

    Returns:
        A :class:`~trainkit.LoaderConfig` with ``val_size=0`` and
        ``lbfgs_size=0``, which build no validation or L-BFGS pool.
    """
    return LoaderConfig(batch_size=1024, steps_per_epoch=8, val_size=0, lbfgs_size=0)
