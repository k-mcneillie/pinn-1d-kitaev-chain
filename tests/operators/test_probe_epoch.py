"""The operator probe records the trainer's epoch, not its own call count."""

from __future__ import annotations

import numpy as np

from operators import (
    ChiralDeepONet,
    OperatorCase,
    OperatorEvaluationProbe,
    OperatorScorer,
    fold_from_positive,
)
from operators.presets import FNO
from trainkit import TrainingHistory


def test_the_recorded_epoch_is_the_trainers_not_a_call_count() -> None:
    scorer = OperatorScorer(
        [OperatorCase(6, 0.5, "train")],
        mu_grid=np.linspace(0.05, 4.0, 10),
        transition_halfwidth=FNO().transition_halfwidth,
    )
    probe = OperatorEvaluationProbe(scorer, every=4)
    history = TrainingHistory()

    probe.on_epoch_end(
        4,
        ChiralDeepONet(
            fold=fold_from_positive, n_basis=4, branch_hidden=8, trunk_hidden=8
        ),
        history,
    )

    assert history.as_dict()["probe_epoch"] == [4.0]
