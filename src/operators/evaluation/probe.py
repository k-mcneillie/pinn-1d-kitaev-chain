"""The operator probe: per-band errors during training."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from trainkit import Callback, TrainingHistory

if TYPE_CHECKING:
    from sesh import Session
from .scorer import OperatorScorer
from .summaries import summarise_by_band


class OperatorEvaluationProbe(Callback):
    """Records per-band operator errors into the training history.

    The operator counterpart of :class:`siren_lowest.BdGEvaluationProbe`:
    every ``every`` epochs (and on the first) it scores the model with an
    :class:`OperatorScorer` and appends ``probe_<band>_<metric>`` for each
    band and metric of :func:`summarise_by_band`, plus ``probe_epoch``.

    Attributes:
        scorer: The scorer run at each evaluation.
        every: Epoch interval between evaluations.
    """

    def __init__(
        self,
        scorer: OperatorScorer,
        *,
        every: int = 100,
        session: Session | None = None,
    ) -> None:
        """Initialise the probe.

        Args:
            scorer: The scorer, with its cases and references prepared.
            every: Epoch interval between evaluations.
            session: Optional :class:`sesh.Session` to log each evaluation.
        """
        self.scorer = scorer
        self.every = every
        self.session = session
        self._calls = 0

    def on_epoch_end(
        self,
        epoch: int,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Evaluate on the first epoch and every ``every`` after.

        Args:
            epoch: The current epoch (unused; the probe counts its own calls).
            model: The operator under training, as the trainer passes it.
            history: The run's history, which receives the metrics.
        """
        del epoch
        self._calls += 1
        if self._calls != 1 and self._calls % self.every != 0:
            return
        bands = summarise_by_band(self.scorer.score(model))
        history.record("probe_epoch", float(self._calls))
        for band, metrics in bands.items():
            for key, value in metrics.items():
                history.record(f"probe_{band}_{key}", value)
        if self.session is not None:
            parts = [
                f"{band}: E MAE {m['e_mae']:.2e}, rel L2 {m['rel_l2']:.2e}, "
                f"infid max {m['infidelity_max']:.2e}, basin {m['basin_rate']:.0%}"
                for band, m in bands.items()
            ]
            self.session.info(f"probe | epoch {self._calls:>5d} | " + " | ".join(parts))


if __name__ == "__main__":
    import numpy as np

    from ..models import ChiralFNO1d
    from .model import OperatorCase

    torch.manual_seed(0)
    cases = [OperatorCase(8, 0.5, "train"), OperatorCase(12, 0.5, "held-out")]
    scorer = OperatorScorer(cases, mu_grid=np.linspace(0.05, 4.0, 20))
    history = TrainingHistory()
    probe = OperatorEvaluationProbe(scorer, every=10)
    probe.on_epoch_end(1, ChiralFNO1d(width=16, n_layers=2, n_modes=6), history)
    keys = [key for key in history.as_dict() if key.startswith("probe_held-out_")]
    print(f"{len(history.as_dict())} series recorded, for example {keys[:2]}")
    assert keys and all(len(history[key]) == 1 for key in history.as_dict())
