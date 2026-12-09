"""The loader settings a preset builds its training data from."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LoaderConfig:
    """Batch shape and pool sizes of a two-phase run's loaders.

    The defaults are the study's half-domain values.

    Attributes:
        batch_size: Rows per training batch.
        steps_per_epoch: Training batches per epoch, so one epoch is this
            many AdamW steps.
        val_size: Rows in the frozen validation pool, drawn once; ``0``
            builds none, though a preset may refuse ``0`` (the semi-supervised
            one always validates).
        lbfgs_size: Rows in the frozen pool the L-BFGS phase optimises on,
            drawn once and passed as a single batch; ``0`` builds none.
    """

    batch_size: int = 1024
    steps_per_epoch: int = 8
    val_size: int = 1024
    lbfgs_size: int = 2048
