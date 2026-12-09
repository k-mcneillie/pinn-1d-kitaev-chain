"""Scalar chemical-potential input shared by the full-SVD models and residual."""

from __future__ import annotations

import torch


def validate_mu_batch(x: torch.Tensor) -> None:
    """Require one column of chemical potentials.

    Args:
        x: The input batch.

    Raises:
        ValueError: If the batch is not a two-dimensional column.
    """
    if x.ndim != 2 or x.shape[1] != 1:
        raise ValueError(f"mu must have shape (batch_size, 1); got {tuple(x.shape)}.")
