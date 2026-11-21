"""Tests for kitaev.training.loss.base.Loss."""

from __future__ import annotations

import pytest
import torch

from kitaev.training.loss.base import Loss


class _BatchSum(Loss):
    """Minimal real subclass: the sum of the batch's first tensor."""

    def __call__(
        self,
        model: torch.nn.Module,
        batch: tuple[torch.Tensor, ...],
        epoch: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        total = model(batch[0]).sum()
        return total, {"epoch": float(epoch), "n_tensors": float(len(batch))}


def test_subclass_is_called_with_model_batch_and_epoch() -> None:
    batch = (torch.ones(3, 1), torch.zeros(3, 1))
    loss, metrics = _BatchSum()(torch.nn.Identity(), batch, 7)
    assert loss.item() == 3.0
    assert metrics == {"epoch": 7.0, "n_tensors": 2.0}


def test_cannot_instantiate_base_loss_directly() -> None:
    with pytest.raises(TypeError):
        Loss()  # type: ignore[abstract]


def test_subclass_without_call_cannot_be_instantiated() -> None:
    class _Incomplete(Loss):
        pass

    with pytest.raises(TypeError):
        _Incomplete()  # type: ignore[abstract]
