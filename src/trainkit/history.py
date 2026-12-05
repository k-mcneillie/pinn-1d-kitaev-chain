"""What a run records: epoch averages, the history, the log line, early stopping."""

from __future__ import annotations

import copy
from collections.abc import Mapping

import torch


class EpochAccumulator:
    """Accumulates per-batch metric dictionaries and averages them at epoch end.

    Tensor metrics are summed where they live, on the device, and read back
    once, in :meth:`averages`, so a batch costs no host synchronisation.
    """

    def __init__(self) -> None:
        """Start with no batches."""
        self._sums: dict[str, torch.Tensor | float] = {}
        self._count = 0

    def update(self, metrics: Mapping[str, torch.Tensor | float]) -> None:
        """Add one batch's metrics into the running totals.

        Args:
            metrics: Mapping of metric name to a scalar for a single batch: a
                0-dim tensor (detached here) or a Python number.
        """
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.detach()
            self._sums[key] = self._sums.get(key, 0.0) + value
        self._count += 1

    def averages(self) -> dict[str, float]:
        """Return the mean of every accumulated metric over all updates.

        Returns:
            Mapping of metric name to its average value, as Python floats.
            Empty if :meth:`update` was never called.
        """
        if self._count == 0:
            return {}
        tensor_keys = [k for k, v in self._sums.items() if isinstance(v, torch.Tensor)]
        totals: dict[str, float] = {
            k: float(v)
            for k, v in self._sums.items()
            if not isinstance(v, torch.Tensor)
        }
        if tensor_keys:
            stacked = torch.stack([torch.as_tensor(self._sums[k]) for k in tensor_keys])
            totals.update(zip(tensor_keys, stacked.tolist(), strict=True))
        return {key: totals[key] / self._count for key in self._sums}


class TrainingHistory:
    """Store per-epoch averaged metrics across the full run, keyed by name.

    See README.md, Design notes: TrainingHistory.
    """

    def __init__(self) -> None:
        """Start with no series."""
        self._series: dict[str, list[float]] = {}

    def record(self, key: str, value: float) -> None:
        """Append a value to the named metric's series.

        Args:
            key: Metric name, typically prefixed ``train_`` or ``val_``.
            value: Value for the current epoch.
        """
        self._series.setdefault(key, []).append(value)

    def __getitem__(self, key: str) -> list[float]:
        """Return the named series; raise ``KeyError`` if absent."""
        return self._series[key]

    def __contains__(self, key: str) -> bool:
        """Return whether a series of this name exists."""
        return key in self._series

    def get(self, key: str, default: list[float] | None = None) -> list[float]:
        """Return the named series, or ``default`` (else ``[]``) if absent.

        Args:
            key: Metric name.
            default: Returned when there is no series ``key``.

        Returns:
            The series, the stored list itself.
        """
        return self._series.get(key, [] if default is None else default)

    def as_dict(self) -> dict[str, list[float]]:
        """Return a plain dict copy of the full history, for example for plotting."""
        return dict(self._series)


def format_epoch_line(
    epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float] | None,
) -> str:
    """Format one epoch's metrics as a single progress line.

    Keys ending in ``_wt`` (``pin_wt``, ``physics_wt``) are schedule weights,
    not loss components, so they go last, at three decimals.

    Args:
        epoch: The epoch number.
        train_metrics: The epoch's averaged training metrics.
        val_metrics: The epoch's averaged validation metrics, if any.

    Returns:
        The line, for example ``"Epoch 0005 | loss: 1.000000 || val_loss: ..."``.
    """

    def _is_weight_key(key: str) -> bool:
        return key.endswith("_wt")

    train_parts = [
        f"{k}: {v:.6f}" for k, v in train_metrics.items() if not _is_weight_key(k)
    ]
    message = f"Epoch {epoch:04d} | " + " | ".join(train_parts)

    if val_metrics is not None:
        val_parts = [
            f"val_{k}: {v:.6f}" for k, v in val_metrics.items() if not _is_weight_key(k)
        ]
        message += " || " + " | ".join(val_parts)

    weight_parts = [
        f"{k}: {v:.3f}" for k, v in train_metrics.items() if _is_weight_key(k)
    ]
    if weight_parts:
        message += " | " + " | ".join(weight_parts)
    return message


class EarlyStopping:
    """Track the best validation loss and snapshot the corresponding model state.

    See README.md, Design notes: EarlyStopping.

    Attributes:
        patience: Epochs without improvement before stopping is
            signalled. ``None`` disables stopping.
        track_state: When ``True`` the best epoch's model state dict is
            deep-copied into ``best_state`` so the trainer can roll back
            to it. When ``False`` only ``best_loss`` and ``best_epoch``
            are tracked (for logging and provenance) and ``best_state``
            stays ``None``, avoiding the per-improvement copy when the
            caller has opted out of best-checkpoint restoration.
        best_loss: Lowest validation loss observed so far.
        best_epoch: Epoch at which ``best_loss`` was recorded.
        best_state: Deep-copied, unwrapped model state dict at
            ``best_epoch``, or ``None`` when ``track_state`` is ``False``.
    """

    def __init__(self, patience: int | None, *, track_state: bool = True) -> None:
        """Start with no best epoch.

        Args:
            patience: Epochs without improvement before stopping is
                signalled; ``None`` disables stopping.
            track_state: Whether to snapshot the best epoch's state dict.
        """
        self.patience = patience
        self.track_state = track_state
        self.best_loss: float = float("inf")
        self.best_epoch: int | None = None
        self.best_state: dict[str, torch.Tensor] | None = None
        self._epochs_without_improvement = 0

    def step(
        self, val_loss: float, epoch: int, unwrapped_model: torch.nn.Module
    ) -> bool:
        """Register one epoch's validation loss and update the best checkpoint.

        Args:
            val_loss: Validation loss for the current epoch.
            epoch: The current epoch number.
            unwrapped_model: The model with any accelerate wrapping
                removed (via ``accelerator.unwrap_model``), so the
                snapshotted state dict has plain, portable keys.

        Returns:
            ``True`` if training should stop now (patience exhausted),
            ``False`` otherwise.
        """
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_epoch = epoch
            if self.track_state:
                self.best_state = copy.deepcopy(unwrapped_model.state_dict())
            self._epochs_without_improvement = 0
        else:
            self._epochs_without_improvement += 1

        return (
            self.patience is not None
            and self._epochs_without_improvement >= self.patience
        )


if __name__ == "__main__":
    history = TrainingHistory()
    stopping = EarlyStopping(patience=2, track_state=False)
    model = torch.nn.Linear(1, 1)
    for epoch, val_loss in enumerate([3.0, 2.0, 2.5, 2.25, 1.0], start=1):
        accumulator = EpochAccumulator()
        for batch_loss in (val_loss - 0.5, val_loss + 0.5):
            accumulator.update({"loss": torch.tensor(batch_loss)})
        history.record("val_loss", accumulator.averages()["loss"])
        if stopping.step(val_loss, epoch, model):
            break
    print(f"history {history['val_loss']}; best epoch {stopping.best_epoch}")
    assert history["val_loss"] == [3.0, 2.0, 2.5, 2.25]  # stopped at epoch 4
    assert stopping.best_epoch == 2 and stopping.best_state is None
