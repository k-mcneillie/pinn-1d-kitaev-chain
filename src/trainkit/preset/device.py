"""Where a run trains: the CPU rule and the accelerator it resolves to."""

from __future__ import annotations

import torch
from accelerate import Accelerator
from accelerate.state import AcceleratorState, PartialState

from .interface import Preset

__all__ = ["make_accelerator", "needs_cpu", "train_device"]


def needs_cpu(
    preset: Preset, *, cpu: bool = False, dtype: torch.dtype = torch.float32
) -> bool:
    """Return whether a run must train on the CPU.

    Args:
        preset: The model to train.
        cpu: The caller's request to use the CPU.
        dtype: The training dtype.

    Returns:
        ``True`` if ``cpu`` is set, the preset is ``cpu_only`` or ``dtype`` is
        float64.
    """
    return cpu or preset.cpu_only or dtype == torch.float64


def train_device(
    preset: Preset, *, cpu: bool = False, dtype: torch.dtype = torch.float32
) -> torch.device:
    """Return the device :func:`train` places a run on when given no accelerator.

    Args:
        preset: The model to train.
        cpu: The caller's request to use the CPU.
        dtype: The training dtype.

    Returns:
        The CPU if :func:`needs_cpu`, otherwise the best available device.
    """
    accelerator = make_accelerator(cpu=needs_cpu(preset, cpu=cpu, dtype=dtype))
    return torch.device(accelerator.device)


def make_accelerator(*, cpu: bool) -> Accelerator:
    """Build an accelerator, resetting accelerate's process-wide state if needed.

    Args:
        cpu: Whether the accelerator must be on the CPU.

    Returns:
        An accelerator on the CPU if ``cpu``, otherwise on the default device.
    """
    if PartialState._shared_state and (PartialState().device.type == "cpu") != cpu:
        AcceleratorState._reset_state(reset_partial_state=True)
    return Accelerator(cpu=cpu)
