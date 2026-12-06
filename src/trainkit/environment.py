"""Describe the software and hardware a run used, for its CSV rows and cards.

See README.md, Design notes: describe_environment.
"""

from __future__ import annotations

import platform

import numpy as np
import torch


def describe_environment(
    device: torch.device | str, dtype: torch.dtype
) -> dict[str, str]:
    """Return the library versions, platform, device and dtype of a run.

    Args:
        device: The device the run trained on.
        dtype: The floating-point dtype the run trained in.

    Returns:
        The keys ``torch``, ``numpy``, ``python``, ``platform``, ``device``
        and ``dtype``, each a string; ``dtype`` drops the ``torch.`` prefix,
        for example ``"float32"``.
    """
    return {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "dtype": str(dtype).removeprefix("torch."),
    }


if __name__ == "__main__":
    record = describe_environment(torch.device("cpu"), torch.float64)
    for key, value in record.items():
        print(f"{key:>8}: {value}")
    assert list(record) == ["torch", "numpy", "python", "platform", "device", "dtype"]
    assert record["device"] == "cpu" and record["dtype"] == "float64"
    assert record["torch"] == torch.__version__
