"""Tests for ``trainkit.describe_environment``."""

from __future__ import annotations

import platform

import numpy as np
import torch

from trainkit import describe_environment


def test_record_names_versions_device_and_dtype() -> None:
    record = describe_environment("cpu", torch.float32)
    assert record == {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": "cpu",
        "dtype": "float32",
    }


def test_device_object_is_stringified() -> None:
    record = describe_environment(torch.device("cpu"), torch.float64)
    assert record["device"] == "cpu" and record["dtype"] == "float64"
