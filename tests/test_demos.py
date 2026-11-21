"""Run the ``__main__`` demo of each core module; a demo asserts its own output."""

from __future__ import annotations

import runpy
import warnings

import pytest


@pytest.mark.parametrize("module", ["kitaev.problem", "kitaev.residuals"])
def test_demo_runs(module: str) -> None:
    with warnings.catch_warnings():
        # The package __init__ has already imported the module; harmless here.
        warnings.filterwarnings("ignore", "'.*' found in sys.modules", RuntimeWarning)
        runpy.run_module(module, run_name="__main__")
