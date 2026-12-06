"""Run the ``__main__`` demo of every source module; a demo asserts its own output."""

from __future__ import annotations

import ast
import runpy
import warnings
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


def _modules_with_a_demo() -> list[str]:
    modules = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name == "__init__.py" or "__pycache__" in path.parts:
            continue
        for node in ast.parse(path.read_text()).body:
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and getattr(node.test.left, "id", "") == "__name__"
            ):
                modules.append(".".join(path.relative_to(SRC).with_suffix("").parts))
    return modules


@pytest.mark.parametrize("module", _modules_with_a_demo())
def test_demo_runs(module: str) -> None:
    with warnings.catch_warnings():
        # The package __init__ has already imported the module; harmless here.
        warnings.filterwarnings("ignore", "'.*' found in sys.modules", RuntimeWarning)
        runpy.run_module(module, run_name="__main__")
