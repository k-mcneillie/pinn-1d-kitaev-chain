"""Execute every project import in the notebooks, so API drift fails in CI.

Each code cell is parsed with ``ast`` (so multi-line imports are handled),
after dropping IPython magic and shell lines (``%`` and ``!``). Only
``from <package> import ...`` statements naming a project package run.
"""

from __future__ import annotations

import ast
import configparser
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(REPO.glob("notebooks/**/*.ipynb"))


def _project_packages() -> frozenset[str]:
    """Return the root packages that ``.importlinter`` lists."""
    config = configparser.ConfigParser()
    config.read(REPO / ".importlinter")
    return frozenset(config["importlinter"]["root_packages"].split())


ROOTS = _project_packages()


def _project_imports(notebook: Path) -> list[str]:
    """Return the notebook's project ``from ... import`` statements, in order."""
    statements = []
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        code = "\n".join(
            line
            for line in source.splitlines()
            if not line.lstrip().startswith(("%", "!"))
        )
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        statements += [
            ast.unparse(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] in ROOTS
        ]
    return statements


def test_notebooks_and_packages_are_found() -> None:
    assert NOTEBOOKS
    assert {"kitaev", "trainkit"} <= ROOTS


@pytest.mark.parametrize(
    "notebook", NOTEBOOKS, ids=[str(p.relative_to(REPO)) for p in NOTEBOOKS]
)
def test_notebook_project_imports_resolve(notebook: Path) -> None:
    failures = []
    for statement in _project_imports(notebook):
        try:
            exec(statement, {})
        except Exception as error:  # noqa: BLE001 - report any failure
            failures.append(f"{statement} -> {type(error).__name__}: {error}")
    assert not failures, "\n".join(failures)
