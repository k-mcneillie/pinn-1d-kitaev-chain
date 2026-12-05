"""Execute every project import in the notebooks, so API drift fails in CI.

Each code cell is parsed with ``ast`` (so multi-line imports are handled),
after dropping IPython magic and shell lines (``%`` and ``!``). Every
``import`` or ``from ... import`` whose root is a project package runs on
its own, outside any enclosing ``try``; a cell that does not parse fails.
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


def _is_project_import(node: ast.AST) -> bool:
    """Return whether ``node`` imports from a project package."""
    if isinstance(node, ast.ImportFrom):
        return bool(node.module) and node.module.split(".")[0] in ROOTS
    if isinstance(node, ast.Import):
        return any(alias.name.split(".")[0] in ROOTS for alias in node.names)
    return False


def _project_imports(notebook: Path) -> list[str]:
    """Return the notebook's project import statements, in order.

    Raises:
        SyntaxError: If a code cell does not parse once magics are dropped.
    """
    statements = []
    for index, cell in enumerate(json.loads(notebook.read_text())["cells"]):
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
        except SyntaxError as error:
            raise SyntaxError(f"cell {index} does not parse: {error}") from error
        statements += [
            ast.unparse(node) for node in ast.walk(tree) if _is_project_import(node)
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
