"""Check the package layout, module header, README and docstring conventions.

The ``__main__`` demos are run by ``tests/test_demos.py``.
"""

from __future__ import annotations

import ast
import importlib
import re
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
# Trees whose modules must stay under the line cap.
LINE_CAP_ROOTS = [SRC, REPO / "experiments"]
LINE_CAP = 300
PACKAGES = sorted(p for p in SRC.rglob("__init__.py") if "__pycache__" not in p.parts)
SECTION = re.compile(
    r"^\s*(Args|Arguments|Returns|Yields|Raises|Attributes|Examples?|Notes?"
    r"|Warns|Warnings?|See Also|Todo):\s*$"
)


def _python_files(root: Path) -> Iterator[Path]:
    yield from (p for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts)


def _prose_lines(doc: str) -> int:
    lines = doc.splitlines()
    for i, line in enumerate(lines):
        if SECTION.match(line):
            lines = lines[:i]
            break
    return len([x for x in lines if x.strip()])


def _is_main_guard(node: ast.stmt) -> bool:
    test = getattr(node, "test", None)
    return (
        isinstance(node, ast.If)
        and isinstance(test, ast.Compare)
        and getattr(test.left, "id", "") == "__name__"
        and isinstance(test.ops[0], ast.Eq)
        and getattr(test.comparators[0], "value", None) == "__main__"
    )


def _is_overload(decorator: ast.expr) -> bool:
    """Whether a decorator is ``overload`` or ``typing.overload``."""
    if isinstance(decorator, ast.Attribute):
        return decorator.attr == "overload"
    return isinstance(decorator, ast.Name) and decorator.id == "overload"


def _api_functions(
    tree: ast.Module,
) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Yield every function and method outside the ``__main__`` demo.

    ``@overload`` stubs are skipped: they declare types only, and the
    implementation that follows them carries the docstring (ruff D418).
    """
    stack: list[ast.AST] = [n for n in tree.body if not _is_main_guard(n)]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and not any(
            _is_overload(d) for d in node.decorator_list
        ):
            yield node
        stack.extend(ast.iter_child_nodes(node))


def test_every_package_has_a_readme() -> None:
    missing = [p.parent for p in PACKAGES if not (p.parent / "README.md").exists()]
    assert [str(p.relative_to(SRC)) for p in missing] == []


def test_modules_stay_under_the_line_cap() -> None:
    long = [
        (str(f.relative_to(REPO)), n)
        for root in LINE_CAP_ROOTS
        for f in _python_files(root)
        if (n := len(f.read_text().splitlines())) > LINE_CAP
    ]
    assert long == []


def test_no_module_starts_with_a_path_comment() -> None:
    path_comment = re.compile(r"^#\s*[\w./-]+\.py\s*$")
    tagged = [
        str(f.relative_to(REPO))
        for root in (SRC, REPO / "experiments", REPO / "tests")
        for f in _python_files(root)
        if path_comment.match(next(iter(f.read_text().splitlines()), ""))
    ]
    assert tagged == []


def test_docstring_prose_is_short() -> None:
    long = []
    for f in _python_files(SRC):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(
                node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
            ):
                limit = 3 if isinstance(node, ast.Module) else 6
                doc = ast.get_docstring(node)
                if doc and _prose_lines(doc) > limit:
                    name = getattr(node, "name", "<module>")
                    long.append(f"{f.relative_to(SRC)}:{name}")
    assert long == []


def test_readme_mentions_every_exported_name() -> None:
    missing = []
    for init in PACKAGES:
        package = ".".join(init.parent.relative_to(SRC).parts)
        names = importlib.import_module(package).__all__
        readme = init.parent / "README.md"
        text = readme.read_text() if readme.exists() else ""
        missing += [
            f"{package}.{name}"
            for name in names
            if not re.search(rf"\b{re.escape(name)}\b", text)
        ]
    assert missing == []


# ruff has no rule requiring an Args: section to exist (D417 only checks one
# that is present), so this covers it.
def test_public_functions_with_parameters_have_an_args_section() -> None:
    missing = []
    for f in _python_files(SRC):
        for node in _api_functions(ast.parse(f.read_text())):
            if node.name.startswith("_"):
                continue
            args = node.args
            params = [
                a.arg
                for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]
                + [a for a in (args.vararg, args.kwarg) if a is not None]
                if a.arg not in ("self", "cls")
            ]
            if params and "Args:" not in (ast.get_docstring(node) or ""):
                missing.append(f"{f.relative_to(SRC)}:{node.name}")
    assert missing == []
