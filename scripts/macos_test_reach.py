"""The repository files a failing test file reaches at one commit: what a change must touch to be able to fail it.

Static and conservative (ZETA-643): the test file, every repo-local module it imports transitively (an `ast` walk over
src/zeta, tests, and scripts at the commit via `git show`, relative imports resolved, package `__init__.py` files
included; a tests/ file's imports inside functions count, a module's import inside a function is a lazy import the
test may never run and does not), every scripts/ file a reached file names in a string (tests
run scripts by path), the data files beside a reached module, every conftest.py on the test's path with what it
imports at load time (its fixtures' imports reach only the tests that use them), and the files that reach every test (CI_FILES: the macOS workflow, its actions, its runner scripts, the
project and lock files). A walk that cannot read a file or passes max_modules raises ReachError: the caller then
treats every change as reaching the test.
"""

from __future__ import annotations

import ast
import re
from pathlib import PurePosixPath
from typing import Protocol

MAX_MODULES = 1000
CI_FILES = ("pyproject.toml", "uv.lock", ".github/workflows/ci-macos-main.yml", ".github/workflows/pytest/",
            ".github/workflows/stored-format/", "scripts/ci_runner/")
ROOTS = ("src/zeta", "tests", "scripts")
_TOKEN = re.compile(r"[\w./-]+")


class GitRunner(Protocol):
    def __call__(self, *args: str) -> tuple[int, str]: ...


class ReachError(Exception):
    """The reach is unknown: the walk could not read the tree or a file, or passed max_modules."""


def file_reach(git: GitRunner, commit: str, test_files: list[str] | set[str],
               max_modules: int = MAX_MODULES) -> frozenset[str]:
    """Repository paths (and CI_FILES prefixes ending in "/") that test_files reach at commit."""
    code, out = git("ls-tree", "-r", "--name-only", commit, "--", *ROOTS, "conftest.py")
    if code:
        raise ReachError(f"cannot list the tree of {commit[:12]}")
    tree = set(out.splitlines())
    packages = {str(PurePosixPath(p).parent) for p in tree if p.endswith("/__init__.py")}
    scripts = [p for p in tree if p.startswith("scripts/")]
    stems = {PurePosixPath(p).stem: p for p in scripts if p.endswith(".py")}
    start = set()
    for test in test_files:
        if test not in tree:
            raise ReachError(f"{test} is not in {commit[:12]}")
        start.add(test)
        for parent in [*PurePosixPath(test).parents][:-1]:
            if f"{parent}/conftest.py" in tree:
                start.add(f"{parent}/conftest.py")
        if "conftest.py" in tree:
            start.add("conftest.py")
    reach, todo = set(), sorted(start)
    while todo:
        path = todo.pop()
        if path in reach:
            continue
        reach.add(path)
        if len(reach) > max_modules:
            raise ReachError(f"the walk passed {max_modules} files")
        if not path.endswith((".py", ".sh")):
            continue
        code, text = git("show", f"{commit}:{path}")
        if code:
            raise ReachError(f"cannot read {path} at {commit[:12]}")
        found = set(_named_scripts(text, scripts, stems if path.startswith("scripts/") else {})
                    if path.startswith(("tests/", "scripts/")) or "/" not in path else ())
        if path.endswith(".py"):
            try:
                found |= _imports(ast.parse(text, filename=path), path, tree,
                                  lazy=path.startswith("tests/") and not path.endswith("/conftest.py"))
            except (SyntaxError, ValueError) as error:
                raise ReachError(f"cannot parse {path}: {error}") from error
        todo.extend(sorted(found - reach))
    dirs = {str(PurePosixPath(p).parent) for p in reach if p.endswith(".py")}
    for path in tree - reach:  # data files beside a reached module (up to the nearest package)
        if not path.endswith(".py") and _package_dir(path, packages) in dirs:
            reach.add(path)
    return frozenset(reach | set(CI_FILES))


def reaches(reach: frozenset[str], files: list[str]) -> list[str]:
    """The files of a change inside reach (a CI_FILES entry ending in "/" is a directory prefix)."""
    prefixes = tuple(p for p in reach if p.endswith("/"))
    return [f for f in files if f in reach or (prefixes and f.startswith(prefixes))]


def _package_dir(path: str, packages: set[str]) -> str:
    parent = PurePosixPath(path).parent
    while str(parent) not in packages and str(parent) not in (".", "src/zeta", "tests", "scripts"):
        parent = parent.parent
    return str(parent)


def _named_scripts(text: str, scripts: list[str], stems: dict[str, str]) -> set[str]:
    """scripts/ files a file names: a *.py/*.sh token a scripts/ path ends with ("scripts" / "test-pr.sh",
    "scripts/merge_gate.py"), or a token equal to a scripts/*.py stem in stems (a script loading another by name:
    script_module("merge_gate_repair"))."""
    found = set()
    for token in set(_TOKEN.findall(text)):
        if token in stems:
            found.add(stems[token])
        elif token.endswith((".py", ".sh")):
            tail = token.lstrip("./")
            found.update(p for p in scripts if p == tail or p.endswith(f"/{tail}"))
    return found


def _module_path(name: str, tree: set[str]) -> list[str]:
    """The files importing module name runs: each package __init__.py on the way and the module itself."""
    parts = name.split(".")
    if not parts or parts[0] not in ("zeta", "tests") and f"scripts/{parts[0]}.py" not in tree:
        return []
    base = {"zeta": "src/zeta", "tests": "tests"}.get(parts[0], "scripts")
    rest = parts[1:] if base != "scripts" else parts
    found, here = [], base
    if f"{here}/__init__.py" in tree:
        found.append(f"{here}/__init__.py")
    for part in rest:
        here = f"{here}/{part}"
        if f"{here}.py" in tree:
            found.append(f"{here}.py")
            break
        if f"{here}/__init__.py" in tree:
            found.append(f"{here}/__init__.py")
        else:
            break
    return found


def _import_nodes(node: ast.AST, lazy: bool):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            yield child
        elif lazy or not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            yield from _import_nodes(child, lazy)


def _imports(module: ast.AST, path: str, tree: set[str], lazy: bool) -> set[str]:
    """The repo files path's imports run: at load time, and with lazy also those inside functions."""
    package = _dotted(str(PurePosixPath(path).parent))
    found: set[str] = set()
    for node in _import_nodes(module, lazy):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.update(_module_path(alias.name, tree))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                if node.level - 1 > len(parts):
                    continue
                base = ".".join(parts[:len(parts) - node.level + 1])
                name = f"{base}.{node.module}" if node.module else base
            else:
                name = node.module or ""
            found.update(_module_path(name, tree))
            for alias in node.names:  # `from pkg import submodule`
                found.update(_module_path(f"{name}.{alias.name}", tree))
    return found


def _dotted(directory: str) -> str:
    directory = directory.removeprefix("src/")
    return "" if directory in (".", "scripts") else directory.replace("/", ".")
