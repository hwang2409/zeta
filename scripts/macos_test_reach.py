"""The repository files a failing test file reaches at one commit: what a change must touch to be able to fail it.

Static and conservative (ZETA-643), over src/zeta, tests, and scripts at the commit (every source read in one
`git grep`): the test file and every conftest.py on its path (the root one included); every repo-local module they
import, transitively, with relative imports resolved and package `__init__.py` files included (a directory with no
`__init__.py` is an implicit namespace package). A test-side file (under tests/, or a conftest.py) also counts its
imports inside functions (fixtures, autouse fixtures) and the zeta.* / tests.* modules it names in a string
(`pytest_plugins`, `import_module`); any other module counts only its load-time imports (an import inside a function
is a lazy import the test may never run). A reached module that scans its package (`pkgutil.iter_modules`,
`pkgutil.walk_packages`: the tool registry) reaches every module of that package. Also: every scripts/ file a
test-side file or a script names in a string (tests run scripts by path), the data files beside a reached module, and
the files that reach every test (CI_FILES: the macOS workflow, its actions, its runner scripts, the project and lock
files). Not followed: code a test runs in a subprocess from a string (`python -c "..."`, `-m zeta`) and a lazy import
inside a src module. A walk that cannot read a file or passes max_modules raises
ReachError: the caller then treats every change as reaching the test.
"""

from __future__ import annotations

import ast
import functools
import re
from pathlib import PurePosixPath
from typing import Protocol

MAX_MODULES = 3000
CI_FILES = ("pyproject.toml", "uv.lock", ".github/workflows/ci-macos-main.yml", ".github/workflows/pytest/",
            ".github/workflows/stored-format/", "scripts/ci_runner/")
ROOTS = ("src/zeta", "tests", "scripts")
_TOKEN = re.compile(r"[\w./-]+")
_MODULE = re.compile(r"(?:zeta|tests)(?:\.\w+)+")
_SCAN = re.compile(r"\b(iter_modules|walk_packages)\(")


class GitRunner(Protocol):
    def __call__(self, *args: str) -> tuple[int, str]: ...


class ReachError(Exception):
    """The reach is unknown: the walk could not read the tree or a file, or passed max_modules."""


def file_reach(git: GitRunner, commit: str, test_files: list[str] | set[str],
               max_modules: int = MAX_MODULES) -> frozenset[str]:
    """Repository paths (and CI_FILES prefixes ending in "/") that test_files reach at commit."""
    tree = _tree(git, commit)
    reach = _walk(_sources(git, commit, tree), commit, tree, _start(tree, test_files, commit), max_modules)
    packages = {str(PurePosixPath(p).parent) for p in tree if p.endswith("/__init__.py")}
    dirs = {str(PurePosixPath(p).parent) for p in reach if p.endswith(".py")}
    for path in tree - reach:  # data files beside a reached module (up to the nearest package)
        if not path.endswith(".py") and _package_dir(path, packages) in dirs:
            reach.add(path)
    return frozenset(reach | set(CI_FILES))


def _tree(git: GitRunner, commit: str) -> frozenset[str]:
    code, out = git("ls-tree", "-r", "--name-only", commit, "--", *ROOTS, "conftest.py")
    if code:
        raise ReachError(f"cannot list the tree of {commit[:12]}")
    return frozenset(out.splitlines())


@functools.lru_cache(maxsize=4)
def _dirs(tree: frozenset[str]) -> frozenset[str]:
    """Every directory that holds a file of tree."""
    return frozenset(str(parent) for path in tree for parent in PurePosixPath(path).parents)


def _sources(git: GitRunner, commit: str, tree: frozenset[str]) -> dict[str, str]:
    """The text of every *.py and *.sh file of tree at commit, read in one `git grep` (a file with no line is empty).
    A file git treats as binary has no text to walk: ReachError."""
    code, out = git("grep", "--null", "-e", "", commit, "--", "*.py", "*.sh")
    if code not in (0, 1):
        raise ReachError(f"cannot read the files of {commit[:12]}")
    lines: dict[str, list[str]] = {p: [] for p in tree if p.endswith((".py", ".sh"))}
    prefix = f"{commit}:"
    for line in out.split("\n") if code == 0 else ():
        name, nul, text = line.partition("\0")
        if not nul and line.startswith("Binary file ") and line.endswith(" matches"):
            if (path := line.removeprefix("Binary file ").removesuffix(" matches").removeprefix(prefix)) in lines:
                raise ReachError(f"cannot read {path} at {commit[:12]}: binary")
        elif (path := name.removeprefix(prefix)) in lines:
            lines[path].append(text)
    return {path: "\n".join(text) for path, text in lines.items()}


def _start(tree: frozenset[str], test_files: list[str] | set[str], commit: str) -> set[str]:
    """The test files and every conftest.py on their paths (the root one included)."""
    start = set()
    for test in test_files:
        if test not in tree:
            raise ReachError(f"{test} is not in {commit[:12]}")
        start.add(test)
        start.update(f"{parent}/conftest.py" for parent in [*PurePosixPath(test).parents][:-1]
                     if f"{parent}/conftest.py" in tree)
        if "conftest.py" in tree:
            start.add("conftest.py")
    return start


def _walk(sources: dict[str, str], commit: str, tree: frozenset[str], start: set[str], max_modules: int) -> set[str]:
    scripts = [p for p in tree if p.startswith("scripts/")]
    stems = {PurePosixPath(p).stem: p for p in scripts if p.endswith(".py")}
    reach, todo = set(), sorted(start)
    while todo:
        path = todo.pop()
        if path in reach:
            continue
        reach.add(path)
        if len(reach) > max_modules:
            raise ReachError(f"the walk passed {max_modules} files")
        if path.endswith((".py", ".sh")):
            todo.extend(sorted(_named(sources, commit, path, tree, scripts, stems) - reach))
    return reach


def _named(sources: dict[str, str], commit: str, path: str, tree: frozenset[str], scripts: list[str],
           stems: dict[str, str]) -> set[str]:
    """The repo files one reached file brings in. A test-side file (tests/, a conftest.py) counts its imports inside
    functions (a fixture's, an autouse fixture's) and the zeta.*/tests.* modules it names in a string (pytest_plugins,
    import_module); any other module counts only its load-time imports."""
    if (text := sources.get(path)) is None:
        raise ReachError(f"cannot read {path} at {commit[:12]}")
    test_side = path.startswith("tests/") or PurePosixPath(path).name == "conftest.py"
    found = set(_named_scripts(text, scripts, stems if path.startswith("scripts/") else {})
                if test_side or path.startswith("scripts/") else ())
    if not path.endswith(".py"):
        return found
    try:
        module = ast.parse(text, filename=path)
    except (SyntaxError, ValueError) as error:
        raise ReachError(f"cannot parse {path}: {error}") from error
    found |= _imports(module, path, tree, lazy=test_side)
    if scans := set(_SCAN.findall(text)):  # a package scan imports the modules of its package by name
        package = f"{PurePosixPath(path).parent}/"
        found.update(p for p in tree if p.startswith(package) and p.endswith(".py") and (
            "walk_packages" in scans or "/" not in p.removeprefix(package).removesuffix("/__init__.py")))
    if test_side:
        for node in ast.walk(module):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and _MODULE.fullmatch(node.value):
                found.update(_module_path(node.value, tree))
    return found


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


def _module_path(name: str, tree: frozenset[str]) -> list[str]:
    """The files importing module name runs: each package __init__.py on the way and the module itself. A directory
    with no __init__.py that holds files is an implicit namespace package: the walk goes on inside it."""
    parts = name.split(".")
    dirs = _dirs(tree)
    if not parts or parts[0] not in ("zeta", "tests") and f"scripts/{parts[0]}.py" not in tree \
            and f"scripts/{parts[0]}" not in dirs:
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
        elif here not in dirs:
            break
    return found


def _import_nodes(node: ast.AST, lazy: bool):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            yield child
        elif lazy or not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            yield from _import_nodes(child, lazy)


def _imports(module: ast.AST, path: str, tree: frozenset[str], lazy: bool) -> set[str]:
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
