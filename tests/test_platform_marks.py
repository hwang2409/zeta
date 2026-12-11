"""The platform classifier that picks the labeled-PR macOS subset, and its repo lint."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support import platform_marks
from tests.support.owned import hang_guard
from tests.support.platform_marks import (
    CATEGORIES,
    PRODUCT_NEUTRAL,
    PlatformClassifier,
    category_of,
    gc_paused,
)

ROOT = Path(__file__).parents[1]
FIX = (
    "add @pytest.mark.platform to the tests that reach this, or teach "
    "tests/support/platform_marks.py the form"
)

# One sample per category: each `target` must classify as platform under that category.
SAMPLES = {
    "processes": "import subprocess\n\ndef target():\n    subprocess.run(['true'], check=True)\n",
    "pty": "import os\n\ndef target():\n    os.openpty()\n",
    "signals": "import os\n\ndef target(pid):\n    os.kill(pid, 0)\n",
    "file-locks": "import fcntl\n\ndef target(fd):\n    fcntl.flock(fd, fcntl.LOCK_EX)\n",
    "sockets": (
        "import asyncio\n\nasync def target():\n"
        "    await asyncio.open_connection('127.0.0.1', 1)\n"
    ),
    "filesystem": "def target(tmp_path):\n    (tmp_path / 'f').chmod(0o600)\n",
    "event-loop": (
        "from prompt_toolkit.input import create_pipe_input\n\n"
        "def target():\n    with create_pipe_input() as pipe:\n        pipe.send_text('x')\n"
    ),
    "os-check": "import sys\n\ndef target():\n    return sys.platform == 'darwin'\n",
}
# Reached indirectly: through a helper, a repo support module, a method, or a loop.
REACHED = {
    "same-module helper": (
        (
            "import signal\n\ndef _arm():\n    signal.signal(signal.SIGTERM, signal.SIG_DFL)\n\n"
            "def target():\n    _arm()\n"
        ),
        "signals",
    ),
    "support module": (
        "from tests.support.spawner import spawn\n\ndef target():\n    spawn()\n",
        "processes",
    ),
    "self method": (
        (
            "import os\n\nclass TestX:\n    def _pipe(self):\n        return os.pipe()\n\n"
            "    def target(self):\n        self._pipe()\n"
        ),
        "event-loop",
    ),
    "loop over constant names": (
        (
            "import os\n\ndef target(monkeypatch):\n    for name in ('stat', 'kill'):\n"
            "        monkeypatch.setattr(os, name, getattr(os, name))\n"
        ),
        "signals",
    ),
    "product entry module": (
        "import zeta.tools.bash as bash_tool\n\ndef target(m):\n    m.setattr(bash_tool, 'LIMIT', 1)\n",
        "processes",
    ),
    "product entry re-export": (
        "from zeta.mcp import StdioMCPClient\n\ndef target(config):\n    StdioMCPClient(config)\n",
        "processes",
    ),
    "setup_module": (
        (
            "import subprocess\n\ndef setup_module():\n    subprocess.run(['true'], check=True)\n\n"
            "def test_target():\n    pass\n"
        ),
        "processes",
    ),
    "inherited self method": (
        (
            "import os\n\nclass Base:\n    def _pipe(self):\n        return os.pipe()\n\n"
            "class TestX(Base):\n    def target(self):\n        self._pipe()\n"
        ),
        "event-loop",
    ),
    "setup inherited from a support module": (
        "from tests.support.spawner import Spawning\n\nclass TestX(Spawning):\n    def target(self):\n        pass\n",
        "processes",
    ),
    "loop method": (
        (
            "import asyncio\n\nasync def target(fd):\n"
            "    asyncio.get_running_loop().add_reader(fd, print)\n"
        ),
        "event-loop",
    ),
}
# Plain file and event-loop use is not platform.
NEUTRAL = {
    "tmp_path read and write": (
        "def target(tmp_path):\n    (tmp_path / 'f').write_text('x')\n"
        "    assert (tmp_path / 'f').read_text() == 'x'\n"
    ),
    "os.environ and os.path": "import os\n\ndef target():\n    return os.path.join(os.environ['HOME'], 'x')\n",
    "asyncio.sleep": "import asyncio\n\nasync def target():\n    await asyncio.sleep(0)\n",
    "platform name in a string": "def target():\n    return 'subprocess.run'\n",
    "unused module import": "import subprocess\n\ndef target():\n    return 1\n",
    "other product code": (
        "from zeta.core.store import ConversationStore\n\ndef target(tmp_path):\n"
        "    ConversationStore(tmp_path)\n"
    ),
}


def _reason(root: Path, source: str) -> str | None:
    (root / "tests" / "support").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "support" / "__init__.py").write_text("")
    (root / "tests" / "support" / "spawner.py").write_text(
        "import subprocess\n\ndef spawn():\n    return subprocess.Popen(['true'])\n\n"
        "class Spawning:\n    def setup_method(self):\n        spawn()\n"
    )
    path = root / "tests" / "test_sample.py"
    path.write_text(source)
    line = next(
        node.lineno for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ("target", "test_target")
    )
    return PlatformClassifier(root).reason_at(path, line)


def test_every_category_has_a_sample() -> None:
    assert sorted(SAMPLES) == sorted(CATEGORIES)


@pytest.mark.parametrize(("category", "source"), SAMPLES.items(), ids=list(SAMPLES))
def test_category_sample_is_platform(tmp_path: Path, category: str, source: str) -> None:
    reason = _reason(tmp_path, source)
    assert reason is not None and reason.split(" -> ")[-1].startswith(category), reason


@pytest.mark.parametrize(("source", "category"), REACHED.values(), ids=list(REACHED))
def test_indirect_use_is_platform(tmp_path: Path, source: str, category: str) -> None:
    reason = _reason(tmp_path, source)
    assert reason is not None and reason.split(" -> ")[-1].startswith(category), reason


@pytest.mark.parametrize("source", NEUTRAL.values(), ids=list(NEUTRAL))
def test_plain_use_is_not_platform(tmp_path: Path, source: str) -> None:
    assert _reason(tmp_path, source) is None


@pytest.mark.parametrize(
    ("source", "unreadable"),
    [
        ("import os\n\ndef f(name):\n    return getattr(os, name)\n", ["getattr(os, name)"]),
        ("import importlib\n\ndef f(name):\n    return importlib.import_module(name)\n",
         ["importlib.import_module(name)"]),
        ("import os\n\ndef f(m):\n    for name in ('stat', 'lstat'):\n        m.setattr(os, name, getattr(os, name))\n", []),
        ("import os\n\nclass Proxy:\n    def __getattr__(self, name):\n        return getattr(os, name)\n", []),
        ("import importlib\n\ndef f(name):\n    return importlib.import_module(f'zeta.{name}')\n", []),
    ],
    ids=["computed getattr", "computed import", "constant loop", "proxy", "product import"],
)
def test_unreadable_forms(tmp_path: Path, source: str, unreadable: list[str]) -> None:
    path = tmp_path / "tests" / "test_sample.py"
    path.parent.mkdir()
    path.write_text(source)
    assert [found.form for found in PlatformClassifier(tmp_path).unreadable(path)] == unreadable


def test_subset_selects_marked_classified_and_included_tests(pytester: pytest.Pytester) -> None:
    pytester.makeini(
        "[pytest]\nasyncio_default_fixture_loop_scope = function\nmarkers =\n    platform: platform test\n"
    )
    pytester.makeconftest(
        "import os, socket\nimport pytest\n\n"
        "@pytest.fixture(autouse=True)\ndef everywhere():\n    socket.socket\n\n"
        "@pytest.fixture\ndef killer():\n    return os.kill\n"
    )
    pytester.makepyfile(
        test_mixed=(
            "import subprocess\nimport pytest\n\n"
            "def test_plain(tmp_path):\n    (tmp_path / 'f').write_text('x')\n\n"
            "def test_spawns():\n    subprocess.run(['true'], check=True)\n\n"
            "def test_by_fixture(killer):\n    pass\n\n"
            "@pytest.mark.platform\ndef test_product_level():\n    pass\n"
        ),
        test_included="def test_plain():\n    pass\n",
    )

    def collected(*options: str) -> set[str]:
        result = pytester.runpytest_inprocess("--collect-only", "-q", *options, plugins=[platform_marks])
        assert result.ret == 0, result.outlines
        return {line.split("::")[1] for line in result.outlines if "::" in line}

    assert collected() == {"test_plain", "test_spawns", "test_by_fixture", "test_product_level"}
    assert collected("--platform-subset") == {"test_spawns", "test_by_fixture", "test_product_level"}
    assert collected("--platform-subset", "--platform-include", "test_included.py") == {
        "test_spawns", "test_by_fixture", "test_product_level", "test_plain"
    }


def _test_files() -> list[Path]:
    return sorted({*ROOT.joinpath("tests").glob("test_*.py"), *ROOT.joinpath("src").rglob("test_*.py")})


@pytest.fixture(scope="module")
def repo() -> PlatformClassifier:
    # One classifier for both repo lints: each parses every test file once.
    return PlatformClassifier(ROOT)


def test_every_file_that_uses_the_platform_has_a_selected_test(repo: PlatformClassifier) -> None:
    with gc_paused():
        candidates = {
            path.relative_to(ROOT).as_posix(): reason
            for path in _test_files()
            if (reason := repo.module_reason(path)) and not repo.selected_by_source(path)
        }
    # The rest may be selected only through a fixture: collect them to find out.
    selected: set[str] = set()
    if candidates:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
             "--platform-subset", *candidates],
            cwd=ROOT,
            env=os.environ | {"PYTEST_ADDOPTS": ""},
            capture_output=True,
            text=True,
            timeout=hang_guard(600),
            check=False,
        )
        assert result.returncode in (0, 5), result.stdout[-4000:] + result.stderr[-4000:]
        selected = {line.split("::")[0] for line in result.stdout.splitlines() if "::" in line}
    blind = [f"{path}: {reason}" for path, reason in candidates.items() if path not in selected]
    assert not blind, (
        "these test files use the platform but no test in them is selected for the macOS "
        f"PR subset; {FIX}:\n" + "\n".join(blind)
    )


def test_no_platform_lookup_is_hidden_from_the_classifier(repo: PlatformClassifier) -> None:
    paths = {*_test_files(), *ROOT.joinpath("tests").rglob("*.py"), ROOT / "conftest.py"}
    with gc_paused():
        hidden = [
            f"{found.path.relative_to(ROOT)}:{found.line}: {found.form}"
            for path in sorted(paths)
            for found in repo.unreadable(path)
        ]
    assert not hidden, f"the classifier cannot tell which function these call; {FIX}:\n" + "\n".join(hidden)


# Product code that uses one of these is platform behavior: a test that reaches it needs the
# macOS run unless tests/support/platform_marks.py knows the module.
_PRIMITIVE_MODULES = ("subprocess", "asyncio.subprocess", "pty", "socket", "fcntl", "signal")
_PRIMITIVE_NAMES = {
    "asyncio": ("subprocess", "create_subprocess_exec", "create_subprocess_shell"),
    "os": ("fork", "forkpty", "kill", "killpg"),
}


def _primitives(tree: ast.Module) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names if alias.name in _PRIMITIVE_MODULES}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if node.module in _PRIMITIVE_MODULES:
                found.add(node.module)
            found |= {
                f"{node.module}.{alias.name}" for alias in node.names
                if alias.name in _PRIMITIVE_NAMES.get(node.module, ())
            }
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.attr in _PRIMITIVE_NAMES.get(node.value.id, ())
        ):
            found.add(f"{node.value.id}.{node.attr}")
    return found


def _product_modules() -> dict[str, Path]:
    modules = {}
    for path in sorted(ROOT.joinpath("src", "zeta").rglob("*.py")):
        parts = path.relative_to(ROOT / "src").with_suffix("").parts
        if "tests" in parts or path.name.startswith("test_") or path.name == "conftest.py":
            continue
        modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return modules


def test_every_product_module_that_uses_the_platform_is_classified() -> None:
    modules = _product_modules()
    unknown = [
        f"{dotted} ({', '.join(sorted(used))})"
        for dotted, path in modules.items()
        if (used := _primitives(ast.parse(path.read_text(encoding="utf-8"))))
        and category_of(dotted) is None
        and dotted not in PRODUCT_NEUTRAL
    ]
    assert not unknown, (
        "these product modules use the platform, but tests/support/platform_marks.py does not "
        "know them, so tests that reach them only through product code are not in the macOS PR "
        "subset. add each to _MODULES with its category, or to PRODUCT_NEUTRAL with why its "
        "tests need no macOS run:\n" + "\n".join(unknown)
    )
    stale = [
        dotted for dotted in PRODUCT_NEUTRAL
        if dotted not in modules or category_of(dotted) is not None
        or not _primitives(ast.parse(modules[dotted].read_text(encoding="utf-8")))
    ]
    assert not stale, (
        "remove these from PRODUCT_NEUTRAL in tests/support/platform_marks.py: each is gone, "
        "uses no platform primitive any more, or is also in _MODULES:\n" + "\n".join(stale)
    )
