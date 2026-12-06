from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

COLLECTION_HOME = Path.home()


def test_console_defaults_are_suite_stable() -> None:
    console = Console(file=StringIO())

    assert console.is_terminal
    assert console.color_system == "truecolor"
    assert not console.no_color


def test_test_home_is_isolated() -> None:
    assert not Path(os.environ["ZETA_HOME"]).is_relative_to(COLLECTION_HOME)


def test_teardown_guard_defaults_to_collection_home(live_home_write_guard) -> None:
    assert live_home_write_guard.live_home == COLLECTION_HOME.resolve()
    assert Path.home() == COLLECTION_HOME


@pytest.mark.parametrize(
    ("name", "directory", "inside"),
    [("HOME", "home", True), ("ZETA_HOME", "zeta", False), ("TMUX_TMPDIR", "tmux", True)],
)
def test_root_pytest_refuses_bootstrap_home_inside_passwd_home(
    tmp_path: Path, name: str, directory: str, inside: bool
) -> None:
    login = tmp_path / "login"
    login.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    alias = scratch / directory
    target = login / "child" if inside else login
    if inside:
        target.mkdir()
    alias.symlink_to(target, target_is_directory=True)
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "conftest.py").write_text(
        (repo / "conftest.py").read_text(encoding="utf-8")
        + "\nfrom contextlib import nullcontext\n"
        "from types import SimpleNamespace\n"
        "import pwd\n"
        "pytest.register_assert_rewrite('tests.support.home_guard')\n"
        "from tests.support import home_guard\n"
        f"pwd.getpwuid = lambda uid: SimpleNamespace(pw_dir={str(login)!r})\n"
        f"home_guard.TemporaryDirectory = lambda **kw: nullcontext({str(scratch)!r})\n",
        encoding="utf-8",
    )
    probe = tmp_path / "test_probe.py"
    marker = tmp_path / "collected"
    probe.write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        "def test_probe():\n"
        "    pass\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--confcutdir", str(tmp_path), str(probe)],
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": str(repo), "PYTEST_ADDOPTS": ""},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, output
    assert f"{name} resolves inside the login home" in output, output
    assert not marker.exists()
    assert list(login.iterdir()) == ([target] if inside else [])
    assert not list(target.iterdir())
    assert list(scratch.iterdir()) == [alias]


@pytest.mark.parametrize(
    "mode", ["clean", "collection", "nested-watch", "ci-shard", "xdist"]
)
def test_source_only_session_guards_the_collection_home(tmp_path: Path, mode: str) -> None:
    # The guarded HOME stands in for the operator home; all paths here are temporary.
    source = tmp_path / "src"
    source.mkdir()
    repo = Path(__file__).resolve().parents[1]
    conftest = tmp_path / "conftest.py"
    shutil.copyfile(repo / "conftest.py", conftest)
    options = []
    if mode == "ci-shard":
        # #1931 is separate; exercise selection at the same pytest hook seam.
        options = ["-p", "no:tests.support.pytest_shard", "--ci-shard", "1"]
        with conftest.open("a", encoding="utf-8") as stream:
            stream.write(
                "\ndef pytest_addoption(parser):\n"
                "    parser.addoption('--ci-shard', type=int, choices=range(1, 5))\n"
                "def pytest_collection_modifyitems(config, items):\n"
                "    shard = config.getoption('--ci-shard')\n"
                "    selected = [item for item in items if item.name == 'test_probe']\n"
                "    rejected = [item for item in items if item not in selected]\n"
                "    assert shard == 1 and len(selected) == len(rejected) == 1\n"
                "    config.hook.pytest_deselected(items=rejected)\n"
                "    items[:] = selected\n"
            )
    elif mode == "xdist":
        options = ["-n", "2", "--dist", "worksteal"]
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    (source / "test_probe.py").write_text(
        "from pathlib import Path\n"
        "import os\n"
        "from zeta.core.session import env_home\n"
        "HOME = Path.home()\n"
        "ZETA_HOME = env_home()\n"
        "PROTECTED = HOME / '.zeta/storage-format.json'\n"
        "def plant():\n"
        "    PROTECTED.parent.mkdir(exist_ok=True)\n"
        "    PROTECTED.write_text('temporary planted write')\n"
        + ("plant()\n" if mode == "collection" else "")
        + "def test_probe(request, tmp_path):\n"
        f"    assert HOME != Path({str(ambient)!r})\n"
        f"    assert ZETA_HOME != Path({str(ambient / '.zeta')!r})\n"
        "    assert ZETA_HOME == Path(os.environ['ZETA_HOME'])\n"
        "    assert ZETA_HOME != HOME / '.zeta'\n"
        + ("    plant()\n" if mode in {"nested-watch", "ci-shard", "xdist"} else "")
        + ("    request.getfixturevalue('watch_home')(tmp_path)\n" if mode == "nested-watch" else "")
        + ("def test_other_shard():\n    raise AssertionError('not deselected')\n" if mode == "ci-shard" else ""),
        encoding="utf-8",
    )
    environment = os.environ | {
        "HOME": str(ambient),
        "ZETA_HOME": str(ambient / ".zeta"),
        "PYTHONPATH": str(repo),
        "PYTEST_ADDOPTS": "",
    }
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--confcutdir", str(tmp_path), *options, str(source)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == (0 if mode == "clean" else 1), output
    assert "1 passed" in output, output
    if mode != "clean":
        assert "tests wrote to live zeta home" in output, output
        assert ".zeta/storage-format.json" in output, output
    assert not list(ambient.iterdir())


@pytest.mark.parametrize("missing", ["ZETA_HOME", "ZETA_TEST_LIVE_HOME"])
def test_home_resolution_without_pytest_override_fails_closed(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    from zeta.core.session import env_home

    monkeypatch.delenv(missing)
    with pytest.raises(RuntimeError, match="pytest must set an isolated ZETA_HOME"):
        env_home()


def test_fd_guard_attributes_outer_hook_teardown_to_the_test(tmp_path: Path) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    for name in ("conftest.py", "sitecustomize.py"):
        shutil.copyfile(Path(__file__).with_name(name), probe / name)
    with (probe / "conftest.py").open("a", encoding="utf-8") as conftest:
        conftest.write("\npytest_plugins = ['retain_fds']\n")
    (probe / "retain_fds.py").write_text(
        "import os\n"
        "import pytest\n"
        "RETAINED = []\n"
        "@pytest.hookimpl(hookwrapper=True)\n"
        "def pytest_runtest_protocol():\n"
        "    yield\n"
        "    RETAINED.extend(os.open('/dev/null', os.O_RDONLY) for _ in range(12))\n",
        encoding="utf-8",
    )
    (probe / "test_probe.py").write_text(
        "def test_owner():\n    pass\n", encoding="utf-8"
    )

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--confcutdir", str(probe)],
        cwd=probe,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 0, output
    assert "fd-retained nodeid=test_probe.py::test_owner grouped=[" in output
    assert "(+12)]" in output


@pytest.mark.parametrize("close_fds", [False, True])
def test_fd_guard_rejects_cumulative_small_leaks(
    tmp_path: Path, close_fds: bool
) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    for name in ("conftest.py", "sitecustomize.py"):
        shutil.copyfile(Path(__file__).with_name(name), probe / name)
    with (probe / "conftest.py").open("a", encoding="utf-8") as conftest:
        conftest.write("\npytest_plugins = ['retain_fds']\n")
    (probe / "retain_fds.py").write_text(
        "import os\n"
        "import pytest\n"
        "RETAINED = []\n"
        "@pytest.fixture(autouse=True)\n"
        "def retain_fds():\n"
        "    yield\n"
        "    opened = [os.open('/dev/null', os.O_RDONLY) for _ in range(12)]\n"
        + (
            "    for descriptor in opened: os.close(descriptor)\n"
            if close_fds
            else "    RETAINED.extend(opened)\n"
        ),
        encoding="utf-8",
    )
    (probe / "test_probe.py").write_text(
        "def test_first(): pass\n"
        "def test_second(): pass\n"
        "def test_third(): pass\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--confcutdir", str(probe)],
        cwd=probe,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == (0 if close_fds else 1), output
    if close_fds:
        assert "breach=[none]" in output
    else:
        assert "worker retained 36 descriptors (budget 32)" in output
        assert "test_probe.py::test_first (+12" in output
        assert "test_probe.py::test_second (+12" in output
        assert "test_probe.py::test_third (+12" in output


@pytest.mark.parametrize("reachable", [False, True])
def test_fd_guard_counts_only_reachable_owners(tmp_path: Path, reachable: bool) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    for name in ("conftest.py", "sitecustomize.py"):
        shutil.copyfile(Path(__file__).with_name(name), probe / name)
    with (probe / "conftest.py").open("a", encoding="utf-8") as conftest:
        conftest.write("\npytest_plugins = ['retain_fds']\n")
    (probe / "retain_fds.py").write_text(
        "import gc\n"
        "import os\n"
        "import pytest\n"
        "gc.disable()\n"
        "LIVE = []\n"
        "class Owner:\n"
        "    def __init__(self):\n"
        "        self.cycle = self\n"
        "        self.fds = [os.open('/dev/null', os.O_RDONLY) for _ in range(12)]\n"
        "    def __del__(self):\n"
        "        for descriptor in self.fds: os.close(descriptor)\n"
        "@pytest.fixture(autouse=True)\n"
        "def retain_fds():\n"
        "    yield\n"
        "    owner = Owner()\n" + ("    LIVE.append(owner)\n" if reachable else ""),
        encoding="utf-8",
    )
    (probe / "test_probe.py").write_text(
        "def test_first(): pass\ndef test_second(): pass\ndef test_third(): pass\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--confcutdir", str(probe)],
        cwd=probe,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == (1 if reachable else 0), output
    if reachable:
        assert "worker retained 36 descriptors (budget 32)" in output
    else:
        assert "breach=[none]" in output
        assert "fd-retained nodeid=test_probe.py" not in output


def test_fd_guard_skips_collection_when_fd_count_is_stable(tmp_path: Path) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    calls = tmp_path / "gc-calls"
    for name in ("conftest.py", "sitecustomize.py"):
        shutil.copyfile(Path(__file__).with_name(name), probe / name)
    with (probe / "conftest.py").open("a", encoding="utf-8") as conftest:
        conftest.write("\npytest_plugins = ['count_gc']\n")
    (probe / "count_gc.py").write_text(
        "import gc\n"
        "from pathlib import Path\n"
        "CALLS = 0\n"
        "COLLECT = gc.collect\n"
        "def count_gc():\n"
        "    global CALLS\n"
        "    CALLS += 1\n"
        "    return COLLECT()\n"
        "gc.collect = count_gc\n"
        f"def pytest_unconfigure(): Path({str(calls)!r}).write_text(str(CALLS))\n",
        encoding="utf-8",
    )
    (probe / "test_probe.py").write_text("def test_stable(): pass\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--confcutdir", str(probe)],
        cwd=probe,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    # test-contract: complexity prove the per-test fast path avoids a heap scan
    assert calls.read_text() == "1"


@pytest.mark.parametrize("close_fds", [False, True])
def test_fd_guard_propagates_worker_breach_to_xdist_controller(
    tmp_path: Path, close_fds: bool
) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    for name in ("conftest.py", "sitecustomize.py"):
        shutil.copyfile(Path(__file__).with_name(name), probe / name)
    with (probe / "conftest.py").open("a", encoding="utf-8") as conftest:
        conftest.write("\npytest_plugins = ['retain_fds']\n")
    (probe / "retain_fds.py").write_text(
        "import os\n"
        "import pytest\n"
        "RETAINED = []\n"
        "@pytest.fixture(autouse=True)\n"
        "def retain_fds(request):\n"
        "    yield\n"
        "    if request.node.name != 'test_leaker': return\n"
        "    opened = [os.open('/dev/null', os.O_RDONLY) for _ in range(36)]\n"
        + (
            "    for descriptor in opened: os.close(descriptor)\n"
            if close_fds
            else "    RETAINED.extend(opened)\n"
        ),
        encoding="utf-8",
    )
    (probe / "test_probe.py").write_text(
        "def test_leaker(): pass\n"
        "def test_other_worker(): pass\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-n",
            "2",
            "--confcutdir",
            str(probe),
        ],
        cwd=probe,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == (0 if close_fds else 1), output
    if close_fds:
        assert output.count("breach=[none]") == 2
    else:
        assert "fd-breach fd-summary worker=gw" in output
        assert "worker retained 36 descriptors (budget 32)" in output
        assert "test_probe.py::test_leaker (+36" in output


def test_path_home_follows_home_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = tmp_path / "home"
    monkeypatch.setenv("HOME", str(expected))

    assert Path.home() == expected


def test_teardown_guard_allows_external_live_history_writer(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    history.parent.mkdir()
    history.write_text("before\n", encoding="utf-8")
    live_home_write_guard = watch_home(live_home)

    live_home_write_guard.declare_external_append(history, b"external\n")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; "
                "Path(__import__('sys').argv[1]).open('a').write('external\\n')"
            ),
            str(history),
        ],
        env={},
        start_new_session=True,
        check=True,
    )

    live_home_write_guard.assert_clean()



def test_teardown_guard_rejects_two_appends_for_one_declaration(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    history.parent.mkdir()
    history.write_text("before\n", encoding="utf-8")
    live_home_write_guard = watch_home(live_home)

    live_home_write_guard.declare_external_append(history, b"first\n")
    append_command = (
        "from pathlib import Path; "
        "Path(__import__('sys').argv[1]).open('a').write(__import__('sys').argv[2])"
    )
    subprocess.run(
        [sys.executable, "-c", append_command, str(history), "first\n"],
        env={},
        start_new_session=True,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-c", append_command, str(history), "second\n"],
        env={},
        start_new_session=True,
        check=True,
    )

    with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
        live_home_write_guard.assert_clean()



def test_teardown_guard_allows_declared_append_creating_file(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    live_home.mkdir()
    live_home_write_guard = watch_home(live_home)

    live_home_write_guard.declare_external_append(history, b"external\n")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; "
                "Path(__import__('sys').argv[1]).open('a').write('external\\n')"
            ),
            str(history),
        ],
        env={},
        start_new_session=True,
        check=True,
    )

    live_home_write_guard.assert_clean()



def test_teardown_guard_allows_two_sequential_declared_appends(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    history.parent.mkdir()
    history.write_text("before\n", encoding="utf-8")
    live_home_write_guard = watch_home(live_home)

    append_command = (
        "from pathlib import Path; "
        "Path(__import__('sys').argv[1]).open('a').write(__import__('sys').argv[2])"
    )
    live_home_write_guard.declare_external_append(history, b"first\n")
    subprocess.run(
        [sys.executable, "-c", append_command, str(history), "first\n"],
        env={},
        start_new_session=True,
        check=True,
    )
    live_home_write_guard.declare_external_append(history, b"second\n")
    subprocess.run(
        [sys.executable, "-c", append_command, str(history), "second\n"],
        env={},
        start_new_session=True,
        check=True,
    )

    live_home_write_guard.assert_clean()



def test_teardown_guard_rejects_wrong_declared_append_content(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    history.parent.mkdir()
    history.write_text("before\n", encoding="utf-8")
    live_home_write_guard = watch_home(live_home)

    live_home_write_guard.declare_external_append(history, b"external\n")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; "
                "Path(__import__('sys').argv[1]).open('a').write('different\\n')"
            ),
            str(history),
        ],
        env={},
        start_new_session=True,
        check=True,
    )

    with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
        live_home_write_guard.assert_clean()



def test_teardown_guard_rejects_declared_test_process_write(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    history.parent.mkdir()
    history.write_text("before\n", encoding="utf-8")
    live_home_write_guard = watch_home(live_home)

    live_home_write_guard.declare_external_append(history, b"test-owned\n")
    with history.open("a", encoding="utf-8") as stream:
        stream.write("test-owned\n")

    with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
        live_home_write_guard.assert_clean()



def test_teardown_guard_rejects_undeclared_external_live_history_writer(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    history.parent.mkdir()
    history.write_text("before\n", encoding="utf-8")
    live_home_write_guard = watch_home(live_home)

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; "
                "Path(__import__('sys').argv[1]).open('a').write('external' + chr(92) + 'n')"
            ),
            str(history),
        ],
        env={},
        start_new_session=True,
        check=True,
    )

    with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
        live_home_write_guard.assert_clean()



def test_teardown_guard_rejects_unattributed_append_before_external_append(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    history.parent.mkdir()
    history.write_text("before\n", encoding="utf-8")
    live_home_write_guard = watch_home(live_home)

    append_command = (
        "from pathlib import Path; "
        "Path(__import__('sys').argv[1]).open('a').write('external' + chr(92) + 'n')"
    )
    subprocess.run(
        [sys.executable, "-c", append_command, str(history)],
        env={},
        start_new_session=True,
        check=True,
    )

    live_home_write_guard.declare_external_append(history, b"external\n")
    subprocess.run(
        [sys.executable, "-c", append_command, str(history)],
        env={},
        start_new_session=True,
        check=True,
    )

    with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
        live_home_write_guard.assert_clean()



def test_teardown_guard_rejects_test_process_live_home_write(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    history.parent.mkdir()
    live_home_write_guard = watch_home(live_home)

    history.write_text("leak\n", encoding="utf-8")

    with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
        live_home_write_guard.assert_clean()



def test_teardown_guard_rejects_stripped_home_child(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "home" / ".zeta"
    live_home_write_guard = watch_home(live_home)
    child_env = os.environ.copy()
    child_env.pop("ZETA_HOME")
    child_env["HOME"] = str(live_home.parent)

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from zeta.core.session import SessionManager; "
                "SessionManager().create(provider='codex', model='fake')"
            ),
        ],
        check=True,
        env=child_env,
        start_new_session=True,
    )

    with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
        live_home_write_guard.assert_clean()



@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
def test_teardown_guard_rejects_tmux_pane_without_home(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "live-home"
    history = live_home / "history"
    live_home.mkdir()
    live_home_write_guard = watch_home(live_home)
    socket = f"zeta-test-{os.getpid()}"
    session = f"zeta-guard-{os.getpid()}"

    try:
        subprocess.run(
            [
                "tmux",
                "-L",
                socket,
                "new-session",
                "-d",
                "-s",
                session,
                "sh",
                "-c",
                (
                    f"unset ZETA_HOME; printf 'pane\\n' >> {shlex.quote(str(history))}; "
                    f"tmux -L {shlex.quote(socket)} wait-for -S zeta-guard-ready; "
                    f"tmux -L {shlex.quote(socket)} wait-for zeta-guard-finish"
                ),
            ],
            check=True,
            env=os.environ.copy(),
        )
        subprocess.run(
            ["tmux", "-L", socket, "wait-for", "zeta-guard-ready"],
            check=True,
        )
        assert history.exists()

        with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
            live_home_write_guard.assert_clean()
    finally:
        subprocess.run(
            ["tmux", "-L", socket, "kill-session", "-t", session],
            check=False,
        )


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
def test_teardown_guard_rejects_tmux_session_manager_child(
    tmp_path: Path, watch_home
) -> None:
    live_home = tmp_path / "home" / ".zeta"
    live_home.mkdir(parents=True)
    live_home_write_guard = watch_home(live_home)
    socket = f"zeta-test-session-manager-{os.getpid()}"
    session = f"zeta-guard-session-manager-{os.getpid()}"
    child_env = os.environ.copy()
    child_env.pop("ZETA_HOME")
    child_env["HOME"] = str(live_home.parent)
    child_code = (
        "from zeta.core.session import SessionManager; "
        "SessionManager().create(provider='codex', model='fake')"
    )
    command = (
        f"{shlex.quote(sys.executable)} -c {shlex.quote(child_code)}; "
        f"tmux -L {shlex.quote(socket)} wait-for -S zeta-session-manager-ready; "
        f"tmux -L {shlex.quote(socket)} wait-for zeta-session-manager-finish"
    )

    try:
        subprocess.run(
            [
                "tmux",
                "-L",
                socket,
                "new-session",
                "-d",
                "-s",
                session,
                "sh",
                "-c",
                command,
            ],
            check=True,
            env=child_env,
        )
        subprocess.run(
            ["tmux", "-L", socket, "wait-for", "zeta-session-manager-ready"],
            check=True,
        )

        with pytest.raises(AssertionError, match="tests wrote to live zeta home"):
            live_home_write_guard.assert_clean()
    finally:
        subprocess.run(
            ["tmux", "-L", socket, "kill-session", "-t", session],
            check=False,
        )


def test_zeta_configuration_environment_is_isolated(tmp_path: Path) -> None:
    """Developer shell configuration cannot change a fresh test process."""
    probe = tmp_path / "probe_test_environment.py"
    probe.write_text(
        """
import os
from pathlib import Path


def test_environment_was_sanitized():
    for name in (
        "ZETA_ANTHROPIC_OAUTH_COMPAT",
        "ZETA_SOMETHING_RANDOM",
        "ANTHROPIC_API_KEY",
        "CLAUDE_CONFIG_DIR",
        "CODEX_HOME",
        "WIKI_AGENT_RUNTIME_DIR",
    ):
        assert name not in os.environ
    assert Path(os.environ["ZETA_HOME"]) != Path.home() / ".zeta"
    assert Path(os.environ["ZETA_HOME"]).is_dir()
    assert os.environ.get("HOME")
    assert os.environ.get("PATH")
""",
        encoding="utf-8",
    )
    child_env = os.environ.copy()
    child_env.update(
        {
            "ZETA_ANTHROPIC_OAUTH_COMPAT": "1",
            "ZETA_SOMETHING_RANDOM": "x",
            "ANTHROPIC_API_KEY": "hostile-key",
            "CLAUDE_CONFIG_DIR": "/hostile/claude",
            "CODEX_HOME": "/hostile/codex",
            "WIKI_AGENT_RUNTIME_DIR": "/hostile/wiki",
        }
    )
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.support.home_guard",
            str(probe),
        ],
        cwd=repo_root,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_fd_guard_tolerates_crashed_xdist_worker(tmp_path: Path) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    for name in ("conftest.py", "sitecustomize.py"):
        shutil.copyfile(Path(__file__).with_name(name), probe / name)
    (probe / "test_probe.py").write_text(
        "import os\n"
        "def test_crash(): os._exit(17)\n"
        "def test_other_worker(): pass\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-n", "2", "--confcutdir", str(probe)],
        cwd=probe,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    output = result.stdout + result.stderr

    assert "INTERNALERROR" not in output, output
    assert result.returncode == 1, output
    assert "test_probe.py::test_crash" in output
