from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import os
import pty
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import types
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

import zeta.cli.main as cli_main
from tests.support.owned import hang_guard
from tests.support.processes import (
    child_handshake,
    read_pty_until,
    reap_process,
    wait_path,
)
from tests.support.sockets import short_socket_path
from tests.support.storage_homes import (
    STORAGE_HOME_SHAPES,
    initialize_storage_home,
    prepared_storage_home,
)
from zeta import _unix_permissions
from zeta.cli import process_name
from zeta.cli.main import build_parser, main
from zeta.core.commands.completion import completion_script
from zeta.project_registry import ProjectRegistry
from zeta.storage_format import StorageFormatError


@contextmanager
def _running_zeta(tmp_path: Path, **env: str) -> Iterator[int]:
    socket_path = short_socket_path(tmp_path)
    with subprocess.Popen(
        [
            str(Path(sys.executable).with_name("zeta")),
            "serve", "--provider", "ollama", "--model", "test", "--socket", str(socket_path),
        ],
        env={**os.environ, "ZETA_HOME": str(tmp_path / "home"), "TMPDIR": str(tmp_path), **env},
    ) as process:
        try:
            wait_path(socket_path, what="zeta serve startup")
            yield process.pid
        finally:
            process.terminate()
            reap_process(process, timeout=10)


def _darwin_process_name(pid: int) -> str:
    return subprocess.check_output(
        ["ps", "-o", "ucomm=", "-p", str(pid)], text=True, timeout=hang_guard(10),
    ).strip()


def _darwin_process_path(pid: int) -> Path:
    return Path(
        subprocess.check_output(
            ["ps", "-o", "comm=", "-p", str(pid)], text=True, timeout=hang_guard(10),
        ).strip()
    )


def _require_uv_darwin_python() -> None:
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    marker = Path(sys.base_prefix) / "lib" / version / "EXTERNALLY-MANAGED"
    if not marker.is_file() or b"managed by uv" not in marker.read_bytes():
        pytest.skip("macOS process naming requires uv-managed CPython")


@pytest.mark.platform
@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="tmux process lookup")
def test_cli_has_zeta_foreground_command(tmp_path: Path) -> None:
    if sys.platform == "darwin":
        _require_uv_darwin_python()

    with _running_zeta(tmp_path) as pid:
        # Observe the same process fields tmux reads in the foreground lookup.
        if sys.platform == "darwin":
            command = _darwin_process_name(pid)
        else:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0", 1)[0].decode()
        assert Path(command).name == "zeta"
        # Startup reached the CLI again after exec without a loop or a leftover alias.
        assert not list(tmp_path.glob(f"zeta-exec-{pid}-*"))


def _tree(root: Path) -> dict[str, tuple[int, int, int, bytes | None]]:
    tree = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        content = path.read_bytes() if stat.S_ISREG(info.st_mode) else None
        tree[str(path.relative_to(root))] = (info.st_ino, info.st_mode, info.st_mtime_ns, content)
    return tree


@pytest.mark.platform
def test_installed_zeta_inbox_inspection_writes_nothing_in_the_home(tmp_path: Path) -> None:
    home = initialize_storage_home(tmp_path / "home")
    registry = ProjectRegistry(home / "projects")
    try:
        registry.create_project("demo", "inspection")
    finally:
        registry._storage_lease.close()
    before = _tree(home)
    env = {**os.environ, "ZETA_HOME": str(home), "_ZETA_TEST_PROCESS_NAME": "1"}
    for name in ("PYTHONEXECUTABLE", "PYTHONHOME", "_ZETA_ORIGINAL_PYTHON"):
        env.pop(name, None)
    # The installed launcher by its shebang: the path that publishes the macOS alias.
    result = subprocess.run(
        [str(Path(sys.executable).with_name("zeta")), "inbox", "--project", "demo"],
        env=env, capture_output=True, text=True, timeout=hang_guard(60), check=False,
    )
    assert result.returncode == 0, result.stderr
    assert '"name": "demo"' in result.stdout
    assert _tree(home) == before, "inbox inspection changed the home"


# Records each exec of the installed launcher: which image ran it, what was
# imported first, and every open of the interpreter it hashes for the alias key.
_EXEC_AUDIT = """
import json, os, sys
_log = os.environ["_ZETA_TEST_EXEC_LOG"]
_source = os.path.realpath(sys._base_executable)
_opens = []
def _audit(event, args):
    if event == "open" and isinstance(args[0], str) and os.path.realpath(args[0]) == _source:
        _opens.append(args[0])
    elif event == "os.exec":
        with open(_log, "a") as out:
            out.write(json.dumps({
                "path": os.fsdecode(args[0]),
                "argv": [os.fsdecode(a) for a in args[1]],
                "cli_main": "zeta.cli.main" in sys.modules,
                "source_opens": len(_opens),
            }) + "\\n")
sys.addaudithook(_audit)
"""


def _run_installed_zeta(tmp_path: Path, home: Path, *argv: str) -> list[dict[str, object]]:
    log = tmp_path / "exec.jsonl"
    log.unlink(missing_ok=True)
    site = tmp_path / "site"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(_EXEC_AUDIT, encoding="utf-8")
    env = {
        **os.environ, "ZETA_HOME": str(home), "TMPDIR": str(tmp_path),
        "PYTHONPATH": str(site), "_ZETA_TEST_EXEC_LOG": str(log),
    }
    for name in ("PYTHONEXECUTABLE", "PYTHONHOME", "_ZETA_ORIGINAL_PYTHON"):
        env.pop(name, None)
    result = subprocess.run(
        [str(Path(sys.executable).with_name("zeta")), *argv], cwd=tmp_path, env=env,
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=hang_guard(60),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS stable process alias")
def test_installed_zeta_execs_alias_before_importing_the_cli(tmp_path: Path) -> None:
    _require_uv_darwin_python()
    home = initialize_storage_home(tmp_path / "home")
    zeta_bin = str(Path(sys.executable).with_name("zeta"))
    source = Path(sys._base_executable).resolve()

    first, = _run_installed_zeta(tmp_path, home, "session", "list")
    alias = Path(str(first["path"]))
    assert alias.name == "zeta" and alias.is_relative_to(home.resolve())
    assert first["argv"] == [str(alias), zeta_bin, "session", "list"]
    assert first["cli_main"] is False, "the launcher imported the CLI before the alias exec"

    # A stale alias at the build's path is republished from the interpreter.
    alias.unlink()
    alias.write_bytes(b"stale")
    alias.chmod(0o700)
    second, = _run_installed_zeta(tmp_path, home, "session", "list")
    assert second["path"] == str(alias)
    assert alias.stat().st_size == source.stat().st_size
    assert os.path.samestat(alias.stat(), source.stat()) or alias.read_bytes() == source.read_bytes()

    # Once the alias and its digest are current, a start reads no interpreter bytes.
    _run_installed_zeta(tmp_path, home, "session", "list")
    warm, = _run_installed_zeta(tmp_path, home, "session", "list")
    assert warm["path"] == str(alias)
    assert warm["source_opens"] == 0, "the launcher hashed an unchanged interpreter"


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS stable process alias")
@pytest.mark.parametrize(
    "argv", [("--help",), ("session", "-h"), ("inbox", "--project", "demo")],
)
def test_installed_zeta_keeps_its_name_on_help_and_inspection(
    tmp_path: Path, argv: tuple[str, ...]
) -> None:
    _require_uv_darwin_python()
    home = initialize_storage_home(tmp_path / "home")
    registry = ProjectRegistry(home / "projects")
    try:
        registry.create_project("demo", "inspection")
    finally:
        registry._storage_lease.close()
    before = _tree(home)
    assert _run_installed_zeta(tmp_path, home, *argv) == []
    assert _tree(home) == before


def test_early_naming_defers_every_route_the_parser_leaves_unnamed() -> None:
    parser = build_parser()
    unnamed: set[str] = set()

    def walk(command: str, sub: argparse.ArgumentParser) -> None:
        if sub.get_default("names_process") is False:
            unnamed.add(command)
        for action in sub._actions:
            if isinstance(action, argparse._SubParsersAction):
                for child in action.choices.values():
                    walk(command, child)

    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                walk(name, sub)
    assert unnamed and unnamed <= process_name._UNNAMED_ROUTES
    for argv in (["inbox"], ["--model", "m", "inbox", "apply"], ["-h"], ["-ch"], ["--he"],
                 ["session", "list", "--help"]):
        assert not process_name._names_before_parse(argv), argv
    for argv in ([], ["session", "list"], ["--print", "check the inbox"], ["-c"], ["serve"]):
        assert process_name._names_before_parse(argv), argv


@pytest.mark.platform
def test_darwin_process_name_rehashes_an_interpreter_changed_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = initialize_storage_home(tmp_path / "zeta-home")
    exec_paths: list[Path] = []
    monkeypatch.setattr(os, "execve", lambda path, *_args: exec_paths.append(Path(path)))
    base, venv, py = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", b"#!/bin/sh\necho build-a\n"
    )
    _configure_fake_darwin_launch(monkeypatch, home, base, venv, py)
    source = base / "bin" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    for _ in range(2):  # the second start takes the digest from the cache
        process_name._name_console_process()
    assert exec_paths[0] == exec_paths[1]

    # Same size, same mtime: only the content (and so st_ctime) changes.
    info = source.stat()
    source.write_bytes(b"#!/bin/sh\necho build-b\n")
    os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns))
    process_name._name_console_process()
    assert exec_paths[2] != exec_paths[0]
    assert exec_paths[2].read_bytes() == b"#!/bin/sh\necho build-b\n"


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS stable process alias")
def test_cli_reuses_stable_darwin_process_alias_under_zeta_home(tmp_path: Path) -> None:
    _require_uv_darwin_python()
    home = (tmp_path / "home").resolve()

    with _running_zeta(tmp_path) as first_pid:
        assert _darwin_process_name(first_pid) == "zeta"
        first_path = _darwin_process_path(first_pid)
        assert first_path.name == "zeta"
        assert first_path.is_relative_to(home), (
            f"expected stable alias under ZETA_HOME {home}, got {first_path}"
        )
        assert first_path.is_file()
        first_ino = first_path.stat().st_ino

    with _running_zeta(tmp_path) as second_pid:
        assert _darwin_process_name(second_pid) == "zeta"
        second_path = _darwin_process_path(second_pid)
        assert second_path == first_path
        assert second_path.stat().st_ino == first_ino
        assert not list(tmp_path.glob(f"zeta-exec-{second_pid}-*"))


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS concurrent stable process alias")
def test_cli_concurrent_darwin_launches_share_one_stable_alias(tmp_path: Path) -> None:
    _require_uv_darwin_python()
    home = (tmp_path / "home").resolve()
    zeta_bin = str(Path(sys.executable).with_name("zeta"))
    sockets = [short_socket_path(tmp_path / f"s{idx}") for idx in range(4)]
    for sock in sockets:
        sock.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "ZETA_HOME": str(home),
        "TMPDIR": str(tmp_path),
        "_ZETA_TEST_PROCESS_NAME": "1",
    }

    with ExitStack() as stack:
        procs = [
            stack.enter_context(
                subprocess.Popen(
                    [
                        zeta_bin,
                        "serve",
                        "--provider",
                        "ollama",
                        "--model",
                        "test",
                        "--socket",
                        str(sock),
                    ],
                    env=env,
                )
            )
            for sock in sockets
        ]
        try:
            for sock in sockets:
                wait_path(sock, what="concurrent zeta serve startup")
            names = {_darwin_process_name(proc.pid) for proc in procs}
            paths = {_darwin_process_path(proc.pid) for proc in procs}
            assert names == {"zeta"}
            assert len(paths) == 1
            alias = next(iter(paths))
            assert alias.name == "zeta"
            assert alias.is_relative_to(home)
            assert alias.is_file()
            assert not list(alias.parent.glob(".zeta-tmp-*"))
            assert not list(tmp_path.glob("zeta-exec-*"))
        finally:
            for proc in procs:
                proc.terminate()
            for proc in procs:
                reap_process(proc, timeout=10)


def _make_fake_uv_python(
    root: Path, version_dir: str, payload: bytes
) -> tuple[Path, Path, Path]:
    python_name = f"python{sys.version_info.major}.{sys.version_info.minor}"
    base = root / version_dir
    source = base / "bin" / python_name
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(payload)
    source.chmod(0o755)
    marker = base / "lib" / python_name / "EXTERNALLY-MANAGED"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(b"[externally-managed]\nError=This Python installation is managed by uv\n")
    venv = root / f"venv-{version_dir}"
    venv_python = venv / "bin" / "python"
    venv_python.parent.mkdir(parents=True, exist_ok=True)
    venv_python.symlink_to(source)
    return base, venv, venv_python


def _configure_fake_darwin_launch(
    monkeypatch: pytest.MonkeyPatch,
    zeta_home: Path | str,
    base: Path,
    venv: Path,
    py: Path,
) -> None:
    python_name = f"python{sys.version_info.major}.{sys.version_info.minor}"
    monkeypatch.setenv("ZETA_HOME", str(zeta_home))
    monkeypatch.delenv("PYTHONEXECUTABLE", raising=False)
    monkeypatch.delenv("PYTHONHOME", raising=False)
    monkeypatch.delenv("_ZETA_ORIGINAL_PYTHON", raising=False)
    if sys.platform != "darwin":
        # test-contract: seam the macOS ACL API is unavailable on a non-Darwin host
        monkeypatch.setattr(_unix_permissions, "_acl_has_no_grants", lambda _: True)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "base_prefix", str(base))
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "executable", str(py))
    # test-contract: seam CPython records the resolved base executable on sys._base_executable
    monkeypatch.setattr(sys, "_base_executable", str(base / "bin" / python_name))
    monkeypatch.setattr(sys, "argv", ["/venv/bin/zeta", "--version"])
    monkeypatch.setattr(sys, "orig_argv", [str(py), "/venv/bin/zeta", "--version"])


@pytest.mark.platform
def test_darwin_process_name_update_cleanup_and_second_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = initialize_storage_home(tmp_path / "zeta-home")
    exec_calls: list[tuple[Path, list[str], dict[str, str]]] = []

    def fake_execve(path: os.PathLike[str] | str, argv: list[str], env: dict[str, str]) -> None:
        exec_calls.append((Path(path), list(argv), dict(env)))

    monkeypatch.setattr(os, "execve", fake_execve)

    base_a, venv_a, py_a = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", b"#!/bin/sh\necho build-a\n"
    )
    _configure_fake_darwin_launch(monkeypatch, home, base_a, venv_a, py_a)

    process_name._name_console_process()
    assert len(exec_calls) == 1
    alias_a, _, env_a = exec_calls[0]
    assert alias_a.is_relative_to(home.resolve())
    assert alias_a.name == "zeta"
    assert alias_a.is_file()

    # Keep an unrelated entry under alias_root to prove cleanup only removes old aliases.
    unrelated = alias_a.parent.parent / "keep-unrelated"
    unrelated.mkdir()
    (unrelated / "note.txt").write_text("keep", encoding="utf-8")

    # Simulate the second pass after execve: restores sys._base_executable and keeps the alias.
    monkeypatch.setenv("_ZETA_ORIGINAL_PYTHON", env_a["_ZETA_ORIGINAL_PYTHON"])
    # test-contract: seam simulate CPython post-exec sys._base_executable pointing at the alias
    monkeypatch.setattr(sys, "_base_executable", str(alias_a))
    monkeypatch.setattr(sys, "orig_argv", [str(alias_a), "/venv/bin/zeta", "--version"])
    process_name._name_console_process()
    assert len(exec_calls) == 1
    assert sys._base_executable == env_a["_ZETA_ORIGINAL_PYTHON"]
    assert sys.orig_argv[0] == str(py_a)
    assert alias_a.is_file()

    # Python update to a newer build chooses a new key and removes the old alias safely.
    base_b, venv_b, py_b = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.11-macos-aarch64-none", b"#!/bin/sh\necho build-b\n"
    )
    _configure_fake_darwin_launch(monkeypatch, home, base_b, venv_b, py_b)

    process_name._name_console_process()
    assert len(exec_calls) == 2
    alias_b, _, _ = exec_calls[1]
    assert alias_b != alias_a
    assert alias_b.parent.name != alias_a.parent.name
    assert alias_b.is_file()
    assert not alias_a.exists()
    assert not alias_a.parent.exists()
    assert (unrelated / "note.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.platform
def test_darwin_process_name_concurrent_copy_fallback_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.delenv("PYTHONEXECUTABLE", raising=False)
    monkeypatch.delenv("PYTHONHOME", raising=False)
    monkeypatch.delenv("_ZETA_ORIGINAL_PYTHON", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")

    base, _venv, _py = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", b"#!/bin/sh\necho copy-race\n"
    )
    source = base / "bin" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    real_link = os.link

    def cross_device_on_source(
        src: os.PathLike[str] | str, dst: os.PathLike[str] | str, **kwargs: object
    ) -> None:
        if Path(src) == source:
            raise OSError(errno.EXDEV, "Cross-device link")
        real_link(src, dst, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "link", cross_device_on_source)
    alias_dir = home / "run" / "process-name" / "cpython-3.14.10-macos-aarch64-none-0123456789abcdef"
    alias_dir.mkdir(parents=True, mode=0o700)
    source_stat = source.stat()
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()

    workers = 6
    barrier = threading.Barrier(workers)
    results: list[bool] = []
    errors: list[BaseException] = []
    lock = threading.Lock()
    alias_dir_fd = os.open(alias_dir, process_name._DIR_FLAGS)

    def worker() -> None:
        try:
            barrier.wait(timeout=hang_guard(10))
            ok = process_name._materialize_alias(alias_dir_fd, source, source_stat, source_digest)
            with lock:
                results.append(ok)
        except BaseException as exc:  # noqa: BLE001 - capture worker failures
            with lock:
                errors.append(exc)

    try:
        threads = [threading.Thread(target=worker) for _ in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=hang_guard(10))
            assert not thread.is_alive()
    finally:
        os.close(alias_dir_fd)

    assert not errors
    assert results == [True] * workers
    assert (alias_dir / "zeta").read_bytes() == source.read_bytes()
    assert not list(alias_dir.glob(".zeta-tmp-*"))


@pytest.mark.platform
def test_darwin_process_name_reopens_lock_after_create_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = initialize_storage_home(tmp_path / "zeta-home")
    payload = b"#!/bin/sh\necho lock-race\n"
    base, venv, py = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", payload
    )
    _configure_fake_darwin_launch(monkeypatch, home, base, venv, py)

    real_open = os.open
    lock_opens: list[tuple[int, int | None]] = []
    exec_paths: list[Path] = []

    def racing_open(
        path: os.PathLike[str] | str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if path == ".lock":
            lock_opens.append((flags, dir_fd))
            if len(lock_opens) == 1:
                # Simulate the winner publishing .lock while the losing O_CREAT returns ENOENT.
                assert dir_fd is not None and flags & os.O_CREAT
                os.close(real_open(path, flags, mode, dir_fd=dir_fd))
                raise FileNotFoundError(errno.ENOENT, "concurrent lock creation")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def fake_execve(path: os.PathLike[str] | str, *_args: object) -> None:
        exec_paths.append(Path(path))

    monkeypatch.setattr(os, "open", racing_open)
    monkeypatch.setattr(os, "execve", fake_execve)
    process_name._name_console_process()

    assert len(exec_paths) == 1, "a launcher that loses the lock creation race must still exec"
    assert exec_paths[0].is_relative_to(home.resolve())
    assert exec_paths[0].read_bytes() == payload
    first, second = lock_opens
    assert second == first, "the loser retries the same create-open on the winner's lock"


@pytest.mark.platform
def test_darwin_process_name_cross_key_interleaving_preserves_exec_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = initialize_storage_home(tmp_path / "zeta-home")

    payload_a = b"#!/bin/sh\necho build-a\n"
    payload_b = b"#!/bin/sh\necho build-b\n"
    base_a, venv_a, py_a = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", payload_a
    )
    base_b, venv_b, py_b = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.11-macos-aarch64-none", payload_b
    )
    python_name = f"python{sys.version_info.major}.{sys.version_info.minor}"

    real_python = sys.executable
    _configure_fake_darwin_launch(monkeypatch, home, base_a, venv_a, py_a)
    fake_darwin_platform = (
        "if sys.platform != 'darwin':\n"
        "    from zeta import _unix_permissions\n"
        "    _unix_permissions._acl_has_no_grants = lambda _: True\n"
        "sys.platform = 'darwin'\n"
    )

    # Part 1: While build A holds the O_CLOEXEC lock across its execve handoff,
    # concurrent build B blocks on the lock and cannot remove build A's alias.
    b_execed = tmp_path / "b-execed"
    b_script = (
        "import fcntl, os, sys\n"
        "from pathlib import Path\n"
        "from zeta.cli import process_name\n"
        # Signal only after the kernel rejects B's lock attempt while A holds it.
        "if len(sys.argv) > 1:\n"
        "    ready_fd = int(sys.argv[1])\n"
        "    real_flock = fcntl.flock\n"
        "    def observe_contention(fd, operation):\n"
        "        assert operation == fcntl.LOCK_EX\n"
        "        try:\n"
        "            real_flock(fd, operation | fcntl.LOCK_NB)\n"
        "        except BlockingIOError:\n"
        "            os.write(ready_fd, b'ZETA_TEST_READY\\n')\n"
        "        else:\n"
        "            raise AssertionError('build B acquired the lock while A held it')\n"
        "        real_flock(fd, operation)\n"
        "    fcntl.flock = observe_contention\n"
        f"{fake_darwin_platform}"
        f"sys.base_prefix = {str(base_b)!r}\n"
        f"sys.prefix = {str(venv_b)!r}\n"
        f"sys.executable = {str(py_b)!r}\n"
        f"sys._base_executable = {str(base_b / 'bin' / python_name)!r}\n"
        "sys.argv = ['/venv/bin/zeta', '--version']\n"
        f"sys.orig_argv = [{str(py_b)!r}, '/venv/bin/zeta', '--version']\n"
        "def fake_exec(path, argv, env):\n"
        "    p = Path(path)\n"
        "    assert p.is_file()\n"
        f"    assert p.read_bytes() == {payload_b!r}\n"
        f"    Path({str(b_execed)!r}).write_text(str(p), encoding='utf-8')\n"
        "os.execve = fake_exec\n"
        "process_name._name_console_process()\n"
    )
    child_env = {
        **os.environ,
        "ZETA_HOME": str(home),
    }
    child_env.pop("PYTHONEXECUTABLE", None)
    child_env.pop("PYTHONHOME", None)
    child_env.pop("_ZETA_ORIGINAL_PYTHON", None)

    child_proc: subprocess.Popen[str] | None = None
    alias_a_seen: list[Path] = []

    def fake_execve_a(path: os.PathLike[str] | str, argv: list[str], env: dict[str, str]) -> None:
        nonlocal child_proc
        alias_a = Path(path)
        alias_a_seen.append(alias_a)
        lock_file = home / "run" / "process-name" / ".lock"
        probe_fd = os.open(lock_file, os.O_RDWR | os.O_CLOEXEC)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)
        with child_handshake() as contention:
            child_proc = subprocess.Popen(
                [real_python, "-c", b_script, str(contention.child_fd)],
                env=child_env,
                pass_fds=contention.pass_fds,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            contention.wait_sync(process=child_proc, timeout=hang_guard(10))
        assert child_proc.poll() is None, "build B must block while build A holds exec lock"
        assert not b_execed.exists()
        assert alias_a.is_file()
        assert alias_a.read_bytes() == payload_a

    monkeypatch.setattr(os, "execve", fake_execve_a)

    try:
        process_name._name_console_process()
        assert child_proc is not None
        stdout, stderr = child_proc.communicate(timeout=hang_guard(10))
        assert child_proc.returncode == 0, stdout + stderr
    finally:
        if child_proc is not None:
            if child_proc.poll() is None:
                child_proc.kill()
                reap_process(child_proc, timeout=5)
            if child_proc.stdout is not None:
                child_proc.stdout.close()
            if child_proc.stderr is not None:
                child_proc.stderr.close()

    assert len(alias_a_seen) == 1
    alias_a = alias_a_seen[0]
    alias_b = Path(b_execed.read_text(encoding="utf-8"))
    assert alias_b != alias_a
    assert alias_b.is_file()
    assert not alias_a.exists()
    assert not alias_a.parent.exists()

    # Part 2: Real os.execve closes the O_CLOEXEC lock fd atomically, so a live
    # execed build A process does not deadlock a subsequent build B launch.
    gate = tmp_path / "exec-gate"
    os.mkfifo(gate)
    live_payload = (
        f"#!/bin/sh\nprintf 'EXECED\\n'\nread -r _ < {shlex.quote(str(gate))}\nexit 0\n"
    ).encode()
    base_c, venv_c, py_c = _make_fake_uv_python(
        tmp_path / "uv-live", "cpython-3.14.12-macos-aarch64-none", live_payload
    )
    live_runner = (
        "import sys\n"
        "from zeta.cli import process_name\n"
        f"{fake_darwin_platform}"
        f"sys.base_prefix = {str(base_c)!r}\n"
        f"sys.prefix = {str(venv_c)!r}\n"
        f"sys.executable = {str(py_c)!r}\n"
        f"sys._base_executable = {str(base_c / 'bin' / python_name)!r}\n"
        "sys.argv = ['/venv/bin/zeta', '--version']\n"
        f"sys.orig_argv = [{str(py_c)!r}, '/venv/bin/zeta', '--version']\n"
        "process_name._name_console_process()\n"
    )
    with (
        os.fdopen(os.open(gate, os.O_RDWR), "wb", buffering=0) as release_gate,
        subprocess.Popen(
            [real_python, "-c", live_runner],
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as live_proc,
    ):
        try:
            assert live_proc.stdout is not None
            assert live_proc.stdout.readline() == b"EXECED\n"
            # While live_proc is still running after real execve, build B must
            # acquire the lock without blocking and complete cleanly.
            b_execed.unlink()
            result = subprocess.run(
                [real_python, "-c", b_script],
                env=child_env,
                capture_output=True,
                text=True,
                timeout=hang_guard(10),
                check=False,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            assert b_execed.is_file()
            release_gate.write(b"done\n")
            live_proc.wait(timeout=hang_guard(10))
            assert live_proc.returncode == 0
        finally:
            if live_proc.poll() is None:
                live_proc.kill()
                reap_process(live_proc, timeout=5)


@pytest.mark.platform
@pytest.mark.parametrize(
    "kind",
    [
        "symlink",
        "not_directory",
        "unsafe_mode",
        "missing_parent",
        "parent_unsafe",
        "unsafe_run_subdir",
        "symlink_alias_root",
        "empty",
    ],
)
def test_darwin_process_name_refuses_unsafe_zeta_home_without_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    home = tmp_path / "zeta-home"
    if kind == "symlink":
        home.symlink_to(target, target_is_directory=True)
        env_home = str(home)
    elif kind == "not_directory":
        home.write_text("keep-me", encoding="utf-8")
        env_home = str(home)
    elif kind == "unsafe_mode":
        home.mkdir()
        home.chmod(0o755)
        env_home = str(home)
    elif kind == "missing_parent":
        home = tmp_path / "missing-parent" / "zeta-home"
        env_home = str(home)
    elif kind == "parent_unsafe":
        parent = tmp_path / "world-parent"
        parent.mkdir()
        parent.chmod(0o777)
        home = parent / "zeta-home"
        env_home = str(home)
    elif kind == "unsafe_run_subdir":
        home.mkdir(mode=0o700)
        run_dir = home / "run"
        run_dir.mkdir()
        run_dir.chmod(0o755)
        env_home = str(home)
    elif kind == "symlink_alias_root":
        home.mkdir(mode=0o700)
        run_dir = home / "run"
        run_dir.mkdir(mode=0o700)
        (run_dir / "process-name").symlink_to(target, target_is_directory=True)
        env_home = str(home)
    else:
        env_home = "   "

    base, venv, py = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", b"#!/bin/sh\necho unsafe\n"
    )
    _configure_fake_darwin_launch(monkeypatch, env_home, base, venv, py)

    called = False

    def unexpected_execve(*_args: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(os, "execve", unexpected_execve)
    process_name._name_console_process()
    assert not called
    assert list(target.iterdir()) == []
    if kind == "not_directory":
        assert home.read_text(encoding="utf-8") == "keep-me"
    elif kind == "unsafe_mode":
        assert stat.S_IMODE(home.lstat().st_mode) == 0o755
        assert list(home.iterdir()) == []
    elif kind in {"missing_parent", "parent_unsafe"}:
        assert not home.exists()
        assert not home.parent.exists() if kind == "missing_parent" else True
    elif kind == "unsafe_run_subdir":
        assert stat.S_IMODE((home / "run").lstat().st_mode) == 0o755
        assert list((home / "run").iterdir()) == []


@pytest.mark.platform
@pytest.mark.parametrize("shape", ("missing", *STORAGE_HOME_SHAPES))
def test_darwin_process_name_does_not_mutate_unadmitted_homes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    home = tmp_path / f"home-{shape}"
    base, venv, py = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", b"#!/bin/sh\necho gated\n"
    )
    _configure_fake_darwin_launch(monkeypatch, home, base, venv, py)

    exec_calls: list[Path] = []

    def fake_execve(path: os.PathLike[str] | str, *_args: object) -> None:
        exec_calls.append(Path(path))

    monkeypatch.setattr(os, "execve", fake_execve)

    if shape == "missing":
        process_name._name_console_process()
        assert not exec_calls
        assert not home.exists()
        process_name.ensure_darwin_process_name_after_admission(home)
        assert len(exec_calls) == 1
        assert exec_calls[0].is_relative_to(home.resolve())
        assert (home / "storage-format.json").is_file()
        return

    with prepared_storage_home(home, shape):  # type: ignore[arg-type]
        before = sorted(p.relative_to(home).as_posix() for p in home.rglob("*"))
        process_name._name_console_process()
        assert not exec_calls
        assert not (home / "run").exists()
        assert sorted(p.relative_to(home).as_posix() for p in home.rglob("*")) == before
        if shape == "empty":
            process_name.ensure_darwin_process_name_after_admission(home)
            assert len(exec_calls) == 1
            assert exec_calls[0].is_relative_to(home.resolve())
            assert (home / "storage-format.json").is_file()
        elif shape != "locked":
            with pytest.raises(StorageFormatError):
                process_name.ensure_darwin_process_name_after_admission(home)
            assert not exec_calls
            assert not (home / "run").exists()


@pytest.mark.platform
@pytest.mark.parametrize("surface", ("headless", "tui"))
@pytest.mark.parametrize("shape", ("missing", "empty", "too-new"))
def test_darwin_process_name_no_session_admits_fresh_and_refuses_incompatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, surface: str, shape: str
) -> None:
    from zeta.cli.retention import create_tui_app

    home = tmp_path / f"home-{surface}-{shape}"
    base, venv, py = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", b"#!/bin/sh\necho no-session\n"
    )
    _configure_fake_darwin_launch(monkeypatch, home, base, venv, py)
    monkeypatch.chdir(tmp_path)

    class _ExecCalled(BaseException):
        pass

    exec_calls: list[Path] = []

    def fake_execve(path: os.PathLike[str] | str, *_args: object) -> None:
        exec_calls.append(Path(path))
        raise _ExecCalled()

    monkeypatch.setattr(os, "execve", fake_execve)

    def run_surface() -> int | None:
        if surface == "headless":
            return main(["--provider", "codex", "--no-session", "-p", "hi"])
        monkeypatch.setattr("zeta.tui.stderr_capture.sys_isatty", lambda: True)
        args = build_parser().parse_args(["--provider", "codex", "--no-session"])
        create_tui_app(args, lambda _msg: None, lambda _exc: False)
        return None

    if shape == "missing":
        process_name._name_console_process()
        assert not exec_calls
        assert not home.exists()
        with pytest.raises(_ExecCalled):
            run_surface()
        assert len(exec_calls) == 1
        assert exec_calls[0].is_relative_to(home.resolve())
        assert (home / "storage-format.json").is_file()
        return

    with prepared_storage_home(home, shape):  # type: ignore[arg-type]
        before = sorted(p.relative_to(home).as_posix() for p in home.rglob("*"))
        process_name._name_console_process()
        assert not exec_calls
        assert sorted(p.relative_to(home).as_posix() for p in home.rglob("*")) == before
        if shape == "empty":
            with pytest.raises(_ExecCalled):
                run_surface()
            assert len(exec_calls) == 1
            assert exec_calls[0].is_relative_to(home.resolve())
            assert (home / "storage-format.json").is_file()
        else:
            if surface == "headless":
                assert run_surface() == 2
            else:
                with pytest.raises(StorageFormatError):
                    run_surface()
            assert not exec_calls
            assert not (home / "run").exists()
            assert sorted(p.relative_to(home).as_posix() for p in home.rglob("*")) == before


@pytest.mark.platform
def test_darwin_process_name_does_not_hide_exec_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = initialize_storage_home(tmp_path / "zeta-home")
    base, venv, py = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", b"#!/bin/sh\necho fail\n"
    )
    _configure_fake_darwin_launch(monkeypatch, home, base, venv, py)

    def failing_execve(*_args: object) -> None:
        raise OSError(errno.ENOEXEC, "Exec format error")

    monkeypatch.setattr(os, "execve", failing_execve)
    with pytest.raises(OSError, match="Exec format error"):
        process_name._name_console_process()

    # The O_CLOEXEC lock descriptor must be closed when execve raises.
    lock_file = home / "run" / "process-name" / ".lock"
    probe_fd = os.open(lock_file, os.O_RDWR | os.O_CLOEXEC)
    try:
        fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(probe_fd)


@pytest.mark.platform
def test_darwin_process_name_falls_back_without_rename_when_stable_alias_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    run_dir = home / "run"
    run_dir.mkdir(mode=0o700)
    blocking = run_dir / "process-name"
    blocking.write_text("not a directory", encoding="utf-8")

    if sys.platform == "darwin":
        _require_uv_darwin_python()
        with _running_zeta(tmp_path) as pid:
            assert _darwin_process_name(pid) == _darwin_process_name(os.getpid())
            assert not list(tmp_path.glob(f"zeta-exec-{pid}-*"))
            assert blocking.read_text(encoding="utf-8") == "not a directory"
        return

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    base, venv, py = _make_fake_uv_python(
        tmp_path / "uv", "cpython-3.14.10-macos-aarch64-none", b"#!/bin/sh\necho fallback\n"
    )
    _configure_fake_darwin_launch(monkeypatch, home, base, venv, py)
    called = False

    def unexpected_execve(*_args: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(os, "execve", unexpected_execve)
    process_name._name_console_process()
    assert not called
    assert not list(tmp_path.glob("zeta-exec-*"))


@pytest.mark.platform
def test_linux_process_name_uses_setproctitle_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "argv", ["/venv/bin/zeta", "--version"])
    monkeypatch.setattr(sys, "orig_argv", ["/venv/bin/python", "/venv/bin/zeta", "--version"])

    titles: list[str] = []
    fake_module = types.ModuleType("setproctitle")
    fake_module.setproctitle = titles.append  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "setproctitle", fake_module)

    process_name._name_console_process()
    assert titles == ["zeta"]
    assert not home.exists()


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS interpreter eligibility")
def test_cli_keeps_original_name_for_unmanaged_darwin_python(tmp_path: Path) -> None:
    # Override the base path before the installed entry point runs, without
    # requiring a second Python installation or changing the actual runtime.
    (tmp_path / "sitecustomize.py").write_text(
        f"import sys\nsys.base_prefix = {str(tmp_path)!r}\n", encoding="utf-8",
    )
    with _running_zeta(tmp_path, PYTHONPATH=str(tmp_path)) as pid:
        assert _darwin_process_name(pid) == _darwin_process_name(os.getpid())
        assert not list(tmp_path.glob(f"zeta-exec-{pid}-*"))


def test_cli_import_does_not_import_command_only_modules() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import zeta.cli.main; "
                "assert not any(name in sys.modules for name in ("
                "'httpx', 'prompt_toolkit.patch_stdout', 'zeta.accounts.login', "
                "'zeta.providers.factory', 'zeta.tui.errors'))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == ""


@pytest.mark.parametrize("argv", [["completion", "zsh"], ["--help"]])
def test_cli_dispatch_keeps_heavy_modules_out_of_light_commands(
    argv: list[str],
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import zeta.cli.main as cli; "
                f"argv = {argv!r}\n"
                "try:\n    cli.main(argv)\n"
                "except SystemExit as exc:\n    assert exc.code == 0\n"
                "assert not any(name in sys.modules for name in "
                "('httpx', 'zeta.accounts', 'zeta.oauth'))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stderr == ""


@pytest.mark.parametrize(("argv", "exit_code"), [(["--help"], 0), (["--bad-option"], 2)])
def test_cli_usage_hides_remote_bridge(
    argv: list[str], exit_code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)

    assert exc.value.code == exit_code
    captured = capsys.readouterr()
    output = captured.out if exit_code == 0 else captured.err
    assert output.startswith("usage:")
    assert "__remote_bridge" not in output
    assert "==SUPPRESS==" not in output


def test_cli_dispatches_remote_bridge(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["__remote_bridge", "attach"]) == 2
    assert capsys.readouterr().err == "zeta remote bridge: attach requires a session id\n"


def test_cli_account_error_exit_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from zeta.accounts import AccountError

    def raise_account_error(_: list[str] | None, **_kwargs: object) -> int:
        raise AccountError("account failed")

    # test-contract: seam patch the console entry point to verify AccountError identity.
    monkeypatch.setattr(cli_main, "_main", raise_account_error)

    assert cli_main.main([]) == 2
    assert capsys.readouterr().err == "zeta: account failed\n"


def test_cli_import_does_not_import_tui_app() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from zeta.cli.main import build_parser; build_parser().parse_args(['-p', 'hello']); build_parser().parse_args(['serve', '--port', '0']); print('zeta.tui.app' in sys.modules)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "False"


def test_mcp_add_requires_a_name_after_empty_inline_option(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--model=", "mcp", "add", "--", "echo", "x"])

    assert exc.value.code == 2
    assert "the following arguments are required: name" in capsys.readouterr().err


def test_mcp_add_preserves_command_tail_after_separate_model_value() -> None:
    args = build_parser().parse_args(
        ["--model", "m", "mcp", "add", "local", "--", "echo", "x"]
    )

    assert args.model == "m"
    assert args.server_command == ["echo", "x"]


def test_removed_fake_provider_has_clear_cli_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="2"):
        build_parser().parse_args(["--provider", "fake"])

    assert (
        "the fake provider was removed; choose claude, codex, ollama or openai"
        in capsys.readouterr().err
    )


class _TTYInput:
    def __init__(self, value: str) -> None:
        self.value = value

    def isatty(self) -> bool:
        return True

    def readline(self) -> str:
        return self.value


class _TTYOutput:
    def __init__(self) -> None:
        self.value = ""

    def isatty(self) -> bool:
        return True

    def write(self, value: str) -> int:
        self.value += value
        return len(value)

    def flush(self) -> None:
        pass


def _seed_cli_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ProjectRegistry, str, Path]:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "scope", repo)
    registry.initialize_memory(project.project_id)
    snapshot = registry.memory_snapshot(project.project_id)
    registry.compare_and_swap_memory(
        project.project_id,
        expected_digest=snapshot.digest,
        updates={"state.md": "# State\nautomatic\n"},
        provenance={"session_id": "s", "seq_start": 1, "seq_end": 1},
    )
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(repo)
    return registry, project.project_id, repo


def test_cli_memory_accept_refuses_non_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    registry, project_id, _ = _seed_cli_memory(tmp_path, monkeypatch)
    assert main(["project", "memory", "accept", "state.md"]) != 0
    error = capsys.readouterr().err
    assert "interactive terminal" in error
    assert registry.memory_log(project_id)[-1]["provenance"] != {"accepted_by": "user"}


def test_cli_memory_accept_refuses_inside_tool_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, project_id, _ = _seed_cli_memory(tmp_path, monkeypatch)
    monkeypatch.setenv("ZETA_TOOL_SUBPROCESS", "1")
    stdin = _TTYInput("accept\n")
    stdout = _TTYOutput()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    assert main(["project", "memory", "accept", "state.md"]) != 0
    assert registry.memory_log(project_id)[-1]["provenance"] != {"accepted_by": "user"}


def test_cli_memory_accept_interactive_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, project_id, _ = _seed_cli_memory(tmp_path, monkeypatch)
    stdin = _TTYInput("state.md\n")
    stdout = _TTYOutput()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    assert main(["project", "memory", "accept", "state.md"]) == 0
    assert registry.memory_log(project_id)[-1]["provenance"] == {"accepted_by": "user"}

    registry, project_id, _ = _seed_cli_memory(tmp_path / "wrong", monkeypatch)
    monkeypatch.setattr("sys.stdin", _TTYInput("nope\n"))
    monkeypatch.setattr("sys.stdout", _TTYOutput())
    assert main(["project", "memory", "accept", "state.md"]) != 0
    assert registry.memory_log(project_id)[-1]["provenance"] != {"accepted_by": "user"}


def test_completion_parser_accepts_both_shells() -> None:
    parser = build_parser()

    assert parser.parse_args(["completion", "zsh"]).shell == "zsh"
    assert parser.parse_args(["completion", "bash"]).shell == "bash"


def test_completion_scripts_are_deterministic_and_cover_cli_surface() -> None:
    parser = build_parser()
    required = _parser_surface(parser)
    root_flags = _parser_options(parser)
    subparsers = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    serve_flags = _parser_options(subparsers.choices["serve"])
    serve_only_flags = serve_flags - root_flags

    for shell in ("zsh", "bash"):
        script = completion_script(shell)
        assert script == completion_script(shell)
        assert all(value in script for value in required)
        assert all(value in script for value in serve_flags)
        if shell == "bash":
            top_flags = script.split('local top_flags="', 1)[1].split('"', 1)[0]
            assert all(value in top_flags for value in root_flags)
            assert not any(value in top_flags for value in serve_only_flags)
        else:
            root_arguments = script.split("'1:command", 1)[0]
            assert all(value in root_arguments for value in root_flags)
            assert not any(value in root_arguments for value in serve_only_flags)


def _parser_surface(parser: argparse.ArgumentParser) -> set[str]:
    surface: set[str] = set()

    def visit(current: argparse.ArgumentParser) -> None:
        for action in current._actions:
            if action.help != argparse.SUPPRESS:
                surface.update(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                for name, subparser in action.choices.items():
                    if subparser._defaults.get("_hidden", False):
                        continue
                    surface.add(name)
                    visit(subparser)

    visit(parser)
    return surface


def _parser_options(parser: argparse.ArgumentParser) -> set[str]:
    return {
        option
        for action in parser._actions
        if action.help != argparse.SUPPRESS
        for option in action.option_strings
    }


def _run_zsh_completion(
    script: str, line: bytes, tmp_path: Path, *, cwd: Path | None = None
) -> bytes:
    tmp_path.mkdir()
    zshrc = tmp_path / ".zshrc"
    # Emit the completed buffer and a marker after the real ZLE widget returns.
    zshrc.write_text(
        "PS1='ZETA_READY> '\n"
        "autoload -Uz compinit\n"
        f"compinit -d {tmp_path / '.zcompdump'}\n"
        f"source {script}\n"
        "_zeta_test_complete() {\n"
        "  zle expand-or-complete\n"
        "  zle -R\n"
        "  print -rn -- \"$BUFFER\"$'\\x1eZETA_COMPLETE\\x1f'\n"
        "}\n"
        "zle -N _zeta_test_complete\n"
        "bindkey '^I' _zeta_test_complete\n",
        encoding="utf-8",
    )
    master, slave = pty.openpty()
    process = None
    try:
        process = subprocess.Popen(
            ["zsh", "-i"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={**os.environ, "HOME": str(tmp_path), "ZDOTDIR": str(tmp_path)},
            cwd=cwd,
        )
        os.close(slave)
        slave = -1
        output = bytearray()
        read_pty_until(master, b"ZETA_READY> ", process=process, output=output)
        start = len(output)
        os.write(master, line + b"\t")
        read_pty_until(
            master,
            b"\x1eZETA_COMPLETE\x1f",
            process=process,
            output=output,
            start=start,
        )
        reap_process(process, timeout=0)
        return bytes(output[start:])
    finally:
        if process is not None and process.poll() is None:
            reap_process(process, timeout=0)
        if slave >= 0:
            os.close(slave)
        os.close(master)


def _run_bash_completion(script: Path, line: bytes, tmp_path: Path) -> bytes:
    tmp_path.mkdir()
    master, slave = pty.openpty()
    process = None
    ready_marker = b"\x1eZETA_BASH_READY\x1f"
    sourced_marker = b"\x1eZETA_BASH_SOURCED\x1f"
    complete_marker = b"\x1eZETA_BASH_COMPLETE\x1f"
    try:
        process = subprocess.Popen(
            ["bash", "--noprofile", "--norc", "-i"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={
                **os.environ,
                "HOME": str(tmp_path),
                "PS1": ready_marker.decode(),
            },
            cwd=tmp_path,
        )
        os.close(slave)
        slave = -1
        output = bytearray()
        read_pty_until(master, ready_marker, process=process, output=output)
        start = len(output)
        os.write(
            master,
            (
                f"source {script}; "
                # test-contract: seam wrap real completion to emit candidates and done.
                "_zeta_definition=$(declare -f _zeta_completions); "
                'eval "${_zeta_definition/_zeta_completions/'
                '_zeta_test_completions}"; '
                "_zeta_completions() { _zeta_test_completions; "
                "printf '\\n%s\\n\\036ZETA_BASH_COMPLETE\\037' "
                '"${COMPREPLY[*]}"; }; '
                "printf '\\036ZETA_BASH_SOURCED\\037'\n"
            ).encode(),
        )
        read_pty_until(
            master, sourced_marker, process=process, output=output, start=start
        )
        start = len(output)
        os.write(master, line + b"\t")
        read_pty_until(
            master, complete_marker, process=process, output=output, start=start
        )
        return bytes(output[start:])
    finally:
        if process is not None and process.poll() is None:
            reap_process(process, timeout=0)
        if slave >= 0:
            os.close(slave)
        os.close(master)


def test_zsh_completion_runs_live_for_global_options(tmp_path) -> None:
    if shutil.which("zsh") is None:
        pytest.skip("zsh is not installed")
    script = tmp_path / "_zeta"
    script.write_text(completion_script("zsh"), encoding="utf-8")

    top_level = _run_zsh_completion(script, b"zeta ", tmp_path / "top")
    session = _run_zsh_completion(
        script, b"zeta --verbose session ", tmp_path / "session"
    )
    provider = _run_zsh_completion(
        script, b"zeta --provider claude ", tmp_path / "provider"
    )
    mcp = _run_zsh_completion(script, b"zeta mcp ", tmp_path / "mcp")
    mcp_add = _run_zsh_completion(script, b"zeta mcp add --", tmp_path / "mcp-add")
    mcp_show = _run_zsh_completion(script, b"zeta mcp show --", tmp_path / "mcp-show")
    resident = _run_zsh_completion(script, b"zeta resident ", tmp_path / "resident")
    resident_run = _run_zsh_completion(script, b"zeta resident run --", tmp_path / "resident-run")
    resident_health = _run_zsh_completion(
        script, b"zeta resident health --", tmp_path / "resident-health"
    )

    assert b"bad substitution" not in (
        top_level
        + session
        + provider
        + mcp
        + mcp_add
        + mcp_show
        + resident
        + resident_run
        + resident_health
    )
    assert b"login" in top_level and b"completion" in top_level and b"resident" in top_level
    assert b"list" in session and b"rename" in session
    assert b"login" in provider and b"session" in provider
    assert b"add" in mcp and b"login" in mcp and b"logout" in mcp
    assert b"--scope" in mcp_add and b"--url" in mcp_add and b"--oauth" in mcp_add
    assert b"--scope" in mcp_show and b"--json" in mcp_show
    assert b"run" in resident and b"health" in resident
    assert b"--session" in resident_run and b"--project" in resident_run
    assert b"--session" in resident_health and b"--project" not in resident_health


def test_bash_completion_runs_live_for_global_options(tmp_path) -> None:
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    script = tmp_path / "zeta"
    script.write_text(completion_script("bash"), encoding="utf-8")
    probe = """
source "$1"
probe() {
    COMP_WORDS=($@)
    COMP_CWORD=$(($# - 1))
    _zeta_completions
    printf '<%s>\n' "${COMPREPLY[*]}"
}
probe zeta ''
probe zeta --verbose session ''
probe zeta --provider claude ''
probe zeta mcp ''
probe zeta mcp add --
probe zeta mcp show --
probe zeta resident ''
probe zeta resident run --
probe zeta resident health --
"""
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", probe, "bash", str(script)],
        check=True,
        capture_output=True,
        text=True,
    )

    lines = result.stdout.splitlines()
    assert "login" in lines[0] and "completion" in lines[0] and "resident" in lines[0]
    assert "list" in lines[1] and "rename" in lines[1]
    assert "login" in lines[2] and "session" in lines[2]
    assert "add" in lines[3] and "login" in lines[3] and "logout" in lines[3]
    assert "--scope" in lines[4] and "--url" in lines[4] and "--oauth" in lines[4]
    assert "--scope" in lines[5] and "--json" in lines[5]
    assert "run" in lines[6] and "health" in lines[6]
    assert "--session" in lines[7] and "--project" in lines[7]
    assert "--session" in lines[8] and "--project" not in lines[8]


def test_bash_completion_routes_split_equals_options_in_a_live_shell(tmp_path) -> None:
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    script = tmp_path / "zeta"
    script.write_text(completion_script("bash"), encoding="utf-8")

    output = _run_bash_completion(
        script, b"zeta --provider=claude session ", tmp_path / "probe"
    )

    assert b"list" in output and b"rename" in output
    assert b"--socket" not in output
    assert b"--port" not in output
    assert b"--cwd" not in output


def test_completion_command_prints_without_reading_runtime_state(capsys) -> None:
    assert main(["completion", "bash"]) == 0
    output = capsys.readouterr().out

    assert output.startswith("# install: zeta completion bash")
    assert "complete -F _zeta_completions zeta" in output


def test_resident_help_surface_is_exact(capsys: pytest.CaptureFixture[str]) -> None:
    for argv, expected in (
        (
            ["resident", "--help"],
            ("resident [-h] {run,health}", "run", "health"),
        ),
        (
            ["resident", "run", "--help"],
            (
                "resident run [-h] --session SESSION_ID --project PROJECT_ID",
                "--session SESSION_ID",
                "--project PROJECT_ID",
                "exact 32-hex existing top-level project session ID",
                "exact registered project ID owning the session",
            ),
        ),
        (
            ["resident", "health", "--help"],
            (
                "resident health [-h] --session SESSION_ID",
                "--session SESSION_ID",
                "exact 32-hex resident session ID",
            ),
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        normalized = " ".join(captured.out.split())
        for snippet in expected:
            assert snippet in normalized


def test_global_max_turns_reaches_served_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import zeta.server

    seen: dict[str, object] = {}

    class FakeServer:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

    async def fake_run_server(server: object) -> None:
        seen["ran"] = isinstance(server, FakeServer)

    monkeypatch.setattr(zeta.server, "ZetaServer", FakeServer)
    monkeypatch.setattr(zeta.server, "run_server", fake_run_server)

    assert main(["--max-turns", "7", "serve", "--cwd", str(tmp_path)]) == 0
    assert seen["max_turns"] == 7
    assert seen["ran"] is True
