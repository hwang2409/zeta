"""Isolate repository pytest sessions before collection and detect home leaks."""

from __future__ import annotations

import json
import os
import pwd
import stat
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import pytest


def _path_snapshot(path: Path) -> tuple[object, ...] | None:
    try:
        metadata = path.lstat()
        content = sha256(path.read_bytes()).digest() if path.is_file() else None
        link_target = path.readlink() if path.is_symlink() else None
    except (FileNotFoundError, OSError):
        return None
    return (
        metadata.st_mode,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
        content,
        link_target,
    )


def _persistence_snapshot(live_home: Path) -> dict[Path, tuple[object, ...]]:
    """Capture marker, inode, metadata, and content for a live-home tree."""

    root = live_home.expanduser().resolve()
    if not root.exists():
        return {}

    snapshot: dict[Path, tuple[object, ...]] = {}
    paths = (root, *root.rglob("*"))
    for path in paths:
        path_snapshot = _path_snapshot(path)
        if path_snapshot is not None:
            snapshot[path.relative_to(root)] = path_snapshot
    return snapshot


def _path_content(path: Path) -> bytes | None:
    try:
        return path.read_bytes() if path.is_file() else None
    except (FileNotFoundError, OSError):
        return None


def _audit_ledger_size(ledger: Path) -> int:
    try:
        return ledger.stat().st_size
    except FileNotFoundError:
        return 0


def _audit_records(ledger: Path, offset: int) -> list[dict[str, object]]:
    try:
        with ledger.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
    except FileNotFoundError:
        return []

    records: list[dict[str, object]] = []
    for line in data.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


@dataclass
class _ExternalDeclaration:
    path: Path
    snapshot: tuple[object, ...] | None
    content: bytes | None
    expected: bytes


class LiveHomeWriteGuard:
    """Detect live-home changes and attribute recorded descendant writes."""

    def __init__(self, live_home: Path, ledger: Path, ownership_token: str) -> None:
        self.live_home = live_home.resolve()
        self._snapshot = MappingProxyType(_persistence_snapshot(self.live_home))
        self._ownership_token = ownership_token
        self._ledger = ledger
        self._ledger_offset = _audit_ledger_size(ledger)
        self._external_declarations: list[_ExternalDeclaration] = []

    def _violations(self) -> set[Path]:
        """Fail closed when a changed path has no attributable mutation."""

        current = _persistence_snapshot(self.live_home)
        changed = {
            path
            for path in self._snapshot.keys() | current.keys()
            if self._snapshot.get(path) != current.get(path)
        }
        if not changed:
            return set()

        records = _audit_records(self._ledger, self._ledger_offset)
        owned_paths: set[Path] = set()
        for record in records:
            path_value = record.get("path")
            if not isinstance(path_value, str):
                continue
            try:
                path = Path(path_value).expanduser().resolve()
                relative = path.relative_to(self.live_home)
            except (OSError, RuntimeError, ValueError):
                continue
            if record.get("ownership_token") == self._ownership_token:
                owned_paths.add(relative)

        violations: set[Path] = set()
        tolerated_parents: set[Path] = set()
        deferred: list[Path] = []
        for path in changed:
            if any(
                recorded_path == path or recorded_path.is_relative_to(path)
                for recorded_path in owned_paths
            ):
                violations.add(self.live_home / path)
                continue
            target = (self.live_home / path).resolve()
            appends = [
                declaration
                for declaration in self._external_declarations
                if declaration.path == target
            ]
            if appends and self._declared_append_chain_matches(
                path, target, current, appends, tolerated_parents
            ):
                continue
            deferred.append(path)
        for path in deferred:
            if path in tolerated_parents and self._only_directory_metadata_changed(
                path, current
            ):
                continue
            violations.add(self.live_home / path)
        return violations

    def _only_directory_metadata_changed(
        self, relative: Path, current: dict[Path, tuple[object, ...]]
    ) -> bool:
        """Tolerate only the timestamp/size churn a declared child creation implies."""

        before = self._snapshot.get(relative)
        after = current.get(relative)
        return (
            before is not None
            and after is not None
            and stat.S_ISDIR(after[0])
            and after[0] == before[0]
            and after[1] == before[1]
            and after[5] == before[5]
            and after[6] == before[6]
        )

    def _declared_append_chain_matches(
        self,
        relative: Path,
        path: Path,
        current: dict[Path, tuple[object, ...]],
        appends: list[_ExternalDeclaration],
        tolerated_parents: set[Path],
    ) -> bool:
        """Match the final content against every declared append, in order."""

        base = appends[0]
        after = current.get(relative)
        if (
            after is None
            or not stat.S_ISREG(after[0])
            or self._snapshot.get(relative) != base.snapshot
        ):
            return False
        after_content = _path_content(path)
        if after_content is None or after[2] != len(after_content):
            return False
        if base.snapshot is None:
            before_content = b""
        else:
            if base.content is None:
                return False
            if after[0] != base.snapshot[0] or after[1] != base.snapshot[1]:
                return False
            before_content = base.content
        expected_final = before_content + b"".join(
            declaration.expected for declaration in appends
        )
        if after_content != expected_final:
            return False
        if base.snapshot is None:
            tolerated_parents.add(relative.parent)
        return True

    def assert_clean(self) -> None:
        violations = self._violations()
        assert not violations, f"tests wrote to live zeta home: {sorted(violations)}"

    def declare_external_append(self, path: Path, expected: bytes) -> None:
        path = path.resolve()
        if not path.is_relative_to(self.live_home):
            raise ValueError("external append must be inside the watched home")
        self._external_declarations.append(
            _ExternalDeclaration(path, _path_snapshot(path), _path_content(path), expected)
        )


_HOME_GUARD = pytest.StashKey[LiveHomeWriteGuard]()
_ISOLATED_HOME = pytest.StashKey[Path]()
_WORKER_FAILURES = pytest.StashKey[list[str]]()


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    cleanup = ExitStack()
    config.add_cleanup(cleanup.close)
    scratch = Path(
        cleanup.enter_context(TemporaryDirectory(prefix="zeta-test-", dir="/tmp"))
    ).resolve()
    homes = {
        "HOME": (scratch / "home").resolve(),
        "ZETA_HOME": (scratch / "zeta").resolve(),
        "TMUX_TMPDIR": (scratch / "tmux").resolve(),
    }
    login_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve(strict=True)
    for name, directory in homes.items():
        if directory.is_relative_to(login_home):
            raise pytest.UsageError(f"{name} resolves inside the login home")
    for directory in homes.values():
        directory.mkdir(mode=0o700)
    live_home, zeta_home = homes["HOME"], homes["ZETA_HOME"]
    guard = LiveHomeWriteGuard(live_home, scratch / "audit.jsonl", uuid.uuid4().hex)
    config.stash[_HOME_GUARD] = guard
    config.stash[_ISOLATED_HOME] = zeta_home
    config.stash[_WORKER_FAILURES] = []

    monkeypatch = cleanup.enter_context(pytest.MonkeyPatch.context())
    for name in tuple(os.environ):
        if name.startswith("ZETA_"):
            monkeypatch.delenv(name)
    for name in (
        "ANTHROPIC_API_KEY",
        "CLAUDE_CONFIG_DIR",
        "CODEX_HOME",
        "EDITOR",
        "VISUAL",
        "WIKI_AGENT_RUNTIME_DIR",
        "TMUX",
        "TMUX_PANE",
    ):
        monkeypatch.delenv(name, raising=False)

    # Toolchain caches belong outside the sentinel, as do all intended writes.
    for name, value in {
        **homes,
        "RUSTUP_HOME": scratch / "rustup",
        "CARGO_HOME": scratch / "cargo",
        "ZETA_TEST_PARENT_PID": os.getpid(),
        "ZETA_TEST_SCRIPTED_PROVIDER": "1",
        "ZETA_TEST_AUDIT_LEDGER": guard._ledger,
        "ZETA_TEST_LIVE_HOME": live_home,
        "ZETA_TEST_OWNERSHIP_TOKEN": guard._ownership_token,
        "ZETA_TEST_TCC_GUARD": "1",
    }.items():
        # test-contract: bootstrap isolate every pytest path and its subprocesses.
        monkeypatch.setenv(name, str(value))
    test_dir = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(test_dir), prepend=os.pathsep)
    run_path(test_dir / "sitecustomize.py")


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error) -> None:
    failure = (getattr(node, "workeroutput", None) or {}).get("home_guard_failure")
    if failure:
        node.config.stash[_WORKER_FAILURES].append(failure)


def pytest_sessionfinish(session: pytest.Session) -> None:
    config = session.config
    failures = config.stash[_WORKER_FAILURES]
    try:
        config.stash[_HOME_GUARD].assert_clean()
        assert os.environ.get("ZETA_HOME") == str(config.stash[_ISOLATED_HOME]), (
            "tests did not restore the isolated ZETA_HOME"
        )
    except AssertionError as exc:
        failures.append(str(exc))
    if failures:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        if hasattr(config, "workeroutput"):
            config.workeroutput["home_guard_failure"] = "\n".join(failures)
        else:
            reporter = config.pluginmanager.get_plugin("terminalreporter")
            if reporter is not None:
                reporter.write_line("\n".join(failures), red=True)


@pytest.fixture(scope="session")
def live_home_write_guard(pytestconfig: pytest.Config) -> LiveHomeWriteGuard:
    return pytestconfig.stash[_HOME_GUARD]


@pytest.fixture
def watch_home(
    live_home_write_guard: LiveHomeWriteGuard, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Path], LiveHomeWriteGuard]:
    def watch(path: Path) -> LiveHomeWriteGuard:
        guard = live_home_write_guard
        watched = LiveHomeWriteGuard(path, guard._ledger, guard._ownership_token)
        monkeypatch.setenv("ZETA_TEST_WATCHED_HOME", str(watched.live_home))
        return watched

    return watch
