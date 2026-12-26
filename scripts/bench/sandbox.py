"""Isolation shared by the benchmark entry points.

One `Sandbox` owns a per-run throwaway root: copied homes, the local provider
stub, scrubbed environments, the network guard, and every spawned process.
Leaving the `with` block (normally, on an exception, or on SIGTERM) stops the
owned processes and removes the root. Imports no zeta code at module load,
so `bench.py` can load it before it re-executes on the measured tree.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

import replay_primitives as _primitives
from replay_attestation import (
    ReplayAttestation,
    ReplayAttestationError,
    validate_replay_home,
)
from replay_primitives import (
    GUARD_SOURCE,
    StubOllama,
    is_credential_name,
    stop_process_group,
)

PERF = Path.home() / ".zeta/scratch/perf"
STUB_MODEL = _primitives.STUB_MODEL
STUB_PROVIDER = _primitives.STUB_PROVIDER
_LoopbackHTTPServer = _primitives._LoopbackHTTPServer
load1 = _primitives.load1
pin_stub_provider = _primitives.pin_stub_provider
summary = _primitives.summary
timed = _primitives.timed
REPLAY_MIN_FREE = 20 * 1024**3
_RUNTIME_LEASE = "runtime.lease"
_SESSION_EXCLUDED = {
    "accounts", "accounts.json", "secrets", "mcp-tokens", "auth.json",
    "credentials.json", "oauth.json", "tokens.json", "anthropic-oauth.json",
    "codex-oauth.json", ".env",
}


@contextlib.contextmanager
def _directory(path: str | Path, parent: int | None = None) -> Iterator[int]:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _regular_file(parent: int, name: str):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise ValueError(f"unsafe replay source file {name!r}: expected one regular link")
    return os.fdopen(fd, "rb")


def _check_space(path: Path) -> None:
    if shutil.disk_usage(path).free < REPLAY_MIN_FREE:
        raise ValueError(f"replay needs at least 20 GiB free on the destination: {path}")


def _copy_file(parent: int, name: str, target: Path, *, optional: bool = False) -> bool:
    try:
        source = _regular_file(parent, name)
    except FileNotFoundError:
        if optional:
            return False
        raise
    with source:
        _check_space(target.parent)
        with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as output:
            shutil.copyfileobj(source, output)
        if os.fstat(source.fileno()).st_nlink != 1:
            raise ValueError(f"source link count changed during replay copy: {name}")
    return True


def _copy_session(
    parent: int, name: str, target: Path, locks: contextlib.ExitStack, skip: frozenset[str] = frozenset()
) -> None:
    folder = locks.enter_context(_directory(name, parent))
    missing_locks = set()
    # Production holds a shared directory lock for store lifetimes and a
    # separate exclusive runtime lease, which can precede the store open.
    try:
        fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for lock_name in (_RUNTIME_LEASE, ".lock"):
            try:
                lock = locks.enter_context(_regular_file(folder, lock_name))
            except FileNotFoundError:
                missing_locks.add(lock_name)
                continue
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError(f"session {target.name} is active or in use; close it before replay") from exc
    _check_space(target.parent)
    target.mkdir(mode=0o700)
    names = set(os.listdir(folder))
    for child in sorted(names - {_RUNTIME_LEASE} - skip):
        if child.lower() in _SESSION_EXCLUDED:
            continue
        info = os.stat(child, dir_fd=folder, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            _copy_session(folder, child, target / child, locks)
        else:
            _copy_file(folder, child, target / child)
    # An opener can create a missing lease before its directory lock is
    # refused. No session data can be written during that window.
    current = set(os.listdir(folder))
    if current != names or current & missing_locks:
        raise ValueError(f"session changed during replay copy: {target.name}")



def _copy_current_memory(project: int, target: Path, paths: contextlib.ExitStack) -> None:
    pointer = target / "memory-current.json"
    if not _copy_file(project, pointer.name, pointer, optional=True):
        # Older projects can have authoritative Markdown rather than versions.
        try:
            memory = paths.enter_context(_directory("memory", project))
        except FileNotFoundError:
            return
        (target / "memory").mkdir(mode=0o700)
        for name in ("brief.md", "state.md", "backlog.md", "changelog.md", "decisions.md"):
            _copy_file(memory, name, target / "memory" / name, optional=True)
        return
    version = json.loads(pointer.read_text())["current"]
    if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{32}", version):
        raise ValueError("invalid current replay project memory version")
    versions = paths.enter_context(_directory("memory-versions", project))
    manifests = paths.enter_context(_directory("versions", versions))
    blobs = paths.enter_context(_directory("blobs", versions))
    target_versions = target / "memory-versions"
    target_versions.mkdir(mode=0o700)
    (target_versions / "versions").mkdir(mode=0o700)
    (target_versions / "blobs").mkdir(mode=0o700)
    manifest = target_versions / "versions" / f"{version}.json"
    _copy_file(manifests, manifest.name, manifest)
    snapshot = json.loads(manifest.read_text())["snapshot"]
    digests = snapshot.values() if isinstance(snapshot, dict) else [snapshot]
    for digest in sorted(set(digests)):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid replay project memory blob digest")
        _copy_file(blobs, digest, target_versions / "blobs" / digest)
    # Only the current context is retained, not historical or unrelated blobs.
    pointer.write_text(json.dumps({"current": version, "history": [version]}))

def _copy_project(root: int, project_id: str, target: Path) -> None:
    with contextlib.ExitStack() as paths:
        try:
            projects = paths.enter_context(_directory("projects", root))
            project = paths.enter_context(_directory(project_id, projects))
        except FileNotFoundError:
            return
        _check_space(target.parent)
        target.mkdir(mode=0o700)
        for name in ("project.json", "AGENTS.md"):
            _copy_file(project, name, target / name, optional=True)
        _copy_current_memory(project, target, paths)


def copy_replay_home(
    source_home: Path, home: Path, session_ids: list[str], *, children: bool = True
) -> None:
    """Populate a new caller-owned home; the caller must already own cleanup.

    With `children=False` each session's child-agent tree (`agents/`) is left out.
    """
    from zeta.session_incarnation import LOCAL_NAMES, create_incarnation

    if not session_ids or any(
        sid in {"", ".", ".."} or Path(sid).parts != (sid,) or "\x00" in sid
        for sid in session_ids
    ):
        raise ValueError("replay requires explicit session IDs, not paths")
    _check_space(home.parent)
    home.mkdir(mode=0o700)
    (home / "sessions").mkdir(mode=0o700)
    (home / "projects").mkdir(mode=0o700)
    with _directory(source_home) as root, _directory("sessions", root) as sessions:
        _copy_file(root, "storage-format.json", home / "storage-format.json", optional=True)
        projects = set()
        for sid in dict.fromkeys(session_ids):
            target = home / "sessions" / sid
            with contextlib.ExitStack() as locks:
                skip = LOCAL_NAMES if children else LOCAL_NAMES | {"agents"}
                _copy_session(sessions, sid, target, locks, skip)
                create_incarnation(target)
            project = json.loads((target / "meta.json").read_text()).get("project_id")
            if project is not None:
                if not isinstance(project, str) or not re.fullmatch(r"p_[0-9a-f]{32}", project):
                    raise ValueError(f"invalid project ID in copied session {sid}")
                projects.add(project)
        for project in sorted(projects):
            _copy_project(root, project, home / "projects" / project)
    for path in home.rglob("*"):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) and (
            not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        ):
            raise ValueError(f"unsafe replay destination {path}: expected one regular link")


def adopt_replay_session(session_id: str, *, worktree: Path, head: str) -> ReplayAttestation:
    """Prepare one session of the wrapper-attested `$ZETA_HOME` in place.

    Raises ReplayAttestationError unless `replay_session.py` attested this home
    for `session_id` and the measured worktree is clean at `head`. Makes no copy:
    the wrapper owns the copy and deletes it at exit. Receipts that name the
    source session are pointed at the replay copy, so no probe reads the real
    home, and the session is pinned to the local provider stub.
    """
    attestation = validate_replay_home(
        session_id=session_id, requested_head=head, worktree=worktree
    )
    session = attestation.session_dir
    source = os.environ.get("ZETA_REPLAY_SOURCE_HOME")
    for root in (Path.home() / ".zeta", *([Path(source)] if source else [])):
        if attestation.home.is_relative_to(root.resolve()):
            raise ReplayAttestationError(f"replay home is inside a source home: {root}")
    if source:
        old = str(Path(source) / "sessions" / session_id).encode()
        new = str(session).encode()
        for name in ("conversation.jsonl", "session_state.json"):
            for path in session.rglob(name):
                raw = path.read_bytes()
                if old in raw:
                    path.write_bytes(raw.replace(old, new))
    pin_stub_provider(session)
    return attestation


class RowCut:
    """Cut one session transcript in place at a row fraction.

    In-place cuts only shrink: order fractions from largest to smallest. A cut
    at the current fraction drops rows a probe appended since the last cut.
    Derived indexes are deleted unless `keep_index`, since they would describe
    removed rows.
    """

    def __init__(self, session: Path) -> None:
        self.session = session
        self.path = session / "conversation.jsonl"
        raw = self.path.read_bytes()
        self.ends: list[int] = []
        index = raw.find(b"\n")
        while index >= 0:
            self.ends.append(index + 1)
            index = raw.find(b"\n", index + 1)
        self.floor = len(self.ends)

    def cut(self, fraction: float, *, keep_index: bool = False) -> None:
        keep = max(1, int(len(self.ends) * fraction))
        if keep > self.floor:
            raise ValueError("in-place cuts only shrink; order fractions from largest")
        if self.path.stat().st_size < self.ends[keep - 1]:
            raise ValueError(f"{self.path} shrank below the cut")
        os.truncate(self.path, self.ends[keep - 1])
        self.floor = keep
        if not keep_index:
            for path in self.session.rglob("*.sqlite*"):
                path.unlink(missing_ok=True)


class Sandbox:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.processes: list[subprocess.Popen[Any]] = []
        self.stub: StubOllama | None = None

    def __enter__(self) -> Self:
        # The root exists only inside the with block: __exit__ does not run when
        # __enter__ raises, so setup failures clean up here.
        PERF.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix=f"{self.prefix}-", dir=PERF))
        self.guard_log = self.root / "network-guard.log"
        self.site = self.root / "site"
        try:
            self.site.mkdir()
            # External timeouts (lockf, kill) send SIGTERM; make it run the cleanup.
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
            self.stub = StubOllama()
            env = self.env()
            os.environ.clear()
            os.environ.update(env)
            exec(GUARD_SOURCE, {})  # noqa: S102 - the guard is this module's own code
            self.write_sitecustomize("")
        except BaseException:
            self._cleanup()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        violations = self._cleanup()
        if violations:
            raise SystemExit(f"network guard refused non-local access:\n{violations}")

    def _cleanup(self) -> str:
        """Stop owned processes and the stub, remove the root; return guard refusals."""
        try:
            for process in self.processes:
                self.stop(process)
            if self.stub is not None:
                self.stub.close()
        finally:
            violations = self.guard_log.read_text() if self.guard_log.exists() else ""
            shutil.rmtree(self.root)
        return violations

    def env(self, home: Path | None = None, **extra: str) -> dict[str, str]:
        """The process environment without credential sources, pinned to the stub."""
        env = {k: v for k, v in os.environ.items() if not is_credential_name(k)}
        env.update(
            # Nonexistent paths: Codex/Claude bootstrap finds no file and, with
            # CLAUDE_CONFIG_DIR set, never falls back to the keychain.
            CODEX_HOME=str(self.root / "no-codex"),
            CLAUDE_CONFIG_DIR=str(self.root / "no-claude"),
            ZETA_OLLAMA_BASE_URL=self.stub_url,
            ZETA_BENCH_GUARD_LOG=str(self.guard_log),
        )
        if home is not None:
            env.update(ZETA_HOME=str(home), ZETA_ACCOUNT_HOME=str(home))
        env.update(extra)
        return env

    @property
    def stub_url(self) -> str:
        assert self.stub is not None
        return self.stub.url

    def use_home(self, home: Path) -> None:
        """Point in-process zeta code at a copied home."""
        os.environ.update(ZETA_HOME=str(home), ZETA_ACCOUNT_HOME=str(home))

    def write_sitecustomize(self, extra: str) -> None:
        """Every child gets the guard; `extra` adds code after it (e.g. a profiler)."""
        (self.site / "sitecustomize.py").write_text(GUARD_SOURCE + extra)

    def check_stubbed(self, home: Path) -> None:
        """Fail before any probe if a copied session could pick a real provider."""
        for meta_path in (home / "sessions").glob("*/meta.json"):
            provider = json.loads(meta_path.read_text()).get("provider")
            if provider != STUB_PROVIDER:
                raise SystemExit(f"{meta_path}: provider {provider!r} is not the stub")
        host = urlsplit(os.environ.get("ZETA_OLLAMA_BASE_URL", "")).hostname
        if host != "127.0.0.1":
            raise SystemExit(f"ollama base url host {host!r} is not 127.0.0.1")

    def spawn(self, argv: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        """Start an owned child in its own process group; the sandbox stops it."""
        process = subprocess.Popen(argv, start_new_session=True, **kwargs)
        self.processes.append(process)
        return process

    @staticmethod
    def stop(process: subprocess.Popen[Any]) -> None:
        """SIGTERM the group, wait, then SIGKILL what is left of it and wait again."""
        stop_process_group(process)
