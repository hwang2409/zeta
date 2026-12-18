"""Read-only validation for wrapper-issued replay-home attestations.

This module performs only validation and never writes attestations, copies
sessions, or opens production stores, settings, telemetry, or TUI code.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

ATTESTATION_FILENAME = ".replay-home-v1.json"
ATTESTATION_VERSION = 1
REPLAY_RUN_ID_ENV = "ZETA_REPLAY_RUN_ID"

_RUN_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_HEAD_RE = re.compile(r"^[0-9a-f]{40}$")
_REQUIRED_KEYS = frozenset({"version", "run_id", "allowed_session_ids"})
_MAX_ATTESTATION_BYTES = 1_048_576


class ReplayAttestationError(ValueError):
    """Raised when replay-home attestation or worktree validation fails."""


@dataclass(frozen=True)
class ReplayAttestation:
    version: int
    run_id: str
    allowed_session_ids: tuple[str, ...]
    home: Path
    session_id: str
    session_dir: Path
    worktree: Path
    head: str
    zeta_file: Path


def validate_session_id(session_id: object) -> str:
    """Validate that a session identifier is a single safe directory name."""
    if (
        not isinstance(session_id, str)
        or session_id in {"", ".", ".."}
        or "/" in session_id
        or "\\" in session_id
        or "\x00" in session_id
        or Path(session_id).parts != (session_id,)
    ):
        raise ReplayAttestationError(
            f"invalid replay session id: {session_id!r}"
        )
    return session_id


def _validate_run_id(value: object, label: str) -> str:
    if not isinstance(value, str) or not _RUN_ID_RE.fullmatch(value):
        raise ReplayAttestationError(
            f"{label} must be 32 lowercase hex characters"
        )
    return value


def _read_attestation_bytes(home_fd: int) -> bytes:
    try:
        att_fd = os.open(
            ATTESTATION_FILENAME,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=home_fd,
        )
    except OSError as exc:
        raise ReplayAttestationError(
            f"missing or unsafe replay attestation {ATTESTATION_FILENAME}: {exc}"
        ) from exc
    try:
        info = os.fstat(att_fd)
        if not stat.S_ISREG(info.st_mode):
            raise ReplayAttestationError(
                f"replay attestation {ATTESTATION_FILENAME} is not a regular file"
            )
        if info.st_nlink != 1:
            raise ReplayAttestationError(
                f"replay attestation {ATTESTATION_FILENAME} must have link count 1"
            )
        if stat.S_IMODE(info.st_mode) & 0o077 != 0:
            raise ReplayAttestationError(
                f"replay attestation {ATTESTATION_FILENAME} must be owner-only (0600)"
            )
        if info.st_uid != os.geteuid():
            raise ReplayAttestationError(
                f"replay attestation {ATTESTATION_FILENAME} is not owned by the current user"
            )
        if info.st_size > _MAX_ATTESTATION_BYTES:
            raise ReplayAttestationError(
                f"replay attestation {ATTESTATION_FILENAME} exceeds size limit"
            )
        with os.fdopen(att_fd, "rb") as handle:
            att_fd = -1
            return handle.read(_MAX_ATTESTATION_BYTES + 1)
    finally:
        if att_fd >= 0:
            os.close(att_fd)


def _parse_attestation(
    raw: bytes, env_run_id: str | None
) -> tuple[int, str, tuple[str, ...]]:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReplayAttestationError(
            f"malformed replay attestation JSON: {exc}"
        ) from exc
    if not isinstance(data, dict) or set(data) != _REQUIRED_KEYS:
        raise ReplayAttestationError(
            "replay attestation must contain exactly version, run_id, and allowed_session_ids"
        )
    version = data["version"]
    if type(version) is not int or version != ATTESTATION_VERSION:
        raise ReplayAttestationError(
            f"unsupported replay attestation version: {version!r}"
        )
    run_id = _validate_run_id(data["run_id"], "attestation run_id")
    env_id = _validate_run_id(env_run_id, REPLAY_RUN_ID_ENV)
    if not hmac.compare_digest(env_id, run_id):
        raise ReplayAttestationError(
            f"{REPLAY_RUN_ID_ENV} does not match attestation run_id"
        )
    allowed_raw = data["allowed_session_ids"]
    if not isinstance(allowed_raw, list) or not allowed_raw:
        raise ReplayAttestationError(
            "attestation allowed_session_ids must be a non-empty list"
        )
    allowed = tuple(validate_session_id(item) for item in allowed_raw)
    if len(set(allowed)) != len(allowed):
        raise ReplayAttestationError(
            "attestation allowed_session_ids must be unique"
        )
    return version, run_id, allowed


def _validate_session_dirs(
    home_fd: int, resolved_home: Path, session_id: str
) -> Path:
    sessions_fd = -1
    session_fd = -1
    try:
        try:
            sessions_fd = os.open(
                "sessions",
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=home_fd,
            )
        except OSError as exc:
            raise ReplayAttestationError(
                f"unsafe or missing sessions directory under replay home: {exc}"
            ) from exc
        try:
            session_fd = os.open(
                session_id,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=sessions_fd,
            )
        except OSError as exc:
            raise ReplayAttestationError(
                f"unsafe or missing replay session directory {session_id!r}: {exc}"
            ) from exc

        sessions_dir = resolved_home / "sessions"
        session_dir = sessions_dir / session_id
        if sessions_dir.is_symlink() or session_dir.is_symlink():
            raise ReplayAttestationError(
                "replay sessions or selected session path must not be a symlink"
            )
        resolved_sessions = sessions_dir.resolve(strict=True)
        resolved_session = session_dir.resolve(strict=True)
        if (
            resolved_sessions != sessions_dir
            or resolved_sessions.parent != resolved_home
            or not resolved_sessions.is_relative_to(resolved_home)
        ):
            raise ReplayAttestationError(
                "replay sessions directory escapes attested home"
            )
        if (
            resolved_session != session_dir
            or resolved_session.parent != resolved_sessions
            or not resolved_session.is_relative_to(resolved_sessions)
            or not resolved_session.is_relative_to(resolved_home)
        ):
            raise ReplayAttestationError(
                "selected replay session escapes attested sessions directory"
            )
        sessions_stat = os.fstat(sessions_fd)
        sessions_lstat = sessions_dir.lstat()
        if (sessions_stat.st_dev, sessions_stat.st_ino) != (
            sessions_lstat.st_dev,
            sessions_lstat.st_ino,
        ):
            raise ReplayAttestationError("replay sessions directory changed")
        session_stat = os.fstat(session_fd)
        session_lstat = session_dir.lstat()
        if (session_stat.st_dev, session_stat.st_ino) != (
            session_lstat.st_dev,
            session_lstat.st_ino,
        ):
            raise ReplayAttestationError("selected replay session directory changed")
        return resolved_session
    finally:
        if session_fd >= 0:
            os.close(session_fd)
        if sessions_fd >= 0:
            os.close(sessions_fd)


def _git(worktree: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(worktree), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        raise ReplayAttestationError(f"git {' '.join(args)} failed: {detail}")
    return result.stdout


def _validate_worktree_and_import(
    worktree: Path, requested_head: str, zeta_file: str | Path | None
) -> tuple[Path, str, Path]:
    if not isinstance(requested_head, str) or not _HEAD_RE.fullmatch(requested_head):
        raise ReplayAttestationError(
            "requested --head must be a 40-character lowercase git commit SHA"
        )
    try:
        resolved_worktree = Path(worktree).resolve(strict=True)
    except OSError as exc:
        raise ReplayAttestationError(
            f"measured worktree does not exist: {worktree}"
        ) from exc
    if not resolved_worktree.is_dir():
        raise ReplayAttestationError(
            f"measured worktree is not a directory: {resolved_worktree}"
        )

    expected_zeta_pkg = resolved_worktree / "src" / "zeta"
    try:
        resolved_zeta_pkg = expected_zeta_pkg.resolve(strict=True)
    except OSError as exc:
        raise ReplayAttestationError(
            f"measured worktree has no src/zeta package: {resolved_worktree}"
        ) from exc

    if zeta_file is None:
        import zeta

        raw_zeta_file = getattr(zeta, "__file__", None)
    else:
        raw_zeta_file = str(zeta_file)
    if not raw_zeta_file:
        raise ReplayAttestationError("imported zeta module has no __file__")
    try:
        resolved_zeta_file = Path(raw_zeta_file).resolve(strict=True)
    except OSError as exc:
        raise ReplayAttestationError(
            f"imported zeta.__file__ does not exist: {raw_zeta_file}"
        ) from exc
    if not resolved_zeta_file.is_relative_to(resolved_zeta_pkg):
        raise ReplayAttestationError(
            f"imported zeta ({resolved_zeta_file}) is outside measured worktree {resolved_zeta_pkg}"
        )

    toplevel = Path(_git(resolved_worktree, "rev-parse", "--show-toplevel").strip()).resolve(
        strict=True
    )
    if toplevel != resolved_worktree:
        raise ReplayAttestationError(
            f"measured worktree {resolved_worktree} is not git toplevel {toplevel}"
        )
    actual_head = _git(resolved_worktree, "rev-parse", "--verify", "HEAD").strip()
    if actual_head != requested_head:
        raise ReplayAttestationError(
            f"worktree HEAD {actual_head} does not match requested --head {requested_head}"
        )
    status_output = _git(resolved_worktree, "status", "--porcelain=v1")
    if status_output.strip():
        raise ReplayAttestationError(
            f"measured worktree is dirty: {resolved_worktree}"
        )
    return resolved_worktree, actual_head, resolved_zeta_file


def validate_replay_home(
    *,
    session_id: str,
    requested_head: str,
    worktree: Path,
    zeta_home: str | Path | None = None,
    env_run_id: str | None = None,
    zeta_file: str | Path | None = None,
) -> ReplayAttestation:
    """Validate replay-home attestation before any production open.

    Enforces:
    1. ZETA_HOME is absolute and resolves to a directory;
    2. .replay-home-v1.json is a regular, owner-only, one-link, non-symlink file
       directly under that home;
    3. version is 1, run_id is 32 lowercase hex, ZETA_REPLAY_RUN_ID matches,
       and allowed_session_ids are unique valid session IDs;
    4. requested session_id is in allowed_session_ids;
    5. $ZETA_HOME/sessions and the selected session are real directories, not
       symlinks, contained below the attested home and its sessions/ directory;
    6. imported zeta.__file__, requested --head, git HEAD, and clean-tree
       status match the measured worktree.
    """
    raw_home = os.environ.get("ZETA_HOME") if zeta_home is None else str(zeta_home)
    if not raw_home:
        raise ReplayAttestationError("ZETA_HOME is not set")
    home_path = Path(raw_home)
    if not home_path.is_absolute():
        raise ReplayAttestationError(f"ZETA_HOME must be absolute: {raw_home!r}")
    try:
        resolved_home = home_path.resolve(strict=True)
    except OSError as exc:
        raise ReplayAttestationError(
            f"ZETA_HOME does not resolve to an existing directory: {raw_home!r}"
        ) from exc

    try:
        home_fd = os.open(
            resolved_home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
    except OSError as exc:
        raise ReplayAttestationError(
            f"ZETA_HOME is not a directory: {resolved_home}"
        ) from exc

    try:
        raw_attestation = _read_attestation_bytes(home_fd)
        effective_env_id = (
            os.environ.get(REPLAY_RUN_ID_ENV) if env_run_id is None else env_run_id
        )
        version, run_id, allowed = _parse_attestation(raw_attestation, effective_env_id)
        checked_sid = validate_session_id(session_id)
        if checked_sid not in allowed:
            raise ReplayAttestationError(
                f"session {checked_sid!r} is not in attestation allowed_session_ids"
            )
        session_dir = _validate_session_dirs(home_fd, resolved_home, checked_sid)
    finally:
        os.close(home_fd)

    resolved_worktree, actual_head, resolved_zeta_file = _validate_worktree_and_import(
        worktree, requested_head, zeta_file
    )
    return ReplayAttestation(
        version=version,
        run_id=run_id,
        allowed_session_ids=allowed,
        home=resolved_home,
        session_id=checked_sid,
        session_dir=session_dir,
        worktree=resolved_worktree,
        head=actual_head,
        zeta_file=resolved_zeta_file,
    )
