"""SSH transport for remote session and memory publication."""

from __future__ import annotations

import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO
from urllib.parse import unquote, urlparse

from .. import memory_migration_plan, project_schema, storage_format
from ..core import session_operation, session_publication, session_tree_budget
from ..core.process_env import subprocess_env
from ..core.session_files import (
    GENERATION_DOMAIN,
    REFERENCES_DOMAIN,
    SESSION_REFERENCE_GENERATION,
    SessionError,
    quarantine_path,
    reservation_path,
)
from ..locking import (
    _CREATE_RACE_RETRIES,
    RETENTION_HOME_ID,
    domain_lock_name,
    open_created,
)
from ..mesh_status import bootstrap
from ..session_incarnation import LOCAL_NAMES, remote_publication_source
from ..storage_format import (
    ACCEPTED_KEY_SETS,
    FEATURE_EPOCHS,
    GATED_HOME_PATHS,
    StorageFeature,
    writer_epoch,
)
from . import (
    RETENTION_PIN_FILENAME,
    RemoteSyncError,
    _append_resume_hint,
    _copy_tree,
    _directory_digest,
    _make_manifest,
    _read_manifest,
    _rewrite_cwd,
    _safe_component,
    _snapshot_reference_ids,
    _transfer_paths,
    _tree_state,
    _write_json,
    operation,
    project_publish,
)
from .errors import RemoteSessionPendingError
from .project_publish import PreparedTransfer, prepare_project_transfer

_HOST = re.compile(r"[A-Za-z0-9_.@-]+\Z")
DEFAULT_MAX_ARCHIVE_BYTES = 1 << 30
DEFAULT_MAX_ARCHIVE_MEMBERS = 200_000

# Remote Python need not have zeta installed: ship the local first-open owner itself.
# Shipped to remote hosts: Python 3.8 stdlib only (Ubuntu 20.04 /usr/bin/python3).
_REMOTE_LEASE_HOME = "\n".join(
    inspect.getsource(function)
    for function in (
        storage_format._home_has_gated_state,
        storage_format._say_waiting,
        storage_format._wait_for_bootstrap,
        storage_format._publish_format_file,
        storage_format._publish_manifest,
        bootstrap.empty_receivers,
        storage_format._initialize_fresh_mesh_status,
        storage_format._lease_home,
        storage_format._missing_manifest_text,
    )
)


_REMOTE_OPEN_CREATED = f"\n_CREATE_RACE_RETRIES = {_CREATE_RACE_RETRIES}\n{inspect.getsource(open_created)}\n"


_REMOTE_WRITER_EPOCH = rf'''
import contextlib, fcntl, json, os, pathlib, secrets, stat, sys, time
from pathlib import Path
from datetime import datetime, timezone
_PROJECT_LOCKS_FEATURE_EPOCH = {FEATURE_EPOCHS[StorageFeature.PROJECT_LOCKS]}
_SESSION_INCARNATION_EPOCH = {FEATURE_EPOCHS[StorageFeature.SESSION_INCARNATION]}
_WRITER_EPOCH = WRITER_EPOCH = {writer_epoch()}
_MESH_STATUS_EPOCH = {storage_format._MESH_STATUS_EPOCH}
_ROOT_AUTHORIZATION_EPOCH = {storage_format.ROOT_AUTHORIZATION_EPOCH}
FENCE = {bootstrap.FENCE!r}
RECEIVERS = {bootstrap.RECEIVERS!r}
EMPTY_HEAD = {bootstrap.EMPTY_HEAD!r}
GATED_HOME_PATHS = {GATED_HOME_PATHS!r}
_MANIFEST = {storage_format._MANIFEST!r}
_BOOTSTRAP_WAIT_SECONDS = {storage_format._BOOTSTRAP_WAIT_SECONDS!r}
_BOOTSTRAP_NOTICE_SECONDS = {storage_format._BOOTSTRAP_NOTICE_SECONDS!r}
_LEASE = None
NOTICE_SINK = None

def _reject(reason): print(f"zeta-remote: {{reason}}", file=sys.stderr); sys.exit(46)

def _epoch_fail(reason): print(f"zeta-remote: {{reason}}", file=sys.stderr); sys.exit(53)

{_REMOTE_LEASE_HOME}
{_REMOTE_OPEN_CREATED}

def _require_remote_root_writer(home_fd):
    # The standalone writer cannot validate provisioned v2 authority without
    # zeta. It can continue to write homes that have never configured authority.
    try:
        try:
            mesh = os.open("mesh", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=home_fd)
        except FileNotFoundError:
            return
        try:
            for name in ("authority-upgrade.v1.json", "authority.json"):
                try:
                    os.stat(name, dir_fd=mesh, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                _epoch_fail("root_migration_incomplete" if name != "authority.json"
                            else "epoch-28 authority requires a zeta writer on the remote host")
        finally:
            os.close(mesh)
    except OSError:
        _epoch_fail("root_migration_incomplete")

def _writer_epoch(home):
    # storage_format.open_writer's lease: bootstrap only an empty home, then
    # retain a shared stored-format lease for the life of this program.
    global _LEASE
    if _LEASE is not None: return _LEASE[1]
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        home_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        lock_fd = open_created({storage_format._LOCK!r}, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=home_fd)
    except OSError: _epoch_fail("cannot open the remote stored-format lock")
    try:
        reason = _lease_home(lock_fd, home, home_fd)
        if reason == "busy": _epoch_fail("another process is initializing the remote home")
        if reason: _epoch_fail(f"{{_missing_manifest_text(home)}} on the remote host, with ZETA_HOME set to that path")
        with os.fdopen(os.open(_MANIFEST, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=home_fd)) as stream:
            manifest = json.load(stream)
        if type(manifest) is not dict or set(manifest) != {{"writer_epoch"}}: _epoch_fail("remote stored-format manifest is invalid")
        epoch = manifest.get("writer_epoch")
        if type(epoch) is not int or epoch < 1 or epoch > _WRITER_EPOCH: _epoch_fail(f"remote stored-format epoch {{epoch!r}} is unsupported (this zeta writes epoch {{_WRITER_EPOCH}})")
        if epoch >= _ROOT_AUTHORIZATION_EPOCH:
            _require_remote_root_writer(home_fd)
    except (OSError, ValueError):
        os.close(lock_fd); _epoch_fail("remote stored-format manifest is unreadable")
    finally:
        os.close(home_fd)
    _LEASE = (lock_fd, epoch)
    return epoch
'''


# Remote Python need not have zeta installed; ship the same retry policy with it.
_PROJECT_AUTHORITY = _REMOTE_WRITER_EPOCH + r'''
def _lock_file(directory_fd, name, operation):
    try:
        fd = open_created(name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd)
    except OSError as exc:
        _reject(f"lock {name}: cannot open ({exc.strerror})")
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        _reject(f"lock {name}: not a regular single-link file")
    os.fchmod(fd, 0o600)
    try:
        fcntl.flock(fd, operation)
    except BlockingIOError:
        os.close(fd)
        sys.exit(52)
    return fd

def _validate_project(project_fd, ident):
    try:
        record_fd = os.open("project.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=project_fd)
        with os.fdopen(record_fd) as stream:
            record = json.load(stream)
    except (OSError, ValueError):
        sys.exit(44)
    if record.get("project_id") != ident:
        _reject(f"projects/{ident}/project.json: project_id does not match")

def _project_fd(projects_fd, ident):
    try:
        fd = os.open(ident, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=projects_fd)
    except OSError:
        sys.exit(44)
    _validate_project(fd, ident)
    return fd

@contextlib.contextmanager
def _project_authority(home, ident, *, identity, exclusive, nonblocking=False):
    epoch = _writer_epoch(home)
    try:
        projects_fd = os.open(home / "projects", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        sys.exit(44)
    project_fd = None
    lock_fd = None
    try:
        project_locks_enabled = epoch >= _PROJECT_LOCKS_FEATURE_EPOCH
        legacy = not project_locks_enabled
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        if nonblocking:
            operation |= fcntl.LOCK_NB
        if legacy or identity:
            lock_fd = _lock_file(projects_fd, ".lock", operation)
            if not identity:
                project_fd = _project_fd(projects_fd, ident)
        else:
            project_fd = _project_fd(projects_fd, ident)
            lock_fd = _lock_file(project_fd, ".memory.lock", operation)
            _validate_project(project_fd, ident)
        yield projects_fd if identity else project_fd
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        if project_fd is not None:
            os.close(project_fd)
        os.close(projects_fd)

class ProjectRegistry:
    def __init__(self, projects):
        self.projects = pathlib.Path(projects)
    def _identity_write(self, *, operation="identity_write"):
        return _project_authority(
            self.projects.parent, "", identity=True, exclusive=True
        )
    def _project_lock(self, project_id, domain, *, exclusive):
        if domain != "memory":
            raise ValueError("generated publisher supports memory only")
        return _project_authority(
            self.projects.parent,
            project_id,
            identity=False,
            exclusive=exclusive,
        )
'''


_PROJECT_FETCH_SCRIPT = _PROJECT_AUTHORITY + r'''
import tarfile
home = pathlib.Path(sys.argv[1]).expanduser().resolve()
ident = sys.argv[2]
if pathlib.Path(ident).parts != (ident,): sys.exit(45)
root = home / "projects" / ident
with _project_authority(home, ident, identity=False, exclusive=False, nonblocking=True):
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for path in [root, *sorted(root.rglob("*"))]:
            relative = path.relative_to(root)
            if path.is_symlink(): _reject(f"{path.relative_to(home)}: symlink in project")
            if path.name in {".lock", ".memory.lock", ".sessions.lock", ".spill.lock", "runtime.lease"}: continue
            if path.is_dir() or path.is_file():
                archive.add(path, arcname=str(pathlib.Path("payload") / relative), recursive=False)
            else: _reject(f"{path.relative_to(home)}: not a file or directory")
'''

_IDENTITY_SCRIPT = r'''
import fcntl, os, pathlib, secrets, sys, tempfile
path = pathlib.Path(os.path.expanduser(sys.argv[1])) / ".machine-id"
path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
lock_path = path.with_name(path.name + ".lock")
lock_path.touch(mode=0o600, exist_ok=True)
lock_path.chmod(0o600)
with lock_path.open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        value = path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        value = ""
    if len(value) != 32 or any(character not in "0123456789abcdef" for character in value):
        value = secrets.token_hex(16)
        fd, temporary_name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
        temporary = pathlib.Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="ascii") as output:
                output.write(value + "\n")
            temporary.chmod(0o600)
            current = path.read_text(encoding="ascii").strip() if path.exists() else ""
            if len(current) == 32 and all(character in "0123456789abcdef" for character in current):
                value = current
            else:
                os.replace(temporary, path)
                value = path.read_text(encoding="ascii").strip()
        finally:
            temporary.unlink(missing_ok=True)
    elif path.stat().st_mode & 0o777 != 0o600:
        path.chmod(0o600)
print(value, end="")
'''

# The remote session install shares the local SessionReferenceGate semantics:
# only at the SESSION_RETENTION feature epoch it takes the shared "references"
# authority (RETENTION_HOME_ID), rejects a destination or referenced id that
# retention is deleting, bumps the durable generation, and holds the lock
# across the rename. Below the feature epoch it is a passthrough.
#
# Every protocol value below is formatted from the real local modules so the
# remote script cannot drift from the gate it mirrors: the generation filename,
# the domain lock-file name, and the reservation/quarantine path rule (the
# "{ident}" placeholder is filled at remote runtime by str.format).
_RESERVATION_RELATIVE = reservation_path(Path(), "{ident}").as_posix()
_QUARANTINE_RELATIVE = quarantine_path(Path(), "{ident}").as_posix()
_SESSION_REFERENCE_GATE = "from __future__ import annotations\n" + _REMOTE_WRITER_EPOCH + rf'''
_SESSION_RETENTION_EPOCH = {FEATURE_EPOCHS[StorageFeature.SESSION_RETENTION]}
_GENERATION_NAME = {SESSION_REFERENCE_GENERATION!r}
_REFERENCE_LOCK_NAME = {domain_lock_name(RETENTION_HOME_ID, REFERENCES_DOMAIN)!r}
_GENERATION_LOCK_NAME = {domain_lock_name(RETENTION_HOME_ID, GENERATION_DOMAIN)!r}
_RETENTION_PIN_FILENAME = {RETENTION_PIN_FILENAME!r}
_RESERVATION_RELATIVE = {_RESERVATION_RELATIVE!r}
_QUARANTINE_RELATIVE = {_QUARANTINE_RELATIVE!r}

def _reference_unavailable(ident):
    print(f"session reference unavailable: {{ident}} is being deleted", file=sys.stderr)
    sys.exit(54)

def _validate_reference_ids(home, ids):
    for ident in ids:
        if not ident or ident in {{".", ".."}} or "/" in ident or "\x00" in ident:
            _reject(f"session reference id is not one path component: {{ident!r}}")
        reservation = home / _RESERVATION_RELATIVE.format(ident=ident)
        quarantined = home / _QUARANTINE_RELATIVE.format(ident=ident)
        if reservation.exists() or quarantined.exists():
            _reference_unavailable(ident)

def _bump_generation(home, lock_dir_fd):
    fd = open_created(_GENERATION_LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=lock_dir_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            _reject("session reference authority is unsafe")
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            _bump_generation_locked(home)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

def _bump_generation_locked(home):
    path = home / _GENERATION_NAME
    try:
        raw = path.read_text(encoding="ascii")
    except FileNotFoundError:
        value = 0
    else:
        if not raw.endswith("\n") or not raw[:-1].isdigit():
            _reject("session reference generation is malformed")
        value = int(raw[:-1])
        if value > 2**63 - 2:
            _reject("session reference generation is out of range")
    value += 1
    temporary = path.with_name(f".{{path.name}}.{{secrets.token_hex(16)}}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        try:
            os.write(fd, f"{{value}}\n".encode("ascii"))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    directory_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)

@contextlib.contextmanager
def _reference_gate(home, ids, *, nonblocking=False):
    if _writer_epoch(home) < _SESSION_RETENTION_EPOCH:
        yield lambda: None
        return
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    home_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try: os.mkdir(".domain-locks", mode=0o700, dir_fd=home_fd)
        except FileExistsError: pass
        lock_dir_fd = os.open(".domain-locks", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=home_fd)
        try:
            lock_name = _REFERENCE_LOCK_NAME
            fd = open_created(lock_name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=lock_dir_fd)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    _reject("session reference authority is unsafe")
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | (fcntl.LOCK_NB if nonblocking else 0))
                except BlockingIOError:
                    sys.exit(56)
                try:
                    _validate_reference_ids(home, ids)
                    yield lambda: _bump_generation(home, lock_dir_fd)
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        finally:
            os.close(lock_dir_fd)
    finally:
        os.close(home_fd)
'''


_REMOTE_PUBLICATION = (
    f"\nSESSION_PUBLICATION_ROOT = {session_publication.SESSION_PUBLICATION_ROOT!r}\n"
    f"SESSION_PUBLICATION_STRIPES = {session_publication.SESSION_PUBLICATION_STRIPES}\n"
    "import hashlib, re\nfrom contextlib import ExitStack\n"
    + "\n".join(inspect.getsource(fn) for fn in (
        session_publication.stripe_index, session_publication._check_entry, session_publication.lock_stripes,
    ))
    + r'''
@contextlib.contextmanager
def _publication(home, ident, referenced=(), *, exporting=False):
    try: index = stripe_index(ident)
    except ValueError: sys.exit(45)
    with _reference_gate(home, (ident, *referenced), nonblocking=exporting) as mark_installed:
        with ExitStack() as owner:
            try: lock_stripes(home, (index,), owner)
            except BlockingIOError: sys.exit(56)
            except OSError: _reject("session publication authority is unsafe or unavailable")
            yield mark_installed


def _session_paths(root):
    for path in sorted(root.rglob("*")):
        if SESSION_PUBLICATION_ROOT not in path.relative_to(root).parts:
            yield path
'''
)

_REMOTE_OPERATION = (
    "\nfrom dataclasses import asdict, dataclass\n"
    f"\nOPERATION_FILE = {session_operation.OPERATION_FILE!r}\n"
    f"MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES = {session_operation.MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES}\n"
    f"_OPERATION_EPOCH = {FEATURE_EPOCHS[StorageFeature.IDEMPOTENT_NEW_SESSION]}\n"
    f"_WINDOW = {session_operation._WINDOW!r}\n"
    + "_ARTIFACT_KEYS = {" + ", ".join(
        f"{version}: frozenset({sorted(keys)!r})" for version, keys in session_operation._ARTIFACT_KEYS.items()
    ) + "}\n"
    + "".join(f"{name} = frozenset({sorted(getattr(session_operation, name))!r})\n"
              for name in ("_SETTINGS_KEYS", "_SETTINGS_V2", "_BUDGET_KEYS"))
    + f"_MAX_LIMIT = {session_tree_budget._MAX_LIMIT}\n"
    f"RESIDENT_ASSIGNMENT_LIMIT = {session_tree_budget.RESIDENT_ASSIGNMENT_LIMIT}\n"
    + "\n".join(inspect.getsource(fn) for fn in (
        SessionError, session_tree_budget.BudgetError, session_tree_budget._count,
        session_tree_budget._invalid, session_tree_budget._object,
        session_tree_budget._window_policy_parts, session_tree_budget._validate_window_policy,
    ))
    # Remote Python 3.8 supports dataclasses, but not their slots option.
    + "\n".join(inspect.getsource(cls).replace("@dataclass(frozen=True, slots=True)", "@dataclass(frozen=True)")
                for cls in (session_tree_budget.BudgetWindowPolicy, session_tree_budget.BudgetCounters,
                            session_tree_budget.BudgetLimits))
    + "\n".join(inspect.getsource(fn) for fn in (
        session_tree_budget._validate_resident_config,
        session_operation._canonical, session_operation._parse_operation_window,
        session_operation._decode_operation, session_operation._read_operation,
    ))
    + f"\nRESIDENT_LIMITS = {session_tree_budget.RESIDENT_LIMITS!r}\n"
    f"RESIDENT_WINDOW_POLICY = {session_tree_budget.RESIDENT_WINDOW_POLICY!r}\n"
    + r'''
def _check_operation(home, ident, fd, *, exporting=False):
    try:
        observed = _read_operation(fd)
    except (OSError, ValueError, RecursionError):
        _reject("invalid or unsafe session operation record")
    if observed is None:
        return None
    artifact, info, data = observed
    if _writer_epoch(home) < _OPERATION_EPOCH or artifact["operation_digest"][:32] != ident:
        _reject("incompatible session operation record")
    if artifact["initial_settings_state"] != "complete":
        if exporting:
            sys.exit(55)
        _reject("cannot install a pending session operation")
    return info.st_dev, info.st_ino, hashlib.sha256(data).digest()
'''
)

_SESSION_FETCH_SCRIPT = (
    _SESSION_REFERENCE_GATE + _REMOTE_PUBLICATION + _REMOTE_OPERATION
    + f"\n_LOCAL_NAMES = {sorted(LOCAL_NAMES)!r}\n"
) + r'''
import tarfile
home = pathlib.Path(sys.argv[1]).expanduser().resolve()
ident = sys.argv[2]


with _publication(home, ident, exporting=True), ExitStack() as held:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        parent = os.open(home / "sessions", flags)
        held.callback(os.close, parent)
        fd = os.open(ident, flags, dir_fd=parent)
        held.callback(os.close, fd)
    except FileNotFoundError:
        sys.exit(44)
    try: fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError: sys.exit(56)
    def prove_generation():
        info = os.fstat(fd)
        entry = os.stat(ident, dir_fd=parent, follow_symlinks=False)
        if (info.st_nlink == 0 or not os.path.samestat(info, entry)
                or not os.path.samestat(info, root.lstat())): sys.exit(56)
    root = home / "sessions" / ident
    prove_generation()
    operation = _check_operation(home, ident, fd, exporting=True)
    if operation is not None: os.fsync(fd)
    locks = [root / ".lock", *(path for path in _session_paths(root) if path.name == ".lock" and path.parent != root)]
    for path in locks:
        try: lock = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError: continue
        held.callback(os.close, lock)
        info = os.fstat(lock)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1: _reject("unsafe session append lock")
        fcntl.flock(lock, fcntl.LOCK_EX)
    prove_generation()
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for path in [root, *_session_paths(root)]:
            relative = path.relative_to(root)
            if path.name in _LOCAL_NAMES or path == root / _RETENTION_PIN_FILENAME: continue
            if path.is_symlink(): _reject(f"{path.relative_to(home)}: symlink in session")
            if path.name in {".lock", ".spill.lock", "runtime.lease"}: continue
            if path.is_dir() or path.is_file():
                archive.add(path, arcname=str(pathlib.Path("payload") / relative), recursive=False)
            else: _reject(f"{path.relative_to(home)}: not a file or directory")
        prove_generation()
        if _check_operation(home, ident, fd, exporting=True) != operation: sys.exit(56)
    sys.stdout.buffer.flush()
'''


_REMOTE_INSTALL_AUTHORITY = (
    f"\n_MESH_EPOCH = {operation._MESH_EPOCH!r}\n"
    f"_MAX_BYTES = {operation._MAX_BYTES!r}\n_SIDECAR = {operation._SIDECAR!r}\n"
    + "\n".join(inspect.getsource(fn) for fn in (
        operation.RemoteOperationRefusal, operation._authority_present,
        operation._reject_dual_ledger, operation._install_guard,
    ))
    + r'''
@contextlib.contextmanager
def _install_authority(home, ident, staging):
    try:
        with _install_guard(home, _writer_epoch(home), staging):
            yield
    except RemoteOperationRefusal as exc:
        _reject(str(exc))
'''
)


_SESSION_INSTALL_BODY = r'''
import hashlib, shutil, tarfile, tempfile
home = pathlib.Path(sys.argv[1]).expanduser().resolve()
ident, expected = sys.argv[2], sys.argv[3]
max_members, max_bytes = int(sys.argv[4]), int(sys.argv[5])
referenced = tuple(json.loads(sys.argv[6]))
if pathlib.Path(ident).parts != (ident,): sys.exit(45)
try: stripe_index(ident)
except ValueError: sys.exit(45)
_writer_epoch(home)
parent = home / "sessions"; parent.mkdir(parents=True, exist_ok=True, mode=0o700)
destination = parent / ident
def digest(root):
    value = hashlib.sha256()
    if not root.exists(): return "missing"
    for path in _session_paths(root):
        if path.name in LOCAL_NAMES or path == root / _RETENTION_PIN_FILENAME:
            continue
        if path.is_symlink(): _reject(f"{path.relative_to(home)}: symlink in session")
        if path.is_file() and path.name not in {".lock", ".memory.lock", ".sessions.lock", ".spill.lock", "runtime.lease"}:
            value.update(path.relative_to(root).as_posix().encode() + b"\0")
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024): value.update(chunk)
    return value.hexdigest()
with tempfile.TemporaryDirectory(prefix=f".{ident}.incoming-", dir=parent) as temporary:
    staging = pathlib.Path(temporary) / ident
    staging.mkdir(mode=0o700)
    members = declared = extracted = 0
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        for member in archive:
            members += 1
            if members > max_members: sys.exit(49)
            if member.size < 0: _reject(f"archive member {member.name}: negative size")
            declared += member.size
            if declared > max_bytes: sys.exit(50)
            if shutil.disk_usage(parent).free < declared - extracted: sys.exit(51)
            parts = pathlib.PurePosixPath(member.name).parts
            if not parts or parts[0] != "payload" or any(p in {"", ".", ".."} for p in parts) or member.issym() or member.islnk(): _reject(f"archive member {member.name}: unsafe path or link")
            target = staging.joinpath(*parts[1:])
            if target.name in LOCAL_NAMES: _reject("archive includes local session identity")
            if target.name == "runtime.lease" or SESSION_PUBLICATION_ROOT in parts: _reject(f"archive member {member.name}: runtime lease")
            if member.isdir(): target.mkdir(parents=True, exist_ok=True, mode=0o700)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                source = archive.extractfile(member)
                if source is None: _reject(f"archive member {member.name}: unreadable")
                with target.open("wb") as output:
                    remaining = member.size
                    while remaining:
                        chunk = source.read(min(1024 * 1024, remaining))
                        if not chunk: _reject(f"archive member {member.name}: truncated")
                        extracted += len(chunk); remaining -= len(chunk)
                        if extracted > max_bytes: sys.exit(50)
                        output.write(chunk)
                    if source.read(1): sys.exit(50)
                target.chmod(0o600)
                # Retention age is transcript mtime; a copy must not reset it.
                try: os.utime(target, (member.mtime, member.mtime))
                except (OverflowError, ValueError): _reject(f"archive member {member.name}: invalid mtime")
            else: _reject(f"archive member {member.name}: not a file or directory")
    staged_fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try: _check_operation(home, ident, staged_fd)
    finally: os.close(staged_fd)
    manifest = json.loads((staging / "transfer.json").read_text())
    resume_cwd = pathlib.Path(manifest.get("resume_cwd", ""))
    expected_cwd = home / "remote-workspaces" / ident
    if resume_cwd != expected_cwd: _reject("transfer.json: resume_cwd does not match the remote workspace")
    with _install_authority(home, ident, staging), _publication(home, ident, referenced) as mark_installed, ExitStack() as held:
        if os.path.lexists(destination):
            lease = os.open(destination, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            held.callback(os.close, lease)
            try: fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: sys.exit(48)
            if not os.path.samestat(os.fstat(lease), destination.lstat()): sys.exit(56)
        if expected != digest(destination): sys.exit(47)
        expected_cwd.mkdir(parents=True, exist_ok=True, mode=0o700)
        pin = destination / _RETENTION_PIN_FILENAME
        # Keep this fail-closed rule identical to _preserve_retention_pin():
        # lexists plus lstat rejects symlinks, non-regular files, and links.
        if os.path.lexists(pin):
            info = os.lstat(pin)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                _reject(
                    "destination retention pin is not a regular single-link file"
                )
            copied_pin = staging / _RETENTION_PIN_FILENAME
            shutil.copyfile(pin, copied_pin)
            copied_pin.chmod(0o600)
            with copied_pin.open("rb") as stream: os.fsync(stream.fileno())
        def _fsync_directory(path):
            directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(directory_fd)
            finally: os.close(directory_fd)
        if _writer_epoch(home) >= _SESSION_INCARNATION_EPOCH: create_incarnation(staging)
        backup = parent / f".{ident}.replaced-{os.getpid()}"
        if backup.exists(): shutil.rmtree(backup)
        mark_installed()
        installed = False
        try:
            if destination.exists():
                destination.rename(backup)
                _fsync_directory(parent)
            staging.rename(destination)
            installed = True
            _fsync_directory(parent)
        except BaseException:
            if installed:
                destination.rename(staging)
            if backup.exists():
                backup.rename(destination)
            _fsync_directory(parent)
            raise
        if backup.exists(): shutil.rmtree(backup)
'''


_SESSION_INSTALL_SCRIPT = (
    _SESSION_REFERENCE_GATE + remote_publication_source() + _REMOTE_PUBLICATION + _REMOTE_OPERATION
    + _REMOTE_INSTALL_AUTHORITY + _SESSION_INSTALL_BODY
)


_PROJECT_INSTALL_WRAPPER = r"""
import sys, tarfile, tempfile
home = Path(sys.argv[1]).expanduser().resolve()
ident, expected, transfer = sys.argv[2], sys.argv[3], sys.argv[4]
max_members, max_bytes = int(sys.argv[5]), int(sys.argv[6])
if Path(ident).parts != (ident,): sys.exit(45)
home.mkdir(parents=True, exist_ok=True, mode=0o700)
_writer_epoch(home)
with tempfile.TemporaryDirectory(prefix=f".{ident}.upload-", dir=home) as temporary:
    staging = Path(temporary) / ident
    staging.mkdir(mode=0o700)
    members = declared = extracted = 0
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        for member in archive:
            members += 1
            if members > max_members: sys.exit(49)
            if member.size < 0: _reject(f"archive member {member.name}: negative size")
            declared += member.size
            if declared > max_bytes: sys.exit(50)
            if shutil.disk_usage(home).free < declared - extracted: sys.exit(51)
            parts = tuple(member.name.split("/"))
            if not member.isfile() or len(parts) < 2 or parts[0] != "payload": _reject(f"archive member {member.name}: not a payload file")
            try: _canonical_snapshot_path(parts[1:])
            except ProjectPublicationError as exc:
                _reject(f"archive member {member.name}: {exc}")
            target = staging.joinpath(*parts[1:])
            if target.exists(): _reject(f"archive member {member.name}: duplicate")
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            source = archive.extractfile(member)
            if source is None: _reject(f"archive member {member.name}: unreadable")
            with target.open("xb") as output:
                remaining = member.size
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk: _reject(f"archive member {member.name}: truncated")
                    extracted += len(chunk); remaining -= len(chunk)
                    if extracted > max_bytes: sys.exit(50)
                    output.write(chunk)
                if source.read(1): sys.exit(50)
            target.chmod(0o600)
    for directory in staging.rglob("*"):
        if directory.is_dir(): directory.chmod(0o700)
    if transfer_digest(staging) != transfer: _reject("archive does not match its transfer digest")
    try:
        publish_local_project(home, ident, staging, expected_digest=expected)
    except ProjectPublicationError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(47)
"""


def _project_install_script() -> str:
    """Ship the dependency-free schema and publisher to an uninstalled peer."""

    schema_filename = project_schema.__file__
    migration_filename = memory_migration_plan.__file__
    publisher_filename = project_publish.__file__
    if None in {schema_filename, migration_filename, publisher_filename}:
        raise RemoteSyncError("project publication module source is unavailable")
    schema_source = Path(schema_filename).read_text(encoding="utf-8")
    accepted = {
        "entry_memory_snapshot_reference": sorted(
            ACCEPTED_KEY_SETS["entry_memory_snapshot_reference"]
        ),
        "legacy_memory_snapshot": sorted(ACCEPTED_KEY_SETS["legacy_memory_snapshot"]),
        "memory_state_root": sorted(ACCEPTED_KEY_SETS["memory_state_root"]),
        "project_registry_record": sorted(ACCEPTED_KEY_SETS["project_registry_record"]),
    }
    dependency_free_registry = (
        f"\nACCEPTED_KEY_SETS = {accepted!r}\n"
        "def reject_unknown_keys(payload, shape):\n"
        "    accepted = ACCEPTED_KEY_SETS.get(shape)\n"
        "    if accepted is None or set(payload) - set(accepted):\n"
        "        raise ValueError(f'unknown keys for {shape}')\n"
    )
    schema_source += dependency_free_registry
    migration_source = Path(migration_filename).read_text(encoding="utf-8").replace(
        "from __future__ import annotations\n\n", "", 1
    )
    publisher_source = Path(publisher_filename).read_text(encoding="utf-8")
    dependencies = (
        "from .. import project_schema\n",
        "from ..project_registry import ProjectRegistry\n",
        (
            "from ..memory_migration_plan import (\n"
            "    LEGACY_MEMORY_FILES,\n"
            "    build_migration_plan,\n"
            "    legacy_memory_digest,\n"
            "    reachable_version_pruning_plan,\n"
            ")\n"
        ),
        "from ..storage_format import reject_unknown_keys\n",
    )
    if any(dependency not in publisher_source for dependency in dependencies):
        raise RemoteSyncError("project publication dependency import is unavailable")
    publisher_source = publisher_source.replace(
        "from __future__ import annotations\n\n", "", 1
    )
    for dependency in dependencies:
        publisher_source = publisher_source.replace(dependency, "", 1)
    return (
        schema_source
        + "\n"
        + _PROJECT_AUTHORITY
        + "\nproject_schema = sys.modules[__name__]\n"
        + migration_source
        + publisher_source
        + "\n"
        + _PROJECT_INSTALL_WRAPPER
    )


@dataclass(slots=True)
class SshTransport:
    """Transfer snapshots through one configured SSH host and remote ZETA_HOME."""

    host: str
    remote_home: str = "~/.zeta"
    name: str | None = None
    max_archive_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES
    max_archive_members: int = DEFAULT_MAX_ARCHIVE_MEMBERS
    capture_home: Path | None = field(default=None, kw_only=True)  # None records no publication facts
    _resolved_home: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not _HOST.fullmatch(self.host) or self.host.startswith("-"):
            raise RemoteSyncError("SSH host is invalid")
        if "\x00" in self.remote_home or "\n" in self.remote_home:
            raise RemoteSyncError("remote ZETA_HOME is invalid")
        if self.name is None:
            self.name = self.host
        _safe_component(self.name, "remote name")
        if type(self.max_archive_bytes) is not int or self.max_archive_bytes < 1:
            raise RemoteSyncError("archive byte limit must be positive")
        if type(self.max_archive_members) is not int or self.max_archive_members < 1:
            raise RemoteSyncError("archive member limit must be positive")

    @classmethod
    def from_url(cls, name: str, value: str, *, capture_home: Path | None = None) -> SshTransport:
        parsed = urlparse(value)
        if parsed.scheme != "ssh" or not parsed.hostname or parsed.query or parsed.fragment:
            raise RemoteSyncError(f"remote {name!r} must be an ssh:// URL")
        host = parsed.netloc
        path = unquote(parsed.path) if parsed.path else "~/.zeta"
        return cls(host=host, remote_home=path, name=name, capture_home=capture_home)

    @property
    def machine_id(self) -> str:
        result = self._run(_IDENTITY_SCRIPT, [self.remote_home])
        value = result.stdout.decode("ascii").strip()
        if len(value) != 32 or any(character not in "0123456789abcdef" for character in value):
            raise RemoteSyncError("remote machine identity is invalid")
        return value

    def publish_session(self, snapshot: Path, *, force: bool) -> Path:
        session_id = _safe_component(snapshot.name, "session id")
        with tempfile.TemporaryDirectory(prefix="zeta-ssh-publish-") as temporary:
            outgoing = Path(temporary) / session_id
            _copy_tree(snapshot, outgoing)
            remote_cwd = Path(self._home()) / "remote-workspaces" / session_id
            previous = _read_manifest(outgoing)
            _rewrite_cwd(outgoing, remote_cwd)
            _append_resume_hint(outgoing)
            _write_json(
                outgoing / "transfer.json",
                _make_manifest(outgoing, str(remote_cwd), previous=previous),
            )
            expected = self._existing_session_state(session_id, outgoing, force)
            if self.capture_home is None:
                self._install_session(session_id, outgoing, expected)
            else:
                from ..telemetry.fact_versions import publication
                from ..telemetry.facts import Kind, Operation, Result

                target = sha256(f"{self.host}\0{self.remote_home}".encode()).hexdigest()[:32]
                outcome = Result.FAILED
                try:
                    self._install_session(session_id, outgoing, expected)
                    outcome = Result.SUCCESS
                finally:
                    publication(self.capture_home, Operation(Kind.PUBLICATION), target=target, force=force, result=outcome)
            shutil.copyfile(outgoing / "transfer.json", snapshot / "transfer.json")
        return snapshot

    def fetch_session(self, session_id: str, destination: Path) -> Path:
        self._fetch_session(_safe_component(session_id, "session id"), destination)
        return destination

    def fetch_project(self, project_id: str, destination: Path) -> str:
        project_id = _safe_component(project_id, "project id")
        try:
            self._fetch_project(project_id, destination)
        except RemoteSyncError as exc:
            if "was not found" in str(exc):
                return "missing"
            raise
        return project_publish.project_digest(destination)

    def publish_project(
        self, project_id: str, snapshot: Path, *, expected_digest: str
    ) -> None:
        project_id = _safe_component(project_id, "project id")
        prepared = prepare_project_transfer(snapshot)
        self._install_project(project_id, prepared, expected_digest)

    def _existing_session_state(
        self, ident: str, source: Path, force: bool
    ) -> str:
        with tempfile.TemporaryDirectory(prefix="zeta-ssh-existing-") as temporary:
            current = Path(temporary) / ident
            try:
                self._fetch_session(ident, current)
            except RemoteSyncError as exc:
                if "was not found" in str(exc):
                    return "missing"
                raise
            expected = _directory_digest(current)
            if not force:
                source_state = _tree_state(source)
                current_state = _tree_state(current)
                if current_state != source_state:
                    if current_state[0] >= source_state[0]:
                        raise RemoteSyncError(
                            "newer remote session exists; use --force to replace it"
                        )
                    raise RemoteSyncError(
                        "remote session differs from the snapshot; use --force to replace it"
                    )
            return expected

    def _home(self) -> str:
        if self._resolved_home is None:
            script = "import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())"
            result = self._run(script, [self.remote_home])
            self._resolved_home = result.stdout.decode().strip()
            if not self._resolved_home.startswith("/"):
                raise RemoteSyncError("remote ZETA_HOME did not resolve absolutely")
        return self._resolved_home

    def _fetch_session(self, ident: str, destination: Path) -> None:
        self._fetch_archive(
            _SESSION_FETCH_SCRIPT, "session", ident, destination
        )

    def _fetch_project(self, ident: str, destination: Path) -> None:
        self._fetch_archive(
            _PROJECT_FETCH_SCRIPT, "project", ident, destination
        )

    def _fetch_error(
        self, result: subprocess.CompletedProcess[bytes], kind: str, ident: str,
    ) -> RemoteSyncError:
        stderr = result.stderr.decode(errors="replace").strip()
        status = result.returncode
        if (kind, status) == ("session", 55):
            return RemoteSessionPendingError()
        messages = {
            (kind, 44): f"remote {kind} {ident} was not found",
            (kind, 52): f"project registry busy on {self.name}; retry",
            ("session", 54): stderr or "session reference unavailable",
            ("session", 56): "remote session is changing; retry",
        }
        return RemoteSyncError(messages.get(
            (kind, status), f"SSH snapshot failed on {self.host} (exit {status}): {stderr}",
        ))

    def _fetch_archive(
        self, script: str, kind: str, ident: str, destination: Path
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="zeta-ssh-fetch-") as temporary:
            archive = Path(temporary) / "snapshot.tar.gz"
            result = self._run_to_file(
                script,
                [self._home(), ident],
                archive,
            )
            if result.returncode:
                raise self._fetch_error(result, kind, ident)
            _unpack(
                archive,
                destination,
                max_members=self.max_archive_members,
                max_bytes=self.max_archive_bytes,
            )

    def _install_project(
        self, ident: str, prepared: PreparedTransfer, expected: str
    ) -> None:
        with tempfile.TemporaryFile() as incoming:
            incoming.write(prepared.archive_bytes)
            incoming.seek(0)
            result = self._run(
                _project_install_script(),
                [
                    self._home(),
                    ident,
                    expected,
                    prepared.transfer_digest,
                    str(self.max_archive_members),
                    str(self.max_archive_bytes),
                ],
                stdin=incoming,
                check=False,
            )
        self._raise_install_error(result, project=True)

    def _install_session(self, ident: str, source: Path, expected: str) -> None:
        _installed_ids, referenced_ids = _snapshot_reference_ids(source, ident)
        with tempfile.TemporaryDirectory(prefix="zeta-ssh-install-") as temporary:
            archive = Path(temporary) / "snapshot.tar.gz"
            _pack(source, archive)
            with archive.open("rb") as incoming:
                result = self._run(
                    _SESSION_INSTALL_SCRIPT,
                    [
                        self._home(),
                        ident,
                        expected,
                        str(self.max_archive_members),
                        str(self.max_archive_bytes),
                        json.dumps(list(referenced_ids)),
                    ],
                    stdin=incoming,
                    check=False,
                )
        self._raise_install_error(result, project=False)

    def _raise_install_error(
        self, result: subprocess.CompletedProcess[bytes], *, project: bool
    ) -> None:
        if result.returncode == 56:
            raise RemoteSyncError("remote session is changing; retry")
        if result.returncode == 47:
            raise RemoteSyncError(
                "remote changed during transfer; retry after inspection"
            )
        if result.returncode == 48:
            raise RemoteSyncError(
                "remote session is active; stop it before replacement"
            )
        if result.returncode == 54:
            raise RemoteSyncError(
                result.stderr.decode(errors="replace").strip()
                or "session reference unavailable"
            )
        if result.returncode == 49:
            raise RemoteSyncError("remote archive exceeds the member limit")
        if result.returncode == 50:
            raise RemoteSyncError("remote archive exceeds the uncompressed byte limit")
        if result.returncode == 51:
            raise RemoteSyncError("remote has insufficient free space for the archive")
        if result.returncode:
            kind = "project" if project else "session"
            raise RemoteSyncError(
                f"SSH {kind} publication failed on {self.host} "
                f"(exit {result.returncode}): "
                f"{result.stderr.decode(errors='replace').strip()}"
            )

    def _run(
        self,
        script: str,
        arguments: list[str],
        *,
        stdin: BinaryIO | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        command = self._command(script, arguments)
        try:
            result = subprocess.run(
                command,
                stdin=stdin if stdin is not None else subprocess.DEVNULL,
                capture_output=True,
                check=False,
                env=subprocess_env(),
            )
        except OSError as exc:
            raise RemoteSyncError(f"could not run ssh: {exc}") from exc
        if check and result.returncode:
            raise RemoteSyncError(
                f"SSH command failed on {self.host} (exit {result.returncode}): "
                f"{result.stderr.decode(errors='replace').strip()}"
            )
        return result

    def _run_to_file(
        self,
        script: str,
        arguments: list[str],
        destination: Path,
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            # stderr goes to a file: a full stderr pipe would block the remote
            # while this loop waits for stdout EOF
            with tempfile.TemporaryFile() as errors:
                process = subprocess.Popen(
                    self._command(script, arguments),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=errors,
                    env=subprocess_env(),
                )
                assert process.stdout is not None
                total = 0
                with destination.open("xb") as output:
                    destination.chmod(0o600)
                    while chunk := process.stdout.read(1024 * 1024):
                        total += len(chunk)
                        if total > self.max_archive_bytes:
                            process.kill()
                            process.wait()
                            raise RemoteSyncError(
                                "remote archive exceeds the compressed byte limit"
                            )
                        output.write(chunk)
                returncode = process.wait()
                errors.seek(0)
                return subprocess.CompletedProcess(
                    process.args, returncode, b"", errors.read()
                )
        except OSError as exc:
            raise RemoteSyncError(f"could not run ssh: {exc}") from exc

    def _command(self, script: str, arguments: list[str]) -> list[str]:
        remote_command = " ".join(
            shlex.quote(value)
            for value in ("/usr/bin/python3", "-B", "-c", script, *arguments)
        )
        return ["ssh", "--", self.host, remote_command]


def _pack(source: Path, destination: Path) -> None:
    with tarfile.open(destination, mode="w:gz") as archive:
        for path in [source, *_transfer_paths(source)]:
            if path.is_symlink():
                raise RemoteSyncError("cannot upload a symlink")
            relative = path.relative_to(source)
            archive.add(
                path,
                arcname=str(Path("payload") / relative),
                recursive=False,
            )


def _unpack(
    archive_path: Path,
    destination: Path,
    *,
    max_members: int,
    max_bytes: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.incoming-",
            dir=destination.parent,
        )
    )
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            members = archive.getmembers()
            if len(members) > max_members:
                raise RemoteSyncError("remote archive exceeds the member limit")
            total = 0
            for member in members:
                if member.size < 0:
                    raise RemoteSyncError("remote archive member has an invalid size")
                total += member.size
                if total > max_bytes:
                    raise RemoteSyncError(
                        "remote archive exceeds the uncompressed byte limit"
                    )
                _validate_member(member)
            if shutil.disk_usage(destination.parent).free < total:
                raise RemoteSyncError(
                    "local destination has insufficient free space for the archive"
                )
            extracted = 0
            for member in members:
                target = staging.joinpath(*Path(member.name).parts[1:])
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True, mode=0o700)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                source = archive.extractfile(member)
                if source is None:
                    raise RemoteSyncError("remote archive member is unreadable")
                with target.open("xb") as output:
                    remaining = member.size
                    while remaining:
                        chunk = source.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise RemoteSyncError(
                                "remote archive member ended before its declared size"
                            )
                        extracted += len(chunk)
                        remaining -= len(chunk)
                        if extracted > max_bytes:
                            raise RemoteSyncError(
                                "remote archive exceeds the uncompressed byte limit"
                            )
                        output.write(chunk)
                    if source.read(1):
                        raise RemoteSyncError(
                            "remote archive member exceeds its declared size"
                        )
                target.chmod(0o600)
                # Retention age is transcript mtime; a copy must not reset it.
                try:
                    os.utime(target, (member.mtime, member.mtime))
                except (OverflowError, ValueError) as exc:
                    raise RemoteSyncError("remote archive member has an invalid mtime") from exc
        if destination.exists():
            shutil.rmtree(destination)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _validate_member(member: tarfile.TarInfo) -> None:
    parts = Path(member.name).parts
    if (
        not parts
        or parts[0] != "payload"
        or any(part in {"", ".", "..", session_publication.SESSION_PUBLICATION_ROOT} for part in parts)
        or member.issym()
        or member.islnk()
    ):
        raise RemoteSyncError("remote archive contains an unsafe path")
    if not member.isdir() and not member.isfile():
        raise RemoteSyncError("remote archive contains an unsupported file")


__all__ = ["SshTransport"]
