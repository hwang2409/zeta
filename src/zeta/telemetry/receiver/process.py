"""``zeta otel receiver``: own the home's receiver lock, bind the fixed port, and serve.

Also the capture protocol check every producer shares. A supervised process shows a
mismatch in its own receiver state. A process with no supervisor for the home (the
subscription proxies, session sync) checks once per ``VERSION_CHECK_SECONDS`` after a
capture found no receiver, prints one line per change, and keeps a marker under
``telemetry/producers/`` while it lives, so the home's TUI and serve show its loss.
"""

from __future__ import annotations

import atexit
import fcntl
import http.client
import json
import math
import os
import re
import secrets
import signal
import socket
import stat
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...locking import open_created
from .. import AUTHORITY, HOST, PORT, ReceiverState
from ..health import receiver_health
from ..spool import CAPTURE_PROTOCOL
from . import write_guard

HEALTH_TIMEOUT_SECONDS = 1.0
IDLE_EXIT_SECONDS = 15 * 60  # an auto-started receiver with no ingest and no /health for this long exits
_HOME_ID = re.compile(r"[0-9a-f]{32}\Z")


def open_receiver_lock(directory: Path, *, create_directory: bool = False) -> int:
    """Open the same lock inode for receiver startup and explicit offline maintenance."""
    if create_directory:
        # Only lock infrastructure may be created before EX. Never chmod an
        # existing directory or publish the home id until admission succeeds.
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(parent)
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise RuntimeError("unsafe telemetry directory")
        fd = open_created("receiver.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=parent)
    finally:
        os.close(parent)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
        os.close(fd)
        raise RuntimeError("unsafe telemetry receiver.lock")
    return fd


class ReceiverBusy(RuntimeError):
    """The receiver lock is held by another owner."""


@contextmanager
def receiver_lock(directory: Path, *, create_directory: bool = False):
    """Take nonblocking EX before any durable telemetry mutation."""
    fd = open_receiver_lock(directory, create_directory=create_directory)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ReceiverBusy from exc
        yield
    finally:
        os.close(fd)


def run_receiver(home: Path, idle_exit: bool = False, *, listener: socket.socket | None = None) -> int:
    """Startup order: lock, home id, bind, migrate, serve. Returns the process exit code.

    With ``idle_exit`` (auto-started receivers), it exits cleanly after ``IDLE_EXIT_SECONDS``
    without an ingest or ``/health`` request; every supervisor checks health every 10 seconds.
    A caller-supplied listener must already be listening on IPv4 loopback; the caller closes it.
    """
    from ...config.settings import SettingsError, load_settings

    enable = "Set the endpoint in ~/.zeta/settings.toml (or $ZETA_HOME/settings.toml) to turn telemetry on."
    try:
        endpoint = load_settings(home=home).settings.otel_endpoint
    except SettingsError as exc:
        print(f"zeta otel receiver: {exc}. {enable}", file=sys.stderr)
        return 1
    if not endpoint:
        print(f"zeta otel receiver: telemetry is off. {enable}", file=sys.stderr)
        return 1

    try:
        import uvicorn  # noqa: F401 - fail before taking the lock when the extra is missing

        from . import app  # noqa: F401
    except ModuleNotFoundError:
        print("zeta otel receiver: OpenTelemetry support is not installed; install zeta[otel]", file=sys.stderr)
        return 1
    directory = home / "telemetry"
    host, port = listener.getsockname() if listener is not None else (HOST, PORT)
    try:
        with receiver_lock(directory, create_directory=True), write_guard.open_directory(directory) as marker_dir:
            return _run_locked(directory, marker_dir, idle_exit, listener)
    except ReceiverBusy:
        try:
            home_id = _read_home_id(directory / "home-id")
        except (OSError, RuntimeError):
            home_id = None
        if home_id and (payload := running_health(host, port)) is not None and payload["home_id"] == home_id:
            print(f"already running at http://{host}:{port}")
        else:
            print(f"zeta otel receiver: another owner holds {directory / 'receiver.lock'}", file=sys.stderr)
    except (OSError, RuntimeError) as exc:
        print(f"zeta otel receiver: {exc}", file=sys.stderr)
    return 1


def _run_locked(directory: Path, marker_dir: int, idle_exit: bool, listener: socket.socket | None) -> int:
    """Serve under the receiver lock the caller holds: home id, write-guard admission, bind, serve."""
    home_id = _home_id(directory)
    guard = write_guard.WriteGuard(marker_dir)
    if (blocked := guard.admission_error(auto=idle_exit)) is not None:
        print(f"zeta otel receiver: {blocked}", file=sys.stderr)
        return write_guard.EXIT_CODE
    try:
        server_socket = nullcontext(listener) if listener is not None else socket.create_server((HOST, PORT))
    except OSError as exc:
        print(f"zeta otel receiver: cannot listen on {AUTHORITY}: {exc.strerror or exc}", file=sys.stderr)
        return 1
    with server_socket as bound:
        guard.start()
        clean = False
        try:
            code, clean, exit_signal = _serve(bound, directory, home_id, IDLE_EXIT_SECONDS if idle_exit else math.inf)
        finally:
            guard.finish(clean=clean)
        if exit_signal is not None:
            signal.raise_signal(exit_signal)  # preserve the CLI signal exit status, now that the guard disarmed
        return code


def _serve(listener: socket.socket, directory: Path, home_id: str, idle_seconds: float) -> tuple[int, bool, int | None]:
    import uvicorn

    from .app import IdleExitServer, IdleTimer, create_app
    from .capture import CaptureServer

    idle = IdleTimer(idle_seconds)
    host, port = listener.getsockname()
    authority = f"{host}:{port}"
    # only a receiver that exits when idle (a supervisor started it) can be retired by a newer producer
    retire = idle.expire_now if math.isfinite(idle_seconds) else None
    app = create_app(directory, home_id, idle, authority=authority, capture_factory=lambda writer: CaptureServer(
        directory, writer, touch_idle=idle.touch, retire=retire,
    ))
    print(f"zeta otel receiver: http://{authority}/v1/traces", flush=True)  # the listener already accepts into its backlog
    server = IdleExitServer(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="on"), idle)
    try:
        server.run(sockets=[listener])
    except SystemExit as exc:
        # Uvicorn exits on failed lifespan startup, even when its app already cleaned up.
        code = exc.code if isinstance(exc.code, int) else 1
    else:
        code = 0 if server.started else 1
    return code, app.state.write_owners_stopped, server.exit_signal


def running_health(host: str, port: int) -> dict[str, Any] | None:
    """Read a bounded receiver health response; never call this on an event loop."""
    connection = http.client.HTTPConnection(host, port, timeout=HEALTH_TIMEOUT_SECONDS)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        if response.status != 200:
            return None
        body = response.read(65537)
        value = json.loads(body) if len(body) <= 65536 else None
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return None
    finally:
        connection.close()
    return value if isinstance(value, dict) and isinstance(value.get("home_id"), str) else None


def home_health(home: Path) -> ReceiverState | None:
    """An unsupervised home can still have a manually running receiver."""
    try:
        home_id = _read_home_id(home / "telemetry" / "home-id")
    except (OSError, RuntimeError):
        payload = None
    else:
        payload = running_health(HOST, PORT)
        if payload is not None and payload["home_id"] != home_id:
            return None
    if (blocked := write_guard.blocked_detail(home / "telemetry")) is not None:
        return ReceiverState("error", blocked)
    if payload is None:
        return None
    health, storage, capture = receiver_health(payload)
    version = receiver_version(payload, home)
    if version["state"] == "compatible":
        return ReceiverState("ready", health=health, storage=storage, capture=capture, version=version)
    return ReceiverState("error", MISMATCH, health=health, storage=storage, capture=capture, version=version)


def receiver_ready(home: Path) -> bool:
    state = home_health(home)
    return state is not None and state.health is not None


def _home_id(directory: Path) -> str:
    """A random, non-secret id for this zeta home, created once with mode 0600."""
    path = directory / "home-id"
    try:
        return _read_home_id(path)
    except FileNotFoundError:
        pass
    temporary = directory / f".home-id.{os.getpid()}.{secrets.token_hex(4)}"
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as file:
        file.write(secrets.token_hex(16) + "\n")
    try:
        os.link(temporary, path)  # atomic: a concurrent first start keeps exactly one id
    except FileExistsError:
        pass
    finally:
        temporary.unlink()
    return _read_home_id(path)


def _read_home_id(path: Path) -> str:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor) as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise RuntimeError(f"{path} is not a regular file")
        value = file.read(64).strip()
    if not _HOME_ID.fullmatch(value):
        raise RuntimeError(f"{path} does not hold a receiver home id")
    return value


MISMATCH = "receiver_version_mismatch"
VERSION_CHECK_SECONDS = 10.0
PRODUCER_KINDS = ("zeta", "subscription_proxy", "subscription_proxy_codex", "session_sync")
# A marker is read by other builds of the same home: its keys never change.
MARKER_KEYS = frozenset({"pid", "kind", "producer_protocol", "receiver_protocol", "first_seen_ns", "unsent"})
MAX_STALE_PRODUCERS = 16
_MARKER_BYTES = 1024
_MARKER_NAME = re.compile(r"(?:\.)?([1-9][0-9]{0,9})\.(?:json|lock|json\.tmp)\Z")
_INT_MAX = (1 << 63) - 1


def receiver_protocol(payload: dict[str, Any]) -> int:
    """A receiver that advertises no capture protocol is legacy: protocol 0."""
    value = payload.get("capture_protocol", 0)
    return value if type(value) is int and 0 <= value <= _INT_MAX else 0


def _compare(protocol: int) -> tuple[str, str | None]:
    if protocol == CAPTURE_PROTOCOL:
        return "compatible", None
    return MISMATCH, "restart_session" if protocol > CAPTURE_PROTOCOL else "stop_receiver"


def receiver_version(payload: dict[str, Any], home: Path) -> dict[str, Any]:
    """This build's capture protocol against the receiver's, with the fix that needs no RETIRE.

    Also lists the home's live unsupervised producers whose captures this receiver does not take.
    """
    protocol = receiver_protocol(payload)
    state, action = _compare(protocol)
    stale, omitted = stale_producers(home, protocol)
    return {
        "state": state, "producer_protocol": CAPTURE_PROTOCOL, "receiver_protocol": protocol, "action": action,
        "relaunched": False, "stale_producers": stale, "stale_producers_omitted": omitted,
    }


@dataclass(slots=True)
class _Unsupervised:
    unsent: int = 0
    checked: float = -math.inf
    shown: tuple[int, str | None] | None = None
    first_seen_ns: int | None = None
    lock_fd: int = -1


_lock = threading.Lock()
_supervised: set[Path] = set()
_unsupervised: dict[Path, _Unsupervised] = {}
_producer_kind = "zeta"
_exiting = False
_atexit_registered = False


def register_supervised(home: Path) -> None:
    """A supervisor shows this home's mismatches itself; kept for the process lifetime, since a
    late capture during shutdown still belongs to that supervised process."""
    with _lock:
        _supervised.add(home)


def set_producer_kind(kind: str) -> None:
    """Name this process in its marker: one of ``PRODUCER_KINDS``."""
    global _producer_kind
    if kind not in PRODUCER_KINDS:
        raise ValueError(f"unknown producer kind {kind!r}")
    _producer_kind = kind


def note_unavailable(home: Path) -> None:
    """One capture found no receiver of this protocol; an unsupervised process checks why, off-thread."""
    with _lock:
        if home in _supervised or _exiting:
            return
        entry = _unsupervised.setdefault(home, _Unsupervised())
        entry.unsent += 1
        now = time.monotonic()
        if now - entry.checked < VERSION_CHECK_SECONDS:
            return
        entry.checked = now
    try:
        threading.Thread(target=_check_version, args=(home,), name="zeta-capture-version-check", daemon=True).start()
    except RuntimeError:  # interpreter shutdown
        pass


def _check_version(home: Path) -> None:
    try:
        home_id = _read_home_id(home / "telemetry" / "home-id")
    except (OSError, RuntimeError):
        return
    payload = running_health(HOST, PORT)
    if payload is None or payload["home_id"] != home_id:
        return  # no receiver, or another home's: nothing to compare
    protocol = receiver_protocol(payload)
    state, action = _compare(protocol)
    with _lock:
        entry = _unsupervised[home]
        if _exiting:
            return
        if state == "compatible":
            _remove_marker(home, entry)
            entry.unsent, entry.shown, entry.first_seen_ns = 0, None, None
            return
        if entry.first_seen_ns is None:
            entry.first_seen_ns = time.time_ns()
        skipped = _write_marker(home, entry, protocol)
        if (protocol, action) == entry.shown or _producer_kind == "subscription_proxy_codex":
            return  # the codex CLI owns that terminal: the marker alone shows it
        entry.shown = (protocol, action)
    fix = "restart this process" if action == "restart_session" else (
        "stop `zeta otel receiver`; a zeta session restarts it from the installed build"
    )
    note = "; marker skipped: unsafe directory" if skipped else ""
    print(
        f"zeta telemetry: captures are not recorded (receiver protocol {protocol}, this build {CAPTURE_PROTOCOL}); {fix}{note}",
        file=sys.stderr, flush=True,
    )


def _producers_dir(home: Path, *, create: bool) -> int:
    """Open ``telemetry/producers`` as a directory fd: not a link, this user's, no group or other access."""
    path = home / "telemetry" / "producers"
    if create:
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    info = os.fstat(fd)
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        os.close(fd)
        raise PermissionError("unsafe telemetry producers directory")
    return fd


def _write_marker(home: Path, entry: _Unsupervised, protocol: int) -> bool:
    """Publish this process's marker under the module lock; True when the directory is unsafe.

    The marker's lock file, held for the process life, is its liveness: the kernel drops it
    when the process dies, so a reused pid never keeps a dead marker alive. Any other failure
    skips this round; the next check retries.
    """
    global _atexit_registered
    try:
        directory = _producers_dir(home, create=True)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    pid = os.getpid()
    try:
        if entry.lock_fd < 0:
            fd = open_created(f"{pid}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=directory)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # a reader that found the lock free may have unlinked it before this flock
                if os.fstat(fd).st_ino != os.lstat(f"{pid}.lock", dir_fd=directory).st_ino:
                    raise FileNotFoundError
            except OSError:
                os.close(fd)
                return False
            entry.lock_fd = fd
            if not _atexit_registered:
                atexit.register(_remove_markers)
                _atexit_registered = True
        marker = json.dumps({
            "pid": pid, "kind": _producer_kind, "producer_protocol": CAPTURE_PROTOCOL,
            "receiver_protocol": protocol, "first_seen_ns": entry.first_seen_ns, "unsent": min(entry.unsent, _INT_MAX),
        }).encode()
        temporary = f".{pid}.json.tmp"
        _unlink(temporary, directory)
        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=directory)
        with os.fdopen(fd, "wb") as file:
            file.write(marker)
        os.replace(temporary, f"{pid}.json", src_dir_fd=directory, dst_dir_fd=directory)
    except OSError:
        pass
    finally:
        os.close(directory)
    return False


def _remove_marker(home: Path, entry: _Unsupervised) -> None:
    if entry.lock_fd < 0:
        return
    pid = os.getpid()
    try:
        directory = _producers_dir(home, create=False)
    except OSError:
        pass
    else:
        try:
            _unlink(f"{pid}.json", directory)
            _unlink(f"{pid}.lock", directory)
        finally:
            os.close(directory)
    os.close(entry.lock_fd)
    entry.lock_fd = -1


def _remove_markers() -> None:
    """At a clean exit: no marker outlives this process, and no check thread writes a new one."""
    global _exiting
    with _lock:
        _exiting = True
        for home, entry in _unsupervised.items():
            _remove_marker(home, entry)


def _unlink(name: str, directory: int) -> None:
    try:
        os.unlink(name, dir_fd=directory)
    except FileNotFoundError:
        pass


def stale_producers(home: Path, protocol: int) -> tuple[list[dict[str, Any]], int]:
    """Live unsupervised producers of ``home`` whose protocol is not ``protocol``, oldest first.

    Returns at most ``MAX_STALE_PRODUCERS`` and the number omitted. Files of dead producers
    (their lock is free or gone) are removed on the way.
    """
    try:
        directory = _producers_dir(home, create=False)
    except OSError:
        return [], 0
    found: list[dict[str, Any]] = []
    try:
        pids = {int(match[1]) for name in os.listdir(directory) if (match := _MARKER_NAME.fullmatch(name))}
        for pid in pids:
            marker = _live_marker(directory, pid)
            if marker is not None and marker["producer_protocol"] != protocol:
                found.append(marker)
    except OSError:
        pass
    finally:
        os.close(directory)
    found.sort(key=lambda marker: (marker["first_seen_ns"], marker["pid"]))
    return found[:MAX_STALE_PRODUCERS], max(0, len(found) - MAX_STALE_PRODUCERS)


def _live_marker(directory: int, pid: int) -> dict[str, Any] | None:
    try:
        lock = os.open(f"{pid}.lock", os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
    except FileNotFoundError:
        lock = -1
    if lock >= 0:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lock)
            return _read_marker(directory, pid)
        except OSError:
            os.close(lock)
            return None
    # the owner is gone: remove its files, the lock last and while holding it
    try:
        for name in (f"{pid}.json", f".{pid}.json.tmp", *((f"{pid}.lock",) if lock >= 0 else ())):
            _unlink(name, directory)
    finally:
        if lock >= 0:
            os.close(lock)
    return None


def _read_marker(directory: int, pid: int) -> dict[str, Any] | None:
    """A live producer's marker, or None when it is absent or not a valid marker (skipped this poll)."""
    try:
        fd = os.open(f"{pid}.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_size > _MARKER_BYTES:
            return None
        value = json.loads(os.read(fd, _MARKER_BYTES + 1))
    except (OSError, ValueError):
        return None
    finally:
        os.close(fd)
    if not isinstance(value, dict) or value.keys() != MARKER_KEYS or not isinstance(value["kind"], str):
        return None
    if any(type(value[key]) is not int or not 0 <= value[key] <= _INT_MAX for key in MARKER_KEYS - {"kind"}):
        return None
    if value["pid"] != pid:
        return None
    return {
        "pid": pid, "kind": value["kind"] if value["kind"] in PRODUCER_KINDS else "zeta",
        "producer_protocol": value["producer_protocol"], "first_seen_ns": value["first_seen_ns"], "unsent": value["unsent"],
    }
