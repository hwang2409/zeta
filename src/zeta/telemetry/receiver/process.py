"""``zeta otel receiver``: own the home's receiver lock, bind the fixed port, and serve."""

from __future__ import annotations

import fcntl
import http.client
import json
import math
import os
import re
import secrets
import socket
import stat
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .. import ReceiverState
from ..health import receiver_health

HOST = "127.0.0.1"
PORT = 4323
AUTHORITY = f"{HOST}:{PORT}"
URL = f"http://{AUTHORITY}/"
OTLP_URL = f"{URL}v1/traces"
HEALTH_TIMEOUT_SECONDS = 1.0
IDLE_EXIT_SECONDS = 15 * 60  # an auto-started receiver with no ingest and no /health for this long exits
_HOME_ID = re.compile(r"[0-9a-f]{32}\Z")


def open_receiver_lock(directory: Path) -> int:
    """Open the same lock inode for receiver startup and explicit offline maintenance."""
    fd = os.open(directory / "receiver.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
        os.close(fd)
        raise RuntimeError("unsafe telemetry receiver.lock")
    return fd


def run_receiver(home: Path, idle_exit: bool = False, *, listener: socket.socket | None = None) -> int:
    """Startup order: home id, lock, bind, migrate, serve. Returns the process exit code.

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
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(directory, 0o700)
        home_id = _home_id(directory)
        lock = open_receiver_lock(directory)
    except (OSError, RuntimeError) as exc:
        print(f"zeta otel receiver: {exc}", file=sys.stderr)
        return 1
    try:
        host, port = listener.getsockname() if listener is not None else (HOST, PORT)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if (payload := running_health(host, port)) is not None and payload["home_id"] == home_id:
                print(f"already running at http://{host}:{port}")
            else:
                print(f"zeta otel receiver: another receiver holds {directory / 'receiver.lock'} but is not answering", file=sys.stderr)
            return 1
        try:
            server_socket = nullcontext(listener) if listener is not None else socket.create_server((HOST, PORT))
        except OSError as exc:
            print(f"zeta otel receiver: cannot listen on {AUTHORITY}: {exc.strerror or exc}", file=sys.stderr)
            return 1
        with server_socket as bound:
            return _serve(bound, directory, home_id, IDLE_EXIT_SECONDS if idle_exit else math.inf)
    finally:
        os.close(lock)  # closing the descriptor releases the lock


def _serve(listener: socket.socket, directory: Path, home_id: str, idle_seconds: float) -> int:
    import uvicorn

    from .app import IdleExitServer, IdleTimer, create_app
    from .capture import CaptureServer

    idle = IdleTimer(idle_seconds)
    host, port = listener.getsockname()
    authority = f"{host}:{port}"
    app = create_app(directory, home_id, idle, authority=authority, capture_factory=lambda writer: CaptureServer(directory, writer, touch_idle=idle.touch))
    print(f"zeta otel receiver: http://{authority}/v1/traces", flush=True)  # the listener already accepts into its backlog
    server = IdleExitServer(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="on"), idle)
    server.run(sockets=[listener])
    return 0 if server.started else 1  # a failed migration fails the lifespan startup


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
        return None
    payload = running_health(HOST, PORT)
    if payload is None or payload["home_id"] != home_id:
        return None
    health, storage, capture = receiver_health(payload)
    return ReceiverState("ready", health=health, storage=storage, capture=capture)


def receiver_ready(home: Path) -> bool:
    return home_health(home) is not None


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
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor) as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise RuntimeError(f"{path} is not a regular file")
        value = file.read(64).strip()
    if not _HOME_ID.fullmatch(value):
        raise RuntimeError(f"{path} does not hold a receiver home id")
    return value
