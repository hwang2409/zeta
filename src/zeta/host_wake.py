"""One per-host wake channel for cross-process durable events.

A writer that committed a durable change calls ``mark`` (inside a ``batch``) or
``wake_hosts`` after the write returned and its lock was released. Every
process on the host that subscribed to the same home gets one callback per
topic: subscribers in the writer's own process through their event loop, other
processes through a one-byte datagram to ``<home>/run/wake/<pid>.sock``.

The durable scan stays the only truth. A wake carries no data and grants no
authority, so a lost, duplicated, or forged wake only delays a scan or adds one.
Rules the callers keep:

- mark only after the write it announces returned, so a failed write wakes
  nobody;
- subscribe before the first scan, so a commit either wakes the poller or is
  seen by that scan;
- pace every poller with ``PollPace``: a failed or retry pass waits one fast
  period before the next pass, even when woken, so no poller runs faster than
  today because of its own writes or another poller's failing writes.

Latency with a writer that does not wake (an old build): at most one backstop
per non-waking event that follows a quiet or announced window; a pass that
finds input no wake announced then keeps the fast period for ``HOLD_SECONDS``.
"""

from __future__ import annotations

import asyncio
import enum
import errno
import logging
import os
import socket
import stat
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

from ._unix_permissions import prepare_socket_directory
from .locking._lease_release import release_later

_LOG = logging.getLogger(__name__)


class WakeTopic(enum.IntFlag):
    FLEET = 1
    INBOX = 2
    ATTENTION = 4
    UPGRADE = 8


_ALL = WakeTopic.FLEET | WakeTopic.INBOX | WakeTopic.ATTENTION | WakeTopic.UPGRADE

BACKSTOP_SECONDS = 30.0
HOLD_SECONDS = 600.0
# A callback that reads this many datagrams may follow a full queue, where a
# writer dropped a byte of any topic: dispatch every topic.
_ALL_TOPICS_AT = 8
_READ_LIMIT = 64
_SEND_LIMIT = 64
_PRUNE_LIMIT = 256
_SUN_PATH = 104 if sys.platform == "darwin" else 108
_SUPPORTED = sys.platform == "darwin" or sys.platform.startswith("linux")

_Key = tuple[int, int]


def _home_key(home: Path | str) -> _Key | None:
    try:
        info = os.stat(home)
    except OSError:
        return None
    return info.st_dev, info.st_ino


def _wake_directory(home: Path | str) -> Path:
    return Path(os.path.abspath(home)) / "run" / "wake"


def _own_name() -> str:
    return f"{os.getpid()}.sock"


@dataclass(eq=False)
class _Host:
    """This process's socket for one home and the subscriptions it serves."""

    key: _Key
    home: Path
    subs: tuple[weakref.ref[WakeSubscription], ...] = ()
    sock: socket.socket | None = None
    path: Path | None = None
    identity: _Key | None = None
    reader_loop: asyncio.AbstractEventLoop | None = None

    def live_subs(self) -> tuple[WakeSubscription, ...]:
        return tuple(
            sub for ref in self.subs
            if (sub := ref()) is not None and not sub._closed and not sub._loop.is_closed()
        )


# Subscriptions are held weakly: a leaked loop is collected and its socket closed.
_hosts: dict[_Key, _Host] = {}
_lock = threading.RLock()
# Serializes bind, rebind, and release of sockets (filesystem work, off-loop).
_bind_lock = threading.Lock()
_local = threading.local()
_over_limit_logged = False


# -- writer side ---------------------------------------------------------------


def wake_hosts(home: Path | str, topics: WakeTopic) -> None:
    """Wake every subscriber of ``home`` for ``topics``. Call after the commit
    and after its lock is released. Any thread; never raises, never blocks."""
    try:
        key = _home_key(home)
        if key is None:
            return
        _dispatch_local(key, topics)
        _send(home, topics)
    except Exception:  # noqa: BLE001 - a wake is advisory; the scan stays the truth
        _LOG.debug("host wake failed", exc_info=True)


@contextmanager
def batch() -> Iterator[None]:
    """Defer this thread's ``mark`` calls to the outermost batch exit.

    The flush runs on a normal and on an exceptional exit: every pending mark
    names a write that already landed.
    """
    depth = getattr(_local, "depth", 0)
    if depth == 0:
        _local.pending = {}
    _local.depth = depth + 1
    try:
        yield
    finally:
        _local.depth = depth
        if depth == 0:
            pending, _local.pending = _local.pending, {}
            for home, topics in pending.values():
                wake_hosts(home, topics)


def mark(home: Path | str, topics: WakeTopic) -> None:
    """Announce a write that returned. Inside a batch: record; outside: wake at once."""
    if getattr(_local, "depth", 0) == 0:
        wake_hosts(home, topics)
        return
    name = os.fspath(home)
    previous = _local.pending.get(name)
    _local.pending[name] = (home, topics if previous is None else previous[1] | topics)


def _dispatch_local(key: _Key, topics: WakeTopic) -> None:
    with _lock:
        host = _hosts.get(key)
        subs = host.live_subs() if host is not None else ()
    for sub in subs:
        if sub.topics & topics:
            with suppress(RuntimeError):  # the loop closed after the check
                sub._loop.call_soon_threadsafe(sub._fire)


def _send(home: Path | str, topics: WakeTopic) -> None:
    global _over_limit_logged
    if not _SUPPORTED:
        return
    directory = _wake_directory(home)
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            return
        names = os.listdir(fd)
    finally:
        os.close(fd)
    own = _own_name()
    targets = sorted(name for name in names if name.endswith(".sock") and name != own)
    if len(targets) > _SEND_LIMIT:
        if not _over_limit_logged:
            _over_limit_logged = True
            _LOG.warning("host wake: %d sockets in %s; waking the first %d", len(targets), directory, _SEND_LIMIT)
        targets = targets[:_SEND_LIMIT]
    if not targets:
        return
    payload = bytes((int(topics) & 0xFF,))
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sender.setblocking(False)
        for name in targets:
            # A stale, full, or vanished socket only costs that host one backstop.
            with suppress(OSError):
                sender.sendto(payload, os.fspath(directory / name))
    finally:
        sender.close()


# -- receiver side -------------------------------------------------------------


class WakeSubscription:
    """One poller's interest in one home's topics."""

    def __init__(
        self,
        host: _Host | None,
        topics: WakeTopic,
        callback: Callable[[], None],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._host = host
        self.topics = topics
        self._callback = callback
        self._loop = loop
        self._closed = False
        # A finalizer can run inside any held lock: it only queues the release.
        self._finalizer = (
            weakref.finalize(self, release_later, _forget, host) if host is not None else None
        )

    @property
    def live(self) -> bool:
        """The socket is bound: other processes can wake this subscriber."""
        host = self._host
        return not self._closed and host is not None and host.sock is not None

    def _fire(self) -> None:
        if self._closed:
            return
        try:
            self._callback()
        except Exception:  # noqa: BLE001 - one subscriber cannot break the others
            _LOG.exception("host wake callback failed")

    async def verify(self) -> None:
        """Re-check the socket file off the loop; rebind it if it was removed."""
        host = self._host
        if host is None or self._closed or host.sock is None:
            return
        fresh = await asyncio.to_thread(_recheck, host)
        if fresh is not None:
            _swap(host, fresh, asyncio.get_running_loop())

    async def aclose(self) -> None:
        """Remove this subscriber; the last one for the home unbinds its socket."""
        if self._closed:
            return
        self._closed = True
        if self._finalizer is not None:
            self._finalizer.detach()
        host = self._host
        if host is None:
            return
        release = _detach(host, asyncio.get_running_loop())
        if release is not None:
            # Off the loop; a second cancel still lets the thread finish.
            await asyncio.shield(asyncio.to_thread(_release, *release))


async def subscribe(
    home: Path | str, topics: WakeTopic, callback: Callable[[], None]
) -> WakeSubscription:
    """Subscribe on the running loop. Call BEFORE the poller's first scan.

    The local subscriber works even when the socket cannot be bound (``live``
    is then false and the poller keeps its fast period).
    """
    loop = asyncio.get_running_loop()
    while True:
        host = await asyncio.to_thread(_attach, home)
        if host is None:
            return WakeSubscription(None, topics, callback, loop)
        with _lock:
            # The last other subscriber closed while we attached: that host is
            # detached and closed, so attach again to the registered one.
            if _hosts.get(host.key) is not host:
                continue
            sub = WakeSubscription(host, topics, callback, loop)
            host.subs = (*tuple(ref for ref in host.subs if ref() is not None), weakref.ref(sub))
            reader = host.reader_loop
            if reader is not None and reader.is_closed():
                host.reader_loop = reader = None
            if reader is None and host.sock is not None:
                _add_reader(host, loop)
            return sub


def _attach(home: Path | str) -> _Host | None:
    """Thread: find or create this process's host for ``home`` and bind it."""
    key = _home_key(home)
    if key is None:
        return None
    with _bind_lock:
        with _lock:
            host = _hosts.get(key)
            if host is None:
                host = _hosts[key] = _Host(key, Path(os.path.abspath(home)))
        if host.sock is None:
            bound = _bind(host.home)
            if bound is not None:
                with _lock:
                    host.sock, host.path, host.identity = bound
    return host


def _bind(home: Path) -> tuple[socket.socket, Path, _Key] | None:
    """Thread: bind ``<pid>.sock`` in a proven private directory, or return None."""
    if not _SUPPORTED:
        return None
    directory = home / "run" / "wake"
    path = directory / _own_name()
    if len(os.fsencode(path)) >= _SUN_PATH:
        return None
    try:
        prepare_socket_directory(directory)
        info = os.lstat(directory)
    except (ValueError, OSError):
        return None
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) & 0o077
    ):
        return None
    _prune(directory)
    try:
        existing = os.lstat(path)
    except FileNotFoundError:
        pass
    except OSError:
        return None
    else:
        # pid reuse or a re-exec: replace our own name only when nothing listens.
        if not stat.S_ISSOCK(existing.st_mode) or _listening(path):
            return None
        _unlink_if_owned(path, (existing.st_dev, existing.st_ino))
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.setblocking(False)
        sock.bind(os.fspath(path))
        bound = os.lstat(path)
        identity = (bound.st_dev, bound.st_ino)
        os.chmod(path, 0o600)
    except OSError:
        sock.close()
        return None
    return sock, path, identity


def _prune(directory: Path) -> None:
    """Thread: remove sockets nobody listens on. Writers never unlink."""
    own = _own_name()
    try:
        names = os.listdir(directory)[:_PRUNE_LIMIT]
    except OSError:
        return
    for name in names:
        if not name.endswith(".sock") or name == own:
            continue
        path = directory / name
        try:
            info = os.lstat(path)
        except OSError:
            continue
        if stat.S_ISSOCK(info.st_mode) and not _listening(path):
            _unlink_if_owned(path, (info.st_dev, info.st_ino))


def _listening(path: Path) -> bool:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        probe.connect(os.fspath(path))
    except OSError as exc:
        # Only a refused or missing peer is stale; any other error keeps the file.
        return exc.errno not in {errno.ECONNREFUSED, errno.ENOENT}
    finally:
        probe.close()
    return True


def _unlink_if_owned(path: Path, identity: _Key) -> None:
    try:
        info = os.lstat(path)
    except OSError:
        return
    if (info.st_dev, info.st_ino) == identity:
        with suppress(FileNotFoundError):
            os.unlink(path)


def _recheck(host: _Host) -> tuple[socket.socket, Path, _Key] | None:
    """Thread: return a fresh binding when the socket file is gone or replaced."""
    with _bind_lock:
        path, identity = host.path, host.identity
        if path is None or identity is None or host.sock is None:
            return None
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            pass
        except OSError:
            return None
        else:
            if (info.st_dev, info.st_ino) == identity:
                return None
        return _bind(host.home)


def _swap(
    host: _Host, fresh: tuple[socket.socket, Path, _Key], loop: asyncio.AbstractEventLoop
) -> None:
    with _lock:
        if not host.live_subs():
            fresh[0].close()
            return
        old = host.sock
        host.sock, host.path, host.identity = fresh
        reader = host.reader_loop
        if reader is None or reader.is_closed() or reader is loop:
            if reader is loop and old is not None:
                loop.remove_reader(old.fileno())
            if old is not None:
                old.close()
            host.reader_loop = None
            _add_reader(host, loop)
            return
    with suppress(RuntimeError):  # the reader loop closed after the check
        reader.call_soon_threadsafe(_move_reader, host, reader, old)


def _move_reader(
    host: _Host, loop: asyncio.AbstractEventLoop, old: socket.socket | None
) -> None:
    with _lock:
        if old is not None:
            if host.reader_loop is loop:
                loop.remove_reader(old.fileno())
            old.close()
        host.reader_loop = None
        if host.live_subs():
            _add_reader(host, loop)


def _add_reader(host: _Host, loop: asyncio.AbstractEventLoop) -> None:
    """Caller holds ``_lock`` and runs on ``loop``."""
    if host.sock is None or host.reader_loop is not None:
        return
    loop.add_reader(host.sock.fileno(), _on_readable, host)
    host.reader_loop = loop


def _install_reader(host: _Host, loop: asyncio.AbstractEventLoop) -> None:
    with _lock:
        if host.reader_loop is None and any(sub._loop is loop for sub in host.live_subs()):
            _add_reader(host, loop)


def _read_mask(sock: socket.socket) -> int:
    """Drain up to ``_READ_LIMIT`` datagrams into one topic mask."""
    count = 0
    mask = 0
    while count < _READ_LIMIT:
        try:
            data = sock.recv(16)
        except OSError:  # drained (EAGAIN) or closed
            break
        count += 1
        if len(data) != 1 or not data[0] or data[0] & ~int(_ALL):
            mask = int(_ALL)  # anything but one known topic byte means all topics
        else:
            mask |= data[0]
    return int(_ALL) if count >= _ALL_TOPICS_AT else mask


def _on_readable(host: _Host) -> None:
    sock = host.sock
    if sock is None:
        return
    mask = _read_mask(sock)
    if not mask:
        return
    topics = WakeTopic(mask)
    with _lock:
        subs = host.live_subs()
    running = asyncio.get_running_loop()
    for sub in subs:
        if not sub.topics & topics:
            continue
        if sub._loop is running:
            sub._fire()
        else:
            with suppress(RuntimeError):
                sub._loop.call_soon_threadsafe(sub._fire)


def _detach(
    host: _Host, loop: asyncio.AbstractEventLoop
) -> tuple[Path, _Key] | None:
    """On the closing subscriber's loop: no I/O but socket close.

    Returns the path to unlink by identity when this was the last subscriber.
    The socket closes here, before the unlink, so a new bind of the same name
    sees a refused probe and replaces it by identity.
    """
    with _lock:
        remaining = host.live_subs()
        host.subs = tuple(weakref.ref(sub) for sub in remaining)
        reader = host.reader_loop
        if not remaining:
            if _hosts.get(host.key) is host:
                del _hosts[host.key]
            return _close_socket(host, loop)
        if reader is loop and not any(sub._loop is loop for sub in remaining):
            if host.sock is not None:
                loop.remove_reader(host.sock.fileno())
            host.reader_loop = None
            successor = remaining[0]._loop
            with suppress(RuntimeError):
                successor.call_soon_threadsafe(_install_reader, host, successor)
    return None


def _close_socket(
    host: _Host, loop: asyncio.AbstractEventLoop | None
) -> tuple[Path, _Key] | None:
    """Caller holds ``_lock``."""
    sock, path, identity = host.sock, host.path, host.identity
    reader = host.reader_loop
    host.sock = host.path = host.identity = None
    host.reader_loop = None
    if sock is None:
        return None
    if reader is not None and reader is loop and not reader.is_closed():
        reader.remove_reader(sock.fileno())
    sock.close()
    return None if path is None or identity is None else (path, identity)


def _release(path: Path, identity: _Key) -> None:
    with _bind_lock:
        with _lock:
            # Linux reuses a freed inode number at once: a live rebind of the
            # same name can match the old identity, so the live host wins.
            if any(host.sock is not None and host.path == path for host in _hosts.values()):
                return
        _unlink_if_owned(path, identity)


def _forget(host: _Host) -> None:
    """A subscription was collected without ``aclose`` (a leaked loop).

    Runs from ``drain_releases`` at a safe point, never inside the finalizer.
    """
    with _lock:
        remaining = host.live_subs()
        host.subs = tuple(weakref.ref(sub) for sub in remaining)
        if remaining:
            return
        if _hosts.get(host.key) is host:
            del _hosts[host.key]
        release = _close_socket(host, None)
    if release is not None:
        _release(*release)


# -- pace ----------------------------------------------------------------------


@dataclass
class PollPace:
    """Pace one poller between its passes.

    Before the first ``passed()``: ``period()`` is fast and ``wait()`` does not
    cool down. After a failed or retry pass the next ``wait()`` sleeps one fast
    period and ignores wakes. After a clean empty pass with a live channel and
    no hold, it waits up to the backstop or a wake.
    """

    fast: float
    hold_until: float = 0.0
    _passes: int = field(default=0, repr=False)
    _cooling: bool = field(default=False, repr=False)
    _busy: bool = field(default=False, repr=False)
    _event: asyncio.Event | None = field(default=None, repr=False)
    _woke: bool = field(default=False, repr=False)
    _announced: bool | None = field(default=None, repr=False)

    @property
    def backstop(self) -> float:
        return max(self.fast, min(BACKSTOP_SECONDS, 30 * self.fast))

    def scanned(self) -> None:
        """Mark the end of the pass's read, before it acknowledges what it found.

        A wake that arrived by now announced the input, including this process's
        own writes during the read (local dispatch). The pass's later writes
        (a delivery claim) announce nothing it found.
        """
        self._announced = self._woke or (self._event is not None and self._event.is_set())

    def passed(self, *, found: bool, retry: bool, failed: bool = False) -> None:
        """Record one pass. ``found``: new durable input first seen on this pass."""
        announced, self._announced = self._announced, None
        if announced is None:
            announced = self._woke or (self._event is not None and self._event.is_set())
        if found and not announced:
            self.hold_until = time.monotonic() + HOLD_SECONDS  # a writer did not wake us
        self._busy = failed or retry or found
        self._cooling = failed or retry
        self._passes += 1

    def period(self, sub: WakeSubscription | None) -> float:
        if self._passes == 0 or sub is None or not sub.live or self._busy:
            return self.fast
        if time.monotonic() < self.hold_until:
            return self.fast
        return self.backstop

    async def wait(self, event: asyncio.Event, sub: WakeSubscription | None) -> bool:
        """Wait for the next pass; True when woken. Clears ``event``."""
        self._event = event
        if self._cooling:
            self._cooling = False
            await self._cool()  # wakes during the cooldown are kept, not acted on
            woke = event.is_set()
        else:
            period = self.period(sub)
            if sub is not None and period > self.fast:
                await sub.verify()
                period = self.period(sub)
            try:
                await asyncio.wait_for(event.wait(), period)
            except TimeoutError:
                woke = False
            else:
                woke = True
        event.clear()
        self._woke = woke
        return woke

    async def _cool(self) -> None:
        await asyncio.sleep(self.fast)
