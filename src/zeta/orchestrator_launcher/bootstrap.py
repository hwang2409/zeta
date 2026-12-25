"""One-shot launcher lease transfer over an already private local connection."""

from __future__ import annotations

import array
import os
import selectors
import socket
import sys
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from .._unix_permissions import Absent, private_dir
from ..authority import wire
from ..core.session_execution import OwnerHint, OwnerSurface, SessionExecutionLease
from ..core.session_files import session_directory
from ..tools._shared._external_identity import identity
from .process_control import _peer_pid, _socket_info, private_listener
from .reservation import SpawnReservation

_TIMEOUT = 3
_LIVENESS_POLL = 0.05
# Hang guard for a live but silent child, not a start-up latency budget.
_START_LIMIT = 60
_HELLO = b"zeta-launch-v1\0"
_SURFACES = {"tui": b"t", "headless": b"h"}


def _hello(session_id: str, surface: OwnerSurface, generation: int) -> bytes:
    wire.pattern(session_id, r"[0-9a-f]{32}")
    wire.require(surface in _SURFACES and type(generation) is int and 1 <= generation < 2**63)
    return _HELLO + bytes.fromhex(session_id) + _SURFACES[surface] + generation.to_bytes(8, "big")


def _read(connection: socket.socket, size: int, deadline: float) -> bytes:
    data = bytearray()
    while len(data) < size:
        _timeout(connection, deadline)
        chunk = connection.recv(size - len(data))
        if not chunk:
            raise OSError("incomplete launcher handoff")
        data.extend(chunk)
    return bytes(data)


def _timeout(connection: socket.socket, deadline: float) -> None:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("launcher handoff expired")
    connection.settimeout(remaining)


def _await_child(sock: socket.socket, alive: Callable[[], None]) -> None:
    """Child start-up is not on the handshake clock; the exact child's liveness bounds it.

    A live child that never sends (stopped, or stuck in a syscall) meets one fixed outer
    limit instead. The child is not signalled: the caller closes its end, so the child
    reads EOF or gets EPIPE and exits by itself.
    """
    limit = monotonic() + _START_LIMIT
    with selectors.DefaultSelector() as selector:
        selector.register(sock, selectors.EVENT_READ)
        while not selector.select(_LIVENESS_POLL):
            alive()
            if monotonic() >= limit:
                raise wire.AuthorityRefusal("process_start_failed")


@contextmanager
def rendezvous(path: Path):
    """A private tmux pane can connect once; unlink before accepting its proof."""
    with ExitStack() as owner:
        listener = owner.enter_context(private_listener(path))
        used = False

        def accept(alive: Callable[[], None]):
            nonlocal used
            if used:
                raise OSError("launcher rendezvous already used")
            used = True
            _await_child(listener, alive)
            _timeout(listener, monotonic() + _TIMEOUT)
            connection, _ = listener.accept()
            try:
                owner.close()
            except BaseException:
                connection.close()
                raise
            return connection

        yield accept


def connect_rendezvous(path: Path) -> socket.socket:
    directory = private_dir(path.parent, create=False)
    if isinstance(directory, Absent):
        raise OSError("missing launcher rendezvous directory")
    peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with directory:
            _socket_info(directory.fd, path.name)
            peer.settimeout(_TIMEOUT)
            peer.connect(str(path))
        return peer
    except BaseException:
        peer.close()
        raise


def offer(connection: socket.socket, lease: SessionExecutionLease, *, sessions: Path, session_id: str,
          owner: OwnerHint, generation: int, birth: tuple[int, ...], commit: Callable[[str], None],
          inherited: bool = False) -> None:
    """Release the lease only after proving the exact child and committing."""
    with connection:
        def prove_process():
            process = identity(owner.pid)
            if process is None or process.birth != birth or process.zombie or (inherited and process.parent != os.getpid()):
                raise OSError("launcher handoff process mismatch")

        # Darwin reports the peer end's last user: for an inherited socketpair that is this
        # launcher until the exact child takes over the end, then that child. Both are sound:
        # this process created the pair and passed the other end only to the exact child,
        # whose pid, birth and parent prove_process checks. A rendezvous peer connected on
        # its own, so only the exact child pid is accepted there.
        peers = {os.getpid(), owner.pid} if inherited else {owner.pid}
        if _peer_pid(connection) not in peers:
            raise OSError("launcher handoff peer mismatch")
        _await_child(connection, prove_process)
        deadline = monotonic() + _TIMEOUT
        hello = _hello(session_id, owner.surface, generation)
        if _read(connection, len(hello), deadline) != hello:
            raise OSError("launcher handoff peer mismatch")

        def send(fd):
            prove_process()
            _timeout(connection, deadline)
            sent = connection.sendmsg([b"L"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))])
            if sent != 1:
                raise OSError("incomplete launcher handoff")
            _timeout(connection, deadline)
            connection.sendall(bytes.fromhex(lease.epoch))

        prove_process()
        with session_directory(sessions, session_id, lifetime=True) as (_, directory):
            lease.handoff(directory, owner, commit, send)


@dataclass(frozen=True, slots=True)
class ReservedHandoff:
    """One launch locator. Authority comes from SCM_RIGHTS and the persisted proof."""

    connection: socket.socket
    device: str
    operation_digest: str
    generation: int
    parent_pid: int
    # The headless launcher reads this child's stderr only until the handoff completes.
    launcher_stderr: bool = False

    def mark_resident_ready(self, home, session_id, project_id, lease: SessionExecutionLease):
        SpawnReservation(home, self.device, self.operation_digest).prove_adoption(
            session_id=session_id, project_id=project_id, surface="headless",
            generation=self.generation, epoch=lease.epoch, ready_lease=lease,
        )

    @contextmanager
    def receive(self, home, session_id, project_id, surface: OwnerSurface):
        reservation = SpawnReservation(home, self.device, self.operation_digest)

        def prove(epoch):
            reservation.prove_adoption(session_id=session_id, project_id=project_id, surface=surface,
                                       generation=self.generation, epoch=epoch)

        with adopt(self.connection, sessions=home / "sessions", session_id=session_id, surface=surface,
                   generation=self.generation, expected_parent=self.parent_pid, prove=prove) as lease:
            if self.launcher_stderr:
                _release_launcher_stderr()
            yield lease


def _release_launcher_stderr() -> None:
    """The launcher closed its unlinked diagnostic file; later stderr must not grow it unseen."""
    sys.stderr.flush()
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 2)
    finally:
        os.close(null)


@contextmanager
def inherited_handoff(locator: str):
    """Decode a local locator; the receiving side still proves the socket and lease."""
    fields = locator.split(":")
    wire.require(len(fields) == 4, "invalid_delivery")
    fd, device, digest, generation = fields
    wire.pattern(fd, r"[1-9][0-9]{0,8}")
    wire.pattern(generation, r"[1-9][0-9]{0,18}")
    wire.require(3 <= int(fd) and int(generation) < 2**63, "invalid_delivery")
    wire.device(device)
    wire.pattern(digest, r"[0-9a-f]{64}")
    with socket.socket(fileno=int(fd)) as connection:
        os.set_inheritable(connection.fileno(), False)
        wire.require(connection.family == socket.AF_UNIX and connection.type == socket.SOCK_STREAM,
                     "invalid_delivery")
        yield ReservedHandoff(connection, device, digest, int(generation), os.getppid(), launcher_stderr=True)


@contextmanager
def pane_handoff(locator: str):
    """Locate the private pane rendezvous; adoption still needs the committed lease."""
    fields = locator.split(":", 4)
    wire.require(len(fields) == 5, "invalid_delivery")
    parent, device, digest, generation, path = fields
    wire.pattern(parent, r"[1-9][0-9]{0,8}")
    wire.pattern(generation, r"[1-9][0-9]{0,18}")
    wire.device(device)
    wire.pattern(digest, r"[0-9a-f]{64}")
    wire.require(int(generation) < 2**63 and Path(path).is_absolute(), "invalid_delivery")
    with connect_rendezvous(Path(path)) as connection:
        yield ReservedHandoff(connection, device, digest, int(generation), int(parent))


@contextmanager
def adopt(connection: socket.socket, *, sessions: Path, session_id: str, surface: OwnerSurface,
          generation: int, expected_parent: int, prove: Callable[[str], None]):
    """Adopt one OS-transferred file description, then run the normal session opener."""
    fds = array.array("i")
    try:
        with connection:
            deadline = monotonic() + _TIMEOUT
            _timeout(connection, deadline)
            if _peer_pid(connection) != expected_parent:
                raise OSError("launcher handoff parent mismatch")
            connection.sendall(_hello(session_id, surface, generation))
            _timeout(connection, deadline)
            message, ancillary, flags, _ = connection.recvmsg(
                1, socket.CMSG_SPACE(2 * fds.itemsize), getattr(socket, "MSG_CMSG_CLOEXEC", 0),
            )
            for level, kind, data in ancillary:
                if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                    fds.frombytes(data[:len(data) - len(data) % fds.itemsize])
            for fd in fds:
                os.set_inheritable(fd, False)
            if (message != b"L" or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
                    or len(ancillary) != 1 or len(fds) != 1):
                raise OSError("invalid launcher handoff")
            epoch = _read(connection, 16, deadline).hex()
            _timeout(connection, deadline)
            if connection.recv(1):
                raise OSError("extra launcher handoff data")
        prove(epoch)
        with session_directory(sessions, session_id, lifetime=True) as (_, directory):
            lease = SessionExecutionLease.adopt_handoff(directory, fds[0], epoch, OwnerHint(surface))
            fds.pop()
            try:
                yield lease
            finally:
                lease.close()
    finally:
        for fd in fds:
            os.close(fd)
