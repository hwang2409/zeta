"""One cooperative stop request to an exact running lease; never signal a pid."""

from __future__ import annotations

import asyncio
import ctypes
import os
import socket
import stat
import struct
import sys
from contextlib import asynccontextmanager, contextmanager, suppress
from functools import cache
from pathlib import Path

from .._unix_permissions import Absent, private_dir
from ..authority import wire
from ..core.session_execution import StaleSessionOwnerError
from ..core.session_files import SessionError
from .adapter import ProcessProof, live_birth

_TIMEOUT = 2
_REPLY = {b"s": "signalled", b"b": "not_quiescent"}


@cache
def _darwin_getpeereid():
    query = ctypes.CDLL(None, use_errno=True).getpeereid
    query.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint))
    query.restype = ctypes.c_int
    return query


def _peer_pid(sock: socket.socket) -> int:
    if sys.platform == "darwin":
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        if _darwin_getpeereid()(sock.fileno(), ctypes.byref(uid), ctypes.byref(gid)) or uid.value != os.geteuid():
            raise OSError("unproved process control peer")
        return sock.getsockopt(0, 0x002)  # SOL_LOCAL, LOCAL_PEERPID
    if sys.platform == "linux":
        pid, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
        if uid == os.geteuid():
            return pid
    raise OSError("unproved process control peer")


def _frame(epoch: str, generation: int) -> bytes:
    wire.pattern(epoch, r"[0-9a-f]{32}")
    wire.require(type(generation) is int and 1 <= generation < 2**63)
    return b"zeta-stop-v1\0" + bytes.fromhex(epoch) + generation.to_bytes(8, "big")


def _socket_info(directory: int, name: str) -> os.stat_result:
    result = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if (not stat.S_ISSOCK(result.st_mode) or stat.S_IMODE(result.st_mode) != 0o600
            or result.st_uid != os.geteuid() or result.st_nlink != 1):
        raise OSError("unproved process control path")
    return result


@asynccontextmanager
async def stop_endpoint(path: Path, *, lease, generation: int, accept):
    """Serve one fixed-size frame at a time, fenced by the runtime's exact lease.

    The caller owns the short, private runtime directory and the generation.
    `accept` runs synchronously on the resident loop and must atomically verify
    quiescence, close admission and latch shutdown when returning true.
    """
    frame = _frame(lease.epoch, generation)
    lease.assert_owned()
    event_loop = asyncio.get_running_loop()

    async def serve(listener):
        while True:
            peer, _ = await event_loop.sock_accept(listener)
            stopped = False
            with peer, suppress(OSError, TimeoutError, SessionError, StaleSessionOwnerError):
                if _peer_pid(peer) <= 0:
                    continue
                peer.setblocking(False)
                async with asyncio.timeout(_TIMEOUT):
                    received = bytearray()
                    while len(received) <= len(frame):
                        block = await event_loop.sock_recv(peer, len(frame) + 1 - len(received))
                        if not block:
                            break
                        received.extend(block)
                    if received != frame:
                        continue
                    lease.assert_owned()
                    stopped = accept()
                    await event_loop.sock_sendall(peer, b"s" if stopped else b"b")
            # The shutdown decision is final even if its requester disconnects
            # before receiving the acknowledgement.
            if stopped:
                listener.close()
                return

    with private_listener(path) as listener:
        listener.setblocking(False)
        task = asyncio.create_task(serve(listener))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


@contextmanager
def private_listener(path: Path):
    directory = private_dir(path.parent, create=False)
    if isinstance(directory, Absent):
        raise OSError("missing process control directory")
    with directory, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))  # never remove or adopt an existing pathname on bind failure
        original = os.stat(path.name, dir_fd=directory.fd, follow_symlinks=False)
        try:
            os.chmod(path.name, 0o600, dir_fd=directory.fd, follow_symlinks=False)
            if not os.path.samestat(original, _socket_info(directory.fd, path.name)):
                raise OSError("process control path changed")
            listener.listen(1)
            yield listener
        finally:
            with suppress(FileNotFoundError):
                info = os.stat(path.name, dir_fd=directory.fd, follow_symlinks=False)
                if os.path.samestat(original, info):
                    os.unlink(path.name, dir_fd=directory.fd)


def request_stop(path: Path, proof: ProcessProof) -> str:
    """Only the connected process can confirm a stop; no pid-based fallback."""
    try:
        frame = _frame(proof.execution_epoch, proof.generation)
        directory = private_dir(path.parent, create=False)
        if isinstance(directory, Absent):
            return "unavailable"
        with directory, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            _socket_info(directory.fd, path.name)
            peer.settimeout(_TIMEOUT)
            peer.connect(str(path))
            if _peer_pid(peer) != proof.pid or live_birth(proof.pid) != proof.birth_token:
                return "unavailable"
            peer.sendall(frame)
            peer.shutdown(socket.SHUT_WR)
            return _REPLY.get(peer.recv(2), "unavailable")
    except (OSError, ValueError):
        return "unavailable"
