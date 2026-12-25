"""Epoch-gated lock order and qualified, atomic status artifacts."""

from __future__ import annotations

import fcntl
import os
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path

from .._unix_permissions import Absent, private_dir
from ..authority import store as authority
from ..authority import wire as w
from ..core.session_files import atomic_publish_file
from ..storage_format import STATUS_FACTS_EPOCH, StorageFeature, feature_enabled
from .bootstrap import FENCE, RECEIVERS, empty_receivers

__all__ = ["FENCE", "RECEIVERS", "empty_receivers"]

LOCAL = "mesh_status.v1.json"
MAX_RECEIVERS = 64 << 20
_LOCAL = threading.local()
_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


@contextmanager
def _mesh(home_fd: int):
    with authority.Transaction(home_fd, 0)._mesh(False) as fd:
        yield fd


def _inode(stat):
    return stat.st_dev, stat.st_ino


def _fence_inode(info):
    authority._qualify(info, directory=False)
    w.require(info.st_size == 0, "invalid_status_fence")
    return _inode(info)


def enabled(epoch: int) -> bool:
    return feature_enabled(epoch, StorageFeature.MESH_STATUS_RECEIVERS)


def held(home: Path) -> bool:
    return getattr(_LOCAL, "home", None) == home.absolute()


def receiver_held() -> bool:
    return getattr(_LOCAL, "receiver", False)


@contextmanager
def status_transaction(home: Path, epoch: int, *, pinned_fd=None, nonblocking=False):
    w.require(enabled(epoch), "feature_disabled")
    w.require(getattr(_LOCAL, "home", None) is None and not authority.authority_held() and not receiver_held(),
              "status_lock_order")
    with _open_fence(home, pinned_fd, nonblocking) as mesh:
        _LOCAL.home = home.absolute()
        try:
            yield mesh
        finally:
            _LOCAL.home = None


@contextmanager
def _open_fence(home, pinned_fd, nonblocking):
    from contextlib import ExitStack

    with ExitStack() as stack:
        try:
            if pinned_fd is None:
                directory = private_dir(home, create=False)
                w.require(not isinstance(directory, Absent))
                pinned_fd = stack.enter_context(directory).fd
            authority._qualify(os.fstat(pinned_fd), directory=True)
            mesh = stack.enter_context(_mesh(pinned_fd))
            fd = os.open(FENCE, _FLAGS, dir_fd=mesh)
            stack.callback(os.close, fd)
            identity = _fence_inode(os.fstat(fd))
            fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
            w.require(identity == _fence_inode(os.fstat(fd)) == _fence_inode(
                os.stat(FENCE, dir_fd=mesh, follow_symlinks=False)))
            w.require(_inode(os.fstat(mesh)) == _inode(os.stat("mesh", dir_fd=pinned_fd, follow_symlinks=False)))
        except BlockingIOError:
            raise
        except (OSError, ValueError):
            raise w.AuthorityRefusal("invalid_status_fence") from None
        previous = getattr(_LOCAL, "mesh", None)
        _LOCAL.mesh = mesh
        try:
            yield mesh
        finally:
            _LOCAL.mesh = previous


def authority_fence(home, epoch, **kwargs):
    return status_transaction(home, epoch, **kwargs) if enabled(epoch) and not held(home) else nullcontext()


@contextmanager
def receiver_locked():
    mesh = getattr(_LOCAL, "mesh", None)
    w.require(mesh is not None and not authority.authority_held() and not receiver_held(), "status_lock_order")
    guard = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=mesh)
    try:
        fcntl.flock(guard, fcntl.LOCK_EX)
        _LOCAL.receiver = True
        try:
            yield mesh
        finally:
            _LOCAL.receiver = False
    finally:
        os.close(guard)


def read_bytes(dfd: int, name: str, limit: int) -> bytes:
    fd = os.open(name, _FLAGS, dir_fd=dfd)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        authority._qualify(info, directory=False)
        w.require(info.st_size <= limit)
        body = file.read(limit + 1)
        w.require(len(body) <= limit)
        return body


def write(dfd: int, name: str, row: dict, limit: int):
    raw = w.canonical(row)
    w.require(len(raw) <= limit, "status_capacity")
    atomic_publish_file(dfd, name, raw)


def initialize(home_fd: int, previous_epoch: int):
    """Only under the exclusive storage format lock, before epoch publication."""
    tx = authority.Transaction(home_fd, previous_epoch)
    current = authority.security_head(tx.read())
    with tx._mesh(True) as mesh:
        try:
            fd = os.open(FENCE, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                         0o600, dir_fd=mesh)
        except FileExistsError:
            # May resume an interrupted epoch advance, not repair a live fence.
            fd = os.open(FENCE, _FLAGS, dir_fd=mesh)
        try:
            _fence_inode(os.fstat(fd))
            os.fsync(fd)
        finally:
            os.close(fd)
        row = empty_receivers(current.digest)
        try:
            old = read_bytes(mesh, RECEIVERS, MAX_RECEIVERS)
        except FileNotFoundError:
            write(mesh, RECEIVERS, row, MAX_RECEIVERS)
        else:
            from .receiver import decode_receivers

            if previous_epoch == STATUS_FACTS_EPOCH and w.decode(old).keys() == {
                "version", "state", "rebuild_started_at", "authority_digest", "heads", "shells",
            }:
                # Epoch 28 never observed source episodes. Do not carry its
                # heads into epoch 29 as though they had an audit trail.
                new = empty_receivers(current.digest, row["history_observed_since"])
                write(mesh, RECEIVERS, new, MAX_RECEIVERS)
            else:
                existing = decode_receivers(old)
                w.require(existing["authority_digest"] == current.digest and not existing["heads"],
                          "invalid_receiver_store")
        os.fsync(mesh)
