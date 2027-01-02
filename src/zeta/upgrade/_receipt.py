"""Bounded local I/O for immutable upgrade records (no startup writes)."""

from __future__ import annotations

import json
import os
import secrets
import stat
from contextlib import contextmanager, suppress
from pathlib import Path

from zeta._unix_permissions import _acl_has_no_grants

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_LIMIT = 256 * 1024
# The coordinator's journal of its current or last attempt.
JOURNAL = "coordinator.json"


def _inode(info):
    return info.st_dev, info.st_ino


@contextmanager
def directory(parent, name, *, create=False, private=True):
    """`private=False` is for a shared parent (`run/`) other zeta parts create under their own
    umask: it must be the user's and not world-writable, but its mode stays the user's (a umask
    002 home makes it group-writable). What it holds (`upgrade/`, `hosts/`) is strictly private."""
    if create:
        with suppress(FileExistsError):
            os.mkdir(name, 0o700, dir_fd=parent)
    fd = os.open(name, _DIR, dir_fd=parent)
    try:
        info = os.fstat(fd)
        safe_mode = (info.st_mode == stat.S_IFDIR | 0o700 if private
                     else stat.S_ISDIR(info.st_mode) and not info.st_mode & stat.S_IWOTH)
        if info.st_uid != os.geteuid() or not safe_mode or not _acl_has_no_grants(fd):
            raise ValueError("unsafe upgrade directory")
        if create:
            os.fsync(parent)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def home_dir(home: Path):
    try:
        if not home.is_absolute() or home.resolve(strict=True) != home:
            raise ValueError("upgrade home must be canonical")
    except RuntimeError as exc:
        raise ValueError("cannot resolve upgrade home") from exc
    with directory(None, home) as fd:
        yield fd, (str(home), *_inode(os.fstat(fd)))
        if _inode(os.stat(home, follow_symlinks=False)) != _inode(os.fstat(fd)):
            raise ValueError("upgrade home changed")


@contextmanager
def records(home_fd, *, create=False):
    with directory(home_fd, "run", create=create, private=False) as run, directory(run, "upgrade", create=create) as fd:
        yield fd


def _pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate upgrade record field")
    return obj


def read(parent, name, *, limit=_LIMIT):
    fd = os.open(name, _READ, dir_fd=parent)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (info.st_mode != stat.S_IFREG | 0o600 or info.st_uid != os.geteuid()
                or info.st_nlink != 1 or info.st_size > limit or not _acl_has_no_grants(fd)):
            raise ValueError("unsafe upgrade record")
        raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("oversized upgrade record")
    return json.loads(raw, object_pairs_hook=_pairs)


def _encode(value):
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    if len(payload) > _LIMIT:
        raise ValueError("oversized upgrade record")
    return payload


def publish(parent, name, value):
    """The coordinator/holder owns this name exclusively. Never replace conflicting evidence."""
    payload = _encode(value)
    try:
        existing = read(parent, name)
    except FileNotFoundError:
        pass
    else:
        if json.dumps(existing, separators=(",", ":"), sort_keys=True).encode() != payload:
            raise ValueError("conflicting upgrade record")
        os.fsync(parent)  # retry after an uncertain directory fsync
        return
    _write(parent, name, payload)


def replace(parent, name, value):
    """Atomically replace a mutable state record (journal, presence) that one owner writes."""
    _write(parent, name, _encode(value))


def remove(parent, name):
    with suppress(FileNotFoundError):
        os.unlink(name, dir_fd=parent)
        os.fsync(parent)


def _write(parent, name, payload):
    temp = f".{secrets.token_hex(16)}.tmp"
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(temp, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temp, dir_fd=parent)


def epoch(home_fd):
    value = read(home_fd, "storage-format.json", limit=256)
    if type(value) is not dict or set(value) != {"writer_epoch"} or type(value["writer_epoch"]) is not int:
        raise ValueError("invalid upgrade epoch")
    return value["writer_epoch"]
