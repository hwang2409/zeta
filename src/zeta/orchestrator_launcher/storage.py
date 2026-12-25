"""Pinned launcher owner file access. No process or inbox work runs under this lock."""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

from .._unix_permissions import Absent, private_dir
from ..authority import wire
from ..authority.store import Transaction, _qualify, read_mesh_json
from ..core.session_files import atomic_publish_file
from ..storage_format import (
    StorageFeature,
    _read_manifest,
    feature_enabled,
    open_writer,
    writer_epoch,
)

ACTIVE = "orchestrator_launches.v1.json"
TOMBSTONES = "orchestrator_tombstones.v1.json"
LOCK = "orchestrator_launches.lock"
MAX_RECORDS = 256
MAX_CONTROLS = 64
MAX_TOMBSTONES = 50_000
ACTIVE_BYTES = 4 * 1024 * 1024
# Key plus canonical, closed tombstone value and separators.
TOMBSTONE_ENTRY_BYTES = 2048
TOMBSTONE_BYTES = 256 + MAX_TOMBSTONES * TOMBSTONE_ENTRY_BYTES


def _aggregate(value, device, **maps):
    if value is None:
        return {"version": 1, "device_id": device, **{key: {} for key in maps}}
    wire.exact(value, "version device_id " + " ".join(maps))
    wire.require(type(value["version"]) is int and value["version"] == 1 and value["device_id"] == device)
    for key, cap in maps.items():
        wire.require(type(value[key]) is dict and len(value[key]) <= cap, "state_unavailable")
        for digest in value[key]:
            wire.pattern(digest, r"[0-9a-f]{64}")
    return value


@contextmanager
def _existing_home(home, *, write, expected_home_fd=None):
    path = Path(home).expanduser()
    directory = private_dir(path, create=False)
    if isinstance(directory, Absent):
        raise FileNotFoundError(path)
    with directory:
        if expected_home_fd is not None:
            wire.require(os.path.samestat(os.fstat(directory.fd), os.fstat(expected_home_fd)), "target_mismatch")
        epoch = _read_manifest(path, directory.fd)
        wire.require(epoch <= writer_epoch() and feature_enabled(epoch, StorageFeature.ORCHESTRATOR_LAUNCHER),
                     "feature_disabled")
        if not write:
            yield Transaction(directory.fd, epoch)
            return
        info = os.fstat(directory.fd)
        with open_writer(path, expected_identity=(info.st_dev, info.st_ino)) as lease:
            wire.require(lease.observed_epoch == epoch, "state_unavailable")
            yield Transaction(lease.directory_fd, epoch)


@contextmanager
def locked(home, device, *, create=False, expected_home_fd=None):
    """Read existing launcher state or serialize an epoch-gated CAS write."""
    if device is not None:
        wire.device(device)
    else:
        wire.require(not create)
    with (_existing_home(home, write=create, expected_home_fd=expected_home_fd) as transaction,
          transaction._mesh(create) as directory):
        flags = (os.O_RDWR | os.O_CREAT) if create else os.O_RDONLY
        fd = os.open(LOCK, flags | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
        try:
            _qualify(os.fstat(fd), directory=False)
            fcntl.flock(fd, fcntl.LOCK_EX if create else fcntl.LOCK_SH)
            wire.require(os.path.samestat(os.fstat(fd), os.stat(LOCK, dir_fd=directory, follow_symlinks=False)),
                         "state_unavailable")
            raw_active = read_mesh_json(directory, ACTIVE, ACTIVE_BYTES)
            if device is None:
                wire.require(type(raw_active) is dict, "effect_missing")
                device = wire.device(raw_active.get("device_id"))
            active = _aggregate(raw_active, device,
                                records=MAX_RECORDS, controls=MAX_CONTROLS, latest_status=MAX_RECORDS)
            tombstones = _aggregate(read_mesh_json(directory, TOMBSTONES, TOMBSTONE_BYTES), device, entries=MAX_TOMBSTONES)
            # The paired snapshot is usable only while this inode is still
            # the launcher owner's lock. Recheck after reading both files.
            def prove_lock():
                try:
                    current = os.stat(LOCK, dir_fd=directory, follow_symlinks=False)
                    held = os.fstat(fd)
                    _qualify(held, directory=False)
                except OSError:
                    raise wire.AuthorityRefusal("invalid_store") from None
                wire.require(os.path.samestat(held, current), "invalid_store")

            prove_lock()
            open_snapshot = True

            def publish(name, data):
                wire.require(create and open_snapshot, "state_unavailable")
                if name == ACTIVE:
                    limit = ACTIVE_BYTES
                    _aggregate(data, device, records=MAX_RECORDS, controls=MAX_CONTROLS, latest_status=MAX_RECORDS)
                else:
                    wire.require(name == TOMBSTONES, "invalid_store")
                    limit = TOMBSTONE_BYTES
                    _aggregate(data, device, entries=MAX_TOMBSTONES)
                wire.require(data is not None, "invalid_store")
                raw = wire.canonical(data)
                wire.require(len(raw) <= limit, "authority_capacity")
                prove_lock()
                atomic_publish_file(directory, name, raw)

            try:
                yield (publish if create else None), active, tombstones
            finally:
                open_snapshot = False
        finally:
            os.close(fd)
