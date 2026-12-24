"""Pinned launcher owner file access. No process or inbox work runs under this lock."""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager

from ..authority import wire
from ..authority.store import Transaction, _qualify, read_mesh_json
from ..core.session_files import atomic_publish_file
from ..storage_format import StorageFeature, feature_enabled, open_writer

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
def locked(home, device, *, create=False):
    """Serialize launcher CAS writers on an epoch-gated, pinned home directory."""
    wire.device(device)
    with open_writer(home) as lease:
        epoch = lease.observed_epoch
        wire.require(feature_enabled(epoch, StorageFeature.ORCHESTRATOR_LAUNCHER), "feature_disabled")
        transaction = Transaction(lease.directory_fd, epoch)
        with transaction._mesh(create) as directory:
            flags = (os.O_RDWR | os.O_CREAT) if create else os.O_RDONLY
            fd = os.open(LOCK, flags | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
            try:
                _qualify(os.fstat(fd), directory=False)
                fcntl.flock(fd, fcntl.LOCK_EX if create else fcntl.LOCK_SH)
                wire.require(os.path.samestat(os.fstat(fd), os.stat(LOCK, dir_fd=directory, follow_symlinks=False)),
                             "state_unavailable")
                active = _aggregate(read_mesh_json(directory, ACTIVE, ACTIVE_BYTES), device,
                                    records=MAX_RECORDS, controls=MAX_CONTROLS, latest_status=MAX_RECORDS)
                tombstones = _aggregate(read_mesh_json(directory, TOMBSTONES, TOMBSTONE_BYTES), device, entries=MAX_TOMBSTONES)
                yield directory, active, tombstones
            finally:
                os.close(fd)


def publish(directory, name, data):
    limit = {ACTIVE: ACTIVE_BYTES, TOMBSTONES: TOMBSTONE_BYTES}[name]
    raw = wire.canonical(data)
    wire.require(len(raw) <= limit, "authority_capacity")
    atomic_publish_file(directory, name, raw)
