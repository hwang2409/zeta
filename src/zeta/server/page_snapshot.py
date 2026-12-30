"""Bounded reuse behind stateless keyset cursors, never a requirement to resume."""

from __future__ import annotations

import os
import stat
import struct
import sys
import threading
import time
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

_MAX_BYTES = 32 * 1024 * 1024
_MAX_ENTRIES = 16
_MAX_AGE = 60.0
_MAX_DEPENDENCIES = 100_000
_RACY_NS = 2_000_000_000
_VERSION = struct.Struct("=QQIqqQ")


def _size(value):
    size = sys.getsizeof(value)
    if isinstance(value, (tuple, list)):
        return size + sum(map(_size, value))
    if isinstance(value, dict):
        return size + sum(_size(k) + _size(v) for k, v in value.items())
    return size


def _capture_cutoff_ns():
    return time.time_ns() - _RACY_NS


def _file_version(path, cutoff_ns):
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    if (max(info.st_ctime_ns, info.st_mtime_ns) >= cutoff_ns or stat.S_ISLNK(info.st_mode)):
        # A write in the same filesystem tick can leave every stat field equal.
        # Never admit or reuse a capture with such a source (or follow links).
        raise ValueError("unstable page dependency")
    return _VERSION.pack(info.st_dev, info.st_ino, info.st_mode, info.st_ctime_ns, info.st_mtime_ns, info.st_size)


class Dependencies:
    """Watch sources before reading; admit only captures outside the racy window."""

    def __init__(self):
        self._cutoff_ns = _capture_cutoff_ns()
        self.versions = {}

    def watch(self, path):
        if self.versions is None:
            return
        path = os.fspath(path)
        if path in self.versions:
            return
        if len(self.versions) >= _MAX_DEPENDENCIES:
            self.versions = None
            return
        try:
            self.versions[path] = _file_version(path, self._cutoff_ns)
        except (OSError, ValueError, struct.error):
            # A probe must not change the owner's handling of unreadable state.
            self.versions = None

    def unchanged(self):
        try:
            return self.versions is not None and all(
                _file_version(path, self._cutoff_ns) == version for path, version in self.versions.items()
            )
        except (OSError, ValueError, struct.error):
            return False


class SortedRows:
    def __init__(self, rows, position, *, descending=False, cap=None):
        self.descending = descending
        ordered = sorted(rows, key=position, reverse=descending)[:cap]
        self.fields = tuple(ordered[0]) if ordered else ()
        self.rows = [tuple(row[name] for name in self.fields) for row in ordered]
        # Store ascending keys even for descending scans so the bisection is strict.
        self.keys = [position(row) for row in (reversed(ordered) if descending else ordered)]

    def after(self, position, limit):
        if position is None:
            offset = 0
        elif self.descending:
            offset = len(self.keys) - bisect_left(self.keys, position)
        else:
            offset = bisect_right(self.keys, position)
        return [dict(zip(self.fields, row)) for row in self.rows[offset:offset + limit]], offset + limit < len(self.rows)


@dataclass(frozen=True, slots=True)
class Snapshot:
    rows: SortedRows
    generation: Any
    dependencies: Dependencies


class PageSnapshots:
    """Latest validated generation per cursor scope. Eviction is a cache miss."""

    def __init__(self):
        self._lock = threading.Lock()
        self._entries = OrderedDict()
        self._bytes = 0
        self._closed = False

    def _remove(self, key):
        _, _, size = self._entries.pop(key)
        self._bytes -= size

    def _expire(self):
        now = time.monotonic()
        for key, (_, expires, _) in tuple(self._entries.items()):
            if expires <= now:
                self._remove(key)

    def get(self, key):
        with self._lock:
            self._expire()
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return entry[0]
        return None

    def put(self, key, snapshot):
        deps = snapshot.dependencies
        size = 512 + _size(key) + _size(snapshot.rows.rows) + _size(snapshot.rows.keys)
        size += _size(snapshot.generation) + _size(deps.versions) + _size(snapshot.rows.fields)
        if size > _MAX_BYTES:
            return
        with self._lock:
            if self._closed:
                return
            self._expire()
            if key in self._entries:
                self._remove(key)
            while len(self._entries) >= _MAX_ENTRIES or self._bytes + size > _MAX_BYTES:
                self._remove(next(iter(self._entries)))
            self._entries[key] = snapshot, time.monotonic() + _MAX_AGE, size
            self._bytes += size

    def close(self):
        with self._lock:
            self._closed = True
            self._entries.clear()
            self._bytes = 0
