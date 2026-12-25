"""Offline enrollment and live reads of named public controller credentials."""

from __future__ import annotations

import fcntl
import os
import re
import threading
from pathlib import Path

from .._unix_permissions import Absent, open_directory, open_file, private_dir, publish
from ..storage_format import StorageFeature, feature_enabled, offline_home
from . import wire as w

_FILENAME = "controller-policy.json"
_LIMIT = 16 * 1024
_NAME = re.compile(r"[a-z][a-z0-9-]{0,31}")
PERMISSION = "mesh.root_authorization"


class PolicyUnavailable(Exception):
    """Malformed, unsafe, or rolled back controller policy."""


def name(value: object) -> str:
    w.require(type(value) is str and len(value) <= 32 and _NAME.fullmatch(value) is not None)
    return value


def _mesh(home_fd: int):
    return open_directory("mesh", parent_fd=home_fd, label="mesh", error=PolicyUnavailable)


def _key_id(raw: bytes) -> str:
    return w.sha(b"zeta.serve.controller-key.v1\0" + raw)


def _entry(row: object) -> None:
    w.exact(row, "name generation key_id public_key algorithm permissions state")
    name(row["name"])
    w.integer(row["generation"], 1)
    w.require(row["key_id"] == _key_id(w.binary(row["public_key"], 32)))
    w.require(row["algorithm"] == "Ed25519" and row["permissions"] == [PERMISSION])
    w.enum(row["state"], {"enabled", "revoked"})


def _read(mesh: int) -> dict | None:
    try:
        with open_file(mesh, _FILENAME, label="controller policy", error=PolicyUnavailable) as file:
            raw = file.read(_LIMIT + 1)
        w.require(len(raw) <= _LIMIT)
        data = w.decode(raw)
        w.require(raw == w.canonical(data))
        w.exact(data, "version revision controllers")
        w.require(w.integer(data["version"], 1) == 1)
        w.integer(data["revision"], 1)
        rows = data["controllers"]
        w.sequence(rows, _entry, 16, order=lambda row: row["name"])
        w.require(len({row["key_id"] for row in rows}) == len(rows))
        return data
    except FileNotFoundError:
        return None
    except (w.AuthorityRefusal, OSError):
        raise PolicyUnavailable() from None


class ControllerPolicy:
    """Live policy reader; serialize reads and pin a process-local rollback floor."""

    def __init__(self, home: Path):
        self._home = home
        self._lock = threading.Lock()
        self._last: dict | None = None

    def enabled(self, credential_name: str | None = None) -> dict | None:
        with self._lock:
            try:
                home = private_dir(self._home, create=False)
                data = None
                if not isinstance(home, Absent):
                    with home, _mesh(home.fd) as mesh:
                        data = _read(mesh)
            except FileNotFoundError:
                data = None
            except (OSError, ValueError):
                raise PolicyUnavailable() from None
            if self._last is not None:
                if data is None or data["revision"] < self._last["revision"]:
                    raise PolicyUnavailable()
                if data["revision"] == self._last["revision"] and data != self._last:
                    raise PolicyUnavailable()
                current = {row["name"]: row for row in data["controllers"]}
                for old in self._last["controllers"]:
                    new = current.get(old["name"])
                    if new is None or new["generation"] < old["generation"] or (
                        new["generation"] == old["generation"] and new != old
                    ):
                        raise PolicyUnavailable()
            self._last = data
            if data is not None:
                for row in data["controllers"]:
                    if row["state"] == "enabled" and credential_name in (None, row["name"]):
                        return dict(row, permissions=list(row["permissions"]))
            return None


def offline_command(home: Path, action: str, *, credential_name=None, public_key_file=None,
                    expected_generation=None) -> dict:
    with offline_home(home) as (epoch, fd):
        w.require(feature_enabled(epoch, StorageFeature.ROOT_AUTHORIZATION), "feature_disabled")
        if action == "list":
            try:
                with _mesh(fd) as mesh:
                    return _read(mesh) or {"version": 1, "revision": 0, "controllers": []}
            except FileNotFoundError:
                return {"version": 1, "revision": 0, "controllers": []}
        credential_name = name(credential_name)
        if action != "revoke":
            with public_key_file.open("rb") as file:
                public_key = file.read(44).decode("ascii")
            key_id = _key_id(w.binary(public_key, 32))
        try:
            os.mkdir("mesh", 0o700, dir_fd=fd)
            os.fsync(fd)
        except FileExistsError:
            pass
        with _mesh(fd) as mesh:
            # The directory is the stable policy lock across atomic file replacements.
            fcntl.flock(mesh, fcntl.LOCK_EX)
            data = _read(mesh) or {"version": 1, "revision": 0, "controllers": []}
            rows = data["controllers"]
            current = next((row for row in rows if row["name"] == credential_name), None)
            if action == "enroll":
                w.require(current is None and len(rows) < 16, "controller_enrollment_refused")
                current = {"name": credential_name, "generation": 1, "algorithm": "Ed25519",
                           "permissions": [PERMISSION], "state": "enabled"}
                rows.append(current)
            else:
                w.require(current is not None and current["state"] == "enabled" and
                          current["generation"] == w.integer(expected_generation, 1), "stale_generation")
                current["generation"] = w.integer(current["generation"] + 1, 1)
            if action == "revoke":
                current["state"] = "revoked"
            else:
                w.require(all(row.get("key_id") != key_id for row in rows), "controller_key_already_registered")
                current.update(public_key=public_key, key_id=key_id)
            rows.sort(key=lambda row: row["name"])
            data["revision"] = w.integer(data["revision"] + 1, 1)
            publish(mesh, _FILENAME, w.canonical(data))
            return data
