"""Stdlib-only format bootstrap primitives, shared by local and SSH writers."""

import hashlib
import json
import os
import secrets
import stat
from datetime import datetime, timezone

FENCE = "status.fence"
RECEIVERS = "status_receivers.v1.json"
EMPTY_HEAD = "sha256:" + hashlib.sha256(b"null").hexdigest()


# The body is shipped to Python 3.8 over SSH.
def empty_receivers(digest=EMPTY_HEAD, started=None):
    return {"version": 1, "state": "ready" if started is None else "rebuilding",
            "rebuild_started_at": started, "authority_digest": digest, "heads": [], "shells": [],
            "authority_generation": None, "authority_changed_at": None,
            "current_episodes": [], "tombstones": [], "history_days": [],
            "history_observed_since": started or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")}  # noqa: UP017


def _publish_format_file(home_fd: int, name: str, body: bytes) -> None:
    temporary = f".{name}.{secrets.token_hex(16)}.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=home_fd)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, name, src_dir_fd=home_fd, dst_dir_fd=home_fd)
        os.fsync(home_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=home_fd)
        except FileNotFoundError:
            pass


def _initialize_fresh_mesh_status(home_fd: int) -> None:
    """Initialize an empty home before publishing its epoch (also shipped to SSH)."""
    try:
        os.mkdir("mesh", 0o700, dir_fd=home_fd)
    except FileExistsError:
        pass  # An empty, private mesh directory is not gated state.
    mesh_fd = os.open("mesh", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=home_fd)
    try:
        info = os.fstat(mesh_fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError("unsafe mesh directory")
        if os.listdir(mesh_fd):
            raise FileExistsError("mesh state already exists")
        _publish_format_file(mesh_fd, FENCE, b"")
        _publish_format_file(mesh_fd, RECEIVERS,
                             json.dumps(empty_receivers(), sort_keys=True, separators=(",", ":")).encode())
        os.fsync(home_fd)
    finally:
        os.close(mesh_fd)
