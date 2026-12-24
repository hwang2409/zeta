"""One ordinary transfer admission rule, shipped unchanged to the SSH installer."""

import contextlib
import fcntl
import json
import os
import re
import stat

from ..core.session_tree_budget import _SIDECAR
from ..core.session_tree_budget.ledger import _MAX_BYTES
from ..storage_format import FEATURE_EPOCHS, StorageFeature

_MESH_EPOCH = FEATURE_EPOCHS[StorageFeature.MESH_AUTHORITY]


class RemoteOperationRefusal(ValueError):
    pass


def _authority_present(home_fd):
    try:
        mesh_fd = os.open("mesh", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=home_fd)
    except FileNotFoundError:
        return False
    try:
        info = os.fstat(mesh_fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise RemoteOperationRefusal("mesh authority state is unsafe or unavailable")
        try:
            os.stat("authority.json", dir_fd=mesh_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
    finally:
        os.close(mesh_fd)
    return True


def _reject_dual_ledger(snapshot):
    try:
        fd = os.open(snapshot / _SIDECAR, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _MAX_BYTES:
            raise RemoteOperationRefusal("invalid session budget record")
        row = json.loads(stream.read(_MAX_BYTES + 1))
    if type(row) is not dict or type(row.get("version")) is not int or row["version"] not in (1, 2):
        raise RemoteOperationRefusal("ordinary transfer cannot install a mesh budget")


@contextlib.contextmanager
def _install_guard(home, epoch, snapshot, validate_present=None):
    """Keep the authority absence proof until the adapter commits publication."""
    if epoch < _MESH_EPOCH:
        yield
        return
    try:
        fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        raise RemoteOperationRefusal("mesh authority state is unsafe or unavailable") from None
    try:
        try:
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
                raise RemoteOperationRefusal("mesh authority state is unsafe or unavailable")
            fcntl.flock(fd, fcntl.LOCK_EX)
            if _authority_present(fd):
                if validate_present is None:
                    raise RemoteOperationRefusal("SSH import unavailable on a configured mesh home")
                validate_present(fd)
            _reject_dual_ledger(snapshot)
        except RemoteOperationRefusal:
            raise
        except (OSError, ValueError, RecursionError):
            raise RemoteOperationRefusal("mesh authority state is unsafe or unavailable") from None
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def install_authority(home, destination_session_id, operation_digest, *, epoch, snapshot):
    """Keep the destination-only absence proof through local publication."""
    from ..authority.store import Transaction

    if epoch >= _MESH_EPOCH and operation_digest is not None and (
        not re.fullmatch(r"[0-9a-f]{64}", operation_digest)
        or operation_digest[:32] != destination_session_id
    ):
        raise RemoteOperationRefusal("incompatible session operation record")

    def validate_present(fd):
        state = Transaction(fd, epoch).read()
        if state is None:
            raise RemoteOperationRefusal("mesh authority state is unsafe or unavailable")
        if destination_session_id in state.index.destinations:
            raise RemoteOperationRefusal("operation_reserved")

    with _install_guard(home, epoch, snapshot, validate_present):
        yield
