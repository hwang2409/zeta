"""One ordinary transfer admission rule, shipped unchanged to the SSH installer."""

import contextlib
import fcntl
import json
import os
import stat

from ..core.session_tree_budget import _MAX_BYTES, _SIDECAR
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


def _read_authority(home_fd):
    from ..authority.store import Transaction

    return Transaction(home_fd).read()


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
def install_authority(home, session_id, epoch, snapshot, *, read_authority=None):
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
            state = None
            if _authority_present(fd):
                if read_authority is None:
                    raise RemoteOperationRefusal("SSH import unavailable on a configured mesh home")
                state = read_authority(fd)
                if state is None:
                    raise RemoteOperationRefusal("mesh authority state is unsafe or unavailable")
            if state is not None and any(
                row["session_operation_digest"] is not None and row["session_operation_digest"][:32] == session_id
                for row in state["replay"]
            ):
                raise RemoteOperationRefusal("operation_reserved")
            _reject_dual_ledger(snapshot)
        except RemoteOperationRefusal:
            raise
        except (OSError, ValueError, RecursionError):
            raise RemoteOperationRefusal("mesh authority state is unsafe or unavailable") from None
        yield
    finally:
        os.close(fd)


def local_install_authority(home, session_id, epoch, snapshot):
    return install_authority(home, session_id, epoch, snapshot, read_authority=_read_authority)
