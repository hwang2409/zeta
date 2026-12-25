"""Serialize durable relay-address ownership in an epoch-32 home."""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager

from ..authority import wire
from ..authority.store import Transaction, _qualify
from ..core.session_files import SessionError, child_directory, session_root
from .address import valid_address

LOCK = "relay-address-allocation.lock"
_MAX_SESSION_ENTRIES = 50_000


@contextmanager
def allocate(manager, session_id: str, address: str | None):
    """Hold one address-allocation lease through the session owner's metadata CAS."""
    from ..core.session import read_session_metadata

    if address is not None and (type(address) is not str or not valid_address(address)):
        raise SessionError("invalid relay address")
    lease = manager._storage_lease
    try:
        with Transaction(lease.directory_fd, lease.observed_epoch)._mesh(True) as directory:
            flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            fd = os.open(LOCK, flags, 0o600, dir_fd=directory)
            try:
                _qualify(os.fstat(fd), directory=False)
                fcntl.flock(fd, fcntl.LOCK_EX)
                if not os.path.samestat(os.fstat(fd), os.stat(LOCK, dir_fd=directory, follow_symlinks=False)):
                    raise SessionError("relay address allocation lock was replaced")
                if address is not None:
                    with session_root(manager.sessions_dir) as root, os.scandir(root) as entries:
                        for count, entry in enumerate(entries, 1):
                            if count > _MAX_SESSION_ENTRIES:
                                raise SessionError("relay address allocation capacity exceeded")
                            if (entry.name.startswith(".") or entry.name == session_id
                                    or not entry.is_dir(follow_symlinks=False)):
                                continue
                            with child_directory(root, entry.name) as child:
                                metadata = read_session_metadata(manager.sessions_dir, entry.name, directory_fd=child)
                            if metadata.relay_address == address:
                                raise SessionError("relay_address_conflict")
                yield
            finally:
                os.close(fd)
    except wire.AuthorityRefusal:
        raise SessionError("relay address allocation is unavailable") from None
