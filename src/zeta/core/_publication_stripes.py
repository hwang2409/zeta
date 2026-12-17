"""Fixed publication inodes. These primitives also run in remote Python 3.8."""

import fcntl
import hashlib
import os
import re
import stat
from contextlib import ExitStack

from ..locking import open_created

SESSION_PUBLICATION_ROOT = ".session-publication"
SESSION_PUBLICATION_STRIPES = 256


def stripe_index(session_id):
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise ValueError("publication requires a full session id")
    digest = hashlib.sha256(
        b"zeta.session.publication-stripe.v1\0" + session_id.encode("ascii")
    ).digest()
    return int.from_bytes(digest[:8], "big") % SESSION_PUBLICATION_STRIPES


def _check_entry(fd, parent_fd, name, *, directory):
    opened = os.fstat(fd)
    entry = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    mode = 0o700 if directory else 0o600
    valid_shape = stat.S_ISDIR(entry.st_mode) if directory else (
        stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1 and entry.st_size == 0
    )
    if (
        not valid_shape or entry.st_uid != os.geteuid()
        or stat.S_IMODE(entry.st_mode) != mode or not os.path.samestat(opened, entry)
    ):
        raise OSError("unsafe session publication inode: " + name)


def lock_stripes(home, indices, owner):
    """Add the sorted, nonblocking stripe set to the caller's owned stack."""
    with ExitStack() as setup:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        home_fd = os.open(home, flags)
        setup.callback(os.close, home_fd)
        try:
            os.mkdir(SESSION_PUBLICATION_ROOT, 0o700, dir_fd=home_fd)
        except FileExistsError:
            pass
        root_fd = os.open(SESSION_PUBLICATION_ROOT, flags, dir_fd=home_fd)
        setup.callback(os.close, root_fd)
        _check_entry(root_fd, home_fd, SESSION_PUBLICATION_ROOT, directory=True)
        # Sync even on a racing open: the creator may not have synced yet.
        os.fsync(home_fd)
        locked = []
        for index in sorted(set(indices)):
            name = f"stripe-{index:03d}.lock"
            fd = open_created(
                name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                0o600, dir_fd=root_fd,
            )
            owner.callback(os.close, fd)
            _check_entry(fd, root_fd, name, directory=False)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked.append((name, fd))
            os.fsync(fd)
        os.fsync(root_fd)
        for name, fd in locked:
            _check_entry(fd, root_fd, name, directory=False)
        _check_entry(root_fd, home_fd, SESSION_PUBLICATION_ROOT, directory=True)
