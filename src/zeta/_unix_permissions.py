"""Prove a listener's pathname is private before creating lock or socket entries."""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys
from functools import cache
from pathlib import Path


@cache
def _darwin_acl() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_get_link_np.argtypes = (ctypes.c_char_p, ctypes.c_int)
    libc.acl_get_link_np.restype = ctypes.c_void_p
    libc.acl_get_entry.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))
    libc.acl_get_tag_type.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))
    libc.acl_free.argtypes = (ctypes.c_void_p,)
    return libc


def _acl_has_no_grants(directory: Path) -> bool:
    if sys.platform.startswith("linux"):
        # POSIX ACL grants to anyone but the owner are bounded by the group mode bits.
        return True
    if sys.platform != "darwin":
        # shortcut: other platforms always refuse (fail closed), add their ACL check when one needs serve.
        return False
    libc = _darwin_acl()
    acl = libc.acl_get_link_np(os.fsencode(directory), 0x100)  # ACL_TYPE_EXTENDED
    if acl is None:
        # Darwin returns ENOENT for an existing path without an extended ACL.
        return ctypes.get_errno() == errno.ENOENT
    try:
        # Deny entries cannot open access, but even inherit-only grants can reach the socket.
        index = 0  # ACL_FIRST_ENTRY
        entry = ctypes.c_void_p()
        tag = ctypes.c_int()
        while libc.acl_get_entry(acl, index, ctypes.byref(entry)) == 0:
            if libc.acl_get_tag_type(entry, ctypes.byref(tag)) != 0 or tag.value != 2:  # ACL_EXTENDED_DENY
                return False
            index = -1  # ACL_NEXT_ENTRY
        return ctypes.get_errno() == errno.EINVAL  # No more entries.
    finally:
        libc.acl_free(acl)


def make_private_directory(directory: Path) -> None:
    """Create a missing directory and its missing parents at exact 0700; never change existing ones."""
    missing = []
    while not os.path.lexists(directory):
        missing.append(directory)
        directory = directory.parent
    for created in reversed(missing):
        try:
            created.mkdir(mode=0o700)
        except FileExistsError:
            continue
        # mkdir applies the umask; set the exact mode only on directories this call created.
        # O_NOFOLLOW: a path swapped for a symlink after mkdir must not redirect the chmod.
        fd = os.open(created, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fchmod(fd, 0o700)
        finally:
            os.close(fd)


def _refusal(directory: Path, info: os.stat_result, socket_parent: bool) -> str | None:
    mode = info.st_mode
    if not stat.S_ISDIR(mode):
        return "is not a directory"
    if info.st_uid not in {0, os.geteuid()}:
        return f"is owned by another user (uid {info.st_uid})"
    # A trusted sticky ancestor such as /tmp protects trusted child entries.
    if mode & 0o022 and (socket_parent or not mode & stat.S_ISVTX):
        return f"is group or other writable (mode {stat.S_IMODE(mode):04o})"
    if not _acl_has_no_grants(directory):
        return "has an ACL entry that grants access to other users"
    return None


def prepare_socket_directory(parent: Path) -> None:
    """Create an absent directory at 0700 or refuse an unproven absolute path."""
    uid = os.geteuid()
    advice = "choose or create a private owner-only directory (mode 0700, no macOS ACL)"
    if not parent.is_absolute():
        raise ValueError(f"socket directory {parent} must be absolute; {advice}")
    # The ancestor walk is lexical: `private/../public` would borrow `private`'s 0700.
    if ".." in parent.parts:
        raise ValueError(f"socket directory {parent} must not contain '..'; {advice}")
    private = False
    try:
        make_private_directory(parent)
    except OSError as exc:
        raise ValueError(f"cannot create socket directory {parent}: {exc.strerror}; {advice}") from exc
    # Check from the root down: a writable ancestor could replace even a 0700 directory.
    for directory in (*reversed(parent.parents), parent):
        try:
            info = directory.lstat()
            reason = _refusal(directory, info, directory == parent)
        except OSError as exc:
            raise ValueError(f"cannot verify socket directory {parent}: {directory}: {exc.strerror}; {advice}") from exc
        if reason is not None:
            raise ValueError(f"cannot prove socket directory {parent} is private: {directory} {reason}; {advice}")
        # An owner-only ancestor blocks traversal through even a 0755 socket directory.
        private = info.st_uid == uid and (private or not info.st_mode & 0o077)
    if not private:
        raise ValueError(
            f"cannot prove socket directory {parent} is private: no owner-only (0700) directory "
            f"owned by you at or above it; {advice}"
        )
