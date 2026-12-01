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


def prepare_socket_directory(parent: Path) -> None:
    """Create an absent directory at 0700 or refuse an unproven absolute path."""
    uid = os.geteuid()
    advice = "choose or create a private owner-only directory (mode 0700, no macOS ACL)"
    if not parent.is_absolute():
        raise ValueError(f"socket directory {parent} must be absolute; {advice}")
    private = False
    # Check from the root down: a writable ancestor could replace even a 0700 directory.
    for directory in (*reversed(parent.parents), parent):
        socket_parent = directory == parent
        try:
            try:
                info = directory.lstat()
            except FileNotFoundError:
                try:
                    directory.mkdir(mode=0o700)
                except FileExistsError:
                    pass
                else:
                    # Only chmod directories this start created, not merely directories we own.
                    directory.chmod(0o700)
                info = directory.lstat()
            mode = info.st_mode
            # A trusted sticky ancestor such as /tmp protects trusted child entries.
            sticky_ancestor = not socket_parent and mode & stat.S_ISVTX
            safe = info.st_uid in {0, uid} and (not mode & 0o022 or sticky_ancestor)
            if not (stat.S_ISDIR(mode) and safe and _acl_has_no_grants(directory)):
                raise ValueError(f"cannot prove socket directory {parent} is private: {directory}; {advice}")
        except OSError as exc:
            raise ValueError(f"cannot verify socket directory {parent}: {directory}: {exc.strerror}; {advice}") from exc
        # An owner-only ancestor blocks traversal through even a 0755 socket directory.
        private = info.st_uid == uid and (private or not mode & 0o077)
    if not private:
        raise ValueError(f"cannot prove socket directory {parent} is private; {advice}")
