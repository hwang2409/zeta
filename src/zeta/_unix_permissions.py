"""Unix private-directory and listener pathname proofs."""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import BinaryIO, Literal, Self


def private_temp_parent() -> str | None:
    """Choose the system scratch parent for internally created private homes."""
    # Darwin spells its default temp directory through /var, a symlink.
    # Use the canonical system scratch parent without resolving user paths.
    return "/private/tmp" if sys.platform == "darwin" else None


@cache
def _darwin_acl() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_get_link_np.argtypes = (ctypes.c_char_p, ctypes.c_int)
    libc.acl_get_link_np.restype = ctypes.c_void_p
    libc.acl_get_fd_np.argtypes = (ctypes.c_int, ctypes.c_int)
    libc.acl_get_fd_np.restype = ctypes.c_void_p
    libc.acl_get_entry.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))
    libc.acl_get_tag_type.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))
    libc.acl_free.argtypes = (ctypes.c_void_p,)
    return libc


def _acl_has_no_grants(directory: Path | int) -> bool:
    if sys.platform.startswith("linux"):
        # POSIX ACL grants to anyone but the owner are bounded by the group mode bits.
        return True
    if sys.platform != "darwin":
        # shortcut: other platforms always refuse (fail closed), add their ACL check when one needs serve.
        return False
    libc = _darwin_acl()
    acl = (
        libc.acl_get_fd_np(directory, 0x100) if isinstance(directory, int)
        else libc.acl_get_link_np(os.fsencode(directory), 0x100)
    )  # ACL_TYPE_EXTENDED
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


def _make_socket_directory(directory: Path) -> None:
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


def _refusal(directory: Path | int, info: os.stat_result, socket_parent: bool) -> str | None:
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
    parent, _ = _follow_trusted_links(parent)
    private = False
    try:
        _make_socket_directory(parent)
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


UnsafeKind = Literal[
    "symlink", "not_directory", "wrong_owner", "unsafe_mode", "darwin_acl",
    "missing_parent", "parent_unsafe",
]
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
# Only the system owns links such as /tmp -> private/tmp or /home -> var/home; nobody else can redirect them.
_TRUSTED_LINK_OWNER = 0
_LINK_HOPS = 8


class UnsafeDirectory(ValueError):
    def __init__(self, kind: UnsafeKind, component_index: int, component: Path, reason: str) -> None:
        self.kind = kind
        self.component_index = component_index
        self.component = component
        self.reason = reason
        super().__init__(
            f"cannot use private directory ({kind}): {component}: {reason}; inspect and repair or relocate it manually"
        )


def _read_trusted_link(directory: Path, link: Path) -> Path | str:
    """Return the target of a root-owned link, or why it cannot be followed safely."""
    try:
        info = os.lstat(directory)
    except OSError as exc:
        return f"root-owned symlink whose directory cannot be inspected ({exc.strerror})"
    if (refusal := _refusal(directory, info, False)) is not None:
        return f"root-owned symlink whose directory {refusal}"
    try:
        return Path(os.readlink(link))
    except OSError as exc:
        return f"root-owned symlink cannot be read ({exc.strerror})"


def _follow_trusted_links(path: Path) -> tuple[Path, tuple[int, str] | None]:
    """Spell an absolute path through its root-owned ancestor links, and nothing else.

    A link is followed only when root owns it, its directory passes `_refusal`, and the
    chain stays within `_LINK_HOPS`; a relative target resolves against the link's
    directory. The leaf is never followed. At the first component that does not
    qualify, the rest is kept as written so the caller's no-follow walk refuses it.
    When that component is a root-owned link, also return its index and why it was not followed.
    """
    pending = list(reversed(path.parts[1:-1]))
    physical = Path("/")
    hops = 0
    while pending:
        name = pending.pop()
        if name == "..":
            physical = physical.parent
            continue
        candidate = physical / name
        try:
            info = os.lstat(candidate)
        except OSError:
            info = None
        if info is not None and stat.S_ISDIR(info.st_mode):
            physical = candidate
            continue
        stop = None
        if info is not None and stat.S_ISLNK(info.st_mode) and info.st_uid == _TRUSTED_LINK_OWNER:
            target = (
                _read_trusted_link(physical, candidate) if hops < _LINK_HOPS
                else f"root-owned symlink chain is longer than {_LINK_HOPS} links"
            )
            if isinstance(target, Path):
                hops += 1
                if target.is_absolute():
                    physical = Path("/")
                pending.extend(reversed(target.parts[1:] if target.is_absolute() else target.parts))
                continue
            stop = (len(physical.parts), target)
        return physical.joinpath(name, *reversed(pending), path.name), stop
    return physical / path.name, None


@dataclass(frozen=True, slots=True)
class PrivateDir:
    """Owns the verified fd until the caller exits its context."""

    fd: int

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        os.close(self.fd)


@dataclass(frozen=True, slots=True)
class Absent:
    """Only the final component is missing; the parent passed inspection."""


def _open_component(parent_fd: int, name: str, *, create: bool) -> tuple[int, bool]:
    created = False
    try:
        return os.open(name, _DIR_FLAGS, dir_fd=parent_fd), created
    except FileNotFoundError:
        if not create:
            raise
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        created = True
    except FileExistsError:
        pass
    return os.open(name, _DIR_FLAGS, dir_fd=parent_fd), created


def _leaf_refusal(fd: int, info: os.stat_result) -> tuple[UnsafeKind, str] | None:
    if info.st_uid != os.geteuid():
        return "wrong_owner", f"owned by uid {info.st_uid}, not you (uid {os.geteuid()})"
    if info.st_mode & 0o077:
        return "unsafe_mode", f"mode {stat.S_IMODE(info.st_mode):04o}, must be 0700"
    if not _acl_has_no_grants(fd):
        return "darwin_acl", "has an ACL entry that grants access to other users"
    return None


def _unopenable(
    parent_fd: int, name: str, leaf: bool, error: OSError, not_followed: str | None,
) -> tuple[UnsafeKind, str]:
    """Classify a component that exists but cannot be opened as a no-follow directory."""
    try:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError:
        return "parent_unsafe", f"cannot be opened ({error.strerror})"
    if stat.S_ISLNK(info.st_mode):
        if leaf:
            return "symlink", "is a symlink; zeta never follows the home itself"
        if info.st_uid != _TRUSTED_LINK_OWNER:
            return "symlink", f"symlink owned by uid {info.st_uid}, not root"
        # None when the link changed after the follow step looked at it.
        return "symlink", not_followed or "root-owned symlink could not be followed safely"
    if not stat.S_ISDIR(info.st_mode):
        return "not_directory" if leaf else "parent_unsafe", "is not a directory"
    return "unsafe_mode" if leaf else "parent_unsafe", f"cannot be opened ({error.strerror})"


def private_dir(path: Path, *, create: bool) -> PrivateDir | Absent:
    """Verify the path without following links except root-owned ancestors; create at most the leaf."""
    if path.anchor != "/" or ".." in path.parts:
        raise UnsafeDirectory("parent_unsafe", 0, path, "must be an absolute path without '..'")
    if len(path.parts) == 1:
        # The filesystem root is not a product-owned home, even for root.
        raise UnsafeDirectory("parent_unsafe", 0, path, "the filesystem root cannot be a home")
    path, stop = _follow_trusted_links(path)
    parent_fd = os.open("/", _DIR_FLAGS)
    current = Path("/")
    try:
        if (reason := _refusal(parent_fd, os.fstat(parent_fd), False)) is not None:
            raise UnsafeDirectory("parent_unsafe", 0, current, reason)
        for index, name in enumerate(path.parts[1:], start=1):
            current /= name
            leaf = index == len(path.parts) - 1
            try:
                fd, created = _open_component(parent_fd, name, create=create and leaf)
            except FileNotFoundError:
                if leaf and not create:
                    return Absent()
                raise UnsafeDirectory(
                    "missing_parent" if not leaf else "parent_unsafe", index, current, "does not exist",
                ) from None
            except OSError as exc:
                if exc.errno not in (errno.ELOOP, errno.ENOTDIR, errno.EACCES, errno.EPERM):
                    raise
                kind, reason = _unopenable(
                    parent_fd, name, leaf, exc, stop[1] if stop is not None and stop[0] == index else None,
                )
                raise UnsafeDirectory(kind, index, current, reason) from None
            try:
                info = os.fstat(fd)
                if leaf:
                    if (refusal := _leaf_refusal(fd, info)) is not None:
                        raise UnsafeDirectory(refusal[0], index, current, refusal[1])
                    if created:
                        os.fchmod(fd, 0o700)
                        os.fsync(fd)
                        os.fsync(parent_fd)
                    result = PrivateDir(fd)
                    fd = -1  # transfer ownership
                    return result
                if (reason := _refusal(fd, info, False)) is not None:
                    raise UnsafeDirectory("parent_unsafe", index, current, reason)
                os.close(parent_fd)
                parent_fd, fd = fd, -1
            finally:
                if fd != -1:
                    os.close(fd)
    finally:
        os.close(parent_fd)
    raise AssertionError("directory walk did not reach its leaf")


_NOFOLLOW = os.O_CLOEXEC | os.O_NOFOLLOW


@contextmanager
def open_directory(directory: Path | str, *, label: str, error: type[Exception],
                   parent_fd: int | None = None) -> Iterator[int]:
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno in (errno.ENOTDIR, errno.ELOOP):
            raise error(f"{label} must be a directory, not a symlink") from None
        raise
    try:
        _require_owner_mode(os.fstat(fd), f"{label} directory", 0o700, error)
        yield fd
    finally:
        os.close(fd)


def _require_owner_mode(info: os.stat_result, name: str, mode: int, error: type[Exception], *,
                        owner_uid: int | None = None) -> None:
    if info.st_uid != (os.getuid() if owner_uid is None else owner_uid):
        raise error(f"{name} must be owned by the current user")
    if stat.S_IMODE(info.st_mode) != mode:
        raise error(f"{name} must have mode {mode:04o}")


@contextmanager
def open_file(directory: int, filename: str, *, label: str, error: type[Exception],
              owner_uid: int | None = None) -> Iterator[BinaryIO]:
    """Open the credential file only when it is safe to read or replace; never parse it."""
    try:
        fd = os.open(filename, os.O_RDONLY | os.O_NONBLOCK | _NOFOLLOW, dir_fd=directory)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise error(f"{label} must not be a symlink") from None
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise error(f"{label} must be a single-link regular file")
        _require_owner_mode(info, label, 0o600, error, owner_uid=owner_uid)
        with os.fdopen(fd, "rb", closefd=False) as file:
            yield file
    finally:
        os.close(fd)


def publish(directory: int, filename: str, data: bytes) -> None:
    temporary = f".{filename}.{os.urandom(16).hex()}.tmp"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | _NOFOLLOW, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "wb") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, filename, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)
