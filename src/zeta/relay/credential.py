"""Read and atomically publish the private relay machine credential."""
from __future__ import annotations

import errno
import fcntl
import json
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlsplit

from .address import SLUG

ID = re.compile(r"[0-9a-f]{32}")
BEARER = re.compile(r"[!-~]+")
_FILENAME = "relay.json"
_NOFOLLOW = os.O_CLOEXEC | os.O_NOFOLLOW


class CredentialError(Exception):
    """The relay credential is invalid, unsafe, or unavailable."""


def validate_origin(server: str) -> None:
    # Reject characters parsers may silently remove or interpret differently.
    if isinstance(server, str) and re.fullmatch(r"https://(?:[a-zA-Z0-9.-]+|\[[0-9a-fA-F:.]+\])(?::[0-9]+)?", server):
        try:
            parts = urlsplit(server)
            if parts.hostname and parts.port != 0:
                return
        except ValueError:
            pass
    raise CredentialError("relay server must be an https origin without a path, query, fragment, or credentials")


@dataclass(frozen=True)
class Credential:
    server: str
    machine_id: str
    slug: str
    bearer: str = field(repr=False)

    def __post_init__(self) -> None:
        validate_origin(self.server)
        for value, pattern in ((self.machine_id, ID), (self.slug, SLUG), (self.bearer, BEARER)):
            if not isinstance(value, str) or not pattern.fullmatch(value):
                raise CredentialError("invalid relay credential")


def credential_path(home: Path) -> Path:
    return home / "secrets" / _FILENAME


@contextmanager
def _open_directory(home: Path, *, create: bool) -> Iterator[int]:
    directory = credential_path(home).parent
    if create:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW)
    except OSError as exc:
        if exc.errno in (errno.ENOTDIR, errno.ELOOP):
            raise CredentialError("relay secrets must be a directory, not a symlink") from None
        raise
    try:
        _require_owner_mode(os.fstat(fd), "relay secrets directory", 0o700)
        yield fd
    finally:
        os.close(fd)


def _require_owner_mode(info: os.stat_result, name: str, mode: int) -> None:
    if info.st_uid != os.getuid():
        raise CredentialError(f"{name} must be owned by the current user")
    if stat.S_IMODE(info.st_mode) != mode:
        raise CredentialError(f"{name} must have mode {mode:04o}")


@contextmanager
def _open_safe(directory: int) -> Iterator[BinaryIO]:
    """Open the credential file only when it is safe to read or replace; never parse it."""
    try:
        fd = os.open(_FILENAME, os.O_RDONLY | os.O_NONBLOCK | _NOFOLLOW, dir_fd=directory)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise CredentialError("relay credential must not be a symlink") from None
        raise
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise CredentialError("relay credential must be a single-link regular file")
        _require_owner_mode(info, "relay credential", 0o600)
        yield file


def _read(directory: int) -> Credential:
    with _open_safe(directory) as file:
        try:
            return Credential(**json.load(file))
        except (CredentialError, ValueError, TypeError, RecursionError):
            pass
    raise CredentialError("invalid relay credential; run `zeta relay enroll --replace` to replace it")


def _exists(directory: int) -> bool:
    try:
        with _open_safe(directory):
            return True
    except FileNotFoundError:
        return False


def require_safe_credential(home: Path) -> None:
    """Raise when an existing credential or its directory is unsafe; never parse it."""
    try:
        with _open_directory(home, create=False) as directory:
            _exists(directory)
            return
    except FileNotFoundError:
        return
    except OSError:
        pass
    raise CredentialError("cannot read the relay credential")


def load_credential(home: Path) -> Credential | None:
    """Return None only when the credential is absent; never follow a symlink."""
    try:
        with _open_directory(home, create=False) as directory:
            return _read(directory)
    except FileNotFoundError:
        return None
    except OSError:
        pass
    raise CredentialError("cannot read the relay credential")


def _publish(directory: int, credential: Credential) -> None:
    temporary = f".{_FILENAME}.{os.urandom(16).hex()}.tmp"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | _NOFOLLOW, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            os.fchmod(file.fileno(), 0o600)
            json.dump(asdict(credential), file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, _FILENAME, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)


def save_credential(home: Path, credential: Credential, *, replace: bool = False) -> Path:
    try:
        with _open_directory(home, create=True) as directory:
            # Serialize the existence check and rename between concurrent enroll commands.
            fcntl.flock(directory, fcntl.LOCK_EX)
            # Refuse an unsafe file even with replace; a corrupt one may be replaced.
            if _exists(directory) and not replace:
                raise CredentialError("relay credential already exists; use --replace to replace it")
            _publish(directory, credential)
            return credential_path(home)
    except OSError:
        pass
    raise CredentialError("cannot write the relay credential")
