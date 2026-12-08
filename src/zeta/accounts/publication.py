"""Lossless publication for account-owned JSON mappings."""

from __future__ import annotations

import os
import re
import stat
import uuid
from collections.abc import Callable, Iterable, Mapping
from os import PathLike
from typing import Any

from ..core.session_files import open_session_file
from ..oauth import OAuthTokens
from ..storage_format import mapping_mutations, open_writer
from .files import read_optional_bytes
from .registry import AccountError


def atomic_publish(directory_fd: int, name: str, data: bytes) -> None:
    temporary = f".{name}.{uuid.uuid4().hex}.tmp"
    fd = open_session_file(
        directory_fd, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL
    )
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        published = open_session_file(directory_fd, name, os.O_RDONLY)
        try:
            os.fchmod(published, 0o600)
        finally:
            os.close(published)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass


_CREDENTIAL_TEMP = re.compile(r"\.oauth\.json\.[0-9a-f]{32}\.tmp")


def discard_credential_temps(directory_fd: int) -> None:
    """Reclaim only exact publisher temps while holding the credential guard."""
    removed = False
    with os.scandir(directory_fd) as entries:
        for entry in entries:
            if _CREDENTIAL_TEMP.fullmatch(entry.name) is None:
                continue
            try:
                info = entry.stat(follow_symlinks=False)
                if (
                    info.st_uid == os.geteuid()
                    and info.st_nlink == 1
                    and info.st_mode == stat.S_IFREG | 0o600
                ):
                    os.unlink(entry.name, dir_fd=directory_fd)
                    removed = True
            except FileNotFoundError:
                continue
    if removed:
        os.fsync(directory_fd)


def discard_unparseable_credential(
    directory_fd: int, parse: Callable[[bytes], OAuthTokens]
) -> None:
    """A new login replaces a credential that does not parse: no field of it can be kept.

    Only a new login or import publication calls this; a refresh over a bad file still fails closed.
    """
    credential = read_optional_bytes(directory_fd, "oauth.json")
    if credential is None:
        return
    try:
        parse(credential)
    except AccountError:
        os.unlink("oauth.json", dir_fd=directory_fd)


def publish_mapping(
    home: str | PathLike[str],
    directory_fd: int,
    name: str,
    value: Mapping[str, Any],
    publish: Callable[[int, str, bytes], None],
    *,
    delete: Iterable[str] = (),
    broad: Iterable[str] = (),
) -> None:
    """Patch owned fields while retaining fields written by newer releases."""

    with open_writer(home) as lease:
        lease.publish_json(
            directory_fd,
            name,
            mapping_mutations(value, delete=delete, broad=broad),
            publish,
        )
