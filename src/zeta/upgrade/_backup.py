"""Offline upgrade transaction. Internal worker; not a host command or a drain proof.

Call only after stopping all old owners and disabling their supervisors. Locks
fence compatible receiver/storage admission, not arbitrary or legacy processes.
A published sibling contains inventory.json and a restorable home/ directory.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from .. import storage_format as storage
from .._unix_permissions import Absent, private_dir
from ..telemetry.receiver.process import ReceiverBusy, receiver_lock

_FREE_FLOOR = 20 << 30
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_RUNTIME_DIRS = {
    ('run',),  # includes the Darwin process-name alias directory and serve sockets
    ('.domain-locks',),
    ('account-locks',),
}
_RUNTIME_FILES = {
    *((name,) for name in storage._WRITER_RUNTIME_FILES),
    ('.upgrade.lock',),
    ('.upgrade-receipt.json',),
    ('telemetry', 'receiver.lock'),
    ('telemetry', 'receiver-startup'),
}
_PRODUCER_MARKER = re.compile(r'(?:[1-9][0-9]{0,9}\.(?:json|lock)|\.[1-9][0-9]{0,9}\.json\.tmp)\Z')
_CAPTURE_SOCKET = re.compile(r'(?:capture\.p[0-9]+|capture-v2)\.sock\Z')


class BackupError(RuntimeError):
    pass


def _excluded(path: tuple[str, ...], mode: int) -> bool:
    if stat.S_ISDIR(mode):
        return path in _RUNTIME_DIRS
    if stat.S_ISREG(mode):
        return path in _RUNTIME_FILES or (
            path[:-1] == ('telemetry', 'producers') and bool(_PRODUCER_MARKER.fullmatch(path[-1]))
        )
    return (
        stat.S_ISSOCK(mode) and path[:-1] == ('telemetry',)
        and bool(_CAPTURE_SOCKET.fullmatch(path[-1]))
    )


@contextmanager
def _open(parent: int, name: str, flags: int) -> Iterator[int]:
    fd = os.open(name, flags, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Entry:
    path: tuple[str, ...]
    kind: str
    mode: int
    size: int = 0
    sha256: str = ''


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _digest(fd: int) -> str:
    with os.fdopen(os.dup(fd), 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _copy_file(source: int, destination: int, name: str) -> None:
    if sys.platform == 'darwin':
        # fclonefileat is clone-only (including on non-APFS, where it fails).
        # A pathname-based cp fallback could silently allocate the full file.
        libc = ctypes.CDLL(None, use_errno=True)
        clone = libc.fclonefileat
        clone.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32)
        clone.restype = ctypes.c_int
        if clone(source, destination, os.fsencode(name), 0x0002) != 0:  # CLONE_NOOWNERCOPY
            err = ctypes.get_errno()
            raise OSError(err, f'APFS clone failed for {name}: {os.strerror(err)}')
    else:
        with (
            os.fdopen(os.dup(source), 'rb') as reader,
            os.fdopen(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=destination), 'wb') as writer,
        ):
            shutil.copyfileobj(reader, writer)


def _file_entry(
    child: int, before: os.stat_result, rel: tuple[str, ...], *, hashes: bool, destination: int | None,
) -> Entry:
    mode = stat.S_IMODE(before.st_mode)
    if before.st_uid != os.getuid() or mode & 0o7022:
        raise BackupError(f'unsafe ownership or mode at {rel!r}')
    if before.st_nlink != 1:
        raise BackupError(f'entry has multiple hard links at {rel!r}')
    digest = _digest(child) if hashes else ''
    if destination is not None:
        os.lseek(child, 0, os.SEEK_SET)
        _copy_file(child, destination, rel[-1])
        with _open(destination, rel[-1], _READ) as output:
            os.fchmod(output, mode)
            os.fsync(output)
    return Entry(rel, 'file', mode, before.st_size, digest)


def _tree(
    fd: int, device: int, *, path: tuple[str, ...] = (), source: bool,
    hashes: bool = False, destination: int | None = None,
) -> list[Entry]:
    """Walk pinned directories; reject replacement, mounts and unknown types."""
    info = os.fstat(fd)
    if info.st_dev != device:
        raise BackupError(f'backup crosses a filesystem at {path!r}')
    if info.st_uid != os.getuid() or info.st_mode & 0o7022 or info.st_mode & 0o700 != 0o700:
        raise BackupError(f'unsafe ownership or mode at {path!r}')
    result = [Entry(path, 'directory', stat.S_IMODE(info.st_mode))]
    for name in sorted(os.listdir(fd)):
        rel = (*path, name)
        before = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if source and _excluded(rel, before.st_mode):
            continue
        if before.st_dev != device:
            raise BackupError(f'backup crosses a filesystem at {rel!r}')
        is_dir = stat.S_ISDIR(before.st_mode)
        if not is_dir and not stat.S_ISREG(before.st_mode):
            raise BackupError(f'cannot safely back up {rel!r}: unsupported file type')
        with _open(fd, name, _DIR if is_dir else _READ) as child:
            if _identity(os.fstat(child)) != _identity(before):
                raise BackupError(f'entry changed while opening {rel!r}')
            if is_dir:
                if destination is None:
                    result.extend(_tree(child, device, path=rel, source=source, hashes=hashes))
                else:
                    os.mkdir(name, 0o700, dir_fd=destination)
                    with _open(destination, name, _DIR) as output:
                        result.extend(_tree(child, device, path=rel, source=True, hashes=hashes, destination=output))
            else:
                result.append(_file_entry(child, before, rel, hashes=hashes, destination=destination))
            if _identity(os.stat(name, dir_fd=fd, follow_symlinks=False)) != _identity(before):
                raise BackupError(f'entry changed while backing up {rel!r}')
    if _identity(os.fstat(fd)) != _identity(info):
        raise BackupError(f'directory changed while backing up {path!r}')
    if destination is not None:
        os.fchmod(destination, stat.S_IMODE(info.st_mode))
        os.fsync(destination)
    return result


def _require_space(fd: int, extra: int) -> None:
    space = os.fstatvfs(fd)
    if space.f_bavail * space.f_frsize < _FREE_FLOOR + extra:
        raise BackupError('not enough disk space to retain 20 GiB free after backup and migration')


def _publish_backup(home: Path, home_fd: int, expected: int, target: int) -> Path:
    sibling = home.with_name(home.name + '.backups')
    repository = private_dir(sibling, create=True)
    assert not isinstance(repository, Absent)
    with repository:
        repo = repository.fd
        device = os.fstat(home_fd).st_dev
        if os.fstat(repo).st_dev != device:
            raise BackupError('backup directory is not on the home filesystem')
        inventory = _tree(home_fd, device, source=True)
        # Both paths need filesystem metadata and inventory overhead. APFS shares
        # file extents; the full-copy path must allocate even sparse logical bytes.
        # Reserve CoW/journal slack for each incarnation sidecar and the manifest.
        block = max(4096, os.fstatvfs(repo).f_frsize)
        migration = 16 * block
        if storage._needs_incarnations(expected, target):
            migration += 16 * block * sum(
                item.path[:1] == ('sessions',) and len(item.path) == 2 and item.kind == 'directory'
                for item in inventory
            )
        copy = 8 * block * len(inventory)
        if sys.platform != 'darwin':
            copy += sum((item.size + block - 1) // block * block for item in inventory)
        _require_space(repo, copy + migration)
        receipt = f'epoch-{expected}-{secrets.token_hex(16)}'
        temporary = f'.{receipt}.tmp'
        os.mkdir(temporary, 0o700, dir_fd=repo)
        published = False
        try:
            with _open(repo, temporary, _DIR) as staging:
                os.mkdir('home', 0o700, dir_fd=staging)
                with _open(staging, 'home', _DIR) as output:
                    copied = _tree(home_fd, device, source=True, hashes=True, destination=output)
                    if _tree(output, device, source=False, hashes=True) != copied or [
                        Entry(item.path, item.kind, item.mode, item.size) for item in copied
                    ] != inventory:
                        raise BackupError('backup inventory or digest verification failed')
                manifest = json.dumps({'version': 1, 'writer_epoch': expected, 'entries': [asdict(e) for e in copied]})
                fd = os.open('inventory.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=staging)
                with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                    stream.write(manifest + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                os.fsync(staging)
            _require_space(repo, migration)
            if not os.path.samestat(os.fstat(home_fd), home.lstat()) or not os.path.samestat(
                os.fstat(repo), sibling.lstat()
            ):
                raise BackupError('home or backup directory was replaced')
            os.rename(temporary, receipt, src_dir_fd=repo, dst_dir_fd=repo)
            published = True
            try:
                os.fsync(repo)
            except OSError as exc:
                raise BackupError(f'cannot confirm durable publication of {sibling / receipt}: {exc}') from exc
        finally:
            if not published:
                shutil.rmtree(temporary, dir_fd=repo)
    return sibling / receipt


def backup_and_advance(home: Path, *, expected_epoch: int, target_epoch: int) -> Path:
    """Require a verified backup even for a same-epoch (code-only) transaction."""
    storage._check_target(expected_epoch, target_epoch, allow_same=True)
    directory = private_dir(home, create=False)
    if isinstance(directory, Absent):
        raise BackupError('upgrade requires an existing home')
    try:
        with directory, receiver_lock(home / 'telemetry', create_directory=True), storage._exclusive_home(directory.fd):
            fd = directory.fd
            changed = expected_epoch != target_epoch
            observed = storage._read_manifest(home, fd, absent_epoch=0 if changed else None)
            storage._check_epoch(observed, expected_epoch)
            backup = _publish_backup(home, fd, expected_epoch, target_epoch)
            try:
                if changed:
                    storage._advance_locked(fd, expected_epoch=expected_epoch, target_epoch=target_epoch)
                storage._check_epoch(storage._read_manifest(home, fd), target_epoch)
            except (OSError, ValueError) as exc:
                raise BackupError(f'advance or postflight failed; backup retained at {backup}: {exc}') from exc
    except ReceiverBusy as exc:
        raise BackupError('telemetry receiver lock is busy; stop all owners before retrying') from exc
    return backup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Internal offline upgrade worker; stop owners and disable supervision first.')
    parser.add_argument('--home', required=True, type=Path)
    parser.add_argument('--expected-epoch', required=True, type=int)
    parser.add_argument('--target-epoch', required=True, type=int)
    args = parser.parse_args(argv)
    try:
        backup = backup_and_advance(args.home, expected_epoch=args.expected_epoch, target_epoch=args.target_epoch)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'offline upgrade: {exc}', file=sys.stderr)
        return 2
    print(backup)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
