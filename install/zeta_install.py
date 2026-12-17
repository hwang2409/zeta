"""Authenticated installer engine. Runs under the bootstrap interpreter with -I -S."""

import argparse
import ctypes
import errno
import fcntl
import functools
import gzip
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

NOFOLLOW = os.O_NOFOLLOW | os.O_CLOEXEC
DIR = os.O_RDONLY | os.O_DIRECTORY | NOFOLLOW
READ = os.O_RDONLY | os.O_NONBLOCK | NOFOLLOW
NEW = os.O_WRONLY | os.O_CREAT | os.O_EXCL | NOFOLLOW
UID = os.geteuid()
MIB = 1024**2
GIB = 1024**3
SLOT = 4096
MAX_GENERATION = 2**64 - 1
LOCK_WAIT = 300
Q = '.zeta-installer.lock'
ROLES = {'I': ('.local', 'share', 'zeta-install'), 'C': ('.cache', 'zeta-install'), 'B': ('.local', 'bin')}
OPS = ('install', 'repair', 'uninstall')
MANIFEST = 'tuple-manifest.json'
RECEIPT = 'receipt'
ID = r'[0-9]+\.[0-9]+\.[0-9]+-g[0-9a-f]{12}'
HEX = r'[0-9a-f]{64}'
NONCE = r'[0-9a-f]{32}'
TUPLE = r'(?:macos-(?:x86_64|aarch64)|linux-(?:x86_64|aarch64)-gnu)'


class Refusal(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(condition, message, code=6):
    if not condition:
        raise Refusal(code, message)


def matches(pattern, text):
    return isinstance(text, str) and re.fullmatch(pattern, text) is not None


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n').encode()


def parse(data):
    value = json.loads(data)
    if canonical(value) != data:
        raise ValueError('non-canonical JSON')
    return value


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(st):
    return st.st_dev, st.st_ino


def mode(st):
    return stat.S_IMODE(st.st_mode)


def lookup(fd, name):
    try:
        return os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def same(fd, parent, name, before):
    current = lookup(parent, name)
    require(current is not None and identity(os.fstat(fd)) == identity(current) == identity(before),
            f'path changed: {name}')
    return current


@functools.cache
def darwin_acl():
    libc = ctypes.CDLL(None, use_errno=True)
    ptr = ctypes.c_void_p
    libc.acl_get_fd_np.argtypes = (ctypes.c_int, ctypes.c_int)
    libc.acl_get_fd_np.restype = ptr
    libc.acl_get_entry.argtypes = (ptr, ctypes.c_int, ctypes.POINTER(ptr))
    libc.acl_get_tag_type.argtypes = (ptr, ctypes.POINTER(ctypes.c_int))
    libc.acl_free.argtypes = (ptr,)
    return libc


def no_grants(fd):
    if sys.platform != 'darwin':
        return sys.platform.startswith('linux')  # effective POSIX ACL grant is bounded by group mode bits
    libc = darwin_acl()
    acl = libc.acl_get_fd_np(fd, 0x100)  # ACL_TYPE_EXTENDED
    if not acl:
        return ctypes.get_errno() == errno.ENOENT
    try:
        index = 0  # ACL_FIRST_ENTRY
        entry = ctypes.c_void_p()
        tag = ctypes.c_int()
        while libc.acl_get_entry(acl, index, ctypes.byref(entry)) == 0:
            if libc.acl_get_tag_type(entry, ctypes.byref(tag)) or tag.value != 2:  # ACL_EXTENDED_DENY
                return False
            index = -1  # ACL_NEXT_ENTRY
        return ctypes.get_errno() == errno.EINVAL
    finally:
        libc.acl_free(acl)


@contextmanager
def directory(parent, name, *, policy='private', create=False):
    """A single no-follow step. Missing is distinct from an unsafe existing entry."""
    before = lookup(parent, name)
    created = False
    if before is None and create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent)
            created = True
        except FileExistsError:
            pass  # Accept only after the same checks as any other existing entry.
        before = lookup(parent, name)
        require(before is not None, f'created directory disappeared: {name}')
    if before is None:
        yield None
        return
    require(stat.S_ISDIR(before.st_mode), f'not a real directory: {name}')
    try:
        fd = os.open(name, DIR, dir_fd=parent)
    except OSError as exc:
        raise Refusal(6, f'cannot verify directory: {name}: {exc}') from exc
    try:
        st = same(fd, parent, name, before)
        if policy == 'ancestor':
            safe = (st.st_uid in (0, UID) and
                    (not mode(st) & 0o022 or st.st_uid == 0 and mode(st) & stat.S_ISVTX))
        else:
            safe = st.st_uid == UID and (mode(st) == 0o700 if policy == 'private' else not mode(st) & 0o022)
            safe = safe and no_grants(fd)
        require(safe, f'unsafe directory ownership, mode or ACL: {name}')
        if created:
            if policy == 'shared':
                os.fchmod(fd, 0o700)  # exact permissions only on our new fd
            os.fsync(fd)
            os.fsync(parent)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def walk(fd, parts, *, policy='private', create=False):
    with ExitStack() as stack:
        for name in parts:
            if fd is None:
                break
            fd = stack.enter_context(directory(fd, name, policy=policy, create=create))
        yield fd


@contextmanager
def verified_home(home):
    parts = home.split('/')[1:]
    require(home.startswith('/') and all(p not in ('', '.', '..') for p in parts), 'HOME must be an absolute lexical directory')
    with ExitStack() as stack:
        root = os.open('/', DIR)
        stack.callback(os.close, root)
        parent = stack.enter_context(walk(root, parts[:-1], policy='ancestor'))
        require(parent is not None, 'HOME ancestor absent')
        fd = stack.enter_context(directory(parent, parts[-1], policy='shared'))
        require(fd is not None, 'HOME absent')
        check_home(fd, home)
        yield fd


def check_home(fd, home):
    # The lexical comparison is a verification only; persistent I/O uses fds.
    st = lookup(None, home)
    require(st is not None and identity(st) == identity(os.fstat(fd)) and
            st.st_uid == UID and not mode(st) & 0o022 and no_grants(fd), 'HOME changed')


@contextmanager
def regular(parent, name, *, exact=0o600, flags=READ):
    before = lookup(parent, name)
    require(before is not None and stat.S_ISREG(before.st_mode), f'not a regular file: {name}')
    try:
        fd = os.open(name, flags, dir_fd=parent)
    except OSError as exc:
        raise Refusal(6, f'cannot verify file: {name}: {exc}') from exc
    try:
        st = same(fd, parent, name, before)
        require(stat.S_ISREG(st.st_mode) and st.st_uid == UID and st.st_nlink == 1 and
                (exact is None or mode(st) == exact), f'unsafe file: {name}')
        yield fd
    finally:
        os.close(fd)


def read_small(parent, name, limit=MIB, *, exact=0o600):
    with regular(parent, name, exact=exact) as fd:
        require(os.fstat(fd).st_size <= limit, f'oversized file: {name}')
        with os.fdopen(os.dup(fd), 'rb') as source:
            data = source.read(limit + 1)
        require(len(data) <= limit, f'oversized file: {name}')
        return data


def write_all(fd, data, offset=None):
    left = memoryview(data)
    while left:
        n = os.write(fd, left) if offset is None else os.pwrite(fd, left, offset)
        if n <= 0:
            raise OSError(errno.EIO, 'short write')
        left = left[n:]
        if offset is not None:
            offset += n


def new_file(fd, name, data):
    out = os.open(name, NEW, 0o600, dir_fd=fd)
    try:
        write_all(out, data)
        os.fsync(out)
        same(out, fd, name, os.fstat(out))
    finally:
        os.close(out)


def remove_tree(fd, name):
    # fd-based shutil checks each directory's identity and never follows symlinks.
    require(shutil.rmtree.avoids_symlink_attacks, 'fd-safe tree removal unavailable', 7)
    shutil.rmtree(name, dir_fd=fd)


def all_absent(home):
    for role, parts in ROLES.items():
        with walk(home, parts[:-1], policy='shared') as parent:
            name = 'zeta' if role == 'B' else parts[-1]
            if role == 'B' and parent is not None:
                with directory(parent, 'bin', policy='shared') as bin_fd:
                    require(bin_fd is None or lookup(bin_fd, name) is None, 'L exists without installer lock authority')
            else:
                require(parent is None or lookup(parent, name) is None, f'{role} exists without installer lock authority')


@contextmanager
def lifecycle_lock(home, lexical_home, operation):
    """Verify the fixed lock file, then hold one kernel lock for the full transaction."""
    fd = None
    try:
        if lookup(home, Q) is None:
            # Another installer can win O_EXCL and publish state during this proof.
            # Only skip a failed proof if there is now an existing Q to verify and lock.
            try:
                all_absent(home)
            except Refusal:
                if lookup(home, Q) is None:
                    raise
            else:
                try:
                    fd = os.open(Q, os.O_RDWR | os.O_CREAT | os.O_EXCL | NOFOLLOW, 0o600, dir_fd=home)
                except FileExistsError:
                    pass
        with ExitStack() as stack:
            if fd is None:
                locked_fd = stack.enter_context(regular(home, Q, flags=os.O_RDWR | os.O_NONBLOCK | NOFOLLOW))
            else:
                locked_fd = fd
            _check_lock(home, locked_fd)
            deadline = time.monotonic() + LOCK_WAIT
            while True:
                try:
                    fcntl.flock(locked_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EWOULDBLOCK, errno.EINTR):
                        raise
                    remaining = deadline - time.monotonic()
                    require(remaining > 0, 'lifecycle lock wait expired after 300 seconds', 10)
                    if exc.errno == errno.EWOULDBLOCK:
                        time.sleep(min(0.1, remaining))
                        require(time.monotonic() < deadline, 'lifecycle lock wait expired after 300 seconds', 10)
            _check_lock(home, locked_fd)
            check_home(home, lexical_home)
            yield _Ownership(home, lexical_home, locked_fd, operation)
    finally:
        if fd is not None:
            os.close(fd)


def _check_lock(home, fd):
    st = os.fstat(fd)
    same(fd, home, Q, st)
    require(stat.S_ISREG(st.st_mode) and st.st_uid == UID and mode(st) == 0o600 and st.st_nlink == 1,
            'unsafe lifecycle lock')


def uint(value):
    return type(value) is int and value >= 0


SLOT_HEADER = re.compile(rb'zeta-installer-q-slot=1\ngeneration=([0-9]+)\npayload-length=([0-9]+)\n'
                         rb'payload-sha256=([0-9a-f]{64})\n\n')


def slot_bytes(generation, record):
    data = canonical(record)
    header = (f'zeta-installer-q-slot=1\ngeneration={generation}\npayload-length={len(data)}\n'
              f'payload-sha256={sha(data)}\n\n').encode()
    require(len(header) + len(data) <= SLOT, 'journal payload too large')
    return (header + data).ljust(SLOT, b'\0')


def parse_slot(raw):
    match = SLOT_HEADER.match(raw)
    if len(raw) != SLOT or not match:
        return None
    gen, length, digest = match.groups()
    end = match.end() + int(length)
    payload = raw[match.end():end]
    if end > SLOT or any(raw[end:]) or sha(payload).encode() != digest:
        return None
    # Hash-consistent but non-canonical/ill-shaped records are corruption, not
    # interrupted writes. Do not fall back to an older slot in this case.
    generation = int(gen)
    try:
        record = parse(payload)
    except (ValueError, RecursionError) as exc:
        raise Refusal(6, 'non-canonical journal payload') from exc
    require(generation <= MAX_GENERATION and slot_bytes(generation, record) == raw, 'non-canonical journal slot')
    require(isinstance(record, dict) and set(record) == {'version', 'pid', 'started_unix_ns', 'operation', 'intent'} and
            type(record['version']) is int and record['version'] == 1 and uint(record['pid']) and
            uint(record['started_unix_ns']) and record['operation'] in OPS, 'invalid journal diagnostics')
    intent = record['intent']
    if intent is not None:
        require(generation > 1 and isinstance(intent, dict) and set(intent) ==
                {'version', 'role', 'path', 'nonce', 'phase', 'st_dev', 'st_ino'}, 'invalid journal intent')
        role = intent['role']
        require(type(intent['version']) is int and intent['version'] == 1 and role in ('I', 'C') and
                intent['path'] == '/'.join(ROLES[role]) and matches(NONCE, intent['nonce']), 'invalid journal intent')
        pair = intent['st_dev'], intent['st_ino']
        require((intent['phase'] == 'precreate' and pair == (None, None)) or
                (intent['phase'] in ('created', 'marked') and all(map(uint, pair))), 'invalid journal phase')
    return generation, record


def marker(role, nonce):
    return f'zeta-install-owner=1\nrole={role}\nuid={UID}\nnonce={nonce}\n'.encode()


def read_owner(fd, role):
    data = read_small(fd, 'owner', 128)
    match = re.fullmatch(rb'zeta-install-owner=1\nrole=([IC])\nuid=([0-9]+)\nnonce=([0-9a-f]{32})\n', data)
    require(match is not None and marker(role, match[3].decode()) == data, f'bad {role} owner marker')
    return match[3].decode()


class _Ownership:
    """Locked root publication. Callers supply a role, never a path or authority."""

    def __init__(self, home, lexical_home, lock, operation):
        self._home = home
        self._lock = lock
        self._diagnostics = {'version': 1, 'pid': os.getpid(), 'started_unix_ns': time.time_ns(), 'operation': operation}
        self._generation = -1
        self._active = 1
        self._intent = None
        raw = os.pread(lock, 2 * SLOT + 1, 0)
        require(len(raw) <= 2 * SLOT, 'oversized lifecycle journal')
        if raw:
            slots = [(entry, i) for i in (0, 1) if (entry := parse_slot(raw[i * SLOT:(i + 1) * SLOT])) is not None]
            require(slots, 'non-empty lifecycle journal has no valid slots')
            if len(slots) == 2 and slots[0][0][0] == slots[1][0][0]:
                require(slots[0][0] == slots[1][0], 'journal slots disagree at equal generation')
            (self._generation, record), self._active = max(slots, key=lambda item: item[0][0])
            self._intent = record['intent']
            require(self._generation < MAX_GENERATION, 'lifecycle journal generation exhausted')
        if self._generation <= 0:
            all_absent(home)
            _check_lock(home, lock)
            check_home(home, lexical_home)
            require(os.pread(lock, 2 * SLOT + 1, 0) == raw, 'bootstrap journal changed')
            all_absent(home)
            if not raw:
                self._publish(None)
            check_home(home, lexical_home)
            os.fsync(home)
            self._publish(None)

    def _publish(self, intent):
        _check_lock(self._home, self._lock)
        generation = self._generation + 1
        require(generation <= MAX_GENERATION, 'lifecycle journal generation exhausted')
        target = 1 - self._active
        data = slot_bytes(generation, dict(self._diagnostics, intent=intent))
        if generation == 0:
            data += bytes(SLOT)  # leave the second slot invalid, without truncation
        else:
            # The format hashes the payload, not the generation header. A
            # torn overwrite could give an old valid payload a newer generation.
            # Invalidate only the inactive slot durably before reusing it.
            write_all(self._lock, bytes(SLOT), target * SLOT)
            os.fsync(self._lock)
        write_all(self._lock, data, target * SLOT)
        os.fsync(self._lock)
        self._generation, self._active, self._intent = generation, target, intent

    def recover_pending_creation(self):
        if self._intent is None:
            return
        intent = self._intent
        role, phase, nonce = intent['role'], intent['phase'], intent['nonce']
        parts = ROLES[role]
        leaf = parts[-1]
        with walk(self._home, parts[:-1], policy='shared') as parent, ExitStack() as stack:
            root = None if parent is None else stack.enter_context(directory(parent, leaf))
            if root is None:
                require(phase == 'precreate', f'{role} intent target missing')
                self._publish(None)
                return
            st = os.fstat(root)
            entries = sorted(os.listdir(root))
            if phase == 'precreate':
                require(not entries, f'{role} precreate target not empty')
                os.fsync(root)
                os.fsync(parent)
                same(root, parent, leaf, st)
                intent = dict(intent, phase='created', st_dev=st.st_dev, st_ino=st.st_ino)
                self._publish(intent)
            else:
                require(identity(st) == (intent['st_dev'], intent['st_ino']), f'{role} intent identity mismatch')
            if phase != 'marked':
                self._commit_marker(root, role, nonce, entries)
                self._publish(dict(intent, phase='marked'))
            else:
                require(entries == ['owner'] and read_owner(root, role) == nonce, f'{role} marked intent mismatch')
            os.fsync(root)
            os.fsync(parent)
            same(root, parent, leaf, st)
            self._publish(None)

    @staticmethod
    def _commit_marker(root, role, nonce, entries):
        expected = marker(role, nonce)
        temp = f'.owner.new-{nonce}'
        if entries == ['owner']:
            require(read_owner(root, role) == nonce, f'{role} owner nonce mismatch')
            return
        require(entries in ([], [temp]), f'unexpected entries in {role} creation target')
        if entries:
            data = read_small(root, temp, len(expected))
            require(expected.startswith(data), f'{role} temporary owner marker mismatch')
            if data != expected:
                os.unlink(temp, dir_fd=root)
                os.fsync(root)
                entries = []
        if not entries:
            new_file(root, temp, expected)
        with regular(root, temp) as fd:
            require(os.pread(fd, len(expected) + 1, 0) == expected, f'{role} temporary owner marker changed')
            os.fsync(fd)
            require(lookup(root, 'owner') is None, f'{role} owner marker appeared')
            os.replace(temp, 'owner', src_dir_fd=root, dst_dir_fd=root)
        os.fsync(root)

    def ensure_owned_root(self, role):
        require(self._intent is None and role in ('I', 'C'), 'invalid root creation request')
        parts = ROLES[role]
        with walk(self._home, parts[:-1], policy='shared', create=True) as parent:
            with directory(parent, parts[-1]) as root:
                if root is not None:
                    read_owner(root, role)
                    return
            self._publish({'version': 1, 'role': role, 'path': '/'.join(parts), 'nonce': secrets.token_hex(16),
                               'phase': 'precreate', 'st_dev': None, 'st_ino': None})
            try:
                os.mkdir(parts[-1], 0o700, dir_fd=parent)
            except FileExistsError:
                pass  # advance only through the durable phase's normal proof
            except OSError:
                self.recover_pending_creation()
                raise
        try:
            self.recover_pending_creation()
        except OSError:
            self.recover_pending_creation()
            raise

    def diagnostics(self):
        require(self._intent is None, 'live intent cannot be replaced by diagnostics')
        self._publish(None)


def host_tuple():
    arch = platform.machine().lower().replace('arm64', 'aarch64')
    return f'macos-{arch}' if sys.platform == 'darwin' else f'linux-{arch}-gnu'


def valid_url(value):
    if not matches(r'https?://[a-zA-Z0-9.:-]+(?:/[a-zA-Z0-9_~./-]+)?', value):
        return False
    url = urlsplit(value)
    return (url.hostname and all(p not in ('', '.', '..') for p in url.path.split('/')[1:]) and
            (url.scheme == 'https' or url.hostname == '127.0.0.1' and url.port))


def transfer(source, size=None, fd=None):
    hash_ = hashlib.sha256()
    total = 0
    while size is None or total < size:
        chunk = source.read(MIB if size is None else min(MIB, size - total))
        if not chunk:
            break
        if fd is not None:
            write_all(fd, chunk)
        hash_.update(chunk)
        total += len(chunk)
    return total, hash_.hexdigest()


class Release:
    """An authenticated index and a pinned outer archive, in the bootstrap directory."""

    def __init__(self, root, digest):
        data = read_small(root, 'release-index.json')
        require(matches(HEX, digest) and sha(data) == digest, 'release index digest mismatch', 5)
        index = parse(data)
        self.digest = digest
        self.id, self.base = index['release_id'], index['public_base_url']
        self.python, self.date = index['python_version'], index['pbs_release']
        require(set(index) == {'release_id', 'public_base_url', 'python_version', 'pbs_release', 'tuples'} and
                matches(ID, self.id) and valid_url(self.base) and matches(r'3\.14\.[0-9]+', self.python) and
                matches(r'[0-9]{8}', self.date), 'invalid release index', 5)
        names = set()
        self.tuple = host_tuple()
        self.row = None
        for row in index['tuples']:
            name = row['tuple']
            require(matches(TUPLE, name) and name not in names and
                    set(row) == {'tuple', 'manifest_path', 'manifest_sha256', 'archive_path', 'archive_sha256',
                                 'archive_size', 'bootstrap_members'} and row['manifest_path'] == MANIFEST and
                    row['archive_path'] == f'zeta-{self.id}-{name}.tar.gz' and
                    all(matches(HEX, row[key]) for key in ('manifest_sha256', 'archive_sha256')) and
                    uint(row['archive_size']) and 0 < row['archive_size'] <= 9 * GIB, 'invalid index tuple', 5)
            names.add(name)
            system, arch, *_ = name.split('-')
            triple = f'{arch}-' + ('apple-darwin' if system == 'macos' else 'unknown-linux-gnu')
            boot = row['bootstrap_members']
            pbs = f'bootstrap/{self.date}/cpython-{self.python}+{self.date}-{triple}-install_only_stripped.tar.gz'
            require(set(boot) == {'uv', 'engine', 'pbs'}, 'wrong fixed bootstrap set', 5)
            for key, path, cap in (('uv', 'bootstrap/uv', 256 * MIB), ('engine', 'bootstrap/zeta_install.py', MIB),
                                   ('pbs', pbs, 512 * MIB)):
                member = boot[key]
                require(set(member) == {'path', 'type', 'size', 'sha256'} and member['path'] == path and
                        member['type'] == 'file' and uint(member['size']) and 0 < member['size'] <= cap and
                        matches(HEX, member['sha256']), 'invalid bootstrap descriptor', 5)
            if name == self.tuple:
                self.row = row
        require(len(names) == 4 and self.row is not None, 'missing release tuple', 5)

    @property
    def url(self):
        return f'{self.base}/releases/{self.id}/install.sh'

    @property
    def archive_key(self):
        return self.row['archive_size'], self.row['archive_sha256']

    def manifest(self, data):
        require(sha(data) == self.row['manifest_sha256'], 'tuple manifest digest mismatch', 5)
        try:
            value = parse(data)
            floor = {'macos': '11.0'} if self.tuple.startswith('macos') else {'glibc': '2.28'}
            require(set(value) == {'release_id', 'commit', 'tuple', 'floors', 'members'} and
                    value['release_id'] == self.id and value['tuple'] == self.tuple and value['floors'] == floor and
                    matches(r'[0-9a-f]{40}', value['commit']) and self.id.endswith(value['commit'][:12]) and
                    isinstance(value['members'], list), 'tuple manifest identity mismatch', 5)
            return value['members']
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            raise Refusal(5, 'malformed tuple manifest') from exc


@contextmanager
def authenticated_inputs(archive, index, digest):
    require(archive.name == 'archive.tar.gz' and index.name == 'release-index.json' and
            archive.parent == index.parent and archive.is_absolute(), 'index and archive must share bootstrap parent', 5)
    with ExitStack() as stack:
        try:
            root = stack.enter_context(directory(None, str(archive.parent)))
            require(root is not None, 'bootstrap parent absent')
            rel = Release(root, digest)
            fd = stack.enter_context(regular(root, archive.name))
            source = stack.enter_context(os.fdopen(os.dup(fd), 'rb'))
            require(os.fstat(fd).st_size == rel.archive_key[0] and transfer(source) == rel.archive_key,
                    'outer archive verification failed', 5)
            source.seek(0)
        except (Refusal, OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
            raise Refusal(5, f'invalid authenticated inputs: {exc}') from exc
        yield rel, source


def member_path(path):
    require(isinstance(path, str) and '\x00' not in path and all(p not in ('', '.', '..') for p in path.split('/')),
            f'unsafe archive member name: {path!r}', 5)
    return path.split('/')


class Payload:
    """Read the raw tar table first; extract only through the already-open payload fd."""

    def __init__(self, source, release):
        self.table = {}
        self.digest = {}
        self.source = source
        source.seek(0)
        with gzip.GzipFile(fileobj=source) as stream:
            total = 0
            while True:
                header = stream.read(512)
                if header == bytes(512):
                    tail = stream.read(10241)
                    require(512 <= len(tail) <= 10240 and not any(tail), 'invalid archive end', 5)
                    break
                # Inspect raw USTAR names before TarInfo can normalize them.
                # TarFile iteration would also interpret extension headers.
                require(header[257:265] == tarfile.POSIX_MAGIC, 'non-USTAR header', 5)
                info = tarfile.TarInfo.frombuf(header, 'utf-8', 'strict')
                leaf = header[:100].split(b'\0', 1)[0].decode('utf-8')
                prefix = header[345:500].split(b'\0', 1)[0].decode('utf-8')
                if info.type == tarfile.DIRTYPE:
                    leaf = leaf.removesuffix('/')
                name = f'{prefix}/{leaf}' if prefix else leaf
                member_path(name)
                require(name == info.name, 'ambiguous archive member name', 5)
                require(len(self.table) < 20000 and name not in self.table and
                        info.type in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE) and not info.linkname,
                        f'duplicate, extension or non-file archive member: {name}', 5)
                is_dir = info.type == tarfile.DIRTYPE
                require((is_dir and info.size == 0) or (not is_dir and 0 <= info.size <= 4 * GIB),
                        f'invalid member size: {name}', 5)
                total += info.size
                require(total <= 8 * GIB, 'archive declared size exceeds cap', 5)
                self.table[name] = is_dir, info.size, stream.tell()
                if name == MANIFEST:
                    require(not is_dir and info.size <= 8 * MIB, 'invalid tuple manifest member', 5)
                    self.manifest = stream.read(info.size)
                    require(len(self.manifest) == info.size, 'short tuple manifest', 5)
                end = self.table[name][2] + ((info.size + 511) // 512) * 512
                require(stream.seek(end) == end, 'truncated archive member', 5)
        require(MANIFEST in self.table, 'tuple manifest absent', 5)
        members = release.manifest(self.manifest)
        declared = {}
        for entry in members:
            require(isinstance(entry, dict) and 'path' in entry, 'invalid manifest member', 5)
            path = entry['path']
            member_path(path)
            require(path != MANIFEST and path in self.table and path not in declared, 'unexpected manifest member', 5)
            is_dir, size, _ = self.table[path]
            if is_dir:
                require(entry == {'path': path, 'type': 'dir'}, 'directory manifest mismatch', 5)
            else:
                require(set(entry) == {'path', 'type', 'size', 'sha256'} and entry['type'] == 'file' and
                        uint(entry['size']) and entry['size'] == size and matches(HEX, entry['sha256']),
                        'file manifest mismatch', 5)
                self.digest[path] = entry['sha256']
            declared[path] = entry
        require(set(declared) == self.table.keys() - {MANIFEST}, 'archive and manifest sets differ', 5)
        needed_dirs = {str(parent) for name in self.digest for parent in Path(name).parents if parent != Path('.')}
        require(needed_dirs == {n for n, row in self.table.items() if row[0]}, 'unexpected or missing directories', 5)
        require(all(declared.get(d['path']) == d for d in release.row['bootstrap_members'].values()),
                'manifest and index bootstrap descriptors differ', 5)

    def extract(self, root):
        self.source.seek(0)
        with gzip.GzipFile(fileobj=self.source) as stream:
            for name, (is_dir, size, offset) in self.table.items():
                if is_dir or name == MANIFEST:
                    continue
                *parents, leaf = member_path(name)
                with walk(root, parents, create=True) as parent:
                    fd = os.open(leaf, NEW, 0o600, dir_fd=parent)
                    try:
                        require(stream.seek(offset) == offset and transfer(stream, size, fd) == (size, self.digest[name]),
                                f'payload digest or size mismatch: {name}', 5)
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    os.fsync(parent)
        os.fsync(root)


class Paths:
    def __init__(self, home):
        self.home = home
        self.I, self.C, self.B = (str(Path(home, *ROLES[role])) for role in ('I', 'C', 'B'))
        self.link = f'{self.B}/zeta'

    def release(self, id_):
        return f'{self.I}/releases/{id_}'

    def target(self, id_):
        return f'{self.release(id_)}/tools/zeta/bin/zeta'

    def link_release(self, target):
        if target is not None and target.startswith(f'{self.I}/releases/'):
            id_ = target[len(f'{self.I}/releases/'):].split('/')[0]
            if matches(ID, id_) and target == self.target(id_):
                return id_
        return None

    def receipt(self, release):
        return {'release_id': release.id, 'tuple': release.tuple, 'public_base_url': release.base, 'install_root': self.I,
                    'install_dir': self.release(release.id), 'cache_root': self.C, 'bin_root': self.B, 'link': self.link,
                    'target': self.target(release.id), 'lifecycle_lock': f'{self.home}/{Q}', 'global_index_sha256': release.digest,
                    'tuple_manifest_sha256': release.row['manifest_sha256'], 'archive_sha256': release.row['archive_sha256']}

    def parse_receipt(self, data):
        try:
            header, *lines, end = data.decode().split('\n')
            keys = ('release_id', 'tuple', 'public_base_url', 'install_root', 'install_dir', 'cache_root', 'bin_root',
                    'link', 'target', 'lifecycle_lock', 'global_index_sha256', 'tuple_manifest_sha256', 'archive_sha256')
            require(header == 'zeta-install-receipt=1' and not end and len(lines) == len(keys), 'malformed receipt')
            values = dict(line.split('=', 1) for line in lines)
            require(tuple(values) == keys, 'unexpected receipt fields')
            id_ = values['release_id']
            require(matches(ID, id_) and matches(TUPLE, values['tuple']) and valid_url(values['public_base_url']) and
                    all(matches(HEX, values[k]) for k in keys[-3:]), 'invalid receipt identity')
            fixed = (self.I, self.release(id_), self.C, self.B, self.link, self.target(id_), f'{self.home}/{Q}')
            require(tuple(values[k] for k in keys[3:10]) == fixed, 'receipt outside this HOME namespace')
            return values
        except (ValueError, KeyError) as exc:
            raise Refusal(6, 'malformed receipt') from exc


def receipt_bytes(values):
    return ('zeta-install-receipt=1\n' + ''.join(f'{key}={value}\n' for key, value in values.items())).encode()


def publish_file(fd, name, data):
    temp = f'.{name}.new-{secrets.token_hex(16)}'
    try:
        new_file(fd, temp, data)
        os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
    finally:
        if lookup(fd, temp) is not None:
            os.unlink(temp, dir_fd=fd)


def link_at(fd, name='zeta'):
    st = None if fd is None else lookup(fd, name)
    if st is None:
        return None, False
    if not stat.S_ISLNK(st.st_mode) or st.st_uid != UID:
        return None, True
    target = os.readlink(name, dir_fd=fd)
    after = lookup(fd, name)
    require(after is not None and identity(st) == identity(after), f'{name} link changed')
    return target, True


def switch_link(fd, target):
    if target is None:
        os.unlink('zeta', dir_fd=fd)
        return
    temp = f'.zeta.new-{secrets.token_hex(16)}'
    os.symlink(target, temp, dir_fd=fd)
    try:
        os.replace(temp, 'zeta', src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        if lookup(fd, temp) is not None:
            os.unlink(temp, dir_fd=fd)


@contextmanager
def roles(home, create_bin=False):
    with ExitStack() as stack:
        fds = {}
        for role, parts in ROLES.items():
            if role == 'B':
                fds[role] = stack.enter_context(walk(home, parts, policy='shared', create=create_bin))
            else:
                parent = stack.enter_context(walk(home, parts[:-1], policy='shared'))
                fd = None if parent is None else stack.enter_context(directory(parent, parts[-1]))
                if fd is not None:
                    read_owner(fd, role)
                fds[role] = fd
        yield fds


def foreign_tool(home, paths):
    # This is a read-only check of uv's default location, not an installer root.
    with walk(home, ('.local', 'share', 'uv', 'tools'), policy='shared') as fd:
        require(fd is None or lookup(fd, 'zeta') is None,
                'foreign uv tool; run UV_TOOL_DIR="$HOME/.local/share/uv/tools" uv tool uninstall zeta')
    found = shutil.which('zeta', path=os.environ.get('PATH', os.defpath))
    require(found is None or os.path.abspath(found) == paths.link, f'foreign zeta on PATH: {found}')


def read_receipt(paths, fd):
    if fd is None or lookup(fd, RECEIPT) is None:
        return None, None
    data = read_small(fd, RECEIPT, 64 * 1024)
    return paths.parse_receipt(data), data


def completed(releases, id_, paths):
    if releases is None or id_ is None:
        return None
    with directory(releases, id_) as fd:
        if fd is None or lookup(fd, '.complete') is None:
            return None
        record = paths.parse_receipt(read_small(fd, '.complete', 64 * 1024))
        require(record['release_id'] == id_, 'complete release identity mismatch')
        manifest = read_small(fd, MANIFEST, 8 * MIB)
        require(sha(manifest) == record['tuple_manifest_sha256'], 'retained manifest digest mismatch')
        with walk(fd, ('tools', 'zeta', 'bin'), policy='shared') as bin_fd:
            if bin_fd is None or lookup(bin_fd, 'zeta') is None:
                return None
            with regular(bin_fd, 'zeta', exact=None) as exe:
                if not mode(os.fstat(exe)) & stat.S_IXUSR:
                    return None
        return record


def cache_archive(fd, release, source):
    name = release.row['archive_path']
    if lookup(fd, name) is not None:
        with regular(fd, name) as existing, os.fdopen(os.dup(existing), 'rb') as stream:
            if os.fstat(existing).st_size == release.archive_key[0] and transfer(stream) == release.archive_key:
                return
    temp = f'.archive.new-{secrets.token_hex(16)}'
    out = os.open(temp, NEW, 0o600, dir_fd=fd)
    try:
        source.seek(0)
        require(transfer(source, fd=out) == release.archive_key, 'bootstrap archive changed during cache copy', 5)
        os.fsync(out)
        os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
    finally:
        os.close(out)
        if lookup(fd, temp) is not None:
            os.unlink(temp, dir_fd=fd)


def sync_tree(fd):
    # uv produces relative and absolute symlinks for interpreter and tool shims.
    # Flush their containing directories; never follow a link when walking.
    for name in os.listdir(fd):
        st = lookup(fd, name)
        require(st is not None and st.st_uid == UID, f'unverified installed entry: {name}', 7)
        if stat.S_ISDIR(st.st_mode):
            with directory(fd, name, policy='shared') as child:
                sync_tree(child)
        elif stat.S_ISREG(st.st_mode):
            opened = os.open(name, READ, dir_fd=fd)
            try:
                same(opened, fd, name, st)
                os.fsync(opened)
            finally:
                os.close(opened)
        else:
            require(stat.S_ISLNK(st.st_mode), f'unsupported installed entry: {name}', 7)
    os.fsync(fd)


VERIFY = r'''
import importlib.metadata as m
import json, pathlib, re, sys
import zeta

def name(value):
    return re.sub(r'[-_.]+', '-', value).lower()

root = pathlib.Path(sys.argv[1])
expected = json.loads(sys.argv[2])
actual = sorted((name(d.metadata['Name']), d.version) for d in m.distributions())
if (actual != sorted(expected.items()) or
    not pathlib.Path(zeta.__file__).resolve().is_relative_to(root / 'tools') or
    not pathlib.Path(sys.base_prefix).resolve().is_relative_to(root / 'python')):
    raise SystemExit('installed distributions, import path or base interpreter did not match the release')
'''


def install_runtime(root, release, paths, scratch, record, payload):
    root_path = Path(paths.release(release.id))
    p = root_path / 'payload'
    with directory(root, 'payload', create=True) as fd:
        payload.extract(fd)
        with directory(fd, 'bootstrap') as bootstrap, regular(bootstrap, 'uv') as uv:
            os.fchmod(uv, 0o500)
    expected = {}
    wheels = [n for n in payload.digest if re.fullmatch(r'wheels/[^/]+\.whl', n)]
    for name in wheels:
        dist, version, *_ = Path(name).name.split('-')
        dist = re.sub(r'[-_.]+', '-', dist).lower()
        require(dist not in expected, 'duplicate wheel distribution', 5)
        expected[dist] = version
    version = release.id.split('-g')[0]
    wheel = f'wheels/zeta-{version}-py3-none-any.whl'
    require(wheel in wheels and 'constraints.txt' in payload.digest, 'tool wheel or constraints absent', 5)
    home = str(scratch / 'home')
    env = {'HOME': home, 'PATH': '/usr/bin:/bin', 'LANG': 'C', 'UV_PYTHON_INSTALL_DIR': str(root_path / 'python'),
           'UV_CACHE_DIR': str(root_path / 'uv-cache'),
           **dict.fromkeys(('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'), 'http://127.0.0.1:1')}
    uv = p / 'bootstrap/uv'
    key = release.tuple + ('-none' if release.tuple.startswith('macos') else '')
    python = root_path / 'python' / f'cpython-{release.python}-{key}/bin/python3.14'
    subprocess.run([uv, 'python', 'install', '--no-config', '--no-bin', '--mirror', (p / 'bootstrap').as_uri(),
                    release.python], env=env, cwd=scratch, check=True)
    subprocess.run([uv, 'tool', 'install', '--no-config', '--offline', '--no-index', '--find-links', p / 'wheels',
                    '--constraints', p / 'constraints.txt', '--no-build', '--no-python-downloads', '--python', python,
                    p / wheel], env=dict(env, UV_TOOL_DIR=str(root_path / 'tools'), UV_TOOL_BIN_DIR=str(root_path / 'bin')),
                   cwd=scratch, check=True)
    target = Path(paths.target(release.id))
    clean_env = {'HOME': home, 'PATH': '/usr/bin:/bin', 'LANG': 'C', 'ZETA_HOME': str(scratch / 'smoke-home')}
    subprocess.run([target.parent / 'python', '-I', '-c', VERIFY, root_path, json.dumps(expected)],
                   env=clean_env, cwd=scratch, check=True)
    subprocess.run([target, '--help'], env=clean_env, cwd=scratch, check=True, stdout=subprocess.DEVNULL)
    new_file(root, MANIFEST, payload.manifest)
    with directory(root, 'engine', create=True) as engine, walk(root, ('payload', 'bootstrap')) as bootstrap:
        new_file(engine, 'zeta_install.py', read_small(bootstrap, 'zeta_install.py'))
        os.fsync(engine)
    for name in ('payload', 'uv-cache'):
        if lookup(root, name) is not None:
            remove_tree(root, name)
    sync_tree(root)
    new_file(root, '.complete', receipt_bytes(record))
    os.fsync(root)


def warn(message):
    print(f'zeta installer: {message}', file=sys.stderr)


def sweep(releases, cache_releases, current, cache_tuple, I, B, paths):
    try:
        for fd in (releases, cache_releases):
            if fd is not None:
                for name in os.listdir(fd):
                    if name != current and matches(ID, name):
                        remove_tree(fd, name)
                os.fsync(fd)
        for fd, pattern in ((cache_tuple, r'\.archive\.new-'), (I, r'\.receipt\.new-'), (B, r'\.zeta\.new-')):
            if fd is not None:
                for name in os.listdir(fd):
                    if not matches(pattern + NONCE, name):
                        continue
                    if fd == B:
                        # Match the exact installer target even if its release was already pruned.
                        target, _ = link_at(fd, name)
                        owned = paths.link_release(target) is not None
                    else:
                        st = lookup(fd, name)
                        owned = st is not None and st.st_uid == UID and stat.S_ISREG(st.st_mode)
                    if owned:
                        os.unlink(name, dir_fd=fd)
                os.fsync(fd)
    except (OSError, Refusal) as exc:
        warn(f'could not finish sweep: {exc}')


def uninstall(home, paths, fds):
    I, C, B = (fds[role] for role in ('I', 'C', 'B'))
    read_receipt(paths, I)
    target, exists = link_at(B)
    if exists and I is not None and paths.link_release(target) is not None:
        os.unlink('zeta', dir_fd=B)
        os.fsync(B)
    elif exists:
        warn(f'kept foreign {paths.link}')
    for role, fd in (('I', I), ('C', C)):
        if fd is not None:
            parts = ROLES[role]
            with walk(home, parts[:-1], policy='shared') as parent:
                same(fd, parent, parts[-1], os.fstat(fd))
                read_owner(fd, role)
                remove_tree(parent, parts[-1])
                os.fsync(parent)
    print(f'uninstall checked {paths.link}, {paths.I}, {paths.C}; kept {paths.home}/{Q}')


def cleanup_release(releases, id_):
    try:
        remove_tree(releases, id_)
        os.fsync(releases)
    except OSError as exc:
        warn(f'could not remove incomplete release: {exc}')


def activate(releases, I, B, release, record, old_target, old_bytes):
    target = record['target']
    try:
        switch_link(B, target)
    except OSError as exc:
        cleanup_release(releases, release.id)
        raise Refusal(7, f'activation failed: {exc}') from exc
    try:
        os.fsync(B)
        publish_file(I, RECEIPT, receipt_bytes(record))
    except OSError as exc:
        try:
            # A failure can occur after receipt rename but before its fsync.
            # Revert the receipt, if necessary, before switching back the link.
            _, now = read_receipt(Paths(str(Path(record['lifecycle_lock']).parent)), I)
            if now != old_bytes:
                if old_bytes is None:
                    os.unlink(RECEIPT, dir_fd=I)
                    os.fsync(I)
                else:
                    publish_file(I, RECEIPT, old_bytes)
            switch_link(B, old_target)
            # Until the rollback is durable, a crash can still expose the new link.
            os.fsync(B)
        except (OSError, Refusal) as rollback:
            raise Refusal(9, f'activation not committed: {exc}; rollback failed: {rollback}; rerun {release.url}') from rollback
        cleanup_release(releases, release.id)
        raise Refusal(8, f'activation rolled back: {exc}') from exc


def install(fds, paths, release, source, scratch):
    I, C, B = (fds[role] for role in ('I', 'C', 'B'))
    record = paths.receipt(release)
    prior, old_bytes = read_receipt(paths, I)
    target, _ = link_at(B)
    id_ = paths.link_release(target)
    with directory(I, 'releases', create=True) as releases, ExitStack() as stack:
        live = completed(releases, id_, paths)
        if live is not None and live != prior:
            require(live == record, 'uncommitted release needs its original immutable installer')
            try:
                publish_file(I, RECEIPT, receipt_bytes(record))
            except OSError as exc:
                raise Refusal(9, f'could not repair receipt: {exc}; rerun {release.url}') from exc
        elif live == record:
            # No cache or release writes on the normal same-release path.
            return
        else:
            require(live is None or id_ != release.id, 'release ID has different authenticated artifacts')
            cache = stack.enter_context(walk(C, ('releases', release.id, release.tuple), create=True))
            cache_archive(cache, release, source)
            if lookup(releases, release.id) is not None:
                with directory(releases, release.id):
                    remove_tree(releases, release.id)
                    os.fsync(releases)
            try:
                payload = Payload(source, release)
                with directory(releases, release.id, create=True) as root:
                    install_runtime(root, release, paths, scratch, record, payload)
            except (Refusal, OSError, ValueError, tarfile.TarError, EOFError, subprocess.SubprocessError) as exc:
                if lookup(releases, release.id) is not None:
                    cleanup_release(releases, release.id)
                if isinstance(exc, (tarfile.TarError, EOFError, UnicodeError, gzip.BadGzipFile)):
                    raise Refusal(5, f'invalid archive: {exc}') from exc
                raise
            # Broken L has no prior complete release; restoring it would republish
            # an incomplete version (and could point at the failed new directory).
            activate(releases, I, B, release, record, target if live else None, old_bytes)
        with (directory(C, 'releases') as cache_releases,
              walk(cache_releases, (release.id, release.tuple)) as current):
            sweep(releases, cache_releases, release.id, current, I, B, paths)


def run(home, operation, release, source, scratch):
    paths = Paths(home)
    with verified_home(home) as fd, lifecycle_lock(fd, home, operation) as ownership:
        ownership.recover_pending_creation()
        with roles(fd) as current:
            if operation == 'uninstall':
                uninstall(fd, paths, current)
                ownership.diagnostics()
                return
            target, exists = link_at(current['B'])
            require(not exists or (current['I'] is not None and paths.link_release(target) is not None),
                    f'foreign install link: {paths.link}')
            foreign_tool(fd, paths)
            read_receipt(paths, current['I'])
        ownership.diagnostics()
        with walk(fd, ROLES['B'], policy='shared', create=True):
            pass
        for role in ('I', 'C'):
            ownership.ensure_owned_root(role)
        with roles(fd) as current:
            install(current, paths, release, source, scratch)
    print(f'zeta installed: {paths.link}')
    if paths.B not in os.environ.get('PATH', '').split(':'):
        escaped = re.sub(r'([\\"$`])', r'\\\1', paths.B)
        print(f'export PATH="{escaped}:$PATH"')


def _interrupted(signum, _frame):
    raise Refusal(7, f'interrupted by signal {signum}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--index', required=True, type=Path)
    parser.add_argument('--index-sha256', required=True)
    parser.add_argument('operation', choices=OPS)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        with authenticated_inputs(args.archive, args.index, args.index_sha256) as (release, source):
            run(os.environ.get('HOME', ''), args.operation, release, source, args.archive.parent)
    except Refusal as exc:
        warn(exc)
        return exc.code
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        warn(exc)
        return 7
    return 0


if __name__ == '__main__':
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _interrupted)
    sys.exit(main())
