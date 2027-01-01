from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta import storage_format
from zeta.session_incarnation import SIDECAR

pytestmark = pytest.mark.platform


@pytest.fixture
def home(tmp_path):
    home = tmp_path.resolve() / 'fixture'
    storage_format.advance(home, expected_epoch=0, target_epoch=18)
    root = home / 'sessions' / 'generated-root'
    root.mkdir(parents=True)
    (root / 'sample.json').write_text('{"unknown_field": [42]}\n')
    (home / 'unregistered-durable-path').write_bytes(b'state outside the storage gates')
    (home / 'run' / 'process-name').mkdir(parents=True)
    (home / 'run' / 'process-name' / 'alias').symlink_to('/not-followed')
    (home / '.upgrade-receipt.json').write_text('{}')
    (home / 'telemetry').mkdir(mode=0o700)
    with closing(sqlite3.connect(home / 'telemetry' / 'telemetry.sqlite3')) as db:
        db.execute('CREATE TABLE rehearsal (value TEXT)')
        db.execute("INSERT INTO rehearsal VALUES ('generated')")
        db.commit()
    return home


def _worker(home: Path, *, target=19, expected=18, setup=''):
    args = ['--home', str(home), '--expected-epoch', str(expected), '--target-epoch', str(target)]
    if setup:
        cmd = [sys.executable, '-c', setup + '\nraise SystemExit(backup.main())', *args]
    else:
        cmd = [sys.executable, '-m', 'zeta.upgrade._backup', *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=hang_guard(30), check=False)


def _backups(home):
    return home.with_name(home.name + '.backups')


def test_restore_published_backup(home):
    with socket.socket(socket.AF_UNIX) as sock:
        # A short bind alias keeps this test below Darwin's sun_path limit.
        from zeta.telemetry.capture_path import capture_address

        with capture_address(home / 'telemetry' / 'capture.p7.sock') as addr:
            sock.bind(addr)
            result = _worker(home)
    assert result.returncode == 0, result.stderr
    published = Path(result.stdout.strip())
    assert published.parent == _backups(home)
    assert published.stat().st_mode & 0o777 == 0o700
    assert storage_format.verify(home).writer_epoch == 19
    assert (home / 'sessions' / 'generated-root' / SIDECAR).is_file()
    inventory = json.loads((published / 'inventory.json').read_bytes())
    assert inventory['writer_epoch'] == 18
    snapshot = published / 'home'
    for entry in inventory['entries']:
        path = snapshot.joinpath(*entry['path'])
        if entry['kind'] == 'file':
            assert path.stat().st_nlink == 1
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
    assert not (snapshot / 'run').exists()
    assert not (snapshot / '.upgrade-receipt.json').exists()
    assert not (snapshot / 'telemetry' / 'capture.p7.sock').exists()
    assert not (snapshot / 'telemetry' / 'receiver.lock').exists()
    home.rename(home.with_name('migrated-aside'))
    if sys.platform == 'darwin':
        subprocess.run(['/bin/cp', '-cRp', str(snapshot), str(home)], check=True, timeout=hang_guard(30))
    else:
        shutil.copytree(snapshot, home)
    assert storage_format.verify(home, capability=18).writer_epoch == 18
    assert not (home / 'sessions' / 'generated-root' / SIDECAR).exists()
    assert (home / 'sessions' / 'generated-root' / 'sample.json').read_text() == '{"unknown_field": [42]}\n'
    assert (home / 'unregistered-durable-path').read_bytes() == b'state outside the storage gates'
    with closing(sqlite3.connect(home / 'telemetry' / 'telemetry.sqlite3')) as db:
        assert db.execute('SELECT value FROM rehearsal').fetchone() == ('generated',)
    assert published.is_dir()


def test_busy_owners_refuse_before_snapshot(home):
    from zeta.telemetry.receiver.process import receiver_lock

    with storage_format.open_writer(home):
        with receiver_lock(home / 'telemetry'):
            result = _worker(home)
            assert result.returncode == 2 and 'telemetry receiver lock is busy' in result.stderr
        result = _worker(home)
        assert result.returncode == 2 and 'active writers' in result.stderr
    assert not _backups(home).exists()
    assert storage_format.verify(home).writer_epoch == 18


def test_locks_span_snapshot_publication_mutation_and_postflight(home):
    result = _worker(home, setup='''
from pathlib import Path
import subprocess, sys
from zeta.upgrade import _backup as backup
from zeta import storage_format as storage
from zeta.session_incarnation import SIDECAR
home = Path(sys.argv[2])

def check_locks():
    for name in ('telemetry/receiver.lock', '.storage-format.lock'):
        probe = "import fcntl, os, sys; fcntl.flock(os.open(sys.argv[1], os.O_RDWR), fcntl.LOCK_EX | fcntl.LOCK_NB)"
        result = subprocess.run([sys.executable, '-c', probe, str(home / name)], capture_output=True, timeout=10)
        assert result.returncode != 0 and b'BlockingIOError' in result.stderr, (name, result.stderr)

copy = backup._copy_file
def copy_file(*args):
    check_locks()
    assert not list(home.with_name(home.name + '.backups').glob('epoch-*'))
    copy(*args)
backup._copy_file = copy_file

advance = storage._advance_locked
def advance_locked(*args, **kwargs):
    check_locks()
    published, = home.with_name(home.name + '.backups').glob('epoch-*')
    assert (published / 'inventory.json').is_file()
    assert not (home / 'sessions/generated-root' / SIDECAR).is_file()
    advance(*args, **kwargs)
storage._advance_locked = advance_locked

read = storage._read_manifest
def read_manifest(*args, **kwargs):
    epoch = read(*args, **kwargs)
    if epoch == 19:
        check_locks()
        print('postflight fenced', file=sys.stderr)
    return epoch
storage._read_manifest = read_manifest
''')
    assert result.returncode == 0, result.stderr
    assert 'postflight fenced' in result.stderr


@pytest.mark.parametrize(('platform', 'expected'), [('darwin', 'reached staging'), ('linux', '20 GiB')])
def test_backup_budget_for_large_logical_home(home, platform, expected):
    result = _worker(home, setup=f'''
from dataclasses import replace
from types import SimpleNamespace
from zeta.upgrade import _backup as backup
backup.sys = SimpleNamespace(platform={platform!r}, stderr=backup.sys.stderr)
backup.os.fstatvfs = lambda fd: SimpleNamespace(f_frsize=4096, f_bavail=(27 << 30) // 4096)
walk = backup._tree
backup._tree = lambda *a, **kw: [
    replace(entry, size=64 << 30) if entry.path == ('unregistered-durable-path',) else entry
    for entry in walk(*a, **kw)
]
mkdir = backup.os.mkdir
def stop_at_staging(name, *a, **kw):
    if str(name).endswith('.tmp'):
        raise backup.BackupError('reached staging')
    return mkdir(name, *a, **kw)
backup.os.mkdir = stop_at_staging
''')
    assert result.returncode == 2 and expected in result.stderr, result.stderr
    assert not list(_backups(home).iterdir())
    assert storage_format.verify(home).writer_epoch == 18


@pytest.mark.parametrize(('setup', 'error'), [
    ('''import os
from zeta.upgrade import _backup as backup
from types import SimpleNamespace
backup.os.fstatvfs = lambda fd: SimpleNamespace(f_frsize=4096, f_bavail=(20 << 30) // 4096)
''', '20 GiB'),
    ('''import os
from zeta.upgrade import _backup as backup
copy = backup._copy_file
def corrupt(source, destination, name):
    copy(source, destination, name)
    fd = os.open(name, os.O_WRONLY | os.O_APPEND, dir_fd=destination)
    try:
        os.write(fd, b'corrupt')
    finally:
        os.close(fd)
backup._copy_file = corrupt
''', 'digest verification failed'),
])
def test_failure_before_publication_preserves_epoch(home, setup, error):
    result = _worker(home, setup=setup)
    assert result.returncode == 2 and error in result.stderr, result.stderr
    assert not list(_backups(home).iterdir())
    assert storage_format.verify(home).writer_epoch == 18
    assert not (home / 'sessions' / 'generated-root' / SIDECAR).exists()


@pytest.mark.parametrize('kind', ['fifo', 'group-writable'])
def test_unsafe_durable_entries_refuse_instead_of_skipping(home, kind):
    path = home / 'sessions' / 'unknown.lock'
    if kind == 'fifo':
        os.mkfifo(path)
    else:
        path.write_bytes(b'')
        path.chmod(0o660)
    result = _worker(home)
    assert result.returncode == 2 and 'unknown.lock' in result.stderr
    assert storage_format.verify(home).writer_epoch == 18
    assert not list(_backups(home).iterdir())


def test_store_links_copy_as_links_and_independent_files_while_work_areas_stay(home):
    durable = home / 'unregistered-durable-path'
    (home / 'sessions' / 'alias.json').hardlink_to(durable)
    (home / 'skills').mkdir(mode=0o700)
    (home / 'skills' / 'linked').symlink_to('../not-followed/anywhere')
    scratch = home / 'scratch'
    (scratch / 'venv').mkdir(parents=True)
    (scratch / 'venv' / 'python').symlink_to('/usr/bin/python3')
    os.mkfifo(scratch / 'stdin-blocked.fifo')
    (scratch / 'uv.lock').write_text('lock')
    (scratch / 'uv.lock').chmod(0o664)
    nested = scratch / 'test-home' / 'run' / 'process-name'
    nested.mkdir(parents=True)
    (nested / 'alias').hardlink_to(scratch / 'uv.lock')
    result = _worker(home)
    assert result.returncode == 0, result.stderr
    published = Path(result.stdout.strip())
    snapshot = published / 'home'
    assert not (snapshot / 'scratch').exists()
    assert os.readlink(snapshot / 'skills' / 'linked') == '../not-followed/anywhere'
    for name in (snapshot / 'unregistered-durable-path', snapshot / 'sessions' / 'alias.json'):
        assert name.stat().st_nlink == 1 and name.read_bytes() == b'state outside the storage gates'
    inventory = json.loads((published / 'inventory.json').read_bytes())
    assert inventory['work_areas'] == ['scratch']
    assert {'path': ['skills', 'linked'], 'kind': 'symlink', 'mode': 0, 'size': 0, 'sha256': '',
            'target': '../not-followed/anywhere'} in inventory['entries']
    assert (scratch / 'stdin-blocked.fifo').exists() and durable.stat().st_nlink == 2


def test_code_only_still_requires_backup_and_leaves_manifest_unchanged(home):
    manifest = home / 'storage-format.json'
    before = manifest.stat()
    for _ in range(2):
        result = _worker(home, target=18)
        assert result.returncode == 0, result.stderr
    assert len(list(_backups(home).iterdir())) == 2
    assert manifest.stat().st_ino == before.st_ino
    assert storage_format.verify(home).writer_epoch == 18
    result = _worker(home, target=storage_format.WRITER_EPOCH + 1)
    assert result.returncode == 2 and 'supported' in result.stderr
    assert len(list(_backups(home).iterdir())) == 2


def test_receiver_cannot_initialize_telemetry_while_locked(home):
    telemetry = home / 'telemetry'
    telemetry.chmod(0o750)
    (home / 'settings.toml').write_text('[otel]\nendpoint = "http://127.0.0.1:4323/v1/traces"\n')
    command = [sys.executable, '-c', 'from zeta.cli.main import main; raise SystemExit(main())']
    env = {**os.environ, 'ZETA_HOME': str(home)}
    with (telemetry / 'receiver.lock').open('wb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run([*command, 'otel', 'receiver'], env=env, capture_output=True, timeout=hang_guard(30), check=False)
        assert result.returncode == 1, result.stderr
        assert not (telemetry / 'home-id').exists(), 'locked receiver startup wrote a home id'
        assert telemetry.stat().st_mode & 0o777 == 0o750, 'locked receiver startup changed directory mode'
        result = subprocess.run([*command, 'otel', 'reclaim'], env=env, capture_output=True, timeout=hang_guard(30), check=False)
        assert result.returncode == 1 and 'stop the receiver' in json.loads(result.stdout)['error']
        autostart = '''
import os
from pathlib import Path
from zeta.telemetry import OTLP_URL
from zeta.telemetry.receiver import autostart
autostart.STARTUP_SECONDS = 0
autostart.supervisor_for(Path(os.environ['ZETA_HOME']), OTLP_URL)
'''
        result = subprocess.run([sys.executable, '-c', autostart], env=env, capture_output=True, timeout=hang_guard(30), check=False)
        assert result.returncode == 1 and b'TelemetryError' in result.stderr
        assert not (telemetry / 'home-id').exists(), 'locked supervisor wrote a home id'


def test_post_publication_failure_keeps_verified_backup(home):
    result = _worker(home, setup='''
from zeta.upgrade import _backup as backup
from zeta import storage_format as storage

def fail(*args, **kwargs):
    raise OSError('injected migration failure')
storage.migrate_incarnations = fail
''')
    published, = _backups(home).iterdir()
    assert result.returncode == 2 and str(published) in result.stderr
    assert 'cannot migrate session incarnations' in result.stderr
    assert storage_format.verify(home).writer_epoch == storage_format.verify(published / 'home').writer_epoch == 18
