"""Revision 9 installer matrix; no test may use the login HOME or public install URL."""

from __future__ import annotations

import errno
import functools
import hashlib
import io
import json
import os
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler
from pathlib import Path

import pytest

from install import zeta_install as engine
from scripts.release import build_release, sync_install_docs
from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import hang_guard
from tests.test_release_build import generated_inputs
from zeta.cli.main import build_parser

pytestmark = pytest.mark.platform
ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = (ROOT / 'install/install.sh.in').read_text()
ENGINE = ROOT / 'install/zeta_install.py'


def private(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


class Host:
    def __init__(self, tmp_path):
        self.home = private(tmp_path.resolve() / 'home')
        self.paths = engine.Paths(str(self.home))
        self.I, self.C, self.B, self.L = map(Path, (self.paths.I, self.paths.C, self.paths.B, self.paths.link))
        self.Q = self.home / engine.Q
        self.scratch = private(tmp_path.resolve() / 'bootstrap')
        self.archive = self.scratch / 'archive.tar.gz'
        self.index = self.scratch / 'release-index.json'
        self.xdg = private(tmp_path.resolve() / 'xdg')
        (self.xdg / 'sentinel').write_text('keep')
        self.env = {'HOME': str(self.home), 'PATH': str(private(tmp_path / 'empty-path')), 'NO_PROXY': '127.0.0.1',
                    **dict.fromkeys(('XDG_DATA_HOME', 'XDG_CACHE_HOME', 'XDG_BIN_HOME', 'TMPDIR'), str(self.xdg))}

    def engine(self, digest, operation='install', code=0):
        result = subprocess.run([sys.executable, '-I', '-S', str(ENGINE), '--archive', str(self.archive),
                                 '--index', str(self.index), '--index-sha256', digest, operation], env=self.env,
                                timeout=hang_guard(20), capture_output=True, text=True, check=False)
        assert result.returncode == code, result.stderr
        return result

    def shell(self, script, *args, code=0):
        result = subprocess.run(['/bin/sh', str(script), *args], env=self.env, timeout=hang_guard(30),
                                capture_output=True, text=True, check=False)
        assert result.returncode == code, result.stderr
        assert sorted(p.name for p in self.xdg.iterdir()) == ['sentinel']
        return result

    def selected(self):
        raw = self.Q.read_bytes()
        return max(filter(None, (engine.parse_slot(raw[:4096]), engine.parse_slot(raw[4096:]))))


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


def fake_uv():
    # The synthetic builder tests native header validation separately. This adapter
    # exercises the installed shell-to-engine protocol on hosts with no PATH tools.
    return f'''#!/bin/sh
set -eu
[ "$HTTP_PROXY" = http://127.0.0.1:1 ] && [ "$HTTPS_PROXY" = "$HTTP_PROXY" ]
case $1 in
    python)
        [ "$2 $3 $4 $5" = 'install --no-config --no-bin --mirror' ]
        mirror=${{6#file://}}
        set -- "$mirror"/20261124/*
        [ "$#" = 1 ] && [ -s "$1" ]
        case $1 in *-apple-darwin-*) key={engine.host_tuple()}-none ;; *) key={engine.host_tuple()} ;; esac
        dir="$UV_PYTHON_INSTALL_DIR/cpython-3.14.10-$key/bin"
        /bin/mkdir -p "$dir"
        printf '%s\\n' '#!/bin/sh' 'exec {shlex.quote(sys.executable)} "$@"' > "$dir/python3.14"
        /bin/chmod 700 "$dir/python3.14"
        ;;
    tool)
        [ "$2 $3 $4 $5" = 'install --no-config --offline --no-index' ]
        /bin/mkdir -p "$UV_TOOL_DIR/zeta/bin" "$UV_TOOL_BIN_DIR" "$UV_CACHE_DIR"
        # Installed-environment verification uses the real uv/PBS qualification separately.
        for name in python zeta; do
            printf '%s\\n' '#!/bin/sh' 'exit 0' > "$UV_TOOL_DIR/zeta/bin/$name"
            /bin/chmod 700 "$UV_TOOL_DIR/zeta/bin/$name"
        done
        ;;
    *) exit 1 ;;
esac
'''.encode()


@pytest.fixture
def loopback(tmp_path, monkeypatch):
    with generated_inputs(tmp_path, monkeypatch, template=TEMPLATE, engine=ENGINE.read_bytes(), uv_program=fake_uv()) as inputs:
        root, local, assets, _ = inputs

        def build(name):
            # Make successive immutable versions without changing the version pin.
            if name != 'first':
                (root / 'version-note').write_text(name)
                subprocess.run(['git', '-C', root, 'add', 'version-note'], check=True)
                subprocess.run(['git', '-C', root, '-c', 'user.name=Fixture', '-c', 'user.email=f@example.invalid',
                                '-c', 'commit.gpgsign=false', 'commit', '-qm', name], check=True)
            out = tmp_path / name
            build_release.build_release(out=out, config_path=local)
            index = json.loads((out / 'release-index.json').read_bytes())
            directory = assets / 'releases' / index['release_id']
            directory.parent.mkdir(exist_ok=True)
            out.rename(directory)
            return directory, index

        yield build


def test_docs_sync():
    readme = (ROOT / 'README.md').read_text()
    section = readme.split(sync_install_docs.START)[1].split(sync_install_docs.END)[0]
    assert section == sync_install_docs.section()
    commands = [snippet for snippet in section.split('`') if snippet.startswith('zeta login ')]
    assert commands == ['zeta login anthropic --account default', 'zeta login codex --account default']
    first_run = readme.split(sync_install_docs.END)[1]
    assert 'run `zeta` in a terminal' in first_run
    assert '(docs/accounts.md#first-run)' in first_run
    parser = build_parser()
    for provider, command in zip(('anthropic', 'codex'), commands, strict=True):
        args = parser.parse_args(shlex.split(command)[1:])
        assert (args.command, args.provider, args.account) == ('login', provider, 'default')


@pytest.mark.parametrize('target_kind', ['owned', 'foreign', 'traversal'])
def test_sweep_only_removes_owned_bin_temp_link(host, loopback, target_kind):
    dist, index = loopback('first')
    owned = host.paths.target('0.0.0-g' + '0' * 12)
    foreign = host.xdg / 'sentinel'
    target = {'owned': owned, 'foreign': str(foreign),
              'traversal': f'{host.paths.release(index["release_id"])}/../../foreign'}[target_kind]
    temp = private(host.B) / ('.zeta.new-' + '0' * 32)
    temp.symlink_to(target)
    assert not Path(owned).exists()  # The abandoned release may already have been pruned.
    host.shell(dist / 'install.sh')
    if target_kind == 'owned':
        assert not temp.is_symlink()
    else:
        assert os.readlink(temp) == target
    assert foreign.read_text() == 'keep'
    assert host.L.readlink() == Path(host.paths.target(index['release_id']))


def test_I1_I2_I3_I4_I29_I32_I36_I40_I41_loopback(host, loopback, tmp_path):
    first, index = loopback('first')
    link = host.shell(first / 'install.sh')
    assert f'export PATH="{host.B}:$PATH"' in link.stdout
    assert host.L.readlink() == Path(host.paths.target(index['release_id']))
    assert host.selected()[0] == 10  # bootstrap 0/1, diagnostics 2, exactly four states for each root
    for path in (host.I, host.C):
        assert path.stat().st_mode & 0o777 == 0o700
    receipt = host.I / 'receipt'
    original = receipt.stat().st_ino, receipt.read_bytes()
    archive, = host.C.rglob('*.tar.gz')
    cached = archive.stat().st_ino
    host.shell(first / 'install.sh', 'repair')
    assert (receipt.stat().st_ino, receipt.read_bytes()) == original
    assert archive.stat().st_ino == cached
    release_dir = Path(host.paths.release(index['release_id']))
    shutil.rmtree(release_dir)
    host.shell(first / 'install.sh')
    assert archive.stat().st_ino == cached
    second, later = loopback('second')
    host.shell(second / 'install.sh')
    assert host.L.readlink() == Path(host.paths.target(later['release_id']))
    assert not release_dir.exists() and not archive.exists()
    host.shell(first / 'install.sh')  # explicit switch back uses the original immutable script
    assert host.L.readlink() == Path(host.paths.target(index['release_id']))
    account_sentinel = private(host.home / '.zeta') / 'not-credentials'
    account_sentinel.write_text('keep')
    other = Host(tmp_path / 'other')
    other.env.update({name: value for name, value in host.env.items() if name.startswith('XDG_')})
    for parent in (other.I.parent, other.C.parent, other.B, other.B.parent):
        private(parent).chmod(0o755)
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(host.shell, second / 'install.sh')
        b = pool.submit(other.shell, first / 'install.sh')
        a.result(timeout=hang_guard(30))
        b.result(timeout=hang_guard(30))
    assert host.Q.stat().st_ino != other.Q.stat().st_ino
    assert other.L.readlink() != host.L.readlink()
    for parent in (other.I.parent, other.C.parent, other.B, other.B.parent):
        assert parent.stat().st_mode & 0o777 == 0o755
    host.shell(second / 'install.sh', 'uninstall')
    assert not host.I.exists() and not host.C.exists() and not host.L.is_symlink()
    assert host.B.is_dir() and host.I.parent.is_dir() and host.C.parent.is_dir()
    assert account_sentinel.read_text() == 'keep'
    assert host.selected()[1]['operation'] == 'uninstall'


def test_I6_to_I9_shell_refusals(host, loopback):
    dist, index = loopback('first')
    script = dist / 'install.sh'
    row = next(row for row in index['tuples'] if row['tuple'] == engine.host_tuple())
    archive = dist / row['archive_path']
    pristine = script.read_text()
    changed = dist / 'changed.sh'
    host.shell(script, 'bad-usage', code=2)
    for old, new in (("index_sha256=", "index_sha256=0"), ('engine_type=file', 'engine_type=dir'),
                     ('uv_path=bootstrap/uv', 'uv_path=bootstrap/unexpected'),
                     ('pbs_size=' + str(row['bootstrap_members']['pbs']['size']), 'pbs_size=999999999')):
        changed.write_text(pristine.replace(old, new))
        host.shell(changed, code=5)
        assert not host.Q.exists()
    changed.write_text(pristine.replace('select_release ||', 'tuple=unknown\nselect_release ||'))
    host.shell(changed, code=3)
    data = archive.read_bytes()
    archive.unlink()
    host.shell(script, code=4)
    archive.write_bytes(data[:-1])
    host.shell(script, code=5)
    archive.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    host.shell(script, code=5)
    # A valid trust root may authorize bytes that fail to execute; no persistent state is touched.
    archive.write_bytes(data)
    changed.write_text(pristine.replace('"$E/uv" python install', '"$E/uv" invalid install'))
    host.shell(changed, code=7)
    assert list(host.home.iterdir()) == []


def input_copy(host, loopback):
    dist, index = loopback('first')
    row = next(row for row in index['tuples'] if row['tuple'] == engine.host_tuple())
    for source, target in ((dist / row['archive_path'], host.archive), (dist / 'release-index.json', host.index)):
        shutil.copyfile(source, target)
        target.chmod(0o600)
    private(host.scratch / 'home')
    return index, row


@pytest.mark.parametrize('case', ['missing', 'digest', 'noncanonical', 'oversize', 'symlink', 'hardlink', 'outside'])
def test_I8_engine_authenticates_index_before_home(host, loopback, case):
    input_copy(host, loopback)
    data = host.index.read_bytes()
    original = hashlib.sha256(data).hexdigest()
    if case == 'missing':
        host.index.unlink()
    elif case == 'digest':
        host.index.write_bytes(data + b' ')
    elif case == 'noncanonical':
        host.index.write_bytes(data + b' ')
        original = hashlib.sha256(host.index.read_bytes()).hexdigest()
    elif case == 'oversize':
        host.index.write_bytes(b' ' * (engine.MIB + 1))
    elif case in ('symlink', 'hardlink'):
        other = host.index.with_suffix('.other')
        host.index.rename(other)
        if case == 'symlink':
            host.index.symlink_to(other)
        else:
            host.index.hardlink_to(other)
    else:
        host.index = host.home / 'release-index.json'
    host.engine(original, code=5)
    assert list(host.home.iterdir()) == []


@pytest.fixture
def request_release(host, loopback, monkeypatch):
    index, row = input_copy(host, loopback)
    digest = engine.sha(host.index.read_bytes())
    for name, value in host.env.items():
        monkeypatch.setenv(name, value)
    return index, row, digest


def run_engine(host, digest, operation='install'):
    previous_umask = os.umask(0o077)
    try:
        return engine.main(['--archive', str(host.archive), '--index', str(host.index), '--index-sha256', digest, operation])
    finally:
        os.umask(previous_umask)


def changed_archive(host, index, row, case):
    with tarfile.open(host.archive, 'r:gz') as original:
        members = [(m, original.extractfile(m).read() if m.isfile() else None) for m in original]
    with tarfile.open(host.archive, 'w:gz', format=tarfile.USTAR_FORMAT) as output:
        for m, data in members:
            if case == 'manifest' and m.name == engine.MANIFEST or case == 'hash' and m.name == 'constraints.txt':
                data = b'!' + data[1:]
            if case == 'missing' and m.name == 'constraints.txt':
                continue
            output.addfile(m, io.BytesIO(data) if data is not None else None)
            if case == 'duplicate' and m.name == 'bootstrap/uv':
                output.addfile(m, io.BytesIO(data))
        if case in ('absolute', 'traversal', 'dot', 'double-slash', 'extra', 'dir', 'symlink', 'hardlink', 'fifo',
                    'pax', 'longname', 'sparse'):
            name = {'absolute': '/out', 'traversal': '../out', 'dot': 'wheels/./out', 'double-slash': 'wheels//out'}.get(case, case)
            member = tarfile.TarInfo(name)
            member.type = {'dir': tarfile.DIRTYPE, 'symlink': tarfile.SYMTYPE, 'hardlink': tarfile.LNKTYPE,
                           'fifo': tarfile.FIFOTYPE, 'pax': tarfile.XHDTYPE, 'longname': tarfile.GNUTYPE_LONGNAME,
                           'sparse': tarfile.GNUTYPE_SPARSE}.get(case, tarfile.REGTYPE)
            if case in ('symlink', 'hardlink'):
                member.linkname = '../out'
            output.addfile(member)
    row.update(archive_sha256=engine.sha(host.archive.read_bytes()), archive_size=host.archive.stat().st_size)
    host.index.write_bytes(engine.canonical(index))
    return engine.sha(host.index.read_bytes())


@pytest.mark.parametrize('case', ['manifest', 'hash', 'missing', 'duplicate', 'absolute', 'traversal', 'dot', 'double-slash',
                                  'extra', 'dir', 'symlink', 'hardlink', 'fifo', 'pax', 'longname', 'sparse'])
def test_I10_I39_archive_rejects_before_activation(host, request_release, case):
    index, row, _ = request_release
    digest = changed_archive(host, index, row, case)
    assert run_engine(host, digest) == 5
    assert host.I.is_dir() and host.C.is_dir() and host.B.is_dir()
    assert not list((host.I / 'releases').iterdir())
    assert not (host.I / 'receipt').exists() and not host.L.is_symlink()
    assert not (host.I / 'out').exists() and host.selected()[1]['intent'] is None


@pytest.mark.parametrize(('stage', 'code'), [('python', 7), ('tool', 7), ('verify', 7), ('link', 7),
                                             ('receipt', 8), ('rollback', 9), ('rollback_fsync', 9)])
def test_I11_to_I17_activation_faults(host, loopback, monkeypatch, capsys, stage, code):
    first, _ = loopback('first')
    host.shell(first / 'install.sh')
    before = host.L.readlink(), (host.I / 'receipt').read_bytes()
    dist, index = loopback('second')
    row = next(r for r in index['tuples'] if r['tuple'] == engine.host_tuple())
    host.archive.write_bytes((dist / row['archive_path']).read_bytes())
    host.index.write_bytes((dist / 'release-index.json').read_bytes())
    host.archive.chmod(0o600)
    host.index.chmod(0o600)
    private(host.scratch / 'home')
    digest = engine.sha(host.index.read_bytes())
    with monkeypatch.context() as fault:
        for name, value in host.env.items():
            fault.setenv(name, value)
        actual_run = subprocess.run
        actual_link = engine.switch_link
        actual_publish = engine.publish_file
        actual_fsync = os.fsync
        restored_fd = None

        def fail(command, *args, **kwargs):
            if stage in ('python', 'tool') and command[1] == stage or stage == 'verify' and command[1] == '-I':
                raise subprocess.CalledProcessError(1, command)
            return actual_run(command, *args, **kwargs)

        def link(fd, target):
            nonlocal restored_fd
            if stage == 'link' or stage == 'rollback' and target == str(before[0]):
                raise OSError(errno.EIO, 'link fault')
            actual_link(fd, target)
            if stage == 'rollback_fsync' and target == str(before[0]):
                restored_fd = fd

        def receipt(fd, name, data):
            if name == 'receipt' and stage in ('receipt', 'rollback', 'rollback_fsync'):
                raise OSError(errno.EIO, 'receipt fault')
            actual_publish(fd, name, data)

        def fsync(fd):
            if fd == restored_fd:
                raise OSError(errno.EIO, 'rollback bin fsync fault')
            actual_fsync(fd)

        fault.setattr(engine.subprocess, 'run', fail)
        fault.setattr(engine, 'switch_link', link)
        fault.setattr(engine, 'publish_file', receipt)
        fault.setattr(engine.os, 'fsync', fsync)
        assert run_engine(host, digest) == code
    second_dir = Path(host.paths.release(index['release_id']))
    assert (host.I / 'receipt').read_bytes() == before[1]
    if code != 9:
        assert host.L.readlink() == before[0] and not second_dir.exists()
    else:
        recovery_url = f'{index["public_base_url"]}/releases/{index["release_id"]}/install.sh'
        assert f'rerun {recovery_url}' in capsys.readouterr().err
        new_target = Path(host.paths.target(index['release_id']))
        if stage == 'rollback_fsync':
            assert host.L.readlink() == before[0]
            # Model a crash that loses the unflushed restoration of the old link.
            host.L.unlink()
            host.L.symlink_to(new_target)
        assert host.L.readlink() == new_target and host.L.is_file()
        complete = (second_dir / '.complete').stat().st_ino
        host.shell(dist / 'install.sh', 'repair')
        assert (second_dir / '.complete').stat().st_ino == complete
        assert (host.I / 'receipt').read_bytes() == (second_dir / '.complete').read_bytes()


def diagnostics(intent=None, operation='install'):
    return {'version': 1, 'pid': 1, 'started_unix_ns': 1, 'operation': operation, 'intent': intent}


def init_q(host):
    host.Q.write_bytes(engine.slot_bytes(0, diagnostics()) + engine.slot_bytes(1, diagnostics()))
    host.Q.chmod(0o600)


@pytest.mark.parametrize('case', ['absent', 'symlink', 'file', 'unsafe', 'symlink_ancestor', 'dotdot'])
def test_I19_unsafe_home(host, request_release, case):
    _, _, digest = request_release
    if case in ('absent', 'symlink', 'file'):
        host.home.rmdir()
        if case == 'symlink':
            host.home.symlink_to(host.xdg)
        elif case == 'file':
            host.home.touch()
    elif case == 'unsafe':
        host.home.chmod(0o777)
    elif case == 'symlink_ancestor':
        alias = host.home.parent / 'alias'
        alias.symlink_to(host.home.parent)
        host.env['HOME'] = str(alias / 'home')
    else:
        host.env['HOME'] = f'{host.home}/../home'
    host.engine(digest, code=6)
    assert not host.Q.exists()


@pytest.mark.parametrize('case', ['symlink', 'dir', 'fifo', 'mode', 'hardlink', 'legacy', 'partial', 'large', 'divergent',
                                  'overflow', 'noncanonical'])
def test_I21_I22_I72_refuse_bad_q_unchanged(host, request_release, case):
    _, _, digest = request_release
    if case == 'symlink':
        host.Q.symlink_to(host.xdg / 'sentinel')
    elif case == 'dir':
        host.Q.mkdir()
    elif case == 'fifo':
        os.mkfifo(host.Q, 0o600)
    else:
        init_q(host)
        if case == 'mode':
            host.Q.chmod(0o644)
        elif case == 'hardlink':
            (host.home / 'second').hardlink_to(host.Q)
        elif case in ('legacy', 'partial', 'large'):
            host.Q.write_bytes({'legacy': b'pid=42\n', 'partial': host.Q.read_bytes()[:50], 'large': bytes(8193)}[case])
        elif case == 'divergent':
            host.Q.write_bytes(engine.slot_bytes(1, diagnostics()) + engine.slot_bytes(1, diagnostics(operation='repair')))
        elif case == 'overflow':
            host.Q.write_bytes(engine.slot_bytes(2**64, diagnostics()))
        else:
            data = json.dumps(diagnostics()).encode()
            header = (f'zeta-installer-q-slot=1\ngeneration=2\npayload-length={len(data)}\n'
                      f'payload-sha256={engine.sha(data)}\n\n').encode()
            host.Q.write_bytes(engine.slot_bytes(1, diagnostics()) + (header + data).ljust(4096, b'\0'))
    before = host.Q.lstat()
    content = host.Q.read_bytes() if host.Q.is_file() else None
    host.engine(digest, code=6)
    after = host.Q.lstat()
    assert (after.st_ino, after.st_mode, after.st_size, after.st_mtime_ns) == (before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns)
    if content is not None:
        assert host.Q.read_bytes() == content
    assert not (host.home / '.local').exists()


@pytest.mark.parametrize('role', ['I', 'C', 'L'])
@pytest.mark.parametrize('journal', ['absent', 'empty', 'zero'])
def test_I20_I71_never_bootstrap_over_state(host, request_release, role, journal):
    _, _, digest = request_release
    target = getattr(host, role)
    private(target.parent)
    if role == 'L':
        target.symlink_to(host.xdg / 'sentinel')
    else:
        private(target)
    if journal != 'absent':
        host.Q.write_bytes(b'' if journal == 'empty' else engine.slot_bytes(0, diagnostics()) + bytes(4096))
        host.Q.chmod(0o600)
        before = host.Q.read_bytes()
    host.engine(digest, code=6)
    assert os.path.lexists(target)
    if journal == 'absent':
        assert not host.Q.exists()
    else:
        assert host.Q.read_bytes() == before


@pytest.mark.parametrize('case', ['foreign-link', 'file', 'path', 'uv', 'receipt', 'unmarked-I', 'unmarked-C', 'marker',
                                  'share', 'local', 'bin', 'cache', 'symlink', 'fifo'])
def test_I18_I37_I38_refuse_foreign_state(host, request_release, case):
    _, _, digest = request_release
    init_q(host)
    if case in ('foreign-link', 'file'):
        private(host.B)
        if case == 'foreign-link':
            host.L.symlink_to(host.xdg / 'sentinel')
        else:
            host.L.write_text('foreign')
    elif case == 'path':
        foreign = Path(host.env['PATH']) / 'zeta'
        foreign.write_text('foreign')
        foreign.chmod(0o700)
    elif case == 'uv':
        private(host.I.parent / 'uv/tools/zeta')
    elif case in ('receipt', 'marker', 'unmarked-I', 'unmarked-C'):
        role = 'C' if case == 'unmarked-C' else 'I'
        root = private(getattr(host, role))
        if case in ('receipt', 'marker'):
            (root / 'owner').write_bytes(engine.marker('I' if case == 'receipt' else 'C', 'a' * 32))
            (root / 'owner').chmod(0o600)
            (root / 'receipt').write_text('invalid')
            (root / 'receipt').chmod(0o600)
    else:
        parent = {'share': host.I.parent, 'local': host.B.parent, 'bin': host.B, 'cache': host.C.parent}.get(case, host.B)
        private(parent.parent)
        if case == 'symlink':
            parent.symlink_to(host.xdg)
        elif case == 'fifo':
            os.mkfifo(parent)
        else:
            parent.mkdir(mode=0o777)
            parent.chmod(0o777)
    before = host.Q.read_bytes()
    host.engine(digest, code=6)
    assert host.Q.read_bytes() == before
    assert (host.xdg / 'sentinel').read_text() == 'keep'


def test_I30_I31_uninstall_retains_foreign_and_absent_parents(host, request_release):
    _, _, digest = request_release
    host.engine(digest, 'uninstall')
    assert sorted(p.name for p in host.home.iterdir()) == [engine.Q]
    inode = host.Q.stat().st_ino
    host.engine(digest)
    host.L.unlink()
    host.L.symlink_to(host.xdg / 'sentinel')
    result = host.engine(digest, 'uninstall')
    assert 'kept foreign' in result.stderr and host.L.is_symlink()
    assert not host.I.exists() and not host.C.exists() and host.Q.stat().st_ino == inode


@pytest.mark.parametrize('operations', [('install', 'install'), ('install', 'uninstall'), ('uninstall', 'install')])
def test_I23_I25_I26_I27_concurrent_waiter(host, request_release, operations):
    _, _, digest = request_release
    init_q(host)
    # Both operations go through a genuinely held flock. Release it only after
    # a waiter has entered LOCK_NB; then run the second while the first may write.
    import fcntl

    with host.Q.open('r+b') as holder, ThreadPoolExecutor(2) as pool:
        fcntl.flock(holder, fcntl.LOCK_EX)
        waiting = threading.Event()
        actual = engine.fcntl.flock

        def flock(fd, flags):
            try:
                return actual(fd, flags)
            except BlockingIOError:
                waiting.set()
                raise

        with pytest.MonkeyPatch.context() as faults:
            faults.setattr(engine.fcntl, 'flock', flock)
            try:
                first = pool.submit(run_engine, host, digest, operations[0])
                assert waiting.wait(hang_guard(10))
                assert not first.done()
            finally:
                fcntl.flock(holder, fcntl.LOCK_UN)
            # Completion provides deterministic ordering for unlike operations.
            second = pool.submit(host.engine, digest, operations[1]) if operations[0] == operations[1] else None
            assert first.result(timeout=hang_guard(20)) == 0
            if second is None:
                host.engine(digest, operations[1])
            else:
                second.result(timeout=hang_guard(20))
    assert host.L.is_symlink() == (operations[-1] == 'install')
    assert host.selected()[1]['intent'] is None


@pytest.mark.parametrize('operation', engine.OPS)
def test_I24_I28_exact_timeout(host, request_release, monkeypatch, operation):
    _, _, digest = request_release
    init_q(host)
    before = host.Q.read_bytes()
    clock = [0]
    attempts = []

    def wait(seconds):
        assert 0 < seconds <= 0.1
        clock[0] += seconds

    def lock(_fd, flags):
        assert flags == engine.fcntl.LOCK_EX | engine.fcntl.LOCK_NB
        attempts.append(clock[0])
        raise BlockingIOError(errno.EWOULDBLOCK, 'held')

    monkeypatch.setattr(engine.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(engine.time, 'sleep', wait)
    monkeypatch.setattr(engine.fcntl, 'flock', lock)
    assert engine.LOCK_WAIT == 300 and run_engine(host, digest, operation) == 10
    assert clock[0] == 300 and len(attempts) in (3000, 3001)
    assert attempts[-1] < 300 and host.Q.read_bytes() == before and not host.B.exists()


CRASH_DRIVER = r'''
import os, sys
sys.path.insert(0, sys.argv.pop(1))
from install import zeta_install as engine
role, point = sys.argv[1:3]
publish = engine._Ownership._publish
mkdir = os.mkdir
new_file = engine.new_file
replace = os.replace
fsync = os.fsync


def die():
    os._exit(85)


def publish_at(self, intent):
    previous = self._intent
    phase = intent['phase'] if intent and intent['role'] == role else None
    if point == 'before-precreate' and phase == 'precreate':
        die()
    if point == 'torn-created' and phase == 'created':
        data = engine.slot_bytes(self._generation + 1, dict(self._diagnostics, intent=intent))
        output = os.pwrite
        offset = (1 - self._active) * engine.SLOT
        def tear(fd, buf, at):
            if fd == self._lock and bytes(buf) == data:
                output(fd, buf[:80], offset)
                os.fsync(fd)
                die()
            return output(fd, buf, at)
        os.pwrite = tear
    publish(self, intent)
    if phase is not None and point == phase:
        die()
    if point == 'clear' and intent is None and previous and previous['role'] == role:
        die()
    if role == 'Q' and point == 'generation0' and self._generation == 0:
        die()
    if role == 'Q' and point == 'generation1' and self._generation == 1:
        die()


def mkdir_at(path, mode=0o777, *, dir_fd=None):
    mkdir(path, mode, dir_fd=dir_fd)
    if point == 'mkdir' and path == 'zeta-install' and role == (
        'C' if os.path.exists(os.path.join(os.environ['HOME'], '.local/share/zeta-install/owner')) else 'I'
    ):
        die()


def write_marker(fd, name, data):
    is_owner = name.startswith('.owner.new-') and b'role=' + role.encode() in data
    new_file(fd, name, data[:7] if is_owner and point == 'partial-marker' else data)
    if is_owner and point in ('partial-marker', 'marker-synced'):
        die()


def rename_at(src, dst, **kwargs):
    replace(src, dst, **kwargs)
    if point == 'renamed' and dst == 'owner':
        if b'role=' + role.encode() in engine.read_small(kwargs['dst_dir_fd'], dst):
            die()


def sync_at(fd):
    fsync(fd)
    if point == 'home-synced' and engine.identity(os.fstat(fd)) == engine.identity(os.stat(os.environ['HOME'])):
        die()


def open_at(path, flags, mode=0o777, *, dir_fd=None):
    fd = open_original(path, flags, mode, dir_fd=dir_fd)
    if point == 'exclusive-open' and path == engine.Q and flags & os.O_EXCL:
        die()
    return fd

engine._Ownership._publish = publish_at
engine.new_file = write_marker
os.mkdir = mkdir_at
os.replace = rename_at
os.fsync = sync_at
open_original = os.open
os.open = open_at
sys.exit(engine.main(sys.argv[3:]))
'''


def crash(host, digest, role, point):
    result = subprocess.run([sys.executable, '-I', '-S', '-c', CRASH_DRIVER, str(ROOT), role, point,
                             '--archive', str(host.archive), '--index', str(host.index), '--index-sha256', digest,
                             'install'], env=host.env, capture_output=True, text=True, check=False, timeout=hang_guard(20))
    assert result.returncode == 85, result.stderr


@pytest.mark.parametrize('role', ['I', 'C'])
@pytest.mark.parametrize('point', ['before-precreate', 'precreate', 'mkdir', 'torn-created', 'created', 'partial-marker',
                                   'marker-synced', 'renamed', 'marked', 'clear'])
def test_I42_to_I61_I63_I64_process_crash_and_recovery(host, request_release, role, point):
    _, _, digest = request_release
    crash(host, digest, role, point)
    _, old = host.selected()
    assert not host.L.is_symlink()
    target = getattr(host, role)
    inode = target.stat().st_ino if target.exists() else None
    startup_other = (host.I / 'owner').read_bytes() if role == 'C' else None
    host.engine(digest)
    assert host.selected()[1]['intent'] is None and host.L.is_symlink()
    if inode is not None:
        assert target.stat().st_ino == inode
    if startup_other is not None:
        assert (host.I / 'owner').read_bytes() == startup_other
    if old['intent'] and inode is not None:
        assert old['intent']['nonce'].encode() in (target / 'owner').read_bytes()
    elif old['intent']:
        assert old['intent']['nonce'].encode() not in (target / 'owner').read_bytes()
    assert not list(target.glob('.owner.new-*'))


def test_I62_every_slot_byte_boundary():
    intent = {'version': 1, 'role': 'I', 'path': '.local/share/zeta-install', 'nonce': 'a' * 32,
                  'phase': 'precreate', 'st_dev': None, 'st_ino': None}
    created = dict(intent, phase='created', st_dev=33, st_ino=9876)
    states = [None, None, intent, created, dict(created, phase='marked'), None]
    for i in range(2, len(states)):
        previous = engine.slot_bytes(i, diagnostics(states[i - 1]))
        # A durable invalidation is required before any byte of the new generation.
        inactive = bytes(engine.SLOT)
        next_ = engine.slot_bytes(i + 1, diagnostics(states[i]))
        old = engine.parse_slot(previous)
        for at in range(engine.SLOT + 1):
            torn = next_[:at] + inactive[at:]
            selected = max(filter(None, (old, engine.parse_slot(torn))), key=lambda slot: slot[0])
            assert selected == (engine.parse_slot(next_) if torn == next_ else old)


@pytest.mark.parametrize('role', ['I', 'C'])
def test_I62_all_partial_marker_lengths(tmp_path, role):
    name = '.owner.new-' + 'b' * 32
    full = engine.marker(role, 'b' * 32)
    for length in range(len(full) + 1):
        root = private(tmp_path / str(length))
        (root / name).write_bytes(full[:length])
        (root / name).chmod(0o600)
        fd = os.open(root, engine.DIR)
        try:
            engine._Ownership._commit_marker(fd, role, 'b' * 32, [name])
            assert (root / 'owner').read_bytes() == full and not (root / name).exists()
        finally:
            os.close(fd)


@pytest.mark.parametrize('role', ['I', 'C'])
@pytest.mark.parametrize('mutate', ['identity', 'nonce', 'mode', 'contents', 'parent', 'temp-link', 'wrong-role'])
def test_I65_intent_mismatch(host, request_release, role, mutate):
    _, _, digest = request_release
    crash(host, digest, role, 'marked' if mutate in ('nonce', 'wrong-role') else 'created')
    target = getattr(host, role)
    if mutate == 'identity':
        target.rename(target.with_name('unrelated'))
        private(target)
    elif mutate in ('nonce', 'wrong-role'):
        nonce = host.selected()[1]['intent']['nonce'] if mutate == 'wrong-role' else '0' * 32
        (target / 'owner').write_bytes(engine.marker(('C' if role == 'I' else 'I') if mutate == 'wrong-role' else role, nonce))
    elif mutate == 'mode':
        target.chmod(0o755)
    elif mutate == 'parent':
        target.parent.chmod(0o777)
    elif mutate == 'temp-link':
        nonce = host.selected()[1]['intent']['nonce']
        (target / f'.owner.new-{nonce}').symlink_to(host.xdg / 'sentinel')
    else:
        (target / 'not-ours').write_text('keep')
    before = host.Q.read_bytes(), sorted(target.iterdir()), target.stat().st_mode
    host.engine(digest, code=6)
    host.engine(digest, operation='uninstall', code=6)
    assert (host.Q.read_bytes(), sorted(target.iterdir()), target.stat().st_mode) == before


@pytest.mark.parametrize('role', ['I', 'C'])
@pytest.mark.parametrize('point', ['precreate', 'mkdir', 'created', 'partial-marker', 'marked'])
def test_I66_uninstall_recovers_live_intent(host, request_release, role, point):
    _, _, digest = request_release
    crash(host, digest, role, point)
    host.engine(digest, 'uninstall')
    assert all(not target.exists() for target in (host.I, host.C))
    assert host.selected()[1]['intent'] is None and host.selected()[1]['operation'] == 'uninstall'


@pytest.mark.parametrize('point', ['exclusive-open', 'generation0', 'home-synced', 'generation1'])
def test_I67_to_I70_bootstrap_crash_recovery(host, request_release, point):
    _, _, digest = request_release
    crash(host, digest, 'Q', point)
    assert set(host.home.iterdir()) == {host.Q}
    if point == 'exclusive-open':
        assert host.Q.read_bytes() == b''
    else:
        assert host.selected()[0] == (1 if point == 'generation1' else 0)
    inode = host.Q.stat().st_ino
    host.engine(digest)
    assert host.Q.stat().st_ino == inode and host.selected()[0] == 10


@pytest.mark.parametrize('role', ['I', 'C'])
def test_I73_both_initialized_slots_corrupt(host, request_release, role):
    _, _, digest = request_release
    crash(host, digest, role, 'clear')
    target = getattr(host, role)
    marker = (target / 'owner').read_bytes()
    host.Q.write_bytes(b'x' * 8192)
    host.engine(digest, code=6)
    assert host.Q.read_bytes() == b'x' * 8192 and (target / 'owner').read_bytes() == marker


def test_production_entrypoint_and_native_runtime(tmp_path):
    """Opt-in local qualification: exact production defaults, no publication."""
    interpreter = os.environ.get('INSTALLER_QUALIFY_PYTHON')
    if not interpreter:
        pytest.skip('set INSTALLER_QUALIFY_PYTHON to a builder Python with pip and packaging')
    host = Host(tmp_path)
    out = tmp_path / 'production'
    cli = ROOT / 'scripts/release/build_release.py'
    command = [interpreter, str(cli), '--out', str(out), '--publication-check']
    build = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=hang_guard(480))
    print(build.stdout, build.stderr, sep='\n')
    assert build.returncode == 1 and 'publication blocked by unresolved licenses:' in build.stderr
    raw = (out / 'release-index.json').read_bytes()
    index = json.loads(raw)
    assert raw == build_release._json(index) and len(index['tuples']) == 4
    assert index['public_base_url'].startswith('https://')
    row = next(row for row in index['tuples'] if row['tuple'] == engine.host_tuple())
    assert build_release._digest(out / row['archive_path']) == row['archive_sha256']
    # Only relocate the authenticated artifacts; retain every archive byte.
    # The normal local-config build seam is exercised by the synthetic tests.
    releases = private(tmp_path / 'www' / 'releases')
    name = index['release_id']
    out.rename(releases / name)
    HTTP = functools.partial(SimpleHTTPRequestHandler, directory=releases.parent)
    with LoopbackHTTPServer(('127.0.0.1', 0), HTTP) as server:
        index['public_base_url'] = f'http://127.0.0.1:{server.server_address[1]}'
        script = releases / name / 'install-local.sh'
        script.write_text(build_release._installer(TEMPLATE, index, build_release._json(index)))
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            host.shell(script)
            host.shell(script, 'repair')
            assert host.L.is_symlink()
            if sys.platform == 'darwin':
                qualify_tmux(host)
            host.shell(script, 'uninstall')
            assert not host.I.exists() and not host.C.exists()
        finally:
            server.shutdown()
            thread.join(timeout=hang_guard(10))
        assert not thread.is_alive()


def qualify_tmux(host):
    """I33: create only a private tmux server with an unauthenticated serve process."""
    tmux = shutil.which('tmux')
    assert tmux is not None
    with tempfile.TemporaryDirectory(dir='/private/tmp', prefix='zeta-tmux-') as temp:
        _qualify_tmux(host, tmux, Path(temp))


def _qualify_tmux(host, tmux, zeta_home):
    server = [tmux, '-L', f'zeta-installer-{os.getpid()}', '-f', '/dev/null']
    env = dict(host.env, PATH='/usr/bin:/bin', TMUX_TMPDIR=str(zeta_home), ZETA_HOME=str(zeta_home), TERM='xterm')
    # Long-running process so tmux can observe the kernel command name. No
    # session is created and no provider is invoked.
    log = zeta_home / 'serve.log'
    command = 'exec ' + shlex.join([str(host.L), 'serve', '--provider', 'ollama', '--model', 'installer-smoke',
                                    '--socket', str(zeta_home / 'listen.sock')])
    command += ' >' + shlex.quote(str(log)) + ' 2>&1'
    try:
        subprocess.run([*server, 'new-session', '-d', '-c', str(host.home), command], env=env, check=True, timeout=hang_guard(10))
        # Wait for the real server to bind, not for an arbitrary startup delay.
        import time

        deadline = time.monotonic() + hang_guard(10)
        while not (zeta_home / 'listen.sock').exists() and time.monotonic() < deadline:
            time.sleep(0.05)  # test-contract: latency the child owns the socket readiness event
        assert (zeta_home / 'listen.sock').exists(), log.read_text() if log.exists() else 'serve pane did not start'
        observed = subprocess.check_output([*server, 'display-message', '-p', '#{pane_current_command}'], env=env,
                                          text=True, timeout=hang_guard(10))
        assert observed.strip() == 'zeta'
    finally:
        subprocess.run([*server, 'kill-server'], env=env, check=False, timeout=hang_guard(10))


@pytest.mark.parametrize('sig', [signal.SIGTERM, signal.SIGKILL])
def test_I34_I35_bootstrap_interruption(host, loopback, sig):
    release, _ = loopback('first')
    script = release / 'install.sh'
    # Stop at a controlled pre-network bootstrap point with an already verified E.
    script.write_text(script.read_text().replace('archive=$E/archive.tar.gz', 'printf "%s\\n" "$E"\nkill -STOP $$'))
    bootstrap = None
    with subprocess.Popen(['/bin/sh', script], env=host.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as process:
        try:
            ready, _, _ = select.select([process.stdout], [], [], hang_guard(10))
            assert ready, 'bootstrap did not report E'
            bootstrap = Path(process.stdout.readline().strip())
            assert bootstrap.parent == Path('/private/tmp' if sys.platform == 'darwin' else '/tmp')
            assert bootstrap.name.startswith('zeta-install.') and bootstrap.is_dir()
            before = bootstrap.stat()
            os.kill(process.pid, sig)
            if sig == signal.SIGTERM:
                os.kill(process.pid, signal.SIGCONT)
                assert process.wait(timeout=hang_guard(10)) == 7
                assert not bootstrap.exists()
            else:
                assert process.wait(timeout=hang_guard(10)) == -signal.SIGKILL
                assert bootstrap.stat().st_ino == before.st_ino and bootstrap.stat().st_mode & 0o777 == 0o700
                assert (bootstrap / 'release-index.json').is_file()
            assert not host.Q.exists()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=hang_guard(10))
            if bootstrap is not None and bootstrap.name.startswith('zeta-install.') and bootstrap.is_dir():
                shutil.rmtree(bootstrap)


@pytest.mark.parametrize(('before', 'after'), [
    ('arch=$(/usr/bin/uname -m)', 'arch=riscv64'),
    ('case $(/usr/bin/uname -s) in', 'case FreeBSD in'),
    ('at_least "$(/usr/bin/sw_vers -productVersion)" 11 0', 'at_least 10.15.7 11 0'),
    ('at_least "${libc#glibc }" 2 28', 'at_least 2.27 2 28'),
    ('libc=$(/usr/bin/getconf GNU_LIBC_VERSION 2>/dev/null)', 'libc=musl'),
    ('/usr/bin/uname /usr/bin/curl', '/usr/bin/installer-test-missing /usr/bin/curl'),
])
def test_I5_unsupported_host(host, loopback, before, after):
    if sys.platform != 'darwin' and 'sw_vers' in before or sys.platform == 'darwin' and ('libc' in before):
        pytest.skip('requires the other host OS')
    release, _ = loopback('first')
    script = release / 'install.sh'
    script.write_text(script.read_text().replace(before, after, 1))
    host.shell(script, code=3)
    assert not host.Q.exists()


@pytest.mark.skipif(sys.platform != 'darwin', reason='Darwin extended ACL')
def test_I37_I38_I65_darwin_acl(host, request_release):
    _, _, digest = request_release
    init_q(host)
    private(host.B)
    subprocess.run(['/bin/chmod', '+a', 'everyone allow list,search', host.B], check=True)
    q = host.Q.read_bytes()
    host.engine(digest, code=6)
    assert not host.I.exists() and host.Q.read_bytes() == q
    subprocess.run(['/bin/chmod', '-N', host.B], check=True)
    crash(host, digest, 'I', 'created')
    subprocess.run(['/bin/chmod', '+a', 'everyone allow list,search', host.I], check=True)
    q = host.Q.read_bytes()
    host.engine(digest, code=6)
    assert sorted(host.I.iterdir()) == [] and host.Q.read_bytes() == q
