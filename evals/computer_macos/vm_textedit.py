"""Private transport for the one disposable VM TextEdit fixture."""
from __future__ import annotations

import asyncio
import base64
import binascii
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import socket
import stat
import sys
import time
from pathlib import Path

from zeta.core.abort import AbortSignal
from zeta.tools.computer.backend import (
    EDIT_OUTCOME_UNVERIFIED,
    ComputerError,
    edit_receipt,
)
from zeta.tools.computer.helper_client import (
    HelperClient,
    HelperError,
    HelperProtocolError,
)
from zeta.tools.computer.mac import MacBackend

from .fixture import TASKS, TEXTEDIT, Task, grade_files
from .reset import Desktop, UnsafeDesktop

NAME = re.compile(r"[a-z][a-z0-9_-]{0,47}")
TOKEN = re.compile(r"[0-9a-f]{64}")
MAC = re.compile(r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}")
FILE_CAP = 64 * 1024
HELPER_CAP = 16 * 1024 * 1024
OP_SECONDS = 12
REAP_SECONDS = 3
REQUEST_CAP = 1024 * 1024
RESULT_CAP = 1024 * 1024
RETAIN_EXIT = 74
teardown_unverified = False

PUBLIC_EDIT_TASK_ID = 'vm-public-edit-proof'
PUBLIC_EDIT_TASK = Task(TEXTEDIT, '', document='tide.txt',
                        initial={'tide.txt': 'The tide is low.'}, expected={'tide.txt': 'The tide is high.'})
_VM_FIXTURES = {'fill': TASKS['textedit-fill'], 'public-edit': PUBLIC_EDIT_TASK}


def _fixture_selector(task):
    for selector, fixture in _VM_FIXTURES.items():
        if task is fixture:
            return selector
    raise UnsafeDesktop('unsupported VM TextEdit fixture')


# macOS ships Perl without requiring guest developer tools. A directory handle plus
# fchdir keeps each fixed relative lookup anchored, without following directory links.
_GUEST = r'''
use strict;
use warnings;
use Fcntl qw(:DEFAULT :mode O_DIRECTORY O_NOFOLLOW);
use Digest::SHA qw(sha256_hex);
use JSON::PP qw(encode_json decode_json);
use MIME::Base64 qw(encode_base64 decode_base64);
use IO::Handle;
use IPC::Open2;
my ($op, $gen, $mac, $sha, @args) = @ARGV;
die "identity: invalid operation metadata\n" unless $gen =~ /\A[0-9a-f]{64}\z/
    && $mac =~ /\A(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\z/ && $sha =~ /\A[0-9a-f]{64}\z/;
my $home = "/Users/admin";
my $helper = "$home/zeta-computer-helper";
my $record = "$gen\n$mac\n$sha\n";
umask 0077;
$SIG{ALRM} = sub { die "guest operation deadline\n" };
alarm($op eq "bootstrap" ? 18 : 8);

sub enter {
    sysopen(my $fd, $_[0], O_RDONLY | O_DIRECTORY | O_NOFOLLOW) or die "directory refused\n";
    chdir($fd) or die "directory anchor failed\n";
    return $fd;
}
sub regular {
    my @seen = lstat($_[0]);
    die "file type/size refused\n" unless @seen && S_ISREG($seen[2]) && $seen[3] == 1 && $seen[7] <= $_[1];
    sysopen(my $fd, $_[0], O_RDONLY | O_NOFOLLOW | O_NONBLOCK) or die "file refused\n";
    my @st = stat($fd);
    die "file type/size refused\n" unless @st && $st[0] == $seen[0] && $st[1] == $seen[1]
        && S_ISREG($st[2]) && $st[3] == 1 && $st[7] <= $_[1];
    return $fd;
}
sub bounded {
    my ($fd, $cap) = @_;
    my $data = "";
    while (1) {
        my $n = sysread($fd, my $block, 8192);
        die "read failed\n" unless defined($n);
        last unless $n;
        $data .= $block;
        die "input too large\n" if length($data) > $cap;
    }
    return $data;
}
sub create {
    my ($name, $data, $mode) = @_;
    sysopen(my $fd, $name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600) or die "create refused\n";
    print {$fd} $data or die "write failed\n";
    $fd->flush && chmod($mode, $fd) && $fd->sync && close($fd) or die "file sync failed\n";
}
sub nic {
    open(my $nic, '-|', '/sbin/ifconfig', 'en0') or die "identity: cannot read en0\n";
    my $out = do { local $/; <$nic> };
    close($nic) or die "identity: cannot read en0\n";
    return lc($1) if $out =~ /^\s*ether\s+([[:xdigit:]:]+)\s*$/m;
    die "identity: missing en0 MAC\n";
}
sub installed {
    return sha256_hex(bounded(regular($helper, 16777216), 16777216));
}
my $live = nic();
die "identity: guest NIC MAC mismatch\n" unless $live eq $mac;
enter($home);
if ($op eq "bootstrap") {
    die "identity: existing guest owner or fixture root\n" if lstat(".zeta-cu-owner") || lstat(".zeta-cu-runs");
    my $binary = bounded(\*STDIN, 16777216);
    die "identity: incoming helper digest mismatch\n" unless sha256_hex($binary) eq $sha;
    mkdir(".zeta-cu-owner", 0700) or die "owner directory create failed\n";
    enter(".zeta-cu-owner");
    create("owner.tmp", $record, 0600);
    rename("owner.tmp", "owner") or die "owner publish failed\n";
    create("helper.tmp", $binary, 0700);
    rename("helper.tmp", $helper) or die "helper install failed\n";
    die "identity: installed helper digest mismatch\n" unless installed() eq $sha;
    my $pid = open2(my $reply, my $request, $helper);
    $request->autoflush(1);
    my ($hello, $state, $capture);
    eval {
        print {$request} qq({"id":1,"op":"hello"}\n) or die "hello write failed\n";
        $hello = decode_json(scalar <$reply>);
        die "helper hello failed\n" unless $hello->{id} == 1 && $hello->{ok};
        if ($hello->{accessibility} && $hello->{screen_recording} && $hello->{kill_switch}) {
            print {$request} qq({"id":2,"op":"state"}\n) or die "state write failed\n";
            $state = decode_json(scalar <$reply>);
            die "helper state failed\n" unless $state->{id} == 2 && $state->{ok};
            if (!$state->{locked} && !$state->{secure_input}) {
                print {$request} qq({"id":3,"op":"screenshot"}\n) or die "capture write failed\n";
                my $shot = decode_json(scalar <$reply>);
                my $png = decode_base64($shot->{png_b64} // "");
                $capture = $shot->{id} == 3 && $shot->{ok} && $shot->{width} > 0 && $shot->{height} > 0
                    && $png =~ /\A\x89PNG\r\n\x1a\n.*\x00\x00\x00\x00IEND\xaeB\x60\x82\z/s;
            }
        }
    };
    my $error = $@;
    kill('KILL', $pid) if $error;
    close($request);
    close($reply);
    waitpid($pid, 0);
    die $error if $error;
    die "helper proof process failed\n" if $?;
    print encode_json({generation=>$gen, mac=>$live, sha=>installed(), hello=>$hello,
                       state=>$state, capture=>$capture ? JSON::PP::true : JSON::PP::false});
    exit;
}
my $home_fd = enter($home);
sub acting_identity {
    die "identity: guest NIC MAC mismatch\n" unless nic() eq $mac;
    eval {
        chdir($home_fd) or die "home anchor failed\n";
        enter(".zeta-cu-owner");
        my $marker = regular("owner", 256);
        my @st = stat($marker);
        die "marker mismatch\n" unless ($st[2] & 0777) == 0600 && bounded($marker, 256) eq $record;
        chdir($home_fd) or die "home anchor failed\n";
        die "helper digest mismatch\n" unless installed() eq $sha;
    };
    die "identity: $@" if $@;
}
acting_identity();
if ($op eq "exec") {
    die "refusing helper flags\n" unless @args == 1 && $args[0] eq "--confine-to-window";
    my $pid = open2(my $reply, my $request, $helper, "--confine-to-window");
    $request->autoflush(1);
    STDOUT->autoflush(1);
    alarm(0);
    my $id = 0;
    my $buffer = '';
    my $frame = sub {
        my ($cap) = @_;
        while (index($buffer, "\n") < 0) {
            die "frame cap exceeded\n" if length($buffer) >= $cap;
            my $n = sysread(STDIN, my $block, 8192);
            die "frame read failed\n" unless defined $n;
            return undef if !$n && !length($buffer);
            die "truncated frame\n" unless $n;
            $buffer .= $block;
        }
        my $len = index($buffer, "\n") + 1;
        die "frame cap exceeded\n" if $len > $cap;
        return substr($buffer, 0, $len, '');
    };
    my $ok = eval {
        while (defined(my $line = $frame->(1048576))) {
            alarm(8);
            ++$id;
            die "unexpected prepare ID\n" unless $id <= 999999999 && $line =~ /\APREPARE $id (\{[^\r\n]*\})\n\z/;
            my $req = decode_json($1);
            die "invalid helper request\n" unless ref($req) eq 'HASH' && !exists($req->{id})
                && defined($req->{op}) && !ref($req->{op}) && $req->{op} =~ /\A[a-z][a-z_]{0,31}\z/;
            $req->{id} = $id;
            acting_identity();
            open(my $random, '<:raw', '/dev/urandom') or die "token source failed\n";
            read($random, my $bytes, 32) == 32 or die "token source failed\n";
            close($random);
            my $token = unpack('H*', $bytes);
            print "READY $id $token\n" or die "ready write failed\n";
            my $commit = $frame->(96);
            last unless defined $commit;
            die "unexpected commit\n" unless $commit eq "COMMIT $id $token\n";
            print {$request} encode_json($req), "\n" or die "helper write failed\n";
            my $response = <$reply>;
            die "helper closed\n" unless defined($response) && $response =~ /\n\z/;
            print $response or die "helper reply failed\n";
            alarm(0);
        }
        1;
    };
    my $error = $@;
    alarm(0);
    kill('KILL', $pid) unless $ok;
    close($request);
    close($reply);
    waitpid($pid, 0);
    die $error unless $ok;
    exit($? ? 1 : 0);
}
if ($op eq "stage") {
    my $data = bounded(\*STDIN, 65536);
    mkdir(".zeta-cu-runs", 0700) or die "run directory create failed\n";
    enter(".zeta-cu-runs");
    mkdir($gen, 0700) or die "generation create failed\n";
    enter($gen);
    mkdir("fixture", 0700) or die "fixture directory create failed\n";
    enter("fixture");
    create("tide.txt", $data, 0600);
    exit;
}
if ($op eq "cleanup" && !lstat(".zeta-cu-runs")) { exit; }
my $runs = enter(".zeta-cu-runs");
my $generation = enter($gen);
if ($op eq "cleanup") {
    # rm does not traverse symlinks; only the fixed generation under the anchored runs directory is removed.
    chdir($runs) or die "runs anchor failed\n";
    system('/bin/rm', '-rf', '--', "./$gen") == 0 or die "fixture cleanup failed\n";
    die "generation still exists\n" if lstat($gen);
    chdir($home_fd) or die "home anchor failed\n";
    rmdir(".zeta-cu-runs") or die "run root cleanup failed\n";
    exit;
}
die "unknown guest operation\n" unless $op eq "pull";
enter("fixture");
opendir(my $dir, '.') or die "inventory open failed\n";
my @inventory;
while (defined(my $entry = readdir($dir))) {
    next if $entry eq '.' || $entry eq '..';
    die "unexpected fixture inventory\n" unless $entry eq 'tide.txt' || $entry eq '.DS_Store';
    push @inventory, $entry;
    regular($entry, 65536);
}
closedir($dir) or die "inventory close failed\n";
die "missing tide.txt\n" unless grep { $_ eq 'tide.txt' } @inventory;
my $bytes = bounded(regular('tide.txt', 65536), 65536);
print encode_json({inventory=>[sort @inventory], size=>length($bytes), data=>encode_base64($bytes, '')});
'''


async def _joined(coro, *, deliver=False):
    """Join owned work; a committed request must deliver its terminal result."""
    task = asyncio.ensure_future(coro)
    interrupted = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            interrupted = True
    result = task.result()
    if interrupted and not deliver:
        raise asyncio.CancelledError
    return result


def _kill_transport(proc):
    try:
        proc.kill()
    except ProcessLookupError:
        pass


def unverified_teardown():
    global teardown_unverified
    teardown_unverified = True
    return UnsafeDesktop('VM transport teardown deadline expired; retain ownership evidence')


async def _reap(spawn, *, graceful=False):
    deadline = asyncio.get_running_loop().time() + REAP_SECONDS
    proc = None
    try:
        async with asyncio.timeout_at(deadline):
            proc = await asyncio.shield(spawn)
            if graceful:
                try:
                    async with asyncio.timeout_at(min(deadline, asyncio.get_running_loop().time() + 1)):
                        if await proc.stdout.read(1) == b'' and await proc.wait() == 0:
                            return True
                except (TimeoutError, OSError):
                    pass
            _kill_transport(proc)
            await proc.communicate()
            return False
    except TimeoutError:
        if proc is None:
            spawn.cancel()
        else:
            _kill_transport(proc)
            # asyncio's public wait/communicate can wait on descendants' pipe FDs.
            for fd in (0, 1, 2):
                if pipe := proc._transport.get_pipe_transport(fd):
                    pipe.close()
        raise unverified_teardown() from None


async def _output(argv, payload, limit):
    """One deadline is set by the caller; no subprocess escapes on cancellation."""
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    ))
    proc = None
    try:
        proc = await asyncio.shield(spawn)

        async def read(stream, cap):
            data = bytearray()
            while block := await stream.read(8192):
                data.extend(block)
                if len(data) > cap:
                    raise UnsafeDesktop('VM subprocess output exceeded cap')
            return bytes(data)

        async def write():
            try:
                proc.stdin.write(payload)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                proc.stdin.close()

        tasks = [asyncio.create_task(coro) for coro in (
            read(proc.stdout, limit), read(proc.stderr, 4096), write(),
        )]
        try:
            stdout, stderr, _ = await asyncio.gather(*tasks)
            rc = await proc.wait()
            if rc:
                # Only report known fixed errors, not external stderr or a command containing metadata.
                detail = 'identity check refused' if b'identity:' in stderr else 'fixed command failed'
                raise UnsafeDesktop(f'VM {detail} (exit {rc})')
            return stdout
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if proc is None or proc.returncode is None or not proc.stdout.at_eof() or not proc.stderr.at_eof():
            await _joined(_reap(spawn))


def _file(path, limit):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise UnsafeDesktop('VM file type or size refused')
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise UnsafeDesktop('VM file size refused')
        return data, info


def _marker_pairs(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('duplicate owner marker field')
    return fields


def _host_marker(root, name, generation, mac, owner_pid):
    state = Path(root) / 'tart-home/cu-v2-managed'
    raw, st = _file(state / f'{name}.owned', 4096)
    row = json.loads(raw, object_pairs_hook=_marker_pairs)
    if (st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o600 or not isinstance(row, dict)
            or row.keys() != {'schema', 'name', 'generation', 'mac', 'owner_pid', 'created_at'}
            or type(row['schema']) is not int or row['schema'] != 1
            or (row['name'], row['generation'], row['mac']) != (name, generation, mac)
            or type(row['owner_pid']) is not int or row['owner_pid'] != int(owner_pid) or row['owner_pid'] <= 1
            or type(row['created_at']) not in (int, float) or not 0 < row['created_at'] < math.inf):
        raise ValueError('owner marker mismatch')
    with os.fdopen(os.open(state / f'{name}.lock', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)) as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError('invalid owner lock')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise ValueError('owner lock not held')


def _storage_work(op, *args):
    if op == 'owner':
        _host_marker(*args)
        return
    path = Path(args[0])
    if op == 'unlink':
        path.unlink(missing_ok=True)
        return
    if op == 'publish':
        if time.monotonic() >= float(args[2]):
            raise TimeoutError('publication deadline expired')
        path.replace(args[1])
        return
    if op == 'grade':
        if len(args) != 2 or args[1] not in _VM_FIXTURES:
            raise ValueError('unsupported VM TextEdit fixture selector')
        print(json.dumps(grade_files(path, _VM_FIXTURES[args[1]])))
        return
    if op == 'seed':
        sys.stdout.buffer.write(_file(path, FILE_CAP)[0])
        return
    if op == 'reserve':
        if path.suffix != '.json':
            raise ValueError('result path must end in .json')
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600))
        return
    if shutil.disk_usage(path.parent).free < 20 * (1 << 30):
        raise ValueError('VM copy refused: less than 20 GiB free')
    if op == 'artifact':
        sys.stdout.buffer.write(_file(path, HELPER_CAP)[0])
    elif op in {'candidate', 'result'}:
        cap = FILE_CAP if op == 'candidate' else RESULT_CAP
        data = sys.stdin.buffer.read(cap + 1)
        if len(data) > cap:
            raise ValueError('candidate too large')
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), 'wb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
    else:
        raise ValueError('unknown VM storage operation')


def _storage_argv(op, *args):
    return [sys.executable, '-c',
            'import sys; from evals.computer_macos.vm_textedit import _storage_work; _storage_work(*sys.argv[1:])',
            op, *map(str, args)]


async def _storage(op, *args, payload=b'', limit=0):
    try:
        async with asyncio.timeout(OP_SECONDS):
            return await _output(_storage_argv(op, *args), payload, limit)
    except UnsafeDesktop as exc:
        detail = 'output reservation refused (requires a new .json path)' if op == 'reserve' else f'{op} storage refused'
        raise UnsafeDesktop(f'VM {detail}') from exc


async def reserve_vm_output(path):
    await _storage('reserve', path)


async def check_live(deadline):
    await asyncio.sleep(0)
    if asyncio.get_running_loop().time() >= deadline:
        raise TimeoutError('VM fixture or result deadline expired')
    if asyncio.current_task().cancelling():
        raise asyncio.CancelledError


async def _publish(path, data, deadline, *, kind):
    pending = path.parent / f'.zeta-cu-{secrets.token_hex(16)}'
    try:
        async with asyncio.timeout_at(deadline):
            await _storage(kind, pending, payload=data)
            await check_live(deadline)
            # Translate the loop deadline into the host worker's monotonic domain.
            worker_deadline = time.monotonic() + max(0, deadline - asyncio.get_running_loop().time())
            await _storage('publish', pending, path, worker_deadline)
            await check_live(deadline)
    except BaseException:
        await _joined(_storage('unlink', pending))
        raise


async def write_vm_result(path, payload, trial_deadline):
    deadline = min(trial_deadline, asyncio.get_running_loop().time() + OP_SECONDS)
    await _publish(path, (json.dumps(payload, indent=2, allow_nan=False) + '\n').encode(), deadline, kind='result')


async def grade_vm_files(folder, task, deadline):
    selector = _fixture_selector(task)
    async with asyncio.timeout_at(deadline):
        await check_live(deadline)
        raw = await _storage('grade', folder, selector, limit=4096)
        await check_live(deadline)
        return json.loads(raw)


class VmTextEdit:
    def __init__(self, name, lane):
        self.root = Path.home() / '.zeta/scratch/cu-improve/vm'
        self.name = name
        self.generation = os.environ.get('ZETA_EVAL_VM_GENERATION', '')
        self.mac = os.environ.get('ZETA_EVAL_VM_MAC', '')
        if (not NAME.fullmatch(name) or name in {'cu-golden', 'cu-golden-v2'}
                or os.environ.get('ZETA_EVAL_VM_NAME') != name
                or os.environ.get('ZETA_EVAL_VM_ROOT') != str(self.root)
                or not TOKEN.fullmatch(self.generation) or not MAC.fullmatch(self.mac)
                or self.mac == '00:00:00:00:00:00'):
            raise UnsafeDesktop('VM mode requires a matching foreground owner allocation')
        try:
            self.control_fd = int(os.environ.pop('ZETA_EVAL_VM_CONTROL'))
            self.reader_fd = int(os.environ.pop('ZETA_EVAL_VM_READER'))
            for fd in (self.control_fd, self.reader_fd):
                if fd < 3:
                    raise ValueError('invalid owner FD')
                os.set_inheritable(fd, False)
        except (KeyError, OSError, ValueError) as exc:
            raise UnsafeDesktop('VM mode requires foreground dispatch capabilities') from exc
        self.fixture = Path('/Users/admin/.zeta-cu-runs') / self.generation / 'fixture'
        self.artifact = lane / 'vm/helper/zeta-computer-helper'
        self.retirement_required = False
        self.staged = False
        self.trial_deadline = math.inf

    async def check_owner(self):
        pid = os.getppid()
        async with asyncio.timeout(OP_SECONDS):
            raw = await _output([str(self.root / 'tart-local'), 'get', self.name, '--format', 'json'], b'', 8192)
            try:
                info = json.loads(raw)
                if info['Running'] is not True or info['MACAddress'].lower() != self.mac:
                    raise ValueError('Tart mismatch')
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                raise UnsafeDesktop('VM Tart identity mismatch') from exc
            await _storage('owner', self.root, self.name, self.generation, self.mac, pid)
            if os.getppid() != pid:
                raise UnsafeDesktop('VM foreground owner exited')

    def _ssh_argv(self, op):
        return [str(self.root / 'v2-ssh'), self.name,
                shlex.join(['/usr/bin/perl', '-e', _GUEST, '--', op, self.generation, self.mac, self.sha])]

    @property
    def helper_argv(self):
        # Desktop appends the sole confinement flag to this fixed program.
        return self._ssh_argv('exec')

    async def _ssh(self, op, payload=b''):
        async with asyncio.timeout(25 if op == 'bootstrap' else OP_SECONDS):
            await self.check_owner()
            return await _output(self._ssh_argv(op), payload, 2 * FILE_CAP if op == 'pull' else 4096)

    async def bootstrap(self):
        await self.check_owner()
        data = await _storage('artifact', self.artifact, limit=HELPER_CAP)
        self.sha = hashlib.sha256(data).hexdigest()
        proof = json.loads(await self._ssh('bootstrap', data))
        if (proof.get('generation'), proof.get('mac'), proof.get('sha')) != (self.generation, self.mac, self.sha):
            raise UnsafeDesktop('VM installed helper identity mismatch')
        hello = proof['hello']
        missing = [key for key in ('screen_recording', 'accessibility') if hello.get(key) is not True]
        if missing:
            raise UnsafeDesktop(f'VM guest-only TCC required for /Users/admin/zeta-computer-helper: {", ".join(missing)}')
        if (hello.get('version') != '0.1.0' or hello.get('kill_switch') is not True
                or proof['state'].get('locked') is not False or proof['state'].get('secure_input') is not False
                or proof.get('capture') is not True):
            raise UnsafeDesktop('VM exact helper state, kill switch or capture proof failed')
        print(json.dumps({'event': 'vm_helper_proof', **proof}), flush=True)

    async def stage(self, folder, task):
        _fixture_selector(task)
        initial = await _storage('seed', folder / 'tide.txt', limit=FILE_CAP)
        if initial != task.initial['tide.txt'].encode('utf-8'):
            raise UnsafeDesktop('unexpected VM TextEdit seed bytes')
        self.staged = True
        await self._ssh('stage', initial)
        return self.fixture

    async def pull(self, folder, task):
        _fixture_selector(task)
        if not self.staged:
            raise UnsafeDesktop('VM pull requires a staged TextEdit fixture')
        raw = await self._ssh('pull')
        try:
            frame = json.loads(raw)
            data = base64.b64decode(frame['data'], validate=True)
            if (frame['inventory'] not in [['tide.txt'], ['.DS_Store', 'tide.txt']]
                    or type(frame['size']) is not int or not frame['size'] == len(data) <= FILE_CAP):
                raise ValueError('unexpected inventory or length')
        except (KeyError, ValueError, TypeError, binascii.Error) as exc:
            raise UnsafeDesktop('VM saved fixture frame refused') from exc
        await _publish(folder / 'tide.txt', data, self.trial_deadline, kind='candidate')

    async def cleanup_fixture(self):
        if self.staged:
            await self._ssh('cleanup')
            self.staged = False


class _VmWire(MacBackend):
    """Use the same JSONL framing below Desktop's unchanged confinement methods."""

    async def _open_transport(self):
        self._control = socket.socket(fileno=self.vm.control_fd)
        self._control.setblocking(False)
        with os.fdopen(self.vm.reader_fd, 'rb', buffering=0) as reader:
            return await asyncio.create_subprocess_exec(
                *self._client._argv, stdin=reader, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, limit=24 * 1024 * 1024,
            )

    async def _call(self, op, *, timeout=OP_SECONDS, abort_signal: AbortSignal | None = None, **args):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        committed = False

        def check_abort():
            if abort_signal is not None and abort_signal.is_set():
                raise asyncio.CancelledError

        check_abort()
        async with asyncio.timeout_at(deadline), self._wire_lock:
            if not self.responsive:
                raise UnsafeDesktop('VM helper session unavailable; clone retirement required')
            check_abort()
            try:
                if self._spawn is None:
                    await self.vm.check_owner()
                    check_abort()
                    self._spawn = asyncio.create_task(self._open_transport())
                proc = await asyncio.shield(self._spawn)
                check_abort()
                self._request_id += 1
                number = self._request_id
                frame = f'PREPARE {number} '.encode() + json.dumps({**args, 'op': op}).encode() + b'\n'
                if number > 999_999_999 or len(frame) > REQUEST_CAP:
                    raise HelperProtocolError('VM helper request exceeded cap')
                await loop.sock_sendall(self._control, frame)
                ready = await proc.stdout.readuntil(b'\n')
                match = re.fullmatch(rb'READY ' + str(number).encode() + rb' ([0-9a-f]{64})\n', ready)
                if match is None:
                    raise HelperProtocolError('invalid VM dispatch readiness frame')
                await self.vm.check_owner()
                check_abort()
                if loop.time() >= deadline:
                    raise TimeoutError('VM helper request deadline expired before COMMIT')
                commit = f'COMMIT {number} '.encode() + match[1] + b'\n'
                # From submission onward a write may reach the owner; it cannot be withdrawn or replayed.
                committed = True
                if abort_signal is not None:
                    abort_signal.require_terminal_delivery()
                reply = await _joined(self._terminal_reply(proc, number, commit, deadline), deliver=True)
                if op == 'hello':
                    self._kill_switch_available = reply.get('kill_switch') is True
                    if reply.get('version') != '0.1.0':
                        raise HelperProtocolError('VM helper version mismatch')
                if op == 'ax_action' and args.get('action') == 'edit_text':
                    receipt = edit_receipt(reply, len(args['edits']))
                    if receipt is None:
                        raise HelperProtocolError('invalid VM edit receipt')
                    return receipt
                return reply
            except HelperError as exc:
                raise ComputerError(exc.code, exc.message, completed=op == 'ax_action' and exc.completed) from exc
            except (asyncio.CancelledError, OSError, RuntimeError, ValueError, asyncio.IncompleteReadError,
                    asyncio.LimitOverrunError, HelperProtocolError) as exc:
                self.force_stop()
                try:
                    await _joined(self._close_transport(), deliver=committed)
                except UnsafeDesktop:
                    if not committed:
                        raise
                if committed:
                    raise ComputerError('outcome_unverified', EDIT_OUTCOME_UNVERIFIED if abort_signal is not None else
                                        'VM helper outcome unverified; clone retirement required') from exc
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise ComputerError('internal', 'VM helper operation failed; clone retirement required') from exc

    async def _terminal_reply(self, proc, number, commit, deadline):
        loop = asyncio.get_running_loop()
        async with asyncio.timeout_at(deadline):
            if loop.time() >= deadline:
                raise TimeoutError('VM helper request deadline expired at COMMIT')
            await loop.sock_sendall(self._control, commit)
            line = await proc.stdout.readline()
            if not line.endswith(b'\n'):
                raise HelperProtocolError('incomplete VM helper frame')
            return HelperClient._parse_response(line, number)


class VmDesktop(Desktop, _VmWire):
    def __init__(self, vm, argv=None):
        self.vm = vm
        self.responsive = True
        self._wire_lock = asyncio.Lock()
        self._control = None
        self._request_id = 0
        super().__init__(argv if argv is not None else vm.helper_argv, require_no_windows=True)

    def stop_input(self):
        self.vm.retirement_required = True

    def force_stop(self):
        self.stop_input()
        self.responsive = False

    async def shutdown(self):
        async with self._wire_lock:
            await _joined(self._close_transport())

    async def _close_transport(self):
        spawn, self._spawn = self._spawn, None
        responsive, self.responsive = self.responsive, False
        try:
            if spawn is None or (spawn.done() and (spawn.cancelled() or spawn.exception() is not None)):
                return
            if self._control is not None:
                self._control.close()
            if responsive and spawn.done():
                if await _reap(spawn, graceful=True):
                    return
                self.force_stop()
                raise UnsafeDesktop('VM helper shutdown required local SSH kill; clone retirement required')
            await _reap(spawn)
        finally:
            if self._control is not None:
                self._control.close()
