"""Single owner for test-pr subprocesses. Never signal a process group."""

import ctypes
import errno
import fcntl
import os
import pwd
import selectors
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

CATCHABLE = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGQUIT)
DEFAULT_TEST_SLOTS = 3
MAX_XDIST_WORKERS = 4
STALE_EMPTY_SLOT_SECONDS = 5.0
SLOT_RELPATH = Path(".zeta/scratch/neenmachine/local-ci/test-slots")


class Interrupted(Exception):
    pass


class LinuxTree:
    def __init__(self):
        # PR_SET_CHILD_SUBREAPER: even a double-forked or setsid() descendant
        # eventually becomes our child, not init's. This includes forks racing
        # with the kill below, so a snapshot of the original tree isn't needed.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        pid = os.getpid()
        self.children = Path(f"/proc/{pid}/task/{pid}/children")

    def clean(self):
        while True:
            for pid in map(int, self.children.read_text().split()):
                # We alone reap, below: a listed child's PID cannot be recycled
                # between reading it and sending the signal, even if it exits.
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                waited, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if not waited:
                # A /proc scan can omit live children when another exits; waiting
                # for a child exit could hang before we kill an omitted child.
                # test-contract: latency back off 5 ms before rescanning for omitted or newly adopted children.
                time.sleep(0.005)


class DarwinTree:
    # XNU proc_pidinfo(PROC_PIDUNIQIDENTIFIERINFO). PID versions are used by
    # libproc's audit-token signaling so we cannot hit a recycled PID.
    identity_layout = struct.Struct("=16xQQI20x")
    PROC_PIDUNIQIDENTIFIERINFO = 17
    PROC_PIDT_SHORTBSDINFO = 13
    PROC_UID_ONLY = 4

    def __init__(self):
        self.lib = ctypes.CDLL(None, use_errno=True)
        self.lib.responsibility_get_uniqueid_responsible_for_pid.restype = ctypes.c_uint64
        self.pid = os.getpid()
        self.uid = os.getuid()
        identity = self.identity(self.pid)
        if identity is None or self.responsible(self.pid) != identity[0]:
            raise OSError("could not establish macOS process ownership")
        self.root = identity[0]

    @classmethod
    def establish(cls):
        # Start a fresh responsibility scope, independent of the invoking
        # terminal/app. SETEXEC retains the public runner PID and its stdio.
        # An explicit scope (unlike implicit responsibility) is inherited across
        # fork, exec, setsid and reparenting while the scope owner is still alive.
        lib = ctypes.CDLL(None)
        attrs = ctypes.c_void_p()
        argv = list(map(os.fsencode, [sys.executable, *sys.orig_argv[1:]]))
        argv = (ctypes.c_char_p * (len(argv) + 1))(*argv)
        env = [b"_ZETA_TEST_PR_DARWIN_PID=" + str(os.getpid()).encode()]
        env += [k + b"=" + v for k, v in os.environb.items() if k != b"_ZETA_TEST_PR_DARWIN_PID"]
        envp = (ctypes.c_char_p * (len(env) + 1))(*env)
        for fn, args in (
            (lib.posix_spawnattr_init, (ctypes.byref(attrs),)),
            (lib.posix_spawnattr_setflags, (ctypes.byref(attrs), 0x40)),  # POSIX_SPAWN_SETEXEC
            (lib.responsibility_spawnattrs_setdisclaim, (ctypes.byref(attrs), 1)),
            (lib.posix_spawn, (None, argv[0], None, ctypes.byref(attrs), argv, envp)),
        ):
            if error := fn(*args):
                raise OSError(error, os.strerror(error))

    def identity(self, pid):
        buf = ctypes.create_string_buffer(self.identity_layout.size)
        size = self.lib.proc_pidinfo(pid, self.PROC_PIDUNIQIDENTIFIERINFO, ctypes.c_uint64(0), buf, len(buf))
        return self.identity_layout.unpack(buf) if size == len(buf) else None

    def responsible(self, pid):
        return self.lib.responsibility_get_uniqueid_responsible_for_pid(pid)

    def pids(self):
        # PROC_UID_ONLY: only PIDs, never paths or process environments.
        n = self.lib.proc_listpids(self.PROC_UID_ONLY, self.uid, None, 0)
        while n >= 0:
            buf = (ctypes.c_int * (n // 4 + 64))()
            n = self.lib.proc_listpids(self.PROC_UID_ONLY, self.uid, buf, ctypes.sizeof(buf))
            if 0 < n < ctypes.sizeof(buf):
                return set(buf[: n // 4]) - {0, self.pid}
            if n <= 0:
                break
        raise OSError("could not list macOS processes")

    def send(self, pid, version, sig):
        # audit_token_t: PID at index 5, PID version at index 7. The kernel
        # atomically checks these against a live process before signaling it.
        token = (ctypes.c_uint32 * 8)(0, 0, 0, 0, 0, pid, 0, version)
        if self.lib.proc_signal_with_audittoken(ctypes.byref(token), sig) < 0:
            error = ctypes.get_errno()
            if error != errno.ESRCH:
                raise OSError(error, os.strerror(error))

    def stopped(self, pid):
        # PROC_PIDT_SHORTBSDINFO: the fourth uint32 is p_stat.
        status = (ctypes.c_uint32 * 16)()
        size = self.lib.proc_pidinfo(pid, self.PROC_PIDT_SHORTBSDINFO, ctypes.c_uint64(0), status, ctypes.sizeof(status))
        return size == ctypes.sizeof(status) and status[3] in (4, 5)  # SSTOP, SZOMB

    def clean(self):
        # The live responsibility anchor keeps ownership of naturally orphaned
        # children. Follow original parent identities too, including a nested
        # runner that started a new scope. Freeze the full tree before killing
        # any parent: an inner scope's tag can disappear with its owner, so keep
        # the discovered identities and ensure nothing can fork in that scope.
        owned = {self.root}
        previous = None
        while True:
            found = {}
            for pid in self.pids():
                if (ident := self.identity(pid)) is None:
                    continue
                responsible = self.responsible(pid)
                if ident == self.identity(pid):
                    found[pid] = (*ident, responsible)
            batch = {}
            while True:
                new = {
                    pid: (ident, version)
                    for pid, (ident, parent, version, responsible) in found.items()
                    if ident in owned or parent in owned or responsible in owned
                }
                if not new:
                    break
                batch.update(new)
                for pid, (ident, _) in new.items():
                    del found[pid]
                    owned.add(ident)

            running = [(pid, version) for pid, (_, version) in batch.items() if not self.stopped(pid)]
            for pid, version in running:
                self.send(pid, version, signal.SIGSTOP)
            # Rescan after all discovered owners are stopped to catch forks
            # that raced discovery. Unrelated PIDs do not affect convergence.
            if not running and previous == batch:
                if not batch:
                    return
                for pid, (_, version) in batch.items():
                    self.send(pid, version, signal.SIGKILL)
                previous = None
            else:
                previous = None if running else batch
            try:
                while os.waitpid(-1, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                pass
            if batch:
                # waitpid cannot report state changes for nonchild descendants.
                # test-contract: latency back off 5 ms before resampling stop, exit, and ownership state.
                time.sleep(0.005)


@contextmanager
def _child_wakeup():
    """Wake on child status changes or a signal recorded by the caller."""
    with ExitStack() as cleanup:
        read_fd, write_fd = os.pipe()
        cleanup.callback(os.close, read_fd)
        cleanup.callback(os.close, write_fd)
        os.set_blocking(write_fd, False)
        os.set_blocking(read_fd, False)
        selector = cleanup.enter_context(selectors.DefaultSelector())
        selector.register(read_fd, selectors.EVENT_READ)
        previous_handler = signal.signal(signal.SIGCHLD, lambda *_: None)
        cleanup.callback(signal.signal, signal.SIGCHLD, previous_handler)
        # A full pipe is already readable. The bytes are only wakeups;
        # callers recheck their own signal and child state after each wake.
        previous_fd = signal.set_wakeup_fd(write_fd, warn_on_full_buffer=False)
        cleanup.callback(signal.set_wakeup_fd, previous_fd)
        # The invoking process may have blocked SIGCHLD before exec.
        previous_mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
        cleanup.callback(signal.pthread_sigmask, signal.SIG_SETMASK, previous_mask)

        def wait(timeout=None):
            if selector.select(timeout):
                try:
                    os.read(read_fd, 4096)
                except BlockingIOError:
                    pass

        yield wait


class Owner:
    def __init__(self):
        self.interrupted = None
        self.forwarding = False
        for sig in CATCHABLE:
            signal.signal(sig, self.on_signal)
        if sys.platform == "darwin":
            if os.environ.pop("_ZETA_TEST_PR_DARWIN_PID", None) != str(os.getpid()):
                # A pending signal must survive SETEXEC, not be caught and
                # forgotten in the old interpreter.
                signal.pthread_sigmask(signal.SIG_BLOCK, CATCHABLE)
                if self.interrupted is not None:
                    signal.pthread_sigmask(signal.SIG_UNBLOCK, CATCHABLE)
                    self.finish_signal()
                DarwinTree.establish()
            self.tree = DarwinTree()
            signal.pthread_sigmask(signal.SIG_UNBLOCK, CATCHABLE)
        elif sys.platform == "linux":
            self.tree = LinuxTree()
        else:
            raise OSError(f"no safe test subprocess ownership on {sys.platform}")
        self.active = False

    def on_signal(self, signum, _frame):
        if self.interrupted is None:
            self.interrupted = signum
            # Only unwind a blocking output write; launch and publication
            # defer interruption until their state is safely owned.
            if self.forwarding:
                raise Interrupted

    def check(self):
        if self.interrupted is not None:
            raise Interrupted

    def finish_signal(self):
        if self.interrupted is not None:
            signal.signal(self.interrupted, signal.SIG_DFL)
            os.kill(os.getpid(), self.interrupted)

    def clean(self):
        if self.active:
            self.tree.clean()
            self.active = False

    def run(self, cmd, *, env=None, capture=False, log=None):
        self.check()
        output = bytearray()
        # Claim the launch before Popen: cleanup still owns a fork that fails
        # before its handle is published, and all later paths use this finally.
        self.active = True
        try:
            try:
                proc = subprocess.Popen(
                    cmd, env=env, start_new_session=True,
                    stdout=subprocess.PIPE if capture or log is not None else None,
                    stderr=subprocess.STDOUT if log is not None else None,
                )
            except (FileNotFoundError, PermissionError) as exc:
                print(f"test-pr: {cmd[0]}: {exc.strerror}", file=sys.stderr)
                return (127 if isinstance(exc, FileNotFoundError) else 126), b""
            if proc.stdout is None:
                with _child_wakeup() as wait:
                    while proc.poll() is None:
                        self.check()
                        wait()
            else:
                with proc.stdout, selectors.DefaultSelector() as selector:
                    selector.register(proc.stdout, selectors.EVENT_READ)
                    while proc.poll() is None:
                        self.check()
                        if selector.select(0.02):
                            chunk = os.read(proc.stdout.fileno(), 65536)
                            if chunk:
                                self.emit(chunk, log, output if capture else None)
                            else:
                                selector.unregister(proc.stdout)
                    # A detached descendant may still hold the pipe open. Clean
                    # the tree before draining it to EOF, not after.
                    self.clean()
                    while chunk := os.read(proc.stdout.fileno(), 65536):
                        self.emit(chunk, log, output if capture else None)
            self.check()
            rc = proc.returncode
            return (rc if rc >= 0 else 128 - rc), bytes(output)
        finally:
            self.clean()
            # Record interrupted children as reaped for Popen (we already own
            # and reap them in clean()). Do not use this status for the record.
            if "proc" in locals():
                proc.poll()

    def emit(self, chunk, log, output):
        if output is not None:
            output.extend(chunk)
        if log is not None:
            self.forwarding = True
            try:
                self.check()
                log.write(chunk)
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            finally:
                self.forwarding = False


def slot_dir(env=None):
    """Host-wide test-slot dir shared with test-slot.sh, ignoring HOME isolation."""
    environ = os.environ if env is None else env
    if override := environ.get("ZETA_TEST_SLOT_DIR"):
        return Path(override)
    try:
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        home = Path.home()
    return home / SLOT_RELPATH


def _slot_count(env=None):
    raw = (os.environ if env is None else env).get("TEST_SLOTS", "").strip()
    if not raw:
        return DEFAULT_TEST_SLOTS
    count = int(raw)
    if count < 1:
        raise ValueError(f"TEST_SLOTS must be >= 1, got {count}")
    return count


def _needs_slot(argv):
    skip = False
    for arg in argv:
        if skip:
            skip = False
        elif arg == "--":
            break
        elif arg == "--record":
            skip = True
        elif arg in ("-h", "--help", "--plan"):
            return False
    return True


def _pid_alive(pid):
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_slot_pid(slot):
    try:
        pid = int((slot / "pid").read_text(encoding="utf-8", errors="replace").strip())
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def _ancestor_pids():
    ancestors = set()
    lib = ctypes.CDLL(None, use_errno=True) if sys.platform == "darwin" else None
    cur = os.getppid()
    for _ in range(64):
        if cur <= 1 or cur in ancestors:
            break
        ancestors.add(cur)
        if lib is not None:
            buf = (ctypes.c_uint32 * 16)()
            if lib.proc_pidinfo(cur, DarwinTree.PROC_PIDT_SHORTBSDINFO, ctypes.c_uint64(0), buf, ctypes.sizeof(buf)) != ctypes.sizeof(buf):
                break
            cur = int(buf[1])
        elif sys.platform == "linux":
            try:
                text = Path(f"/proc/{cur}/stat").read_text(encoding="utf-8", errors="replace")
                cur = int(text[text.rfind(")") + 1 :].split()[1])
            except (OSError, IndexError, ValueError):
                break
        else:
            break
    return ancestors


def _ancestor_holds_slot(root):
    ancestors = _ancestor_pids()
    if not ancestors:
        return False
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if entry.name.startswith("slot.") and entry.is_dir(follow_symlinks=False):
                    pid = _read_slot_pid(Path(entry.path))
                    if pid in ancestors and _pid_alive(pid):
                        return True
    except OSError:
        pass
    return False


@contextmanager
def _reclaim_lock(root):
    fd = os.open(root / ".reclaim.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _is_stale(slot):
    try:
        st = os.lstat(slot)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    pid = _read_slot_pid(slot)
    return (not _pid_alive(pid)) if pid is not None else (time.time() - st.st_mtime > STALE_EMPTY_SLOT_SECONDS)


def _reclaim_stale(root, slot):
    if not _is_stale(slot):
        return False
    quarantine = None
    with _reclaim_lock(root):
        if not _is_stale(slot):
            return False
        quarantine = root / f".reclaim-{os.getpid()}-{os.urandom(4).hex()}"
        try:
            os.rename(slot, quarantine)
        except OSError:
            return False
    shutil.rmtree(quarantine, ignore_errors=True)
    return True


def _write_atomic(path, text):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _claim_slot(root, count, cmd):
    for i in range(1, count + 1):
        slot = root / f"slot.{i}"
        try:
            os.mkdir(slot)
        except FileExistsError:
            if not _reclaim_stale(root, slot):
                continue
            try:
                os.mkdir(slot)
            except FileExistsError:
                continue
        st = os.lstat(slot)
        held = (slot, (st.st_dev, st.st_ino))
        try:
            _write_atomic(slot / "pid", f"{os.getpid()}\n")
            _write_atomic(slot / "cmd", f"{cmd}\n")
        except BaseException:
            _release_slot(root, held)
            raise
        return held
    return None


def _release_slot(root, held):
    slot, inode = held
    quarantine = None
    try:
        with _reclaim_lock(root):
            try:
                st = os.lstat(slot)
            except FileNotFoundError:
                return
            if stat.S_ISDIR(st.st_mode) and (st.st_dev, st.st_ino) == inode:
                quarantine = root / f".release-{os.getpid()}-{os.urandom(4).hex()}"
                try:
                    os.rename(slot, quarantine)
                except FileNotFoundError:
                    quarantine = None
    except OSError:
        return
    if quarantine is not None:
        shutil.rmtree(quarantine, ignore_errors=True)


def _capped_env(env):
    capped = dict(env)
    capped["_ZETA_TEST_PR_MAX_XDIST_WORKERS"] = str(MAX_XDIST_WORKERS)
    default = min(os.cpu_count() or 1, MAX_XDIST_WORKERS)
    raw = capped.get("PYTEST_XDIST_AUTO_NUM_WORKERS", "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError:
            val = default
        capped["PYTEST_XDIST_AUTO_NUM_WORKERS"] = str(val if val <= 0 else min(val, MAX_XDIST_WORKERS))
    else:
        capped["PYTEST_XDIST_AUTO_NUM_WORKERS"] = str(default)
    return capped


def relay():
    # A caller can exec test-pr with its own live children. Start the owner in
    # a new process so neither backend can mistake those children for test jobs.
    # The relay owns no test state; it routes signals, exit status, and the
    # host-wide test slot.
    first = None

    def receive(sig, _frame):
        nonlocal first
        if first is None:
            first = sig

    for sig in CATCHABLE:
        signal.signal(sig, receive)

    argv = sys.argv[1:]
    root = None
    held = None
    rc = 0
    try:
        with _child_wakeup() as wait:
            if _needs_slot(argv):
                try:
                    root = slot_dir()
                    count = _slot_count()
                    root.mkdir(parents=True, exist_ok=True)
                except (OSError, ValueError) as exc:
                    print(f"test-pr: refusing: {exc}", file=sys.stderr)
                    return 2
                if not _ancestor_holds_slot(root):
                    cmd = f"{os.getcwd()}: sh scripts/test-pr.sh {' '.join(argv)}".replace("\n", " ")[:200]
                    start = time.monotonic()
                    next_notice = 0.0
                    while first is None and (held := _claim_slot(root, count, cmd)) is None:
                        waited = time.monotonic() - start
                        if waited >= next_notice:
                            print(
                                f"test-pr: all {count} test slots busy, waiting ({int(waited)}s)",
                                file=sys.stderr,
                                flush=True,
                            )
                            next_notice += 60.0
                        wait(0.2)
            if first is None:
                forwarded = False
                entry = Path(__file__).with_name("test_pr.py")
                with subprocess.Popen(
                    [sys.executable, "-E", "-S", str(entry), *argv],
                    start_new_session=True,
                    env=_capped_env(os.environ),
                ) as owner:
                    while (rc := owner.poll()) is None:
                        if first is not None and not forwarded:
                            owner.send_signal(first)
                            forwarded = True
                        wait()
    finally:
        if root is not None and held is not None:
            _release_slot(root, held)
    if first is not None or rc < 0:
        sig = first if first is not None else -rc
        signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)
    return rc


if __name__ == "__main__":
    sys.exit(relay())
