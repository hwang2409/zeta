"""Process ownership for test-pr and the host test-slot shim."""

import ctypes
import errno
import os
import selectors
import signal
import struct
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from test_slot import GATE, Pool

CATCHABLE = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGQUIT)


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

    def _live(self, pid):
        try:
            stat = Path(f"/proc/{pid}/stat").read_bytes()
        except OSError:
            return False
        _, sep, rest = stat.rpartition(b")")
        if not sep:
            return False
        fields = rest.split()
        return bool(fields) and fields[0] not in (b"Z", b"X", b"x")

    def clean(self):
        leaked = set()
        while True:
            try:
                while os.waitpid(-1, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                return tuple(sorted(leaked))
            for pid in map(int, self.children.read_text().split()):
                # We alone reap, below: a listed child's PID cannot be recycled
                # between reading it and sending the signal, even if it exits.
                if pid not in leaked and self._live(pid):
                    leaked.add(pid)
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                waited, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return tuple(sorted(leaked))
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

    def state(self, pid):
        # PROC_PIDT_SHORTBSDINFO: the fourth uint32 is p_stat.
        status = (ctypes.c_uint32 * 16)()
        size = self.lib.proc_pidinfo(pid, self.PROC_PIDT_SHORTBSDINFO, ctypes.c_uint64(0), status, ctypes.sizeof(status))
        return status[3] if size == ctypes.sizeof(status) else None

    def clean(self):
        # The live responsibility anchor keeps ownership of naturally orphaned
        # children. Follow original parent identities too, including a nested
        # runner that started a new scope. Freeze the full tree before killing
        # any parent: an inner scope's tag can disappear with its owner, so keep
        # the discovered identities and ensure nothing can fork in that scope.
        owned = {self.root}
        leaked = {}
        previous = None
        while True:
            try:
                while os.waitpid(-1, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                pass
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

            running = []
            for pid, (ident, version) in batch.items():
                pstat = self.state(pid)
                if pstat is None or pstat == 5:  # exited or SZOMB
                    continue
                cur = self.identity(pid)
                if cur is None or cur[0] != ident or cur[2] != version:
                    continue
                leaked.setdefault(ident, pid)
                if pstat != 4:  # SSTOP
                    running.append((pid, version))
            for pid, version in running:
                self.send(pid, version, signal.SIGSTOP)
            # Rescan after all discovered owners are stopped to catch forks
            # that raced discovery. Unrelated PIDs do not affect convergence.
            if not running and previous == batch:
                if not batch:
                    return tuple(sorted(leaked.values()))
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
                os.read(read_fd, 4096)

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
        self.grouped = os.environ.pop(GATE, None) is not None
        self.active = False
        self.leaked = ()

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
            leaked = self.tree.clean()
            self.active = False
            return leaked
        return ()

    def run(self, cmd, *, env=None, capture=False, log=None):
        self.check()
        self.leaked = ()
        output = bytearray()
        # Claim the launch before Popen: cleanup still owns a fork that fails
        # before its handle is published, and all later paths use this finally.
        self.active = True
        try:
            try:
                proc = subprocess.Popen(
                    cmd, env=env, start_new_session=not self.grouped,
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
                self.leaked = self.clean()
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
                    self.leaked = self.clean()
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

    def run_slot_command(self, cmd):
        # Keep this group leader alive until cleanup; the command can exit
        # while its shell/package-manager workers still hold the lease.
        proc = None
        self.active = True
        try:
            self.check()
            proc = subprocess.Popen(cmd)
            with _child_wakeup() as wait:
                deadline = None
                while True:
                    if self.interrupted is not None and deadline is None:
                        sig = self.interrupted
                        if sig in (signal.SIGINT, signal.SIGTERM) and os.getpgrp() == os.getpid():
                            os.killpg(os.getpid(), sig)
                        else:
                            # A nested shim borrows the surrounding group;
                            # never broadcast into someone else's lease.
                            proc.send_signal(sig)
                        deadline = time.monotonic() + 2
                    if (rc := proc.poll()) is not None:
                        return rc
                    timeout = None if deadline is None else deadline - time.monotonic()
                    if timeout is not None and timeout <= 0:
                        # A stubborn leader must not keep the lease forever.
                        return 1
                    wait(timeout)
        finally:
            self.clean()
            if proc is not None:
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


def relay(entry, argv, *, pool=None):
    # Keep the public PID outside the new group. Cleanup owns only the fresh
    # owner's descendants, even when a caller execs us with live children.
    first = None

    def receive(sig, _frame):
        nonlocal first
        if first is None:
            first = sig

    def spawn(*, inherit_group=False, gate=None):
        child_env = os.environ.copy()
        child_env.pop(GATE, None)
        if gate is not None or inherit_group:
            child_env[GATE] = str(gate if gate is not None else -1)
        return subprocess.Popen(
            [sys.executable, "-E", "-S", str(entry), *argv],
            start_new_session=not inherit_group, env=child_env,
            pass_fds=() if gate is None else (gate,),
        )

    for sig in CATCHABLE:
        signal.signal(sig, receive)
    rc = 0
    with _child_wakeup() as wait:
        admission = None
        if pool is None:
            admission = spawn(), None
        else:
            label = f"{os.getcwd()}: {entry.name} {' '.join(argv)}".replace("\n", " ")[:200]
            start = time.monotonic()
            next_notice = 0
            while first is None:
                if admission := pool.launch(spawn, label):
                    break
                waited = time.monotonic() - start
                if waited >= next_notice:
                    print(f"test-slot: all {pool.count} test slots busy, waiting ({int(waited)}s)", file=sys.stderr)
                    next_notice += 60
                # test-contract: allow cross-process lease release to wake admission within 200 ms.
                wait(0.2)
        if admission is not None:
            owner, slot = admission
            forwarded = False
            try:
                with owner:
                    while (rc := owner.poll()) is None:
                        if first is not None and not forwarded:
                            owner.send_signal(first)
                            forwarded = True
                        wait()
            finally:
                if slot is not None:
                    try:
                        pool.release(slot, owner.pid)
                    except OSError as exc:
                        print(f"test-slot: could not release {slot}: {exc}", file=sys.stderr)
    if first is not None or rc < 0:
        sig = first if first is not None else -rc
        if sig != signal.SIGKILL:
            signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)
    return rc


def _plan_only_exit(argv):
    if "--plan" not in argv:
        return None
    import test_pr

    return test_pr.main_plan_if_selected(argv)


def main(argv):
    plan_rc = _plan_only_exit(argv)
    if plan_rc is not None:
        return plan_rc
    local = os.environ.get("GITHUB_ACTIONS") != "true"
    try:
        return relay(
            Path(__file__).with_name("test_pr.py"), argv,
            pool=Pool() if local and _needs_slot(argv) else None,
        )
    except (OSError, ValueError) as exc:
        print(f"test-pr: refusing: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
