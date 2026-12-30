"""Host-wide test slot pool and xdist worker cap for scripts/test-pr.sh.

Shares the slot directory and mkdir+pid protocol with
``~/.zeta/scratch/neenmachine/local-ci/test-slot.sh`` so concurrent local runs
across projects share one host-wide pool (default 3 slots), even when pytest
isolates ``HOME``.
"""

import ctypes
import fcntl
import json
import os
import pwd
import selectors
import shlex
import shutil
import signal
import stat
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

DEFAULT_SLOTS = 3
MAX_XDIST_WORKERS = 4
STALE_EMPTY_SECONDS = 5.0
POLL_INTERVAL_SECONDS = 0.2
WAIT_NOTICE_SECONDS = 60.0

SLOT_DIR_ENV = "ZETA_TEST_SLOT_DIR"
SLOTS_COUNT_ENV = "TEST_SLOTS"
SLOT_HELD_ENV = "_ZETA_TEST_PR_SLOT_OWNER"

_DEFAULT_SLOT_RELPATH = Path(".zeta") / "scratch" / "neenmachine" / "local-ci" / "test-slots"
_DARWIN_PROC_PIDT_SHORTBSDINFO = 13
_PYTEST_SHORT_ARG_FLAGS = frozenset("kmocpWrb")
_PYTEST_SHORT_NOARG_FLAGS = frozenset("qvsxldf")


class SlotConfigError(Exception):
    """Invalid or unusable host test-slot configuration."""


class SlotLease:
    """Represents a claimed (or inherited) slot in the shared host pool."""

    def __init__(self, slot_dir, slot_path, inode, pid, *, owned):
        self.slot_dir = slot_dir
        self.slot_path = slot_path
        self.inode = inode
        self.pid = pid
        self.owned = owned

    @property
    def held_env_value(self):
        if not self.owned or self.slot_path is None:
            return None
        return json.dumps({
            "dir": str(self.slot_dir.resolve()),
            "slot": self.slot_path.name,
            "pid": self.pid,
        })

    def release(self):
        if not self.owned or self.slot_path is None:
            return
        slot_path = self.slot_path
        self.slot_path = None
        self.owned = False
        quarantine = None
        try:
            with _reclaim_lock(self.slot_dir):
                try:
                    st = os.lstat(slot_path)
                except FileNotFoundError:
                    return
                if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != self.inode:
                    return
                quarantine = self.slot_dir / f".release-{self.pid}-{os.urandom(4).hex()}"
                try:
                    os.rename(slot_path, quarantine)
                except FileNotFoundError:
                    quarantine = None
        except OSError:
            return
        if quarantine is not None:
            shutil.rmtree(quarantine, ignore_errors=True)


def needs_slot(argv):
    """Return False for --help/-h and --plan invocations (read-only)."""
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "--":
            break
        if arg == "--record":
            skip_next = True
            continue
        if arg.startswith("--record="):
            continue
        if arg in ("-h", "--help", "--plan"):
            return False
    return True


def resolve_slot_dir(env=None):
    """Resolve the host-wide slot directory, ignoring HOME isolation."""
    environ = os.environ if env is None else env
    override = environ.get(SLOT_DIR_ENV)
    if override:
        return Path(override)
    try:
        login_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        login_home = Path.home()
    return login_home / _DEFAULT_SLOT_RELPATH


def resolve_slot_count(env=None):
    """Resolve TEST_SLOTS (default 3); refuse non-positive or malformed values."""
    environ = os.environ if env is None else env
    raw = environ.get(SLOTS_COUNT_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_SLOTS
    try:
        count = int(raw.strip())
    except ValueError as exc:
        raise SlotConfigError(f"invalid {SLOTS_COUNT_ENV}: {raw!r}") from exc
    if count < 1:
        raise SlotConfigError(f"{SLOTS_COUNT_ENV} must be >= 1, got {count}")
    return count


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


def _parent_pid(pid, darwin_lib=None):
    if sys.platform == "darwin":
        lib = darwin_lib if darwin_lib is not None else ctypes.CDLL(None, use_errno=True)
        buf = (ctypes.c_uint32 * 16)()
        size = lib.proc_pidinfo(
            pid,
            _DARWIN_PROC_PIDT_SHORTBSDINFO,
            ctypes.c_uint64(0),
            buf,
            ctypes.sizeof(buf),
        )
        if size != ctypes.sizeof(buf):
            return None
        ppid = int(buf[1])
        return ppid if ppid > 1 else None
    if sys.platform == "linux":
        try:
            text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        end = text.rfind(")")
        if end < 0:
            return None
        fields = text[end + 1 :].split()
        if len(fields) < 2:
            return None
        try:
            ppid = int(fields[1])
        except ValueError:
            return None
        return ppid if ppid > 1 else None
    return None


def ancestor_pids(max_depth=64):
    """Return live ancestor PIDs (excluding self and PID 1) without spawning subprocesses."""
    ancestors = set()
    darwin_lib = ctypes.CDLL(None, use_errno=True) if sys.platform == "darwin" else None
    cur = os.getppid()
    for _ in range(max_depth):
        if cur <= 1 or cur in ancestors:
            break
        ancestors.add(cur)
        nxt = _parent_pid(cur, darwin_lib=darwin_lib)
        if nxt is None or nxt <= 1 or nxt == cur:
            break
        cur = nxt
    return ancestors


def _read_slot_pid(slot_path):
    pid_path = slot_path / "pid"
    try:
        st = os.lstat(pid_path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    try:
        text = pid_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        pid = int(text)
    except ValueError:
        return None
    return pid if pid > 0 else None


def _has_inherited_slot(slot_dir, env):
    """Detect if an ancestor (test-slot.sh or outer test-pr.sh) already holds a slot here."""
    ancestors = ancestor_pids()
    if ancestors:
        try:
            with os.scandir(slot_dir) as entries:
                for entry in entries:
                    if not entry.name.startswith("slot."):
                        continue
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    pid = _read_slot_pid(Path(entry.path))
                    if pid is not None and pid in ancestors and _pid_alive(pid):
                        return True
        except OSError:
            pass

    raw = env.get(SLOT_HELD_ENV)
    if not raw:
        return False
    try:
        info = json.loads(raw)
        owner_dir = info["dir"]
        slot_name = info["slot"]
        pid = info["pid"]
    except (ValueError, KeyError, TypeError):
        return False
    if (
        not isinstance(owner_dir, str)
        or not isinstance(slot_name, str)
        or not isinstance(pid, int)
        or pid <= 0
        or "/" in slot_name
        or "\\" in slot_name
        or not slot_name.startswith("slot.")
    ):
        return False
    try:
        if Path(owner_dir).resolve() != slot_dir.resolve():
            return False
    except OSError:
        return False
    return _pid_alive(pid) and _read_slot_pid(slot_dir / slot_name) == pid


@contextmanager
def _reclaim_lock(slot_dir):
    lock_path = slot_dir / ".reclaim.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _is_stale_slot(slot_path, now):
    try:
        st = os.lstat(slot_path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    pid = _read_slot_pid(slot_path)
    if pid is not None:
        return not _pid_alive(pid)
    return (now - st.st_mtime) > STALE_EMPTY_SECONDS


def _reclaim_if_stale(slot_dir, slot_path):
    if not _is_stale_slot(slot_path, time.time()):
        return False
    quarantine = None
    with _reclaim_lock(slot_dir):
        if not _is_stale_slot(slot_path, time.time()):
            return False
        quarantine = slot_dir / f".reclaim-{os.getpid()}-{os.urandom(4).hex()}"
        try:
            os.rename(slot_path, quarantine)
        except FileNotFoundError:
            quarantine = None
            return False
    if quarantine is not None:
        shutil.rmtree(quarantine, ignore_errors=True)
    return True


def _write_slot_file(slot_path, name, content):
    tmp_path = slot_path / f".{name}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.write(content)
    os.replace(tmp_path, slot_path / name)


def _create_lease(slot_dir, slot_path, cmd_text):
    st = os.lstat(slot_path)
    lease = SlotLease(slot_dir, slot_path, (st.st_dev, st.st_ino), os.getpid(), owned=True)
    try:
        _write_slot_file(slot_path, "pid", f"{os.getpid()}\n")
        _write_slot_file(slot_path, "cmd", f"{cmd_text}\n")
    except BaseException:
        lease.release()
        raise
    return lease


def _try_claim(slot_dir, slots, cmd_text):
    for index in range(1, slots + 1):
        slot_path = slot_dir / f"slot.{index}"
        try:
            os.mkdir(slot_path)
        except FileExistsError:
            if not _reclaim_if_stale(slot_dir, slot_path):
                continue
            try:
                os.mkdir(slot_path)
            except FileExistsError:
                continue
        return _create_lease(slot_dir, slot_path, cmd_text)
    return None


@contextmanager
def _signal_wakeup():
    """Interruptible sleep backed by Python's signal wakeup pipe."""
    with ExitStack() as cleanup:
        read_fd, write_fd = os.pipe()
        cleanup.callback(os.close, read_fd)
        cleanup.callback(os.close, write_fd)
        os.set_blocking(write_fd, False)
        os.set_blocking(read_fd, False)
        selector = cleanup.enter_context(selectors.DefaultSelector())
        selector.register(read_fd, selectors.EVENT_READ)
        previous_fd = signal.set_wakeup_fd(write_fd, warn_on_full_buffer=False)
        cleanup.callback(signal.set_wakeup_fd, previous_fd)

        def wait(timeout):
            if selector.select(timeout):
                try:
                    os.read(read_fd, 4096)
                except BlockingIOError:
                    pass

        yield wait


def _format_cmd(argv):
    joined = " ".join(argv)
    prefix = f"{os.getcwd()}: sh scripts/test-pr.sh"
    raw = f"{prefix} {joined}" if joined else prefix
    return raw.replace("\r", " ").replace("\n", " ")[:200]


def acquire_slot(
    argv,
    *,
    env=None,
    interrupted=None,
    poll_interval=POLL_INTERVAL_SECONDS,
    stderr=None,
):
    """Acquire one host-wide test slot, waiting interruptibly until available."""
    environ = os.environ if env is None else env
    err = sys.stderr if stderr is None else stderr
    check_interrupted = (lambda: None) if interrupted is None else interrupted
    slot_dir = resolve_slot_dir(environ)
    slots = resolve_slot_count(environ)
    try:
        slot_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SlotConfigError(f"cannot access test slot directory {slot_dir}: {exc}") from exc

    if _has_inherited_slot(slot_dir, environ):
        return SlotLease(slot_dir, None, None, os.getpid(), owned=False)

    if check_interrupted() is not None:
        return None

    cmd_text = _format_cmd(argv)
    lease = _try_claim(slot_dir, slots, cmd_text)
    if lease is not None:
        return lease

    start = time.monotonic()
    next_notice = 0.0
    with _signal_wakeup() as wait:
        while True:
            if check_interrupted() is not None:
                return None
            lease = _try_claim(slot_dir, slots, cmd_text)
            if lease is not None:
                return lease
            if check_interrupted() is not None:
                return None
            waited = time.monotonic() - start
            if waited >= next_notice:
                print(
                    f"test-pr: all {slots} test slots busy, waiting ({int(waited)}s)",
                    file=err,
                    flush=True,
                )
                next_notice += WAIT_NOTICE_SECONDS
            wait(poll_interval)


def _cap_numprocesses_value(value, max_workers):
    """Return (capped_value, changed, is_auto)."""
    if value in ("auto", "logical"):
        return value, False, True
    try:
        parsed = int(value)
    except ValueError:
        return value, False, False
    if parsed > max_workers:
        return str(max_workers), True, False
    return value, False, False


def _cap_maxprocesses_value(value, max_workers):
    """Return (capped_value, changed); treat <= 0 as uncapped in xdist."""
    try:
        parsed = int(value)
    except ValueError:
        return value, False
    if parsed <= 0 or parsed > max_workers:
        return str(max_workers), True
    return value, False


def _cap_tx_value(value, remaining):
    """Cap a --tx xspec against the remaining worker budget.

    Returns (new_value_or_None, changed, new_remaining).
    """
    if remaining <= 0:
        return None, True, 0
    if "*" in value:
        count_str, rest = value.split("*", 1)
        if count_str.isdigit():
            count = int(count_str)
            if count <= 0:
                return value, False, remaining
            capped = min(count, remaining)
            return f"{capped}*{rest}", capped != count, remaining - capped
    return value, False, remaining - 1


def _match_short_n(token):
    """Match -n..., -qn..., etc., skipping arg-taking short flags like -k/-m."""
    if not token.startswith("-") or token.startswith("--") or len(token) < 2:
        return None
    if token[1] in _PYTEST_SHORT_ARG_FLAGS:
        return None
    index = 1
    while index < len(token) and token[index] in _PYTEST_SHORT_NOARG_FLAGS:
        index += 1
    if index < len(token) and token[index] == "n":
        return token[: index + 1], token[index + 1 :]
    return None


def cap_pytest_addopts(addopts, max_workers=MAX_XDIST_WORKERS):
    """Cap xdist worker options inside PYTEST_ADDOPTS without enabling xdist."""
    if not addopts or not addopts.strip():
        return addopts
    try:
        tokens = shlex.split(addopts)
    except ValueError:
        return addopts

    out = []
    changed = False
    saw_auto = False
    saw_maxprocesses = False
    tx_remaining = max_workers
    double_dash_index = None
    i = 0
    total = len(tokens)

    while i < total:
        tok = tokens[i]
        if tok == "--":
            double_dash_index = len(out)
            out.extend(tokens[i:])
            break

        if len(tok) == 2 and tok[0] == "-" and tok[1] in _PYTEST_SHORT_ARG_FLAGS:
            out.append(tok)
            if i + 1 < total:
                out.append(tokens[i + 1])
                i += 2
            else:
                i += 1
            continue

        if tok == "--numprocesses":
            out.append(tok)
            if i + 1 < total:
                capped, did_change, is_auto = _cap_numprocesses_value(tokens[i + 1], max_workers)
                out.append(capped)
                changed = changed or did_change
                saw_auto = saw_auto or is_auto
                i += 2
            else:
                i += 1
            continue

        if tok.startswith("--numprocesses="):
            capped, did_change, is_auto = _cap_numprocesses_value(tok.split("=", 1)[1], max_workers)
            out.append(f"--numprocesses={capped}")
            changed = changed or did_change
            saw_auto = saw_auto or is_auto
            i += 1
            continue

        if tok == "--maxprocesses":
            saw_maxprocesses = True
            out.append(tok)
            if i + 1 < total:
                capped, did_change = _cap_maxprocesses_value(tokens[i + 1], max_workers)
                out.append(capped)
                changed = changed or did_change
                i += 2
            else:
                i += 1
            continue

        if tok.startswith("--maxprocesses="):
            saw_maxprocesses = True
            capped, did_change = _cap_maxprocesses_value(tok.split("=", 1)[1], max_workers)
            out.append(f"--maxprocesses={capped}")
            changed = changed or did_change
            i += 1
            continue

        if tok == "--tx":
            if i + 1 < total:
                capped, did_change, tx_remaining = _cap_tx_value(tokens[i + 1], tx_remaining)
                changed = changed or did_change
                if capped is not None:
                    out.extend((tok, capped))
                i += 2
            else:
                out.append(tok)
                i += 1
            continue

        if tok.startswith("--tx="):
            capped, did_change, tx_remaining = _cap_tx_value(tok.split("=", 1)[1], tx_remaining)
            changed = changed or did_change
            if capped is not None:
                out.append(f"--tx={capped}")
            i += 1
            continue

        short_n = _match_short_n(tok)
        if short_n is not None:
            prefix, rest = short_n
            if rest == "":
                out.append(prefix)
                if i + 1 < total:
                    capped, did_change, is_auto = _cap_numprocesses_value(tokens[i + 1], max_workers)
                    out.append(capped)
                    changed = changed or did_change
                    saw_auto = saw_auto or is_auto
                    i += 2
                else:
                    i += 1
                continue
            sep = "=" if rest.startswith("=") else ""
            raw_val = rest[1:] if sep else rest
            capped, did_change, is_auto = _cap_numprocesses_value(raw_val, max_workers)
            out.append(f"{prefix}{sep}{capped}")
            changed = changed or did_change
            saw_auto = saw_auto or is_auto
            i += 1
            continue

        out.append(tok)
        i += 1

    if saw_auto and not saw_maxprocesses:
        flag = f"--maxprocesses={max_workers}"
        if double_dash_index is None:
            out.append(flag)
        else:
            out.insert(double_dash_index, flag)
        changed = True

    if not changed:
        return addopts
    return shlex.join(out)


def _capped_auto_workers(env, max_workers=MAX_XDIST_WORKERS):
    cpus = os.cpu_count() or 1
    default = min(cpus, max_workers)
    raw = env.get("PYTEST_XDIST_AUTO_NUM_WORKERS")
    if raw is not None and raw.strip():
        try:
            parsed = int(raw.strip())
        except ValueError:
            return str(default)
        if parsed <= 0:
            return str(parsed)
        return str(min(parsed, max_workers))
    return str(default)


def cap_xdist_env(env, max_workers=MAX_XDIST_WORKERS):
    """Return a copy of env with xdist workers capped at max_workers when requested."""
    capped = dict(env)
    capped["PYTEST_XDIST_AUTO_NUM_WORKERS"] = _capped_auto_workers(capped, max_workers)
    if "PYTEST_ADDOPTS" in capped:
        capped["PYTEST_ADDOPTS"] = cap_pytest_addopts(capped["PYTEST_ADDOPTS"], max_workers)
    return capped
