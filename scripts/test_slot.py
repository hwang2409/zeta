"""Host test admission, shared by test-pr and the external test-slot shim."""

import argparse
import fcntl
import os
import pwd
import shutil
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

DEFAULT_SLOTS = 3
GATE = "_ZETA_TEST_SLOT_GATE"


def slot_dir():
    if override := os.environ.get("ZETA_TEST_SLOT_DIR"):
        return Path(override)
    return Path(pwd.getpwuid(os.getuid()).pw_dir) / ".zeta/scratch/neenmachine/local-ci/test-slots"


def identity(slot):
    # Keep pid/cmd readable by legacy status. Only repo leases have pgid.
    for name in ("pgid", "pid"):
        try:
            pid = int((slot / name).read_text())
            if pid > 0:
                return name, pid
        except (FileNotFoundError, ValueError):
            pass
    return None, None


def alive(kind, number):
    try:
        (os.killpg if kind == "pgid" else os.kill)(number, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


class Pool:
    def __init__(self, count=None):
        self.root = slot_dir()
        self.count = int(count if count is not None else os.environ.get("TEST_SLOTS") or DEFAULT_SLOTS)
        if self.count < 1:
            raise ValueError("test slot count must be >= 1")

    @contextmanager
    def transaction(self):
        self.root.mkdir(parents=True, exist_ok=True)
        # Never unlink or replace this inode, even when all slots are empty.
        with (self.root / ".lease.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True

    def records(self):
        return self.root.glob("slot.*")

    def status(self):
        for slot in sorted(self.records()):
            kind, number = identity(slot)
            if kind and alive(kind, number):
                try:
                    label = (slot / "cmd").read_text().rstrip()
                except FileNotFoundError:
                    label = ""
                print(f"{slot.name}: {kind} {number} {label}")

    def launch(self, spawn, label):
        """Return (child, owned slot), or None if admission would block."""
        with self.transaction() as locked:
            if not locked:
                return None
            # A nested caller through the new shim stays in the leased group.
            member = ("pgid", os.getpgrp())
            if any(identity(slot) == member for slot in self.records()):
                return spawn(inherit_group=True), None
            for n in range(1, self.count + 1):
                slot = self.root / f"slot.{n}"
                try:
                    kind, number = identity(slot)
                    if kind:
                        stale = not alive(kind, number)
                    else:
                        # A legacy mkdir can precede pid publication. The old
                        # reaper is NOT serialized: quiesce it before cutover.
                        stale = time.time() - slot.stat().st_mtime > 5
                    if not stale:
                        continue
                    shutil.rmtree(slot)
                except FileNotFoundError:
                    pass
                try:
                    slot.mkdir()
                except FileExistsError:
                    continue
                return self.publish(spawn, slot, label), slot
        return None

    @staticmethod
    def publish(spawn, slot, label):
        # The new group cannot start work before the record exists. If the
        # launcher dies before then, EOF aborts the launch instead.
        read_fd, write_fd = os.pipe()
        try:
            child = spawn(gate=read_fd)
            (slot / "pgid").write_text(f"{child.pid}\n")
            (slot / "pid").write_text(f"{child.pid}\n")
            (slot / "cmd").write_text(label + "\n")
            os.write(write_fd, b"1")
            return child
        except BaseException:
            shutil.rmtree(slot)
            raise
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def release(self, slot, pgid):
        with self.transaction() as locked:
            if locked and identity(slot) == ("pgid", pgid) and not alive("pgid", pgid):
                shutil.rmtree(slot)
            # If busy, the next admission reclaims the record under this lock.


def enter_group():
    """Owner startup gate; the ready value survives the macOS SETEXEC."""
    if (fd := os.environ.get(GATE)) is None:
        return
    if int(fd) >= 0:
        with os.fdopen(int(fd), "rb") as gate:
            if gate.read(1) != b"1":
                sys.exit(2)
        os.environ[GATE] = "-1"


def run_command(command):
    from test_pr_owner import Interrupted, Owner

    enter_group()
    owner = Owner()
    try:
        rc = owner.run_slot_command(command)
    except Interrupted:
        rc = 1
    except (FileNotFoundError, PermissionError) as exc:
        print(f"test-slot: {command[0]}: {exc.strerror}", file=sys.stderr)
        rc = 127 if isinstance(exc, FileNotFoundError) else 126
    owner.finish_signal()
    if rc < 0:
        sig = -rc
        if sig != signal.SIGKILL:
            signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)
    return rc


def main(argv):
    if argv[:1] == ["--slot-command"] and GATE in os.environ:
        return run_command(argv[1:])

    from test_pr_owner import relay

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", type=int, metavar="SLOTS")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        pool = Pool(args.n)
        if not args.command or args.command == ["status"]:
            pool.status()
            return 0
        command = args.command[1:] if args.command[0] == "--" else args.command
        if not command:
            parser.error("missing command")
        return relay(Path(__file__), ["--slot-command", *command], pool=pool)
    except (OSError, ValueError) as exc:
        print(f"test-slot: refusing: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
