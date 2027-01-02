"""`zeta upgrade`: plan, apply, and status for one home and its editable install.

```text
apply → home upgrade lock → settle an earlier attempt → fetch + plan (refuse on blockers)
  → request → every host drains and parks (or abort: old build, same roots)
  → telemetry receiver retires → install lock EX (no image of the old build left)
  → commit intent → fast-forward + tool reinstall when dependencies changed
  → target build runs the backup-required storage transaction (slice 1)
  → done receipt → each parked host relaunches its same command on the target build
```

Any failure before the home changes restores the old install and publishes an
abort, so parked hosts reopen their roots on the old build. A failure after
the backup or the epoch moved leaves `recovery_required`: ordinary launches stay
fenced, and `status` names the backup and the exact steps.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from uuid import uuid4

from ..locking import open_created
from . import _fallback, _launch, _receipt, lifecycle, watch
from . import pane as _pane
from ._install import Install, InstallError
from ._provenance import Build, birth_of
from .report import target_moved

UPGRADE_LOCK = ".upgrade.lock"
APPLY_LOG = "apply.log"
DRAIN_SECONDS = 600.0
# The parked hosts' wait for an outcome: drain, backup, and migration together.
OUTCOME_SECONDS = 2400.0
REOPEN_SECONDS = 120.0
_TERMINAL = frozenset({"done", "aborted"})


class UpgradeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Host:
    pid: int
    surface: str
    roots: tuple[str, ...]
    idle: bool
    build: Build | None
    birth: str = field(repr=False, default="")
    pane: dict | None = field(repr=False, default=None)  # a TUI's tmux slot and restart command

    def label(self) -> str:
        roots = ", ".join(self.roots) or "no sessions"
        return f"{self.surface} pid {self.pid} ({roots})"

    def to_json(self) -> dict:
        return {"pid": self.pid, "surface": self.surface, "roots": list(self.roots), "idle": self.idle,
                "sha": None if self.build is None else self.build.sha}

    def to_journal(self) -> dict:
        # The pane stays in the journal: status views never show it.
        return {**self.to_json(), "pane": self.pane}


@dataclass(frozen=True)
class Plan:
    home: str
    checkout: str
    from_sha: str | None
    to_sha: str | None
    from_epoch: int | None
    to_epoch: int | None
    dependencies_changed: bool
    hosts: tuple[Host, ...]
    backup_bytes: int
    free_bytes: int
    blockers: tuple[str, ...]
    notes: tuple[str, ...] = ()

    @property
    def up_to_date(self) -> bool:
        # An unknown side is not a match: an uninitialized home or unreadable install is not up to date.
        known = None not in (self.from_sha, self.to_sha, self.from_epoch, self.to_epoch)
        return known and self.from_sha == self.to_sha and self.from_epoch == self.to_epoch

    def to_json(self) -> dict:
        from . import _backup

        return {**{key: value for key, value in asdict(self).items() if key != "hosts"},
                "hosts": [host.to_json() for host in self.hosts], "blockers": list(self.blockers),
                "notes": list(self.notes), "up_to_date": self.up_to_date, "free_floor_bytes": _backup._FREE_FLOOR}


@dataclass
class Journal:
    attempt_id: str
    state: str  # draining, committing, done, aborted, recovery_required
    checkout: str
    from_sha: str
    to_sha: str
    from_epoch: int
    to_epoch: int
    dependencies_changed: bool
    hosts: list[dict]
    attempt: dict | None = None
    step: str = ""
    backup: str | None = None
    error: str | None = None
    reopened: list[int] = field(default_factory=list)
    parked: list[int] = field(default_factory=list)  # hosts that closed and wait to relaunch
    backups_before: list[str] = field(default_factory=list)
    updated: float = 0.0


_JOURNAL_KEYS = frozenset(item.name for item in fields(Journal))


def _canonical(home: Path) -> Path:
    try:
        return Path(home).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise UpgradeError(f"no zeta home at {home}") from exc


# -- records ---------------------------------------------------------------------------------------

def _read_journal(home: Path) -> Journal | None:
    try:
        with _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records:
            raw = _receipt.read(records, _receipt.JOURNAL)
        # A journal from a newer or older build may carry keys this one does not know.
        return Journal(**{key: value for key, value in raw.items() if key in _JOURNAL_KEYS})
    except FileNotFoundError:
        return None
    except (*lifecycle._INVALID,) as exc:
        raise UpgradeError(f"unreadable upgrade journal: {exc}") from None


def _write_journal(home: Path, journal: Journal) -> None:
    journal.updated = time.time()
    with _receipt.home_dir(home) as (fd, _), _receipt.records(fd, create=True) as records:
        _receipt.replace(records, _receipt.JOURNAL, asdict(journal))


def _hosts(home: Path, *, prune: bool = False) -> tuple[Host, ...]:
    live = []
    try:
        with (_receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records,
              _receipt.directory(records, watch.HOSTS) as directory):
            for name in sorted(os.listdir(directory)):
                if name.startswith("."):
                    continue
                try:
                    raw = _receipt.read(directory, name)
                    pane = raw.get("pane")
                    host = Host(raw["pid"], raw["surface"], tuple(raw["roots"]), raw["idle"] is True,
                                None if raw["build"] is None else Build(**raw["build"]), raw["birth"],
                                pane if isinstance(pane, dict) else None)
                    alive = birth_of(host.pid) == host.birth
                except ProcessLookupError:
                    alive = False
                except lifecycle._INVALID:
                    continue
                if alive:
                    live.append(host)
                elif prune:
                    _receipt.remove(directory, name)
    except FileNotFoundError:
        pass
    return tuple(live)


def _epoch(home: Path) -> int:
    with _receipt.home_dir(home) as (fd, _):
        return _receipt.epoch(fd)


def _backups(home: Path) -> set[str]:
    """Published backups only: a killed worker can leave its `.epoch-*.tmp` staging copy."""
    try:
        return {name for name in os.listdir(home.with_name(home.name + ".backups")) if name.startswith("epoch-")}
    except FileNotFoundError:
        return set()


def _new_backup(home: Path, journal: Journal) -> str | None:
    """The backup this attempt published, also when its coordinator stopped before recording it."""
    if journal.backup is not None or journal.state == "draining":
        return journal.backup
    new = sorted(_backups(home) - set(journal.backups_before))
    return str(home.with_name(home.name + ".backups") / new[-1]) if new else None


def _home_problem(home: Path) -> str | None:
    """Every record read needs a private home: say so instead of failing inside one."""
    try:
        with _receipt.home_dir(home):
            return None
    except (OSError, ValueError) as exc:
        return (f"the home {home} must be a directory you own with mode 0700 and no ACL grants "
                f"({exc}); fix it with `chmod 700 {home}`")


@contextmanager
def _flock(path: Path, mode: int) -> Iterator[bool]:
    fd = open_created(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
    finally:
        os.close(fd)


def _running(home: Path) -> bool:
    if not (home / UPGRADE_LOCK).exists():
        return False
    with _flock(home / UPGRADE_LOCK, fcntl.LOCK_SH) as free:
        return not free


def recovery_required(home: Path) -> bool:
    """For the launch fence: an attempt passed its commit intent and nothing confirmed it."""
    try:
        journal = _read_journal(home)
    except UpgradeError:
        return False  # status reports an unreadable journal; it is not proof of a change
    if journal is None or journal.state in _TERMINAL or journal.state == "draining":
        return False
    return journal.state == "recovery_required" or not _running(home)


# -- plan ------------------------------------------------------------------------------------------

def plan(home: Path, *, install: Install | None = None, fetch: bool = True) -> Plan:
    """What `apply` would do now. Fetches the target ref unless `fetch` is False; changes no install or home state."""
    home = _canonical(home)
    install = install or Install.running()
    notes = []
    if install.problem() is None:
        if not fetch:
            notes.append("origin/main was not fetched: this plan uses the last fetched ref")
        else:
            try:
                install.fetch()
            except InstallError as exc:
                notes.append(f"{exc}; using the last fetched ref")
    return _plan(home, install, notes=tuple(notes))


@dataclass(frozen=True)
class _Target:
    from_sha: str | None = None
    to_sha: str | None = None
    to_epoch: int | None = None
    dependencies_changed: bool = False


def _plan(home: Path, install: Install, *, notes: tuple[str, ...] = (), locked: bool = False) -> Plan:
    blockers, notes = [], list(notes)
    if (problem := _home_problem(home)) is not None:
        blockers.append(problem)
        target = _install_checks(install, blockers)
        return Plan(str(home), str(install.checkout), target.from_sha, target.to_sha, None, target.to_epoch,
                    target.dependencies_changed, (), 0, 0, tuple(blockers), tuple(notes))
    if not locked and _running(home):
        blockers.append("an upgrade is already running")
    try:
        journal = _read_journal(home)
    except UpgradeError as exc:
        journal = None
        blockers.append(str(exc))
    if journal is not None and journal.state == "recovery_required":
        blockers.append("an earlier upgrade needs recovery: see `zeta upgrade status`")
    target = _install_checks(install, blockers)
    from_epoch = None
    try:
        from_epoch = _epoch(home)
    except lifecycle._INVALID:
        blockers.append("the home has no readable storage-format.json")
    if target.to_epoch is not None and from_epoch is not None and target.to_epoch < from_epoch:
        blockers.append(f"the target build writes epoch {target.to_epoch}, older than the home's epoch {from_epoch}")
    hosts = _hosts(home)
    blockers += _host_checks(home, install, hosts, target.from_sha, notes)
    size, free = _disk_checks(home, from_epoch, target.to_epoch, blockers)
    return Plan(str(home), str(install.checkout), target.from_sha, target.to_sha, from_epoch, target.to_epoch,
                target.dependencies_changed, hosts, size, free, tuple(blockers), tuple(notes))


def _install_checks(install: Install, blockers: list[str]) -> _Target:
    if (problem := install.problem()) is not None:
        blockers.append(problem)
        return _Target()
    from_sha, to_sha = install.head(), install.resolve()
    if to_sha is None:
        blockers.append("no origin/main ref in the checkout")
        return _Target(from_sha)
    if not install.fast_forwards(from_sha, to_sha):
        blockers.append(f"origin/main {to_sha[:12]} is not a fast-forward of {from_sha[:12]}")
        return _Target(from_sha, to_sha)
    # The tool is reinstalled only when dependencies change, so only then must it be a uv tool.
    changed = install.dependencies_changed(from_sha, to_sha)
    if changed and (tool := install.tool_problem()) is not None:
        blockers.append(tool)
    try:
        to_epoch = install.epoch(to_sha)
    except InstallError as exc:
        blockers.append(str(exc))
        to_epoch = None
    return _Target(from_sha, to_sha, to_epoch, changed)


def _host_problems(hosts: tuple[Host, ...], from_sha: str | None) -> list[str]:
    """Every host must prove one build, the checkout's: apply checks the hosts again under its lock."""
    problems = []
    for host in hosts:
        if host.build is None:
            problems.append(f"{host.label()} cannot prove its build; restart it once to make it upgradable")
        elif from_sha is not None and host.build.sha != from_sha:  # unknown: the install blocker says why
            problems.append(f"{host.label()} runs {host.build.sha[:12]}, not the checkout; restart it first")
    if len({host.build for host in hosts}) > 1:
        problems.append("the hosts run different builds; restart them first")
    return problems


def _host_checks(home: Path, install: Install, hosts: tuple[Host, ...], from_sha: str | None,
                 notes: list[str]) -> list[str]:
    blockers = _host_problems(hosts, from_sha)
    if not hosts and _writers_busy(home):
        blockers.append("a zeta process that cannot drain holds this home (headless, resident, or older build)")
    if (lock := _launch.install_lock(install.checkout)) is not None:
        holders = _holders(lock)
        if holders is None:
            notes.append("cannot list the processes that run this install; apply checks it after the drain")
        elif others := sorted(holders - {host.pid for host in hosts} - {os.getpid()}):
            pids = ", ".join(map(str, others))
            blockers.append(f"pid {pids} runs this install but cannot drain (headless, resident, relay, or "
                            "older build); stop it first")
    return blockers


def _disk_blocker(free: int, required: int, floor: int) -> str:
    gib = 1 << 30
    return (
        f"not enough disk: the backup needs {required / gib:.1f} GiB free "
        f"(it keeps {floor >> 30} GiB free after backup and migration); "
        f"{free / gib:.1f} GiB is free"
    )


def _disk_checks(
    home: Path, from_epoch: int | None, to_epoch: int | None, blockers: list[str],
) -> tuple[int, int]:
    # The launch fence imports this module; only a plan needs the backup's walk. It
    # applies the backup's own scope and refusals, so apply refuses before any host drains.
    from . import _backup

    expected = 0 if from_epoch is None else from_epoch
    target = expected if to_epoch is None or from_epoch is None else to_epoch
    try:
        info = _backup.preflight(home, expected_epoch=expected, target_epoch=target)
    except (_backup.BackupError, OSError, ValueError) as exc:
        blockers.append(f"the backup would refuse this home: {exc}")
        stat = os.statvfs(home.parent)
        free = stat.f_bavail * stat.f_frsize
        if free < _backup._FREE_FLOOR:
            blockers.append(_disk_blocker(free, _backup._FREE_FLOOR, _backup._FREE_FLOOR))
        return 0, free
    if info.free_bytes < info.required_free_bytes:
        blockers.append(_disk_blocker(info.free_bytes, info.required_free_bytes, _backup._FREE_FLOOR))
    return info.backup_bytes, info.free_bytes


def _holders(path: Path) -> set[int] | None:
    """Processes with `path` open (the install lock every console launch holds); None: cannot tell."""
    try:
        target = path.stat()
    except FileNotFoundError:
        return set()
    except OSError:
        return None
    if sys.platform == "linux":
        found = set()
        for pid in filter(str.isdigit, os.listdir("/proc")):
            with suppress(OSError):
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    with suppress(OSError):
                        info = os.stat(f"/proc/{pid}/fd/{fd}")
                        if (info.st_dev, info.st_ino) == (target.st_dev, target.st_ino):
                            found.add(int(pid))
                            break
        return found
    try:
        done = subprocess.run(["lsof", "-t", "--", str(path)], capture_output=True, text=True, timeout=20,
                              check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode not in (0, 1) or (done.returncode == 1 and done.stdout.strip()):
        return None
    return {int(line) for line in done.stdout.split() if line.isdigit()}


def _writers_busy(home: Path) -> bool:
    from .. import storage_format as storage
    from .._unix_permissions import Absent, private_dir

    directory = private_dir(home, create=False)
    if isinstance(directory, Absent):
        return False
    with directory:
        try:
            with storage._exclusive_home(directory.fd):
                return False
        except storage.StorageFormatError:
            return True


# -- apply -----------------------------------------------------------------------------------------

class _Abort(Exception):
    def __init__(self, reason: str, parked: tuple[lifecycle.Handoff, ...] = ()):
        super().__init__(reason)
        self.parked = parked


@dataclass(frozen=True)
class Timing:
    drain: float = DRAIN_SECONDS
    outcome: float = OUTCOME_SECONDS
    reopen: float = REOPEN_SECONDS
    settle: float = 15.0


_TIMING = Timing()


def apply(home: Path, *, install: Install | None = None, target: str | None = None,
          confirm: Callable[[Plan], bool] | None = None, say: Callable[[str], None] = lambda _: None,
          timing: Timing = _TIMING) -> Journal | None:
    """Run one upgrade attempt to a terminal state. None: already up to date.

    `target` is the SHA a caller reviewed in a plan; without it, `confirm` sees the plan.
    """
    home = _canonical(home)
    if (problem := _home_problem(home)) is not None:
        raise UpgradeError(problem)
    install = install or Install.running()
    home_lock = open_created(home / UPGRADE_LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        try:
            fcntl.flock(home_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise UpgradeError("an upgrade is already running") from None
        _settle(home, install, say)
        if target is None:
            with suppress(InstallError):
                install.fetch()
        current = _plan(home, install, locked=True)
        if target is not None and current.to_sha != target:
            raise UpgradeError(f"the plan changed: {target_moved(current.to_sha, current.blockers)}; plan again")
        if current.blockers:
            raise UpgradeError("; ".join(current.blockers))
        if current.up_to_date:
            return None
        if target is None and (confirm is None or not confirm(current)):
            raise UpgradeError("not confirmed")
        return _attempt(home, install, current, say, timing)
    finally:
        os.close(home_lock)


def _attempt(home: Path, install: Install, current: Plan, say, timing: Timing) -> Journal:
    hosts = _hosts(home, prune=True)
    if _host_problems(hosts, current.from_sha):
        raise UpgradeError("the hosts changed since the plan; plan again")
    journal = Journal(uuid4().hex, "draining", str(install.checkout), current.from_sha, current.to_sha,
                      current.from_epoch, current.to_epoch, current.dependencies_changed,
                      [host.to_journal() for host in hosts])
    attempt = None
    if hosts:
        old = hosts[0].build
        attempt = lifecycle.Attempt(journal.attempt_id, lifecycle.identify_home(home), old,
                                    replace(old, sha=current.to_sha), current.from_epoch, current.to_epoch)
        journal.attempt = asdict(attempt)
    _step(home, journal, say, "draining hosts")
    parked: tuple[lifecycle.Handoff, ...] = ()
    install_lock = None
    try:
        try:
            if attempt is not None:
                parked = _drain(home, attempt, hosts, timing, say)
            _step(home, journal, say, "stopping the telemetry receiver")
            _drain_telemetry(home, time.monotonic() + 60)
            install_lock = _take_install(install, time.monotonic() + 30)
            if attempt is not None:
                parked = _late_hosts(home, attempt, journal, timing)
        except (_Abort, *lifecycle._INVALID) as stop:
            parked = getattr(stop, "parked", ()) or parked
            _abort(home, install, journal, attempt, parked, str(stop), say)
        else:
            _commit_or_recover(home, install, journal, attempt, parked, say)
    finally:
        # Release before the reopen wait: each relaunch takes the install lock shared.
        if install_lock is not None:
            os.close(install_lock)
    _finish(home, journal, parked, say, timing)
    return journal


def _commit_or_recover(home, install, journal, attempt, parked, say) -> None:
    before = _backups(home)
    journal.state, journal.backups_before = "committing", sorted(before)
    _step(home, journal, say, "backing up and advancing")
    try:
        journal.backup = str(_commit(home, install, journal))
    except (UpgradeError, InstallError, OSError, subprocess.SubprocessError) as exc:
        _failed_commit(home, install, journal, attempt, parked, str(exc), say)
        return
    journal.state = "done"
    _step(home, journal, say, "relaunching hosts")
    _publish(home, attempt, "done", parked, journal)


def _step(home: Path, journal: Journal, say, step: str) -> None:
    journal.step = step
    _write_journal(home, journal)
    say(step)


def _drain(home: Path, attempt: lifecycle.Attempt, hosts: tuple[Host, ...], timing: Timing,
           say) -> tuple[lifecycle.Handoff, ...]:
    now, wall = time.monotonic(), time.time()
    deadline = now + timing.drain
    with _receipt.home_dir(home) as (fd, _), _receipt.records(fd, create=True) as records:
        _receipt.publish(records, watch.request_name(attempt.attempt_id), {
            "attempt": asdict(attempt), "drain_until": wall + timing.drain,
            "park_until": wall + timing.drain + timing.outcome})
    expected = {(host.pid, host.birth): host for host in hosts}
    while True:
        finished, parked, declined = _evidence(home, attempt.attempt_id)
        unresolved = [host for key, host in expected.items()
                      if key not in parked and key not in declined and _alive(*key)]
        if not unresolved and not declined:
            return tuple(parked.values())
        if not unresolved or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    # Abort: let every host that already finished reach its waiter, so the receipt names it,
    # and let every live host that still drains (its deadline is this one) say what blocked it.
    # Read once more: a host may have finished just inside its deadline, after the last read.
    # One that finishes later still reopens on the old build from the abort receipt.
    finished, parked, declined = _evidence(home, attempt.attempt_id)
    settle = time.monotonic() + timing.settle

    def settling() -> bool:
        return any(key not in parked for key in finished) or any(
            key not in parked and key not in declined and _alive(*key) for key in expected)

    while settling() and time.monotonic() < settle:
        time.sleep(0.2)
        finished, parked, declined = _evidence(home, attempt.attempt_id)
    # Each host names what blocked it; one that never answered may have stalled or exited.
    busy = [f"{expected[key].label()}: {declined[key] or 'could not drain'}" if key in declined
            else f"{expected[key].label()} finished but did not park in time" if key in finished
            else f"{expected[key].label()} did not answer"
            for key in expected if key not in parked]
    raise _Abort("; ".join(busy), tuple(parked.values()))


def _late_hosts(home: Path, attempt: lifecycle.Attempt, journal: Journal,
                timing: Timing) -> tuple[lifecycle.Handoff, ...]:
    """Every parked host, read again under the install lock, for the done receipt.

    A host that started during the drain also finishes and parks, but `_drain` may have read
    before it parked. With the install lock held no host runs the old build any more, so each
    one that finished has parked or is about to: wait up to `settle` for it.
    """
    settle = time.monotonic() + timing.settle
    finished, parked, _ = _evidence(home, attempt.attempt_id)
    while any(key not in parked for key in finished) and time.monotonic() < settle:
        time.sleep(0.2)
        finished, parked, _ = _evidence(home, attempt.attempt_id)
    known = {host["pid"] for host in journal.hosts}
    for key, handoff in parked.items():
        if handoff.pid not in known and key in finished:
            journal.hosts.append({"pid": handoff.pid, "surface": handoff.surface,
                                  "roots": list(finished[key]), "idle": True, "sha": attempt.old_build.sha})
    return tuple(parked.values())


def _alive(pid: int, birth: str) -> bool:
    try:
        return birth_of(pid) == birth
    except (ProcessLookupError, *lifecycle._INVALID):
        return False


def _evidence(home: Path, attempt_id: str):
    finished, parked, declined = {}, {}, {}
    with _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records:
        for name in os.listdir(records):
            if not name.startswith(attempt_id + "."):
                continue
            with suppress(*lifecycle._INVALID):
                raw = _receipt.read(records, name)
                if name.endswith(".finish.json"):
                    handoff = lifecycle.Handoff(**raw["proof"]["handoff"])
                    roots = tuple(item["root"]["session_id"] for item in raw["proof"]["roots"])
                    finished[(handoff.pid, handoff.birth)] = roots
                elif name.endswith(".parked.json"):
                    handoff = lifecycle.Handoff(**raw["handoff"])
                    parked[(handoff.pid, handoff.birth)] = handoff
                elif name.endswith(".declined.json"):
                    reason = raw.get("reason")
                    declined[(raw["pid"], raw["birth"])] = reason if isinstance(reason, str) else None
    return finished, parked, declined


def _drain_telemetry(home: Path, deadline: float) -> None:
    from ..telemetry.capture_client import retire_receiver
    from ..telemetry.receiver.process import ReceiverBusy, receiver_lock
    from ..telemetry.spool import CAPTURE_PROTOCOL

    if not (home / "telemetry").is_dir():
        return
    while True:
        try:
            with receiver_lock(home / "telemetry"):
                return
        except ReceiverBusy:
            pass
        except (OSError, RuntimeError) as exc:
            raise _Abort(f"cannot check the telemetry receiver: {exc}") from None
        result = retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL, upgrade=True)
        if result in ("not_owned", "control_invalid", "not_stale"):
            raise _Abort("the telemetry receiver was started by hand (or by an older build); stop it first")
        if time.monotonic() >= deadline:
            raise _Abort("the telemetry receiver did not stop in time")
        time.sleep(0.5)


def _take_install(install: Install, deadline: float) -> int | None:
    path = _launch.install_lock(install.checkout)
    if path is None:
        raise _Abort("the install has no lock; it cannot be upgraded in place")
    fd = open_created(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise _Abort(f"another zeta process still runs from {install.checkout}") from None
            time.sleep(0.2)


def _commit(home: Path, install: Install, journal: Journal) -> Path:
    if journal.to_sha != journal.from_sha:
        install.move(journal.from_sha, journal.to_sha)
    if journal.dependencies_changed:
        install.reinstall_tool()
    command = install.worker(home, expected_epoch=journal.from_epoch, target_epoch=journal.to_epoch)
    done = subprocess.run(command, capture_output=True, text=True, timeout=3600, check=False)
    if done.returncode != 0:
        lines = done.stderr.strip().splitlines()
        raise UpgradeError(lines[-1] if lines else f"storage transaction exited {done.returncode}")
    if _epoch(home) != journal.to_epoch or install.head() != journal.to_sha:
        raise UpgradeError("postflight: the home or the install is not at the target")
    return Path(done.stdout.strip())


def _failed_commit(home, install, journal, attempt, parked, reason, say) -> None:
    journal.backup = _new_backup(home, journal)
    try:
        unchanged = journal.backup is None and _epoch(home) == journal.from_epoch
    except lifecycle._INVALID:
        unchanged = False
    if unchanged:
        try:
            head = install.head()
            if head != journal.from_sha:
                install.move(head, journal.from_sha)
                if journal.dependencies_changed:
                    install.reinstall_tool()
        except InstallError as exc:
            reason = f"{reason}; restoring the old install failed: {exc}"
        else:
            _abort(home, install, journal, attempt, parked, reason, say)
            return
    journal.state, journal.error = "recovery_required", reason
    _step(home, journal, say, "recovery required")


def _abort(home, install, journal, attempt, parked, reason, say) -> None:
    journal.error = reason
    try:
        intact = install.head() == journal.from_sha and _epoch(home) == journal.from_epoch
    except (InstallError, *lifecycle._INVALID):
        intact = False
    if not intact:
        journal.state = "recovery_required"
        _step(home, journal, say, "recovery required")
        return
    journal.state = "aborted"
    _step(home, journal, say, f"aborted: {reason}")
    _publish(home, attempt, "aborted", parked, journal)


def _publish(home, attempt, outcome, parked, journal) -> None:
    # An abort receipt goes out even with no parked host: a host whose finish landed
    # after the last read waits for it, and reopens on the old build from it.
    if attempt is None or (outcome == "done" and not parked):
        return
    try:
        lifecycle.publish_outcome(home=home, attempt=attempt, outcome=outcome, parked=parked)
    except lifecycle._INVALID as exc:
        journal.error = f"parked hosts were not released: {exc}"
        _write_journal(home, journal)


def _finish(home: Path, journal: Journal, parked, say, timing: Timing) -> None:
    """Wait for each closed host to reopen on the outcome's build.

    A host that exited instead is started again at once in its recorded tmux slot,
    unless another host has its roots open now. One with no slot is reported with
    its resume command.
    """
    with suppress(*lifecycle._INVALID), _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records:
        _receipt.remove(records, watch.request_name(journal.attempt_id))
    sha = journal.to_sha if journal.state == "done" else journal.from_sha
    waiting: dict[int, str] = {}
    if journal.state in _TERMINAL:
        waiting = {handoff.pid: handoff.birth for handoff in parked}
        with suppress(*lifecycle._INVALID):
            waiting |= {pid: birth for pid, birth in _evidence(home, journal.attempt_id)[0] if pid not in waiting}
    journal.parked = sorted(waiting)
    known = {host["pid"]: host for host in journal.hosts}
    deadline = time.monotonic() + timing.reopen
    while waiting and time.monotonic() < deadline:
        live = _hosts(home)
        for pid, birth in list(waiting.items()):
            host = known.get(pid, {})
            if _back(host, pid, birth, sha, live):
                del waiting[pid]
                journal.reopened.append(pid)
            elif not host.get("recreated") and not _alive(pid, birth):
                if _recreate(host, pid, say):
                    deadline = max(deadline, time.monotonic() + timing.reopen)
                else:
                    del waiting[pid]  # `status` names its resume command
        time.sleep(0.2)
    _step(home, journal, say, journal.state)


def _back(host: dict, pid: int, birth: str, sha: str, live: tuple[Host, ...]) -> bool:
    """The waiting host runs `sha` again: as itself, or once started again, as its roots' new host.

    It also counts as back when it exited and other hosts have all its roots open now.
    """
    roots = set(host.get("roots", ()))
    if host.get("recreated"):
        same = bool(roots) and any(roots <= set(item.roots) and _on(item, sha) for item in live)
    else:
        same = any(item.pid == pid and item.birth == birth and _on(item, sha) for item in live)
    others = {root for item in live if item.pid != pid for root in item.roots}
    return same or bool(roots) and roots <= others and not _alive(pid, birth)


def _on(host: Host, sha: str) -> bool:
    return host.build is not None and host.build.sha == sha


def _recreate(host: dict, pid: int, say) -> bool:
    """Start a host that exited in its recorded tmux slot; False when it has none."""
    pane = host.get("pane")
    if pane is None or not host.get("roots") or not _pane.recreate(pane):
        return False
    host["recreated"] = True  # in its journal host entry, which older builds keep opaque
    say(f"{host['surface']} pid {pid} exited; started it again in its tmux slot")
    return True


def _failures(home: Path, attempt_id: str) -> list[str]:
    """What each host's `.failed.json` says: the reopen step that fell back to an ordinary launch."""
    found = []
    with suppress(*lifecycle._INVALID), _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records:
        for name in sorted(os.listdir(records)):
            if name.startswith(attempt_id + ".") and name.endswith(_fallback.FAILED):
                with suppress(*lifecycle._INVALID):
                    raw = _receipt.read(records, name)
                    found.append(f"pid {int(raw['pid'])} reopened as an ordinary launch after "
                                 f"{raw['stage']} failed: {raw['error']}: {raw['message']}")
    return found


def _settle(home: Path, install: Install, say) -> None:
    """Under the home lock: close out an attempt whose coordinator stopped."""
    journal = _read_journal(home)
    if journal is None or journal.state in _TERMINAL:
        return
    attempt = None if journal.attempt is None else lifecycle._decode_attempt(journal.attempt)
    # No new host may drain into this attempt: it ends here, before its `drain_until`.
    with suppress(*lifecycle._INVALID), _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records:
        _receipt.remove(records, watch.request_name(journal.attempt_id))
    _, parked, _ = _evidence(home, journal.attempt_id)
    parked = tuple(parked.values())
    try:
        head, epoch = install.head(), _epoch(home)
    except (InstallError, *lifecycle._INVALID) as exc:
        raise UpgradeError(f"cannot check the earlier attempt: {exc}") from None
    journal.backup = _new_backup(home, journal)
    changed = journal.backup is not None
    # Done needs the target's storage transaction, which publishes the backup last before
    # its advance: a code-only target with no backup may still miss its tool reinstall.
    if head == journal.to_sha and epoch == journal.to_epoch and changed:
        journal.state, journal.error = "done", "confirmed after its coordinator stopped"
        _publish(home, attempt, "done", parked, journal)
    elif head == journal.from_sha and epoch == journal.from_epoch and (
            journal.state == "recovery_required" or not changed):
        # Nothing changed, or recovery restored the old install and the backup.
        journal.state = "aborted"
        journal.error = "restored" if changed else journal.error or "its coordinator stopped before any change"
        _publish(home, attempt, "aborted", parked, journal)
    else:
        # A backup appeared, so the migration may have started: only a restore settles it.
        journal.state = "recovery_required"
        _write_journal(home, journal)
        raise UpgradeError("an earlier upgrade needs recovery: see `zeta upgrade status`")
    _step(home, journal, say, f"earlier attempt {journal.attempt_id[:8]} {journal.state}")


# -- status ----------------------------------------------------------------------------------------

def status(home: Path) -> dict:
    home = _canonical(home)
    if (problem := _home_problem(home)) is not None:
        raise UpgradeError(problem)
    journal = _read_journal(home)
    running = _running(home)
    if journal is None:
        return {"state": "none", "running": running, "attempt": None, "steps": []}
    state = journal.state
    if state not in _TERMINAL and state != "recovery_required" and not running:
        state = "interrupted"
    journal.backup = _new_backup(home, journal)
    view = {key: getattr(journal, key) for key in (
        "attempt_id", "step", "from_sha", "to_sha", "from_epoch", "to_epoch", "backup", "error",
        "reopened", "parked", "updated")}
    view["hosts"] = [{key: value for key, value in host.items() if key not in ("pane", "recreated")}
                     for host in journal.hosts]
    view["recreated"] = [host["pid"] for host in journal.hosts if host.get("recreated")]
    view["failed"] = _failures(home, journal.attempt_id)
    log = home / "run" / "upgrade" / APPLY_LOG
    view["log"] = str(log) if log.is_file() else None
    return {"state": state, "running": running, "attempt": view, "steps": _steps(home, journal, state)}


def _steps(home: Path, journal: Journal, state: str) -> list[str]:
    roots = [(host["surface"], root) for host in journal.hosts for root in host["roots"]]
    resume = [f"zeta --resume {root}" if surface == "tui" else f"resume {root} from your serve client"
              for surface, root in roots]
    if state == "interrupted" and journal.state == "draining":
        return ["the coordinator stopped before changing anything",
                "run `zeta upgrade apply` to release parked sessions, or resume them:", *resume]
    if state in ("interrupted", "recovery_required"):
        copy = "cp -c -R" if sys.platform == "darwin" else "cp -a"
        steps = ["stop every zeta process that uses this home"]
        if journal.backup is not None:
            from ._backup import WORK_AREAS

            failed = f"{home}.failed-{journal.attempt_id[:8]}"
            steps.append(f"mv {home} {failed} && {copy} {journal.backup}/home {home}")
            # The backup holds the store only: agent work areas move back unchanged.
            steps += [f"mv {failed}/{name} {home}/{name}" for name in WORK_AREAS if (home / name).exists()]
        steps.append(f"git -C {journal.checkout} reset --keep {journal.from_sha}")
        if journal.dependencies_changed:
            steps.append(f"uv tool install --force --editable {journal.checkout}")
        steps += ["run `zeta upgrade apply` to verify the restored state and clear this fence",
                  "then resume:", *resume]
        return steps
    # Only a host that closed for this attempt can be missing; one that never closed still runs.
    missing = [(host["surface"], root) for host in journal.hosts
               if host["pid"] in journal.parked and host["pid"] not in journal.reopened for root in host["roots"]]
    if state in _TERMINAL and missing:
        return ["some hosts did not reopen; resume them:",
                *(f"zeta --resume {root}" if surface == "tui" else f"resume {root} from your serve client"
                  for surface, root in missing)]
    return []


# Detaches the coordinator from the host that asked: that host drains, parks, and execs,
# so it could never reap the coordinator. This short-lived parent exits at once instead.
_DETACH = "import subprocess, sys; subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, start_new_session=True)"


def spawn_apply(home: Path, target: str) -> None:
    """Start a detached coordinator for a reviewed plan; it outlives the host that asked.

    Its output goes to `run/upgrade/apply.log`, which `status` names. Worker thread only.
    """
    home = _canonical(home)
    with _receipt.home_dir(home) as (fd, _), _receipt.records(fd, create=True) as records:
        log = open_created(APPLY_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                           dir_fd=records)
    try:
        subprocess.run(
            [sys.executable, "-I", "-S", "-c", _DETACH,
             sys.executable, "-m", "zeta.cli.upgrade.command", "apply", "--target", target],
            env={**os.environ, "ZETA_HOME": str(home)}, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            close_fds=True, timeout=60, check=True,
        )
    except subprocess.SubprocessError as exc:
        raise UpgradeError(f"could not start the upgrade coordinator: {exc}") from None
    finally:
        os.close(log)


def render(value: dict) -> str:
    return json.dumps(value, indent=2, sort_keys=True)
