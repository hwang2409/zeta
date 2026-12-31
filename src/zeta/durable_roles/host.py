"""The one root-open path for every host surface: TUI, serve and the resident.

`open_root` decides, per root, whether it is a role's current root (host it
through the role claim), a root that handed its role on (refuse), or a plain
session. A foreground open of a role that another process hosts takes it over
once when the holder is provably releasable: a serve over its Unix socket
(`role_release`), or a resident proved by its health record (SIGTERM). Any
other holder gives `role_busy` naming it. All of it is synchronous and runs
off the event loop.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.session_execution import execution_owner_state, session_owner_address
from ..core.session_files import SessionError, require_off_loop_lock, session_directory
from ..project_errors import ProjectRegistryBusyError, ProjectRegistryError
from ..storage_format import StorageFeature, feature_enabled
from . import RoleBusy, RoleConflict, RoleError, RoleRecord, read_roles
from ._validation import check_id, resolve_role
from .records import RoleRef

if TYPE_CHECKING:
    from ..accounts.home import AccountHomes
    from ..core.session import OpenedSession, SessionManager
    from ..project_registry import ProjectRegistry
    from ..runtime.role_resume import RoleSwitch
    from ..watch.effects import WatchEffects

# The serve requester's wait for a released close, and the resident's wait for its lease.
ROLE_RELEASE_TIMEOUT = 30.0
# Slightly above serve's 30 s release bound, so its `role_busy` reply still arrives.
_SOCKET_TIMEOUT = 31.0
_MAX_REPLY = 1 << 20


class RoleRootSuperseded(RoleError):
    """This root handed its role to a newer root; its history stays readable."""

    def __init__(self, root_id: str, role_id: str, current_root: str) -> None:
        self.root_id = root_id
        self.role_id = role_id
        self.current_root = current_root
        super().__init__(
            f"role_root_superseded: session {root_id} handed role {role_id} to session {current_root}; "
            f"open the role with `zeta --role {role_id}`, read this history with "
            f"`zeta session export {root_id}` or serve `session_history_read`"
        )


class RoleHeld(RoleBusy):
    """`role_busy` with the holder this host could not take over."""

    def __init__(self, role_id: str, holder: str, retry_after_ms: int | None = None) -> None:
        self.role_id = role_id
        self.holder = holder
        self.retry_after_ms = retry_after_ms
        super().__init__(f"role_busy: role {role_id} is hosted by {holder}")


@dataclass(frozen=True, slots=True)
class TookOver:
    surface: str
    pid: int

    def notice(self, role_id: str) -> str:
        return f"took over role {role_id} from {self.surface} pid {self.pid}"


def host_permit(_root: str, _ref: RoleRef | None) -> bool:
    """The local host principal owns the home and so every root of a project.

    `open_roots` and `resolve_refs` still check that each root and item
    belongs to the role's project, so this grants nothing across projects.
    """
    return True


@dataclass(frozen=True, slots=True)
class _Found:
    project_id: str
    record: RoleRecord
    current: bool


def _lookup(manager: SessionManager, root_id: str) -> _Found | None:
    registry = manager.project_registry
    if registry is None or not feature_enabled(registry._storage_lease.observed_epoch, StorageFeature.PROJECT_LOCKS):
        return None
    metadata = manager.read_metadata(root_id)
    if metadata.project_id is None or metadata.parent_session_id is not None:
        return None
    try:
        roles = read_roles(registry, metadata.project_id)
    except ProjectRegistryBusyError:
        raise
    except ProjectRegistryError:
        # A missing project or an unavailable registry holds no role; a corrupt role document still fails closed.
        return None
    for record in roles.values():
        if record.current_root == root_id:
            return _Found(metadata.project_id, record, True)
    for record in roles.values():
        handoff = record.handoff
        if root_id in {handoff.source_root, handoff.previous_root} or any(
            ref.source_root == root_id for ref in handoff.refs
        ):
            return _Found(metadata.project_id, record, False)
    return None


def role_of_root(manager: SessionManager, root_id: str) -> tuple[str, RoleRecord] | None:
    """(project, role) when `root_id` is a role's current root. Call off-loop."""
    found = _lookup(manager, root_id)
    return (found.project_id, found.record) if found is not None and found.current else None


def unhosted_role_notices(manager: SessionManager, project_id: str | None, own_root: str | None) -> tuple[str, ...]:
    """One line per role of the project with live lanes and no host. Reads only; call off-loop.

    A TUI never hosts another role: it names the command that does.
    """
    registry = manager.project_registry
    if project_id is None or registry is None:
        return ()
    try:
        if not feature_enabled(registry._storage_lease.observed_epoch, StorageFeature.PROJECT_LOCKS):
            return ()
        roles = read_roles(registry, project_id)
    except (RoleError, OSError, ProjectRegistryError):
        # A best-effort notice: a missing project or an unavailable registry shows none.
        return ()
    return tuple(
        f"role {record.label} has live lanes and no host: zeta --role {record.name or record.role_id}"
        for record in live_lane_roles(roles)
        if record.current_root != own_root and not root_owned(manager.sessions_dir, record.current_root)
    )


def root_owned(sessions: Path, root: str) -> bool:
    """Does any process hold `root`'s execution lease? A probe only: it takes no claim."""
    try:
        with session_directory(sessions, root, lifetime=True) as (_, fd):
            return execution_owner_state(fd) is not None
    except (OSError, SessionError):
        return False


# How often a host checks the role document for an outside change (lane commit, switch).
ROLE_DOC_SCAN_INTERVAL = 15.0


class RoleDocScan:
    """Has the project's role document changed since the last call? Identity and `mtime_ns` only.

    A commit replaces the file (new inode) and every write changes its mtime, so
    a reader rereads the document only when this says so. Sync; call off-loop.
    """

    def __init__(self, registry: ProjectRegistry, project_id: str) -> None:
        self._path = registry.root / project_id / "durable_roles.json"
        self._seen: tuple[int, int, int] | None | bool = False

    def changed(self) -> bool:
        try:
            info = os.stat(self._path, follow_symlinks=False)
            seen: tuple[int, int, int] | None = (info.st_dev, info.st_ino, info.st_mtime_ns)
        except FileNotFoundError:
            seen = None
        changed, self._seen = seen != self._seen, seen
        return changed

    @property
    def present(self) -> bool:
        """The document existed at the last `changed()`."""
        return self._seen not in (None, False)


def live_lane_roles(roles: dict[str, RoleRecord]) -> tuple[RoleRecord, ...]:
    """Roles with a live or queued lead, in role order: the ones a host must keep running."""
    return tuple(
        record for record in sorted(roles.values(), key=lambda item: item.role_id)
        if any(lane.lead is not None or lane.queue for lane in record.lanes)
    )


@dataclass(frozen=True, slots=True)
class RoleTarget:
    """A role open resolved to its root: the current root, or a staged successor with its switch."""

    project_id: str
    role_id: str
    root_id: str
    switch: RoleSwitch | None


def open_root(
    manager: SessionManager, root_id: str, *, foreground: bool, effects: WatchEffects | None = None,
    homes: AccountHomes | None = None, target: RoleTarget | None = None,
) -> OpenedSession:
    """Open `root_id` for this host. Sync; call off-loop.

    `target` (from `role_target`) names the role explicitly, which a staged
    successor needs. Raises `RoleRootSuperseded` for a root that handed its
    role on and `RoleHeld` when the role's host cannot be taken over.
    """
    require_off_loop_lock("root open", RoleError)
    if target is not None:
        if target.root_id != root_id:
            raise RoleConflict("role target changed")
        return _open_role(manager, target, foreground, effects, homes)
    found = _lookup(manager, root_id)
    if found is None:
        opened = manager.open(root_id)
        try:
            # A switch may have made this root current between the read and the lease.
            found = _lookup(manager, root_id)
        except BaseException:
            opened.store.close()
            raise
        if found is None:
            return opened
        opened.store.close()
    if not found.current:
        raise RoleRootSuperseded(root_id, found.record.role_id, found.record.current_root)
    target = RoleTarget(found.project_id, found.record.role_id, root_id, None)
    return _open_role(manager, target, foreground, effects, homes)


def role_target(
    manager: SessionManager, project_id: str, role: str, *, new: bool, cwd: str | None = None,
    switch_id: str | None = None, launch: tuple[str | None, str | None] = (None, None),
) -> RoleTarget:
    """Resolve a role open: its current root, or (`new`) stage a fresh root that takes it over.

    `role` is a role name or a 32-hex id (`resolve_role`); a `new` open by name stores the name.

    `new` is not idempotent: a replay after a lane commit returns `role_conflict`.
    An unknown role with `new` adopts the fresh root, on the host's `launch`
    (provider, model) or else the home settings'. Sync; call off-loop.
    """
    from ..runtime.role_resume import RoleSwitch

    require_off_loop_lock("role open", RoleError)
    role_id, name = resolve_role(role)
    registry = manager.project_registry
    if registry is None:
        raise RoleError("role project registry unavailable")
    expected = read_roles(registry, project_id).get(role_id)
    if not new:
        if expected is None:
            raise RoleError(f"role {role} does not exist; start it with --new")
        return RoleTarget(project_id, role_id, expected.current_root, None)
    if switch_id is None:
        switch_id = _hex(project_id, role_id, str(0 if expected is None else expected.generation))
    check_id(switch_id)
    root = _hex(project_id, role_id, switch_id)
    if expected is not None and expected.handoff.switch_id == switch_id and expected.current_root == root:
        # A replay of a committed switch opens the root it made current.
        return RoleTarget(project_id, role_id, root, None)
    _stage_root(manager, root, project_id, expected, cwd, launch)
    refs = () if expected is None else _carried_refs(manager, expected)
    return RoleTarget(project_id, role_id, root, RoleSwitch(expected, switch_id, refs, name))


def _hex(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:32]


def _stage_root(
    manager: SessionManager, root: str, project_id: str, expected: RoleRecord | None, cwd: str | None,
    launch: tuple[str | None, str | None],
) -> None:
    if (manager.sessions_dir / root).exists():
        return
    if expected is not None:
        previous = manager.read_metadata(expected.current_root)
        provider, model, cwd = previous.provider, previous.model, previous.cwd
    else:
        from ..config.settings import load_settings

        settings = load_settings(home=manager.home).settings
        provider, model = launch[0] or settings.provider, launch[1] or settings.model
    if not provider or not model:
        raise RoleError("a new role root needs a configured provider and model")
    manager.create(
        provider=provider, model=model, cwd=cwd, project_id=project_id, auto_project=False, _session_id=root,
    ).store.close()


def _carried_refs(manager: SessionManager, expected: RoleRecord) -> tuple[RoleRef, ...]:
    """The predecessor's references plus the old root's top-level child runs."""
    carried = [ref for ref in expected.handoff.refs if ref.kind != "watch_transfer"]
    old = expected.current_root
    agents = manager.sessions_dir / old / "agents"
    with suppress(OSError):
        for entry in sorted(agents.iterdir(), key=lambda path: path.name):
            if not entry.name.isdigit() or not (entry / "agent_lifecycle.json").is_file():
                continue
            ref = RoleRef("child", old, f"{old}:{int(entry.name)}")
            if ref not in carried:
                carried.append(ref)
    return tuple(carried)


def _open_role(
    manager: SessionManager, target: RoleTarget, foreground: bool, effects: WatchEffects | None,
    homes: AccountHomes | None,
) -> OpenedSession:
    from ..runtime.role_resume import RoleResume

    role_id = target.role_id
    resume = RoleResume(target.project_id, role_id, target.root_id, host_permit, target.switch, effects)
    took_over = None
    for attempt in range(2):
        try:
            opened = resume.open(manager, homes)
        except RoleHeld:
            raise
        except RoleBusy:
            registry = manager.project_registry
            assert registry is not None
            record = read_roles(registry, target.project_id).get(role_id)
            if record is None:
                raise RoleConflict("role changed") from None
            holder = _holder(manager.sessions_dir, record.current_root)
            if attempt or not foreground or holder is None:
                label = "another process" if holder is None else f"{holder[0]} pid {holder[1]}"
                raise RoleHeld(role_id, label) from None
            took_over = _take_over(manager.home, role_id, record.current_root, holder)
            continue
        return opened if took_over is None else replace(opened, took_over=took_over)
    raise AssertionError("unreachable")


def _holder(sessions: Path, root: str) -> tuple[str, int, str | None] | None:
    """(surface, pid, serve socket) of another process holding `root`'s lease, or None."""
    try:
        with session_directory(sessions, root, lifetime=True) as (_, fd):
            if execution_owner_state(fd) != "external":
                return None
            owner = session_owner_address(fd)
    except (OSError, SessionError):
        return None
    if owner is None or owner[0] is None:
        return None
    return owner[0], owner[1], owner[2]


def role_holder(sessions: Path, root: str) -> str | None:
    """`<surface> pid <N>` of another process hosting `root`, or None. Call off-loop."""
    holder = _holder(sessions, root)
    return None if holder is None else f"{holder[0]} pid {holder[1]}"


def _take_over(home: Path, role_id: str, root: str, holder: tuple[str, int, str | None]) -> TookOver:
    surface, pid, control = holder
    if surface == "serve":
        # A lease from before serves recorded their socket names the default one.
        _request_release(Path(control) if control else home / "run" / "serve.sock", role_id, root, pid)
    elif surface == "headless" and _resident_proved(home, root, pid):
        os.kill(pid, signal.SIGTERM)
        _wait_lease_free(home / "sessions", root)
    else:
        # A TUI, a `zeta -p` run, a child or a recovery opener is never signalled.
        raise RoleHeld(role_id, f"{surface} pid {pid}")
    return TookOver(surface, pid)


def _resident_proved(home: Path, root: str, pid: int) -> bool:
    from ..resident.health import (
        ResidentHealthError,
        _live_resident_lease_matches,
        read_resident_health,
    )

    try:
        health = read_resident_health(home, root)
    except (ResidentHealthError, OSError, ValueError):
        return False
    if health.process["pid"] != pid:
        return False
    try:
        home_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return False
    try:
        return _live_resident_lease_matches(home_fd, root, pid)
    finally:
        os.close(home_fd)


def _wait_lease_free(sessions: Path, root: str) -> None:
    deadline = time.monotonic() + ROLE_RELEASE_TIMEOUT
    while _holder(sessions, root) is not None and time.monotonic() < deadline:
        time.sleep(0.05)


def _request_release(control: Path, role_id: str, root: str, pid: int) -> None:
    """Ask the hosting serve to retire this role's root; wait as its reply says, then return."""
    try:
        reply = _release_call(control, role_id, root, pid)
    except (OSError, ValueError):
        raise RoleHeld(role_id, f"serve pid {pid}") from None
    error = reply.get("error")
    if error is None and reply.get("result") == {"released": True}:
        return
    data = error.get("data") if isinstance(error, dict) else None
    data = data if isinstance(data, dict) else {}
    holder = data.get("holder") if isinstance(data.get("holder"), str) else f"serve pid {pid}"
    retry = data.get("retry_after_ms")
    if data.get("code") == "role_busy" and type(retry) is int and 0 < retry <= ROLE_RELEASE_TIMEOUT * 1000:
        # The close is still running; it always finishes. Retry the claim once after it.
        time.sleep(retry / 1000)
        return
    raise RoleHeld(role_id, holder)


def _release_call(path: Path, role_id: str, root: str, pid: int) -> dict:
    from ..server.diagnostics import unix_peer_pid

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(_SOCKET_TIMEOUT)
        # A home deep enough to pass the AF_UNIX length limit may link a shorter socket path.
        client.connect(os.path.realpath(path))
        if unix_peer_pid(client) != pid:
            # Another serve answers on that path: only the lease holder may release the root.
            raise ValueError("the serve on that socket does not hold the role")
        reader = client.makefile("rb")
        hello = _rpc(client, reader, 1, "hello", {
            "protocol_version": "1.0", "client_version": "1.2", "features": ["multi_controller", "durable_roles_v1"],
        })
        if (hello.get("error") or {}).get("code") == -32001:
            # A legacy controller holds serve's controller slot: a client is attached.
            return {"error": {"data": {"code": "role_busy", "holder": "serve client"}}}
        features = ((hello.get("result") or {}).get("capabilities") or {}).get("features") or ()
        if "durable_roles_v1" not in features:
            raise ValueError("serve does not support role release")
        return _rpc(client, reader, 2, "role_release", {"role_id": role_id, "root_id": root})


def _rpc(client: socket.socket, reader, request_id: int, method: str, params: dict) -> dict:
    frame = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
    client.sendall(json.dumps(frame, separators=(",", ":")).encode() + b"\n")
    while True:
        line = reader.readline(_MAX_REPLY)
        if not line:
            raise ValueError("serve closed the connection")
        value = json.loads(line)
        if isinstance(value, dict) and value.get("id") == request_id:
            return value


__all__ = [
    "ROLE_DOC_SCAN_INTERVAL", "ROLE_RELEASE_TIMEOUT", "RoleDocScan", "RoleHeld", "RoleRootSuperseded", "RoleTarget", "TookOver", "host_permit",
    "live_lane_roles", "open_root", "role_holder", "role_of_root", "role_target", "root_owned",
    "unhosted_role_notices",
]
