"""The open project attention queue and its decision views."""

from __future__ import annotations

import os
import stat
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .attention_records import (
    AttentionRecord,
    AttentionStore,
    Broken,
    Loaded,
    Missing,
    state_attention_slots,
)
from .core.session import SessionMetadata, read_session_metadata
from .core.session_execution import (
    OwnerHint,
    SessionExecutionLease,
    live_execution_owner_state,
)
from .core.session_files import SessionError, child_directory, session_root
from .project_errors import ProjectRegistryError
from .project_registry import ProjectRegistry
from .runtime.project_registry_state import (
    ProjectRegistryState,
    available_project_registry,
)
from .storage_format import verify

if TYPE_CHECKING:
    from .attention_replies import AttentionReplies


@dataclass(frozen=True, slots=True)
class DecisionItem:
    session_id: str
    project_id: str | None
    project_name: str
    record: AttentionRecord | Broken
    other_project: bool = False

    @property
    def is_fyi(self) -> bool:
        return isinstance(self.record, AttentionRecord) and not self.record.requires_action


@dataclass(frozen=True, slots=True)
class ProjectAttentionItem:
    session_id: str
    record: AttentionRecord | Broken

    @property
    def is_fyi(self) -> bool:
        return isinstance(self.record, AttentionRecord) and not self.record.requires_action


@dataclass(frozen=True, slots=True)
class ProjectAttentionPage:
    items: tuple[ProjectAttentionItem, ...]
    total: int
    action_required_total: int
    info_total: int
    next_offset: int


def attention_owners(
    home: Path, project_id: str | None, *, unassigned_session: str | None = None,
) -> Iterator[tuple[SessionMetadata, Path]]:
    """Find top-level owners with an attention store, live or dead."""
    sessions = home / "sessions"
    try:
        entries = (sessions / unassigned_session,) if unassigned_session else tuple(sessions.iterdir())
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return
    for session_dir in entries:
        # Most sessions have never created attention; skip their metadata reads.
        if not (session_dir / "attention").is_dir():
            continue
        sid = session_dir.name
        try:
            metadata = read_session_metadata(sessions, sid)
        except (OSError, SessionError, ValueError):
            continue
        if _owner_selected(metadata, project_id, unassigned_session):
            yield metadata, session_dir


def _owner_selected(
    metadata: SessionMetadata, project_id: str | None, unassigned_session: str | None
) -> bool:
    owner_project = metadata.project_id
    return not (
        metadata.parent_session_id is not None
        or (project_id is not None and owner_project != project_id)
        or (unassigned_session is not None and (
            owner_project is not None or metadata.session_id != unassigned_session
        ))
    )


@dataclass(frozen=True, slots=True)
class OwnerRecords:
    """One top-level attention owner with every record it stores."""

    metadata: SessionMetadata
    session_dir: Path
    records: tuple[AttentionRecord | Broken, ...]


def read_attention_owners(home: Path) -> tuple[OwnerRecords, ...]:
    """Walk every top-level owner and its records once, for views that filter one walk."""
    owners = []
    epoch = None
    for metadata, session_dir in attention_owners(Path(home), None):
        try:
            if epoch is None:
                epoch = verify(home).writer_epoch
            records = AttentionStore(session_dir, writer_epoch=epoch).list()
        except (OSError, ValueError):
            continue
        owners.append(OwnerRecords(metadata, session_dir, records))
    return tuple(owners)


def _owner_records(
    project_id: str | None,
    unassigned_session: str | None,
    owners: tuple[OwnerRecords, ...],
) -> Iterator[OwnerRecords]:
    return (
        owner for owner in owners
        if _owner_selected(owner.metadata, project_id, unassigned_session)
    )


def _belongs_to_owner(record: AttentionRecord, owner: SessionMetadata) -> bool:
    return record.project_id == owner.project_id and record.session_id == owner.session_id


@dataclass(frozen=True, slots=True)
class ItemOwner:
    """A top-level session of the project queue that stores the item; `record` is None when broken."""

    metadata: SessionMetadata
    session_dir: Path
    record: AttentionRecord | None

    @property
    def session_id(self) -> str:
        return self.metadata.session_id

    @property
    def owns(self) -> bool:
        return (
            self.record is not None
            and self.record.project_id == self.metadata.project_id
            and self.record.session_id == self.metadata.session_id
        )


def item_owners(
    home: Path,
    project_id: str,
    attention_id: str,
    *,
    owners: tuple[tuple[SessionMetadata, Path], ...] | None = None,
) -> tuple[ItemOwner, ...]:
    """The one owner lookup for an attention id: every queue session that stores it.

    `owners` reuses one `attention_owners` walk across several ids.
    """
    epoch = verify(home).writer_epoch
    found = []
    for metadata, session_dir in owners if owners is not None else attention_owners(home, project_id):
        try:
            record = AttentionStore(session_dir, writer_epoch=epoch).get(attention_id)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            record = None
        found.append(ItemOwner(metadata, session_dir, record))
    return tuple(found)


def foreign_owner(
    home: Path,
    project_id: str,
    current_session: str,
    attention_id: str,
    *,
    owners: tuple[tuple[SessionMetadata, Path], ...] | None = None,
) -> tuple[ItemOwner, ...]:
    """Other queue sessions that own the item; a broken or misowned record raises ValueError."""
    matches = tuple(
        owner for owner in item_owners(home, project_id, attention_id, owners=owners)
        if owner.session_id != current_session
    )
    for owner in matches:
        if owner.record is None:
            raise ValueError(f"attention record {attention_id} in session {owner.session_id} is broken")
        if not owner.owns:
            raise ValueError("attention record ownership does not match its project")
    return matches


@contextmanager
def dead_owner(
    home: Path, owner_id: str, *, registry_state: ProjectRegistryState | None = None
) -> Iterator[AttentionReplies]:
    """Hold a dead owner's recovery lease around its reply owner; a live owner raises SessionOwnedError."""
    from .attention_replies import AttentionReplies

    with session_root(home / "sessions") as root_fd, child_directory(root_fd, owner_id) as directory_fd:
        lease = SessionExecutionLease.acquire(
            directory_fd,
            session_id=owner_id,
            owner=OwnerHint("headless"),
            recovery=True,
            require_unowned=True,
            home=home,
        )
        try:
            yield AttentionReplies(home, owner_id, registry_state=registry_state)
        finally:
            lease.close()


def owner_state(home: Path, owner_id: str) -> str | None:
    """Probe the owner's lease without waiting: "owned", "recovery", "external", or None when unheld.

    A history refill of a closed session is not a live owner: it reads None.
    """
    with session_root(home / "sessions") as root_fd, child_directory(root_fd, owner_id) as directory_fd:
        return live_execution_owner_state(directory_fd)


def live_item_owner(home: Path, project_id: str, attention_id: str) -> str | None:
    """Name the session that owns an open item of the project queue, only while that session is live.

    A dead owner, one being recovered, an unknown item, or several owners give None.
    """
    owners = [
        owner.session_id for owner in item_owners(home, project_id, attention_id)
        if owner.owns and owner.record is not None and owner.record.status == "open"
    ]
    if len(owners) != 1:
        return None
    try:
        state = owner_state(home, owners[0])
    except (OSError, SessionError):
        return None
    return owners[0] if state in {"owned", "external"} else None


def session_attention_counts(sessions: Path, owner: SessionMetadata, epoch: int) -> tuple[int, int]:
    """Return stored slots and the session's open action count in one store walk."""
    session_dir = sessions / owner.session_id
    store = AttentionStore(session_dir, writer_epoch=epoch)
    stored = action_required = 0
    for attention_id in state_attention_slots(session_dir):
        stored += 1
        if owner.parent_session_id is None:
            state = store.record_state(attention_id)
            if (isinstance(state, Loaded) and _belongs_to_owner(state.value, owner)
                and state.value.status == "open" and state.value.requires_action
            ):
                action_required += 1
    return stored, action_required


def open_attention_items(
    home: Path,
    project_id: str | None,
    *,
    unassigned_session: str | None = None,
    epoch: int | None = None,
    include_auto_ack: bool = False,
    owners: tuple[OwnerRecords, ...] | None = None,
) -> Iterator[ProjectAttentionItem]:
    """Read validated open records, optionally including auto-acked FYIs.

    Without a project, serve reads all queues; an unassigned interactive session
    instead reads only its own records. `owners` filters one shared
    `read_attention_owners` walk instead of reading the store again.
    """
    def shown(record: AttentionRecord | Broken, metadata: SessionMetadata) -> bool:
        return isinstance(record, Broken) or (
            _belongs_to_owner(record, metadata)
            and (record.status == "open" or (include_auto_ack and record.auto_acknowledged))
        )

    if owners is not None:
        for owner in _owner_records(project_id, unassigned_session, owners):
            for record in owner.records:
                if shown(record, owner.metadata):
                    yield ProjectAttentionItem(owner.metadata.session_id, record)
        return
    for metadata, session_dir in attention_owners(home, project_id, unassigned_session=unassigned_session):
        try:
            if epoch is None:
                epoch = verify(home).writer_epoch
            records = AttentionStore(session_dir, writer_epoch=epoch).list()
        except (OSError, ValueError):
            continue
        for record in records:
            if shown(record, metadata):
                yield ProjectAttentionItem(metadata.session_id, record)


def open_project_attention(
    home: Path, project_id: str, *, offset: int = 0, limit: int = 100, fyi: bool = False
) -> ProjectAttentionPage:
    """Read open attention from every top-level session in one project."""
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if type(limit) is not int or limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")
    rows: list[ProjectAttentionItem] = []
    actions = info = broken = 0
    for item in open_attention_items(Path(home), project_id):
        record = item.record
        if isinstance(record, Broken):
            broken += 1
        else:
            actions += record.requires_action
            info += not record.requires_action
        if item.is_fyi == fyi:
            rows.append(item)
    rows.sort(
        key=lambda item: (
            item.record.created_at if isinstance(item.record, AttentionRecord) else "",
            item.session_id,
            item.record.id,
        )
    )
    return ProjectAttentionPage(
        tuple(rows[offset : offset + limit]), actions + info + broken, actions, info,
        offset + limit if offset + limit < len(rows) else 0,
    )


def compact_age(created_at: str, *, now: datetime | None = None) -> str:
    current = now or datetime.now(UTC)
    try:
        seconds = max(0, int((current - datetime.fromisoformat(created_at)).total_seconds()))
    except ValueError:
        return "unknown age"
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m"
    hours = minutes // 60
    if hours < 24:
        return f"{hours}h"
    return f"{hours // 24}d"


def _project_names(registry: ProjectRegistry | None) -> dict[str, str]:
    if registry is None:
        return {}
    try:
        projects = registry.list_projects()
    except (OSError, ProjectRegistryError):
        return {}
    return {project.project_id: project.name for project in projects}


def _decision_item(
    session_id: str, record: AttentionRecord | Broken, names: dict[str, str], *, other_project: bool = False
) -> DecisionItem:
    if isinstance(record, Broken):
        return DecisionItem(session_id, None, "Unassigned", record)
    return DecisionItem(
        session_id,
        record.project_id,
        names.get(record.project_id or "", "Unassigned"),
        record,
        other_project,
    )


def _decision_sort_key(item: DecisionItem) -> tuple[bool, str, str, bool, str]:
    group = (item.project_name, item.project_id or "") if item.other_project else ("", "")
    record = item.record
    if isinstance(record, Broken):
        return item.other_project, *group, True, record.path
    return item.other_project, *group, not record.requires_action, record.created_at


def open_decisions(
    home: Path,
    session_id: str,
    registry_state: ProjectRegistryState | None = None,
    *,
    owners: tuple[OwnerRecords, ...] | None = None,
) -> tuple[DecisionItem, ...]:
    """Show the viewed project's queue and auto-acked FYIs, then other projects' open decisions.

    `owners` is one `read_attention_owners` walk shared with `closed_by_reply`.
    """
    home = Path(home)
    try:
        project_id = read_session_metadata(home / "sessions", session_id).project_id
    except (OSError, SessionError, ValueError):
        return ()
    state = registry_state or available_project_registry(home / "projects")
    names = _project_names(state.registry)
    items = (
        _decision_item(item.session_id, item.record, names)
        for item in open_attention_items(
            home, project_id, unassigned_session=session_id if project_id is None else None,
            include_auto_ack=True, owners=owners,
        )
    )
    # A decision only the user can make stalls its project with no signal elsewhere.
    elsewhere = (
        _decision_item(item.session_id, item.record, names, other_project=True)
        for item in open_attention_items(home, None, owners=owners)
        if isinstance(item.record, AttentionRecord)
        and item.record.requires_action
        and item.record.project_id not in (None, project_id)
    )
    return tuple(sorted((*items, *elsewhere), key=_decision_sort_key))


@dataclass(frozen=True, slots=True)
class _QueueFacts:
    """What counting needs from one queue: its broken records and the
    (project, session, requires_action) of each record whose status is open."""

    broken: int
    open: tuple[tuple[str | None, str, bool], ...]


_QUEUE_FACTS: dict[Path, tuple[dict[str, tuple[int, ...]], _QueueFacts]] = {}
_QUEUE_FACTS_LOCK = threading.Lock()


def _queue_stamps(session_dir: Path) -> dict[str, tuple[int, ...]]:
    """Map each record file name to its stamp, in directory order with no sort.

    Records are replaced by rename and repaired by rewrite, so an add, removal,
    replacement, or in-place repair changes the map.
    """
    directory = session_dir / "attention"
    if session_dir.is_symlink() or directory.is_symlink():
        raise ValueError("unsafe attention directory")
    stamps: dict[str, tuple[int, ...]] = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            if Path(entry.name).suffix == ".json":
                info = entry.stat(follow_symlinks=False)
                stamps[entry.name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return stamps


def _queue_facts(session_dir: Path, epoch: int) -> _QueueFacts:
    """Read one queue's facts, reusing the last complete read while no record file changed.

    The stamped names are the entire inventory. A missing or unreadable slot
    makes this read uncacheable: the failure can clear without a stamp change.
    """
    stamps = _queue_stamps(session_dir)
    with _QUEUE_FACTS_LOCK:
        cached = _QUEUE_FACTS.get(session_dir)
    if cached is not None and cached[0] == stamps:
        return cached[1]
    broken = 0
    complete = True
    open_records = []
    store = AttentionStore(session_dir, writer_epoch=epoch)
    for name in stamps:
        state = store.record_file_state(name)
        if isinstance(state, Missing):
            complete = False
        elif isinstance(state, Broken):
            broken += 1
            if state.reason == "unreadable":
                complete = False
        elif (record := state.value).status == "open":
            open_records.append((record.project_id, record.session_id, record.requires_action))
    facts = _QueueFacts(broken, tuple(open_records))
    if complete:
        with _QUEUE_FACTS_LOCK:
            _QUEUE_FACTS[session_dir] = (stamps, facts)
    return facts


def open_attention_counts(home: Path, session_id: str) -> tuple[int, int, int, int]:
    """Count the open items `open_decisions` lists, in one walk, with no item list or sort.

    Auto-acknowledged FYIs are listed but not counted, as in the decisions badge.
    Returns the viewed queue's open action, FYI, and broken counts, and the open
    items that need action in other projects' queues. Each queue's record facts
    are reused until one of its record files changes, so repeated polls do not
    re-read closed history.
    """
    home = Path(home)
    try:
        project_id = read_session_metadata(home / "sessions", session_id).project_id
        epoch = verify(home).writer_epoch
    except (OSError, SessionError, ValueError):
        return 0, 0, 0, 0
    action = fyi = broken = elsewhere = 0
    for metadata, session_dir in attention_owners(home, None):
        own = metadata.project_id == project_id and (
            project_id is not None or metadata.session_id == session_id
        )
        try:
            facts = _queue_facts(session_dir, epoch)
        except (OSError, ValueError):
            continue
        broken += facts.broken if own else 0
        for record_project, record_session, requires_action in facts.open:
            if record_project != metadata.project_id or record_session != metadata.session_id:
                continue
            if own:
                action += requires_action
                fyi += not requires_action
            elif requires_action and record_project not in (None, project_id):
                elsewhere += 1
    return action, fyi, broken, elsewhere


CLOSED_DAYS = 7
CLOSED_LIMIT = 20


def closed_by_reply(
    home: Path,
    session_id: str,
    *,
    limit: int = CLOSED_LIMIT,
    now: datetime | None = None,
    owners: tuple[OwnerRecords, ...] | None = None,
) -> tuple[ProjectAttentionItem, ...]:
    """Items of the viewed project's queue closed by a reply in the last 7 days, newest first."""
    home = Path(home)
    try:
        project_id = read_session_metadata(home / "sessions", session_id).project_id
    except (OSError, SessionError, ValueError):
        return ()
    cutoff = (now or datetime.now(UTC)).timestamp() - CLOSED_DAYS * 86_400
    epoch = verify(home).writer_epoch
    rows = []
    unassigned = session_id if project_id is None else None
    if owners is None:
        owners = []
        for metadata, session_dir in attention_owners(home, project_id, unassigned_session=unassigned):
            try:
                owners.append(OwnerRecords(
                    metadata, session_dir, AttentionStore(session_dir, writer_epoch=epoch).list()
                ))
            except (OSError, ValueError):
                continue
    for owner in _owner_records(project_id, unassigned, tuple(owners)):
        metadata = owner.metadata
        for record in owner.records:
            if (
                isinstance(record, AttentionRecord)
                and record.resolved_by is not None
                and record.session_id == metadata.session_id
                and _timestamp(record.resolved_at) >= cutoff
            ):
                rows.append(ProjectAttentionItem(metadata.session_id, record))
    rows.sort(key=lambda item: _timestamp(item.record.resolved_at), reverse=True)
    return tuple(rows[:limit])


# A stamp written this close to the time it was taken may hide a later write
# with the same timestamp (coarse clocks), so it never proves "unchanged".
RACY_WINDOW_NS = 2_000_000_000
# Reuse is bounded: out-of-band writers that keep directory stamps, and the
# 7-day closed cutoff, are at most this stale.
FULL_SCAN_BACKSTOP = 60.0


@dataclass(frozen=True, slots=True)
class DecisionsStamp:
    """Stat stamps of every input of one decisions scan, taken before the scan."""

    key: tuple[object, ...]
    settled: bool


def decisions_scan_stamp(
    home: Path, session_id: str, *, now_ns: int | None = None
) -> DecisionsStamp | None:
    """Stat the scan inputs without reading them; None when stats cannot prove reuse.

    Every zeta writer of these inputs publishes by temp file plus rename (or
    unlinks), so each write changes a stamped directory. The key covers the
    storage manifest, the projects directory and records, the viewed session's
    meta, and each root's attention/, attention/staged/ and meta. The sessions
    directory needs no stamp: the key names every entry.
    """
    home = Path(home)
    sessions = home / "sessions"
    paths = [home / "storage-format.json", home / "projects", sessions / session_id / "meta.json"]
    try:
        projects = sorted(os.listdir(home / "projects"))
    except (FileNotFoundError, NotADirectoryError):
        projects = []
    except OSError:
        return None
    paths.extend(home / "projects" / name / "project.json" for name in projects)
    try:
        entries = sorted(os.listdir(sessions))
    except (FileNotFoundError, NotADirectoryError):
        entries = []
    except OSError:
        return None
    key: list[object] = []
    newest = 0

    def stamp(path: Path) -> os.stat_result | None:
        nonlocal newest
        try:
            info = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            key.append((str(path), None))
            return None
        if stat.S_ISLNK(info.st_mode):
            raise _Unprovable
        key.append((str(path), stat.S_IFMT(info.st_mode), info.st_dev, info.st_ino, info.st_size,
                    info.st_mtime_ns, info.st_ctime_ns))
        newest = max(newest, info.st_mtime_ns)
        return info

    try:
        for path in paths:
            stamp(path)
        for name in entries:
            attention = stamp(sessions / name / "attention")
            if attention is not None and stat.S_ISDIR(attention.st_mode):
                stamp(sessions / name / "attention" / "staged")
                stamp(sessions / name / "meta.json")
    except _Unprovable:
        return None
    except OSError:
        return None
    taken = time.time_ns() if now_ns is None else now_ns
    return DecisionsStamp(tuple(key), newest < taken - RACY_WINDOW_NS)


class _Unprovable(Exception):
    """A symlink's own stamp does not follow its target."""


class DecisionsScanGate:
    """Remember the stamp taken before the last full scan; prove a poll can skip the next one."""

    def __init__(self) -> None:
        self._last: tuple[DecisionsStamp, float] | None = None

    def record(self, stamp: DecisionsStamp | None, *, now: float) -> None:
        self._last = None if stamp is None else (stamp, now)

    def clear(self) -> None:
        self._last = None

    def reusable(self, stamp: DecisionsStamp | None, *, now: float) -> bool:
        last = self._last
        return (
            stamp is not None
            and last is not None
            and last[0].settled
            and last[0].key == stamp.key
            and 0 <= now - last[1] < FULL_SCAN_BACKSTOP
        )


def _timestamp(value: str | None) -> float:
    try:
        return datetime.fromisoformat(value or "").timestamp()
    except ValueError:
        return 0.0


def reply_origin(via: str, from_project: str, from_session: str, project_id: str | None) -> str:
    """Name a reply's sender; the item's own project is left out."""
    if via == "relay":
        return f"relay {from_project}/{from_session[:8]}"
    if from_project == project_id:
        return f"agent session {from_session[:8]}"
    return f"agent {from_project}/{from_session[:8]}"


def unverified_reply_lines(record: AttentionRecord, *, now: datetime | None = None) -> tuple[str, ...]:
    """One line per reply that named the item but could not close it."""
    return tuple(
        f"unverified reply: {reply_origin(item.via, item.from_project, item.from_session, record.project_id)} · "
        f"message {item.message_id[:8]} · {compact_age(item.received_at, now=now)}"
        for item in record.unverified_replies
    )


def closed_reply_line(item: ProjectAttentionItem, *, now: datetime | None = None) -> str:
    record = item.record
    assert isinstance(record, AttentionRecord) and record.resolved_by is not None
    return (
        f"{compact_age(record.resolved_at or '', now=now)} · session {record.resolved_by.from_session[:8]} · "
        f"message {record.resolved_by.message_id[:8]} · {record.title}"
    )


def format_closed_decisions(items: tuple[ProjectAttentionItem, ...]) -> str:
    if not items:
        return f"no items closed by a reply in the last {CLOSED_DAYS} days"
    return "\n".join(
        [f"closed by reply (last {CLOSED_DAYS} days):"]
        + [f"  {item.record.id} {closed_reply_line(item)}" for item in items]
    )


def format_open_decisions(
    items: tuple[DecisionItem, ...], *, fyi: bool | None, forms: tuple[dict, ...] = (),
) -> str:
    if fyi is not None:
        items = tuple(item for item in items if item.is_fyi == fyi)
    else:
        items = tuple(
            item for item in items
            if isinstance(item.record, Broken) or not item.record.auto_acknowledged
        )
    if not items and not forms:
        return "no FYI items" if fyi else "no open attention items"
    lines = ["FYI items:" if fyi else "open attention items:"]
    for form in forms:
        expiry = datetime.fromtimestamp(form["expires_at"], UTC).isoformat(timespec="seconds")
        lines.append(f"  {form['id']} [server form] {form['server']} · {form['tool']} (expires {expiry})")
    for index, item in enumerate(items):
        if item.other_project and not (index and items[index - 1].other_project):
            lines.append("open decisions in other projects:")
        record = item.record
        if isinstance(record, Broken):
            lines.append(f"  {record.id} [broken] {record.path}: {record.reason}")
            continue
        lines.append(f"  {record.id} [{record.kind}] {record.title} [{item.project_name} · {item.session_id[:8]}]")
        lines.extend(f"    {line}" for line in unverified_reply_lines(record))
    return "\n".join(lines)


__all__ = ["DecisionItem", "open_attention_counts", "open_decisions"]
