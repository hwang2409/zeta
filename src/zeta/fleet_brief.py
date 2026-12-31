"""`/brief` and `fleet.brief`: a deterministic fleet view of one session, read from snapshots only.

The root's child board (`zeta.fleet_board.read_board`) is the typed source: every
descendant run with its lifecycle, open questions, hold, issue, and CI facts.
`read_fleet_brief` merges it with the viewed store's direct-child lifecycle read
(this process's run ownership and indexed child updates) and each run's lifecycle
record (description, agent type, progress and finish times) into a typed, bounded,
read-only `FleetBrief`. `render_brief` turns that projection into the `/brief`
text; `read_fleet_brief_page` pages the same merge as `fleet.brief` JSON.

The read uses the board, the children's lifecycle records and owner leases, one
capture of the parent store's child markers and indexed child updates, and one
walk of the open attention queues. It never opens a child store and never calls a
provider, so it answers when the provider fails. It does file reads and advances
the board: run it off the event loop. A board that is not current is shown as
incomplete, never as complete.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from dataclasses import astuple, dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any, Literal

from .attention_decisions import compact_age, open_attention_counts
from .core.agent_state import LoadedAgentLifecycle, read_agent_lifecycle_state
from .core.child_runs import (
    NONTERMINAL_AGENT_STATES,
    marker_supports_recovery,
    project_agent_status,
    read_agent_status,
    unreadable_agent_status,
)
from .core.session import read_session_metadata, validate_session_id
from .core.session_execution import execution_owner_state
from .core.session_files import (
    SessionError,
    child_directory,
    descend_directory,
    session_root,
)
from .core.store import ConversationStore
from .fleet.presence import FleetAddress, read_root_presence
from .fleet_board import (
    ADVANCE_SECONDS,
    BOARD_PAGE_LIMIT,
    LOCK_SECONDS,
    BoardCursor,
    BoardStatus,
    ChildBoardEntry,
    CiCheckState,
    CiSnapshot,
    Hold,
    Question,
    SourceWatermark,
    read_board,
)
from .machine_identity import ensure_machine_id
from .read_page import InvalidParams, TooLarge

LINE_MAX = 160
LIVE_SHOWN = 50
FINISHED_SHOWN = 10
# One `/brief` reads at most this many board pages (each advances the board a
# bounded step) within ``BRIEF_SECONDS`` in total; a page that is not current
# restarts from the first page, and a spent budget reads PARTIAL.
BOARD_READS = 8
BRIEF_SECONDS = 3.0
# A `fleet.brief` page holds one of serve's shared read workers: it waits only
# briefly for another reader and advances a short step, else reads PARTIAL.
SERVE_LOCK_WAIT = 0.1
SERVE_ADVANCE_SECONDS = 0.25
_HEX_ID = re.compile(r"[0-9a-f]{32}\Z")
_CURSOR_VERSION = 1
_MAX_CURSOR_CHARS = 4096

type DetailKind = Literal["update", "reason", "result", "step"]


@dataclass(frozen=True, slots=True)
class AttentionCounts:
    """Open attention of one project queue, by what it asks of the user.

    ``elsewhere`` counts items that need action in other projects' queues.
    """

    action: int
    fyi: int
    broken: int
    elsewhere: int


@dataclass(frozen=True, slots=True)
class ChildBrief:
    """One direct child. Text fields are one line, without controls, at most ``LINE_MAX``.

    ``live`` means the durable state is not terminal. ``recovery_unknown`` means
    no process owns that live child and restart recovery may still resume it:
    its state and update are the last ones it wrote, not current activity.
    """

    handle: str
    state: str
    live: bool
    recovery_unknown: bool
    report_status: str | None
    agent_type: str
    description: str
    last_progress_at: str | None
    seconds_since_progress: float | None
    finished_at: str | None
    detail_kind: DetailKind | None
    detail: str | None
    # Board facts. ``depth`` 1 is a direct child of the viewed session.
    depth: int
    questions: tuple[Question, ...]
    questions_truncated: bool
    hold: Hold | None
    issue: str | None
    ci: CiSnapshot | None  # the newest PR observation; None means no CI evidence yet
    incomplete: frozenset[str]


@dataclass(frozen=True, slots=True)
class FleetBrief:
    """A bounded projection: every live child up to ``LIVE_SHOWN``, then the
    ``FINISHED_SHOWN`` newest finished ones; ``state_counts`` counts all.

    ``board`` is the child board's status; only CURRENT lists nested runs and
    board facts completely. ``board_truncated`` means more runs than one brief reads.
    """

    children: tuple[ChildBrief, ...]
    state_counts: tuple[tuple[str, int], ...]
    live_omitted: int
    finished_omitted: int
    attention: AttentionCounts | None
    board: BoardStatus
    board_truncated: bool
    nested: int

    @property
    def total(self) -> int:
        return sum(count for _state, count in self.state_counts)


def _one_line(text: str) -> str:
    """The first nonblank line, without terminal controls, cut to ``LINE_MAX``."""
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    line = "".join(char if char.isprintable() else " " for char in line)
    return line if len(line) <= LINE_MAX else line[: LINE_MAX - 1] + "…"


def _detail(child: Mapping[str, Any], live: bool) -> tuple[DetailKind | None, str | None]:
    update = child.get("latest_update")
    if live and type(update) is str and update.strip():
        return "update", _one_line(update.removeprefix(f"child {child['handle']} "))
    reason = child.get("reason")
    if type(reason) is str and reason:
        return "reason", _one_line(reason)
    result = child.get("final_result")
    if not live and type(result) is str and result.strip():
        return "result", _one_line(result)
    step = child.get("current_step")
    if live and type(step) is str and step:
        return "step", _one_line(step)
    return None, None


def _child_brief(child: Mapping[str, Any], entry: ChildBoardEntry | None, depth: int) -> ChildBrief:
    """The one merge: lifecycle fields from ``child`` (an `agent_status` row), board facts from ``entry``."""
    live = child["state"] in NONTERMINAL_AGENT_STATES
    kind, detail = _detail(child, live)
    report = child.get("report_status")
    if report is None and entry is not None and entry.lifecycle is not None:
        report = entry.lifecycle.report_status
    progress = child.get("last_progress_at")
    seconds = child.get("seconds_since_progress")
    finished = child.get("finished_at")
    return ChildBrief(
        handle=str(child["handle"]),
        state=str(child["state"]),
        live=live,
        recovery_unknown=child.get("recovery_unknown") is True,
        report_status=report if type(report) is str else None,
        agent_type=_one_line(str(child.get("agent_type") or "")),
        description=_one_line(str(child.get("description") or "")),
        last_progress_at=progress if type(progress) is str else None,
        seconds_since_progress=float(seconds) if type(seconds) in (int, float) else None,
        finished_at=finished if type(finished) is str else None,
        detail_kind=kind,
        detail=detail,
        depth=depth,
        questions=entry.questions if entry else (),
        questions_truncated=entry.questions_truncated if entry else False,
        hold=entry.hold if entry else None,
        issue=entry.issue.kind if entry and entry.issue else None,
        ci=max(entry.ci, key=lambda snapshot: snapshot.generation) if entry and entry.ci else None,
        incomplete=entry.incomplete if entry else frozenset(),
    )


@dataclass(frozen=True, slots=True)
class _ParentSnapshot:
    """The parent store's child facts, captured once per read.

    ``read_agent_status`` reads these attributes; one capture keeps the marker
    copy to one per read instead of one per child.
    """

    session_dir: Path
    directory_fd: int
    receipts: tuple[tuple[str, str], ...]
    markers: Mapping[str, Any]
    report_statuses: Mapping[str, str]
    latest_updates: Mapping[str, str]

    @classmethod
    def of(cls, store: ConversationStore) -> _ParentSnapshot:
        return cls(
            store.session_dir, store.directory_fd, tuple(store.active_agent_receipts()),
            store.agent_children(), store.agent_report_statuses(), store.agent_latest_updates(),
        )

    def active_agent_receipts(self) -> tuple[tuple[str, str], ...]:
        return self.receipts

    def agent_children(self) -> Mapping[str, Any]:
        return self.markers

    def agent_report_statuses(self) -> Mapping[str, str]:
        return self.report_statuses

    def agent_latest_updates(self) -> Mapping[str, str]:
        return self.latest_updates


def _read_lifecycle_file(parent: _ParentSnapshot, child_path: Path) -> tuple[object, str | None]:
    """Read one child's lifecycle record and owner lease, and nothing else.

    ``read_child_lifecycle`` would open an ownerless recoverable child's store
    (a transcript load) to decide whether it is suspended; this read reports
    that case as unknown instead.
    """
    with ExitStack() as cleanup:
        directory_fd = parent.directory_fd
        for component in child_path.relative_to(parent.session_dir.absolute()).parts:
            directory_fd = cleanup.enter_context(child_directory(directory_fd, component))
        result = read_agent_lifecycle_state(directory_fd, child_path / "agent_lifecycle.json")
        return result, execution_owner_state(directory_fd)


def _with_final_result(lifecycle: object, handle: str, **fields: object) -> dict:
    """Project one child as `agent_status <handle>` does, so a finished child keeps its latest result."""
    return project_agent_status(lifecycle, handle, **{**fields, "requested_handle": handle})


def _read_children(store: ConversationStore, running_handles: frozenset[str]) -> list[dict[str, Any]]:
    parent = _ParentSnapshot.of(store)
    recoverable = frozenset(
        marker["child_instance_id"] for marker in parent.markers.values()
        if type(marker) is dict and type(marker.get("child_instance_id")) is str
        and marker_supports_recovery(marker)
    )
    owners: dict[str, str | None] = {}

    def read(snapshot: _ParentSnapshot, child_path: Path) -> tuple[object, str | None]:
        result, owner = _read_lifecycle_file(snapshot, child_path)
        if isinstance(result, LoadedAgentLifecycle) and type(handle := result.value.get("handle")) is str:
            owners[handle] = owner
        return result, owner

    # A recoverable orphan is not "lost": restart recovery may still suspend it.
    children = read_agent_status(
        parent, running_handles=running_handles | recoverable,
        read_lifecycle=read, project_status=_with_final_result,
    )
    for child in children:
        handle = child["handle"]
        if (
            handle in recoverable and handle not in running_handles
            and owners.get(handle, "owned") in {None, "recovery"}
            and child["state"] in NONTERMINAL_AGENT_STATES - {"suspended"}
        ):
            child["recovery_unknown"] = True
    return children


def _tree_key(child: ChildBrief) -> tuple[int, ...]:
    """Run ids are ``<root>:<n>:<m>...``: numeric order puts each run right after its spawner."""
    return tuple(int(part) if part.isdigit() else -1 for part in child.handle.split(":")[1:])


def project_fleet_brief(
    children: Iterable[ChildBrief], attention: AttentionCounts | None,
    *, board: BoardStatus, board_truncated: bool = False,
) -> FleetBrief:
    """Bound and order merged runs: live ones in tree order first, then the newest finished."""
    briefs = list(children)
    live = sorted((child for child in briefs if child.live), key=_tree_key)
    done = sorted((child for child in briefs if not child.live), key=lambda child: child.finished_at or "", reverse=True)
    return FleetBrief(
        children=(*live[:LIVE_SHOWN], *done[:FINISHED_SHOWN]),
        state_counts=tuple(sorted(Counter(child.state for child in briefs).items())),
        live_omitted=max(0, len(live) - LIVE_SHOWN),
        finished_omitted=max(0, len(done) - FINISHED_SHOWN),
        attention=attention,
        board=board,
        board_truncated=board_truncated,
        nested=sum(child.depth > 1 for child in briefs),
    )


def _board_view(session_dir: Path) -> tuple[Path, str]:
    """The root board that holds ``session_dir``'s runs, and the run id it is viewed as."""
    root = session_dir.absolute()
    while root.parent.name == "agents":
        root = root.parent.parent
    return root, child_run_id_for_path(root, session_dir) or root.name


def _board_entries(root_dir: Path, view_id: str) -> tuple[BoardStatus, list[ChildBoardEntry], bool]:
    """Every board run under ``view_id`` from one board snapshot, within ``BOARD_READS`` page reads
    and ``BRIEF_SECONDS`` in total.

    A page that is not current breaks the snapshot: drop what was read and start
    again, so the result never mixes two snapshots. Returns status, runs, and
    whether more runs remain than the reads covered.
    """
    entries: list[ChildBoardEntry] = []
    cursor: BoardCursor | None = None
    status = BoardStatus.PARTIAL
    deadline = monotonic() + BRIEF_SECONDS
    for _ in range(BOARD_READS):
        if (left := deadline - monotonic()) <= 0:
            return BoardStatus.PARTIAL, [], False
        page = read_board(
            root_dir, cursor=cursor, lock_wait=min(LOCK_SECONDS, left), advance_seconds=min(ADVANCE_SECONDS, left),
        )
        status = page.status
        if status is BoardStatus.UNAVAILABLE:
            return status, [], False
        if status is not BoardStatus.CURRENT:
            entries, cursor = [], None
            continue
        entries += (entry for entry in page.children if entry.child_instance_id.startswith(view_id + ":"))
        if page.next_cursor is None:
            return status, entries, False
        cursor = page.next_cursor
    return status, entries if status is BoardStatus.CURRENT else [], status is BoardStatus.CURRENT


def _board_row(directory_fd: int, view_id: str, entry: ChildBoardEntry) -> dict[str, Any]:
    """An `agent_status` row for a board run that is not a direct child: its own lifecycle record
    for description and times, with the board's lifecycle state and lease ownership."""
    handle = entry.child_instance_id
    components = tuple(part for segment in handle[len(view_id) + 1:].split(":") for part in ("agents", segment))
    try:
        with descend_directory(directory_fd, components) as fd:
            result = read_agent_lifecycle_state(fd, Path(*components, "agent_lifecycle.json"))
        if isinstance(result, LoadedAgentLifecycle):
            row = _with_final_result(result.value, handle, notifications=())
        else:
            row = unreadable_agent_status(handle, reason=getattr(result, "reason", "missing lifecycle record"))
    except (OSError, SessionError, ValueError, TypeError):
        row = unreadable_agent_status(handle, reason="could not read child state")
    life = entry.lifecycle
    if life is not None:
        live = life.state in NONTERMINAL_AGENT_STATES
        row.update(state=life.state, report_status=life.report_status, recovery_unknown=live and life.owned is False)
        if live:
            row.pop("reason", None)  # an unreadable record's reason is not the run's outcome
    return row


def _merge(
    directory_fd: int, view_id: str, rows: list[dict[str, Any]], entries: Iterable[ChildBoardEntry],
) -> list[ChildBrief]:
    """Direct-child rows keep their process-aware state; board runs without a row read their own record."""
    board = {entry.child_instance_id: entry for entry in entries}
    depth = view_id.count(":")
    merged = [_child_brief(row, board.pop(str(row["handle"]), None), 1) for row in rows]
    merged += (
        _child_brief(_board_row(directory_fd, view_id, entry), entry, entry.child_instance_id.count(":") - depth)
        for entry in board.values()
    )
    return merged


def read_fleet_brief(
    store: ConversationStore,
    *,
    running_handles: frozenset[str],
    home: Path | None,
    root_session_id: str,
) -> FleetBrief:
    """Project every run under ``store`` and the root session's open attention counts.

    ``running_handles`` are the runs this process drives; ``home`` None skips attention.
    """
    attention = None if home is None else AttentionCounts(*open_attention_counts(home, root_session_id))
    rows = _read_children(store, running_handles)
    root_dir, view_id = _board_view(store.session_dir)
    status, entries, truncated = _board_entries(root_dir, view_id)
    return project_fleet_brief(
        _merge(store.directory_fd, view_id, rows, entries), attention, board=status, board_truncated=truncated,
    )


def _age(stamp: str | None, now: datetime | None) -> str:
    age = compact_age(stamp, now=now) if stamp is not None else "unknown age"
    return "at unknown time" if age == "unknown age" else f"{age} ago"


_FAILED_CHECKS = frozenset({CiCheckState.FAILED, CiCheckState.CANCELED})
_WAITING_CHECKS = frozenset({CiCheckState.QUEUED, CiCheckState.PENDING})
_BOARD_GAP = "questions, holds, issues, CI and nested runs may be missing"


def ci_state(snapshot: CiSnapshot) -> Literal["superseded", "unknown", "failed", "pending", "passed"]:
    """One word for a PR observation: a failed or canceled check fails it, then any waiting check."""
    states = {check.state for check in snapshot.checks}
    if snapshot.superseded:
        return "superseded"
    if not states:
        return "unknown"
    if states & _FAILED_CHECKS:
        return "failed"
    return "pending" if states & _WAITING_CHECKS else "passed"


def _board_lines(child: ChildBrief) -> Iterable[str]:
    if child.questions:
        pending = sum(question.pending is True for question in child.questions)
        unknown = len(child.questions) - pending
        text = f"{pending} pending" + (f", {unknown} unconfirmed" if unknown else "")
        yield f"    question: {text}" + (" (more not shown)" if child.questions_truncated else "")
    if (hold := child.hold) is not None:
        text = hold.kind + (f" until {_one_line(hold.until)}" if hold.until else "")
        if hold.automatic_recovery is not None:
            text += "; recovers automatically" if hold.automatic_recovery else "; no automatic recovery"
        yield f"    hold: {text}" + ("" if hold.active else " (not confirmed by the run)")
    if child.issue is not None:
        yield f"    issue: {child.issue}"
    if (ci := child.ci) is not None:
        scope = ci.scope
        counts = Counter(check.state.value for check in ci.checks)
        tally = ", ".join(f"{count} {state}" for state, count in sorted(counts.items()))
        head = f"{scope.expected_head[:12]} (head now {ci.observed_head[:12]})" if ci.superseded else scope.expected_head[:12]
        yield f"    ci: {scope.repository}#{scope.pr_number} {head} {ci_state(ci)}" + (f" ({tally})" if tally else "")
    if child.incomplete:
        yield "    incomplete: " + ", ".join(sorted(child.incomplete))


def render_brief(
    view: str, brief: FleetBrief, *, attention_scope: str = "project queue", now: datetime | None = None,
) -> str:
    """The `/brief` text. ``attention_scope`` names whose queue the counts are:
    a child view shows its root session's project queue, labeled as such."""
    summary = ", ".join(f"{count} {state}" for state, count in brief.state_counts)
    nested = f" ({brief.nested} nested)" if brief.nested else ""
    lines = [f"brief · {view} · {brief.total} children{nested}" + (f": {summary}" if summary else "")]
    if brief.board is not BoardStatus.CURRENT:
        lines.append(f"board · {brief.board.value} (incomplete): {_BOARD_GAP}")
    elif brief.board_truncated:
        lines.append(f"board · incomplete: more runs than one brief reads; {_BOARD_GAP}")
    counts = brief.attention
    if counts is None:
        lines.append(f"attention · {attention_scope}: unavailable")
    else:
        parts = [f"{counts.action} need action", f"{counts.fyi} FYI"]
        if counts.broken:
            parts.append(f"{counts.broken} broken")
        if counts.elsewhere:
            parts.append(f"{counts.elsewhere} need action in other projects")
        lines.append(f"attention · {attention_scope}: " + " · ".join(parts))
    for child in brief.children:
        age = (
            f"progress {_age(child.last_progress_at, now)}" if child.live
            else f"finished {_age(child.finished_at, now)}"
        )
        state = f"{child.state}/{child.report_status}" if child.report_status and not child.live else child.state
        lines.append(f"  {child.handle}  {state}  {age}  [{child.agent_type}] {child.description}")
        if child.recovery_unknown:
            lines.append("    owner: none; recovery state unknown (last written state shown)")
        if child.detail is not None:
            lines.append(f"    {child.detail_kind}: {child.detail}")
        lines += _board_lines(child)
    if brief.live_omitted:
        lines.append(f"  +{brief.live_omitted} more live children not shown")
    if brief.finished_omitted:
        lines.append(f"  +{brief.finished_omitted} older finished children not shown")
    return "\n".join(lines)


def child_run_id_for_path(root_dir: Path, path: Path) -> str | None:
    """Name the run at ``<root>/agents/<n>/agents/<m>...`` as ``<root id>:<n>:<m>``, or None.

    Child store ids are parent-local numbers, so only the full run id names one child.
    """
    try:
        parts = path.absolute().relative_to(root_dir.absolute()).parts
    except ValueError:
        return None
    if not parts or len(parts) % 2 or any(part != "agents" for part in parts[::2]):
        return None
    return ":".join((root_dir.name, *parts[1::2]))


class FleetRemoteRoot(Exception):
    """The address names a root on another machine; only that machine's serve reads it."""


def parse_root_address(value: object) -> FleetAddress:
    """The exact closed ``address`` object that ``fleet.list`` returns, for a top-level root."""
    if not isinstance(value, Mapping) or set(value) != {"machine_id", "session_id", "activation_id", "execution_epoch"}:
        raise InvalidParams("root must be the exact fleet.list address")
    hex_ids = (value["machine_id"], value["activation_id"], value["execution_epoch"])
    session_id = value["session_id"]
    if any(type(item) is not str or _HEX_ID.match(item) is None for item in hex_ids) or (
        type(session_id) is not str or not 0 < len(session_id) <= 240 or ":" in session_id
    ):
        raise InvalidParams("invalid root address")
    try:
        validate_session_id(session_id)
    except SessionError:
        raise InvalidParams("invalid root address") from None
    return FleetAddress(**value)


def _encode_cursor(session_id: str, cursor: BoardCursor) -> str:
    text = json.dumps(
        [_CURSOR_VERSION, session_id, cursor.after_child, cursor.revision, list(astuple(cursor.watermark))],
        separators=(",", ":"),
    )
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def _decode_cursor(value: object, session_id: str) -> BoardCursor | None:
    """A cursor names one root's board snapshot; a stale one reads as a partial page."""
    if value is None:
        return None
    try:
        if type(value) is not str or not 0 < len(value) <= _MAX_CURSOR_CHARS:
            raise ValueError
        version, root, after, revision, mark = json.loads(base64.urlsafe_b64decode(value + "=" * (-len(value) % 4)))
        if version != _CURSOR_VERSION or root != session_id or type(after) is not str or type(revision) is not str:
            raise ValueError
        kinds = (int, (str, type(None)), str, (str, type(None)), int, int, int, int, int)
        if type(mark) is not list or len(mark) != len(kinds) or not all(
            isinstance(item, kind) and type(item) is not bool for item, kind in zip(mark, kinds, strict=True)
        ):
            raise ValueError
    except (binascii.Error, UnicodeDecodeError, ValueError, TypeError):
        raise InvalidParams("invalid cursor") from None
    return BoardCursor(SourceWatermark(*mark), after, revision)


def _child_wire(child: ChildBrief) -> dict[str, Any]:
    hold, ci = child.hold, child.ci
    return {
        "child_instance_id": child.handle, "depth": child.depth, "state": child.state, "live": child.live,
        "report_status": child.report_status, "recovery_unknown": child.recovery_unknown,
        "agent_type": child.agent_type, "description": child.description,
        "last_progress_at": child.last_progress_at, "finished_at": child.finished_at,
        "detail_kind": child.detail_kind, "detail": child.detail,
        "questions": [{"question_id": q.question_id, "pending": q.pending} for q in child.questions],
        "questions_truncated": child.questions_truncated,
        "hold": None if hold is None else {
            "kind": hold.kind, "active": hold.active, "until": hold.until,
            "automatic_recovery": hold.automatic_recovery,
        },
        "issue": child.issue,
        "ci": None if ci is None else {
            "repository": ci.scope.repository, "pr_number": ci.scope.pr_number,
            "expected_head": ci.scope.expected_head, "observed_head": ci.observed_head,
            "state": ci_state(ci),
            "checks": dict(sorted(Counter(check.state.value for check in ci.checks).items())),
        },
        "incomplete": sorted(child.incomplete),
    }


def read_fleet_brief_page(
    home: Path, params: Mapping[str, Any], fits: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    """One ``fleet.brief`` page: one board page of the root's runs, merged with their records.

    ``current_address`` is the root's live activation from fleet presence (None when
    no process runs it); ``stale_address`` is true when it is not ``root``.

    Off the event loop. Raises ``InvalidParams``, ``FleetRemoteRoot``,
    ``SessionNotFoundError``, ``FleetPresenceError``, or ``TooLarge``; no model call
    and no transcript read.
    """
    root = parse_root_address(params.get("root"))
    limit = params.get("limit", BOARD_PAGE_LIMIT)
    if type(limit) is not int or not 1 <= limit <= BOARD_PAGE_LIMIT:
        raise InvalidParams(f"limit must be an integer between 1 and {BOARD_PAGE_LIMIT}")
    cursor = _decode_cursor(params.get("cursor"), root.session_id)
    machine_id = ensure_machine_id(home)
    if root.machine_id != machine_id:
        raise FleetRemoteRoot(root.machine_id)
    sessions = home / "sessions"
    read_session_metadata(sessions, root.session_id)
    page = read_board(
        sessions / root.session_id, cursor=cursor, limit=limit,
        lock_wait=SERVE_LOCK_WAIT, advance_seconds=SERVE_ADVANCE_SECONDS,
    )
    with session_root(sessions) as sessions_fd, child_directory(sessions_fd, root.session_id) as root_fd:
        children = _merge(root_fd, root.session_id, [], page.children)
    attention = open_attention_counts(home, root.session_id)
    live = read_root_presence(home, root.session_id)
    current = page.status is BoardStatus.CURRENT
    mark = page.watermark
    result = {
        "machine_id": machine_id,
        "root": root.to_wire(),
        "current_address": None if live is None else live.address.to_wire(),
        "stale_address": live is None or live.address != root,
        "board_status": page.status.value,
        "incomplete": not current or any(child.incomplete for child in children),
        "watermark": None if mark is None else {"sequence": mark.sequence, "row_id": mark.row_id},
        "attention": dict(zip(("action", "fyi", "broken", "elsewhere"), attention, strict=True)),
        "children": [_child_wire(child) for child in children],
        "next_cursor": None if page.next_cursor is None else _encode_cursor(root.session_id, page.next_cursor),
    }
    if not fits(result):
        raise TooLarge("brief page does not fit one frame")
    return result


__all__ = [
    "AttentionCounts", "ChildBrief", "FleetBrief", "FleetRemoteRoot", "child_run_id_for_path", "ci_state",
    "parse_root_address", "project_fleet_brief", "read_fleet_brief", "read_fleet_brief_page", "render_brief",
]
