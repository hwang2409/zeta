"""`/brief`: a deterministic fleet view of one session, read from snapshots only.

`read_fleet_brief` projects one session's direct children and its project's
open attention counts into a typed, bounded, read-only `FleetBrief`.
`render_brief` turns that projection into the `/brief` text; other consumers
read the projection, not the text.

The read uses the children's lifecycle records and owner leases, one capture
of the parent store's child markers and indexed child updates, and one walk of
the open attention queues. It never reads a transcript, never opens a child
store, and never calls a provider, so it answers when the provider fails. It
does file reads: run it off the event loop.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from .attention_decisions import compact_age, open_attention_counts
from .core.agent_state import LoadedAgentLifecycle, read_agent_lifecycle_state
from .core.child_runs import (
    NONTERMINAL_AGENT_STATES,
    marker_supports_recovery,
    project_agent_status,
    read_agent_status,
)
from .core.session_execution import execution_owner_state
from .core.session_files import child_directory
from .core.store import ConversationStore

LINE_MAX = 160
LIVE_SHOWN = 50
FINISHED_SHOWN = 10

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


@dataclass(frozen=True, slots=True)
class FleetBrief:
    """A bounded projection: every live child up to ``LIVE_SHOWN``, then the
    ``FINISHED_SHOWN`` newest finished ones; ``state_counts`` counts all."""

    children: tuple[ChildBrief, ...]
    state_counts: tuple[tuple[str, int], ...]
    live_omitted: int
    finished_omitted: int
    attention: AttentionCounts | None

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


def _child_brief(child: Mapping[str, Any]) -> ChildBrief:
    live = child["state"] in NONTERMINAL_AGENT_STATES
    kind, detail = _detail(child, live)
    report = child.get("report_status")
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


def project_fleet_brief(
    children: list[Mapping[str, Any]], attention: AttentionCounts | None
) -> FleetBrief:
    """Bound and order `agent_status`-shaped child rows: live first, then newest finished."""
    briefs = [_child_brief(child) for child in children]
    live = [child for child in briefs if child.live]
    done = sorted((child for child in briefs if not child.live), key=lambda child: child.finished_at or "", reverse=True)
    return FleetBrief(
        children=(*live[:LIVE_SHOWN], *done[:FINISHED_SHOWN]),
        state_counts=tuple(sorted(Counter(child.state for child in briefs).items())),
        live_omitted=max(0, len(live) - LIVE_SHOWN),
        finished_omitted=max(0, len(done) - FINISHED_SHOWN),
        attention=attention,
    )


def read_fleet_brief(
    store: ConversationStore,
    *,
    running_handles: frozenset[str],
    home: Path | None,
    root_session_id: str,
) -> FleetBrief:
    """Project ``store``'s direct children and the root session's open attention counts.

    ``running_handles`` are the runs this process drives; ``home`` None skips attention.
    """
    attention = None if home is None else AttentionCounts(*open_attention_counts(home, root_session_id))
    return project_fleet_brief(_read_children(store, running_handles), attention)


def _age(stamp: str | None, now: datetime | None) -> str:
    age = compact_age(stamp, now=now) if stamp is not None else "unknown age"
    return "at unknown time" if age == "unknown age" else f"{age} ago"


def render_brief(
    view: str, brief: FleetBrief, *, attention_scope: str = "project queue", now: datetime | None = None,
) -> str:
    """The `/brief` text. ``attention_scope`` names whose queue the counts are:
    a child view shows its root session's project queue, labeled as such."""
    summary = ", ".join(f"{count} {state}" for state, count in brief.state_counts)
    lines = [f"brief · {view} · {brief.total} children" + (f": {summary}" if summary else "")]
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


__all__ = [
    "AttentionCounts", "ChildBrief", "FleetBrief", "child_run_id_for_path",
    "project_fleet_brief", "read_fleet_brief", "render_brief",
]
