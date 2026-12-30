"""`/brief`: a deterministic fleet view of one session, read from snapshots only.

It reads the children's lifecycle records, the store's indexed child updates
and finish report statuses, and the open attention queue. It never reads a
transcript and never calls a provider, so it answers when the provider fails.
Run it off the event loop: it reads small files.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .attention_decisions import DecisionItem, compact_age, open_decisions
from .attention_records import Broken
from .core.child_runs import (
    NONTERMINAL_AGENT_STATES,
    project_agent_status,
    read_agent_status,
)
from .core.store import ConversationStore
from .runtime.project_registry_state import ProjectRegistryState

LINE_MAX = 160
FINISHED_SHOWN = 10


@dataclass(frozen=True, slots=True)
class AttentionCounts:
    """Open attention in the viewed project's queue, by what it asks of the user."""

    action: int
    fyi: int
    broken: int
    elsewhere: int

    @classmethod
    def of(cls, items: Sequence[DecisionItem]) -> AttentionCounts:
        own = [item for item in items if not item.other_project]
        broken = sum(isinstance(item.record, Broken) for item in own)
        fyi = sum(item.is_fyi for item in own)
        return cls(len(own) - broken - fyi, fyi, broken, len(items) - len(own))

    def line(self) -> str:
        parts = [f"{self.action} need action", f"{self.fyi} FYI"]
        if self.broken:
            parts.append(f"{self.broken} broken")
        if self.elsewhere:
            parts.append(f"{self.elsewhere} need action in other projects")
        return "attention: " + " · ".join(parts)


def attention_counts(
    home: Path, root_session_id: str, registry_state: ProjectRegistryState | None
) -> AttentionCounts:
    """Count the queue `/decisions` lists, from the same reader."""
    return AttentionCounts.of(open_decisions(home, root_session_id, registry_state))


def _one_line(text: str) -> str:
    """The first nonblank line, without terminal controls, cut to ``LINE_MAX``."""
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    line = "".join(char if char.isprintable() else " " for char in line)
    return line if len(line) <= LINE_MAX else line[: LINE_MAX - 1] + "…"


def _age(stamp: object, now: datetime | None) -> str:
    age = compact_age(stamp, now=now) if type(stamp) is str else "unknown age"
    return "at unknown time" if age == "unknown age" else f"{age} ago"


def _last_line(child: Mapping[str, object]) -> str | None:
    handle = str(child["handle"])
    live = child["state"] in NONTERMINAL_AGENT_STATES
    update = child.get("latest_update")
    if live and type(update) is str and update.strip():
        return "update: " + _one_line(update.removeprefix(f"child {handle} "))
    reason = child.get("reason")
    if type(reason) is str and reason:
        return "reason: " + _one_line(reason)
    result = child.get("final_result")
    if not live and type(result) is str and result.strip():
        return "result: " + _one_line(result)
    step = child.get("current_step")
    if live and type(step) is str and step:
        return "step: " + _one_line(step)
    return None


def _child_lines(child: Mapping[str, object], now: datetime | None) -> list[str]:
    live = child["state"] in NONTERMINAL_AGENT_STATES
    age = (
        f"progress {_age(child.get('last_progress_at'), now)}"
        if live
        else f"finished {_age(child.get('finished_at'), now)}"
    )
    state = str(child["state"])
    if type(report := child.get("report_status")) is str and not live:
        state = f"{state}/{report}"
    description = _one_line(str(child.get("description") or ""))
    lines = [f"  {child['handle']}  {state}  {age}  [{child.get('agent_type')}] {description}"]
    if (last := _last_line(child)) is not None:
        lines.append(f"    {last}")
    return lines


def render_brief(
    view: str,
    children: Sequence[Mapping[str, object]],
    attention: AttentionCounts | None,
    *,
    now: datetime | None = None,
) -> str:
    """Render the brief. Live children come first; only the newest finished ones show."""
    states = Counter(str(child["state"]) for child in children)
    summary = ", ".join(f"{count} {state}" for state, count in sorted(states.items()))
    lines = [f"brief · {view} · {len(children)} children" + (f": {summary}" if summary else "")]
    lines.append(attention.line() if attention is not None else "attention: unavailable")
    live = [child for child in children if child["state"] in NONTERMINAL_AGENT_STATES]
    done = sorted(
        (child for child in children if child["state"] not in NONTERMINAL_AGENT_STATES),
        key=lambda child: str(child.get("finished_at") or ""),
        reverse=True,
    )
    for child in (*live, *done[:FINISHED_SHOWN]):
        lines.extend(_child_lines(child, now))
    if len(done) > FINISHED_SHOWN:
        lines.append(f"  +{len(done) - FINISHED_SHOWN} older finished children not shown")
    return "\n".join(lines)


def _with_final_result(lifecycle: object, handle: str, **fields: object) -> dict:
    """Project one child as `agent_status <handle>` does, so a finished child keeps its latest result."""
    return project_agent_status(lifecycle, handle, **{**fields, "requested_handle": handle})


def build_brief(
    store: ConversationStore,
    *,
    view: str,
    running_handles: frozenset[str] | None,
    home: Path | None,
    root_session_id: str,
    registry_state: ProjectRegistryState | None,
    now: datetime | None = None,
) -> str:
    """Read the snapshots for `store`'s children and the root's queue, then render."""
    children = read_agent_status(
        store, running_handles=running_handles, project_status=_with_final_result
    )
    attention = None if home is None else attention_counts(home, root_session_id, registry_state)
    return render_brief(view, children, attention, now=now)


__all__ = ["AttentionCounts", "attention_counts", "build_brief", "render_brief"]
