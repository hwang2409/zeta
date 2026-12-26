"""``zeta session stats``: read-only tool-call counts for a session tree."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from ..core.context_parts.code_audit import code_projection
from ..core.session import SessionError, SessionManager, env_home, read_session_metadata
from ..core.store import ConversationStore
from ..core.store._history_index import HistoryIndexError
from ..core.transcript_recovery.errors import ObserverSnapshotChanged

STATS_HELP = """\
count tool calls by tool name in a session and all its descendant agents.
read-only: no session writes, no model calls.

nested calls are the calls a `code` tool call made inside its script; they
are counted apart from top-level calls. code_share is code calls / all
top-level calls. counts cover every persisted row, rewound branches included.

--json prints one object (version 1):
  {"version": 1, "session_id": str,
   "total": STATS,
   "agents": [{"handle": str, "agent_type": str|null, "model": str|null,
               "stats": STATS}, ...],
   "unreadable": [{"handle": str, "error": str}, ...]}
STATS is
  {"tool_calls": int, "by_name": {name: int}, "code_calls": int,
   "code_share": float, "nested_calls": int, "nested_by_name": {name: int},
   "nested_omitted": int}
nested_omitted counts nested calls the code result recorded without a name.
"""

_NESTED_ID = re.compile(r":code:[1-9][0-9]*\Z")


@dataclass
class ToolStats:
    by_name: Counter[str] = field(default_factory=Counter)
    nested_by_name: Counter[str] = field(default_factory=Counter)
    nested_omitted: int = 0

    def add(self, other: ToolStats) -> None:
        self.by_name.update(other.by_name)
        self.nested_by_name.update(other.nested_by_name)
        self.nested_omitted += other.nested_omitted

    @property
    def tool_calls(self) -> int:
        return sum(self.by_name.values())

    @property
    def nested_calls(self) -> int:
        return sum(self.nested_by_name.values()) + self.nested_omitted

    def to_dict(self) -> dict[str, object]:
        total = self.tool_calls
        code = self.by_name.get("code", 0)
        return {
            "tool_calls": total,
            "by_name": dict(self.by_name.most_common()),
            "code_calls": code,
            "code_share": round(code / total, 4) if total else 0.0,
            "nested_calls": self.nested_calls,
            "nested_by_name": dict(self.nested_by_name.most_common()),
            "nested_omitted": self.nested_omitted,
        }


def _count_store(store: ConversationStore) -> ToolStats:
    stats = ToolStats()
    seen: set[str] = set()
    code_ids: set[str] = set()
    refs = [ref for ref in store.resident_refs() if ref.type == "message"]
    for entry in store.stream_rows(refs):
        message = entry.data.get("message")
        if not isinstance(message, Mapping):
            continue
        for block in message.get("content") or ():
            if not isinstance(block, Mapping) or block.get("type") != "tool_use":
                continue
            call = block.get("tool_call")
            if not isinstance(call, Mapping):
                continue
            call_id, name = call.get("id"), call.get("name")
            # Nested approval rows repeat a code call's inner call; it is counted from the code result.
            if type(call_id) is not str or type(name) is not str or call_id in seen or _NESTED_ID.search(call_id):
                continue
            seen.add(call_id)
            stats.by_name[name] += 1
            if name == "code":
                code_ids.add(call_id)
        result = message.get("tool_result")
        if not isinstance(result, Mapping) or result.get("tool_call_id") not in code_ids:
            continue
        code_ids.discard(result["tool_call_id"])
        structured = result.get("structured_content")
        projection = code_projection(structured if isinstance(structured, dict) else None)
        for row in projection.get("calls") or ():
            if isinstance(row, Mapping) and type(row.get("name")) is str:
                stats.nested_by_name[row["name"]] += 1
        omitted = projection.get("omitted_calls")
        if type(omitted) is int and omitted > 0:
            stats.nested_omitted += omitted
    return stats


def _children(path: Path) -> list[str]:
    try:
        with os.scandir(path / "agents") as entries:
            names = [entry.name for entry in entries if entry.name.isdigit() and entry.is_dir(follow_symlinks=False)]
    except FileNotFoundError:
        return []
    return sorted(names, key=int, reverse=True)


def _walk(root: Path, root_id: str) -> Iterator[tuple[str, Path]]:
    """Yield (handle, path) depth first, root first, children in spawn order."""
    pending = [(root_id, root)]
    while pending:
        handle, path = pending.pop()
        yield handle, path
        pending.extend((f"{handle}:{name}", path / "agents" / name) for name in _children(path))


def _read_agent(path: Path) -> tuple[dict[str, object], ToolStats]:
    # One store open at a time: memory stays bounded by one transcript's row index.
    with ConversationStore(
        path.parent, session_id=path.name, _read_only=True, _observer_snapshot=True, _must_exist=True,
    ) as store:
        return store.agent_lifecycle() or {}, _count_store(store)


def _agent_row(handle: str, path: Path, root_model: str | None) -> dict[str, object]:
    try:
        lifecycle, stats = _read_agent(path)
    except ObserverSnapshotChanged:
        # A live writer replaced the log during the read: read the new log once.
        lifecycle, stats = _read_agent(path)
    agent_type, model = lifecycle.get("agent_type"), lifecycle.get("model")
    return {
        "handle": handle,
        "agent_type": agent_type if type(agent_type) is str else ("root" if ":" not in handle else None),
        "model": model if type(model) is str else (root_model if ":" not in handle else None),
        "stats": stats,
    }


def collect(home: Path, session_id: str) -> dict[str, object]:
    manager = SessionManager(home)
    full_id = manager.resolve_id(session_id)
    try:
        root_model: str | None = read_session_metadata(manager.sessions_dir, full_id).model
    except SessionError:
        root_model = None
    total = ToolStats()
    agents: list[dict[str, object]] = []
    unreadable: list[dict[str, str]] = []
    for handle, path in _walk(manager.sessions_dir / full_id, full_id):
        try:
            row = _agent_row(handle, path, root_model)
        except (OSError, ValueError, HistoryIndexError) as exc:
            if ":" not in handle:
                raise SessionError(f"session {full_id} could not be read: {exc}") from exc
            unreadable.append({"handle": handle, "error": str(exc) or type(exc).__name__})
            continue
        total.add(row["stats"])
        agents.append({**row, "stats": row["stats"].to_dict()})
    return {
        "version": 1, "session_id": full_id, "total": total.to_dict(),
        "agents": agents, "unreadable": unreadable,
    }


def _counts(counter: Mapping[str, int], limit: int) -> str:
    items = list(counter.items())
    text = ", ".join(f"{name} {count}" for name, count in items[:limit])
    return text + (f", +{len(items) - limit} more" if len(items) > limit else "") if text else "-"


def _print_text(report: Mapping[str, object], out: IO[str]) -> None:
    total = report["total"]
    agents, unreadable = report["agents"], report["unreadable"]
    print(f"session {report['session_id']}: {len(agents)} agents read, {len(unreadable)} unreadable", file=out)
    print(
        f"tree total: {total['tool_calls']} tool calls, code {total['code_calls']} "
        f"({total['code_share']:.1%}), nested {total['nested_calls']}"
        + (f" ({total['nested_omitted']} unnamed)" if total["nested_omitted"] else ""),
        file=out,
    )
    print("by name:", file=out)
    for name, count in total["by_name"].items():
        print(f"  {name:24} {count:>8}", file=out)
    if total["nested_by_name"]:
        print("nested by name:", file=out)
        for name, count in total["nested_by_name"].items():
            print(f"  {name:24} {count:>8}", file=out)
    print(f"\n{'AGENT':20}  {'TYPE':12}  {'MODEL':20}  {'CALLS':>6}  {'CODE':>5}  {'NESTED':>6}  TOP TOOLS", file=out)
    root = str(report["session_id"])
    for agent in agents:
        stats = agent["stats"]
        handle = str(agent["handle"]).replace(root, root[:8], 1)
        print(
            f"{handle:20}  {agent['agent_type'] or '-':12}  {agent['model'] or '-':20}  "
            f"{stats['tool_calls']:>6}  {stats['code_calls']:>5}  {stats['nested_calls']:>6}  "
            f"{_counts(stats['by_name'], 4)}",
            file=out,
        )
    for item in unreadable:
        print(f"unreadable {item['handle']}: {item['error']}", file=out)


def run_stats(session_id: str, *, as_json: bool, out: IO[str], err: IO[str]) -> int:
    try:
        report = collect(env_home(), session_id)
    except SessionError as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    if as_json:
        print(json.dumps(report, indent=2), file=out)
    else:
        _print_text(report, out)
    return 0
