"""Process-local snapshots for live child-agent progress."""

from __future__ import annotations

import copy
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.child_lifecycle import resolve_recorded_child_model
from .checkpoints import load_session_json
from .child_lifecycle import select_legacy_child_lifecycle

if TYPE_CHECKING:
    from .store import ConversationStore

_LOGGER = logging.getLogger(__name__)
_lock = threading.Lock()
# Writers replace the map, so readers never wait behind a publication sink.
_lifecycles: dict[str, dict[str, Any]] = {}
# serve's lifecycle projection sinks: sink(kind, run_id, row, number, store), where
# kind is "progress" (number = revision), "started" or "ended" (number = parent row seq)
ChildRunSink = Callable[[str, str, dict[str, object], int, object | None], None]
_sinks: list[ChildRunSink] = []
# process-local lifecycle freshness; never persisted or compared across processes
_revision = 0
_live_revision = 0


def register_child_run_sink(sink: ChildRunSink) -> Callable[[], None]:
    """Receive child lifecycle facts until the returned function is called."""
    with _lock:
        _sinks.append(sink)

    def unregister() -> None:
        with _lock:
            if sink in _sinks:
                _sinks.remove(sink)

    return unregister


def post_child_progress(store: ConversationStore, lifecycle: dict[str, Any]) -> None:
    """Post one semantic lifecycle change with the next revision to every sink."""
    global _revision
    from .child_runs import project_child_run_row, run_row_identity

    run_id = lifecycle.get("handle")
    if type(run_id) is not str:
        return
    run_id = str(lifecycle["handle"])
    resident = store._resident and store._resident()
    store = resident or store
    session_id, parent_run_id = run_row_identity(run_id)
    row = project_child_run_row({**lifecycle, "model": resolve_recorded_child_model(lifecycle).model}, session_id=session_id, parent_run_id=parent_run_id, accepts_follow_ups=store.accepts_follow_ups)
    with _lock:
        _revision += 1
        # posted under the lock, so sinks see revisions in order
        for sink in tuple(_sinks):
            sink("progress", run_id, row, _revision, store)


def publish_child_started(
    run_id: str, sequence: int, data: dict[str, Any], *, lifecycle: dict[str, Any], accepts_follow_ups: bool
) -> None:
    """Publish a durable start row installed in the immediate parent's store."""
    from .child_runs import (
        project_child_run_row,
        provider_switch_field,
        run_row_identity,
        worktree_field,
    )

    run_id = str(data["run_id"])
    session_id, parent_run_id = run_row_identity(run_id)
    identity = resolve_recorded_child_model(lifecycle)
    row = project_child_run_row({"handle": run_id, "harness": identity.harness, "model": identity.model, "description": data.get("task"), "agent_type": data.get("name") or "general", "state": "running", "turns_used": 0, "tool_calls": 0, "current_step": "starting", "started_at": data.get("started_at"), "last_progress_at": data.get("started_at"), "finished_at": None, "elapsed": 0.0, **provider_switch_field(lifecycle), **worktree_field(lifecycle)}, session_id=session_id, parent_run_id=parent_run_id, accepts_follow_ups=accepts_follow_ups)
    with _lock:
        for sink in tuple(_sinks):
            sink("started", run_id, row, sequence, None)


def publish_child_ended(run_id: str, receipt_sequence: int, lifecycle: object) -> None:
    """The one publisher of ``child_ended``: call it only after the immediate
    parent durably installed a new receipt for a run whose lifecycle is terminal."""
    from .child_runs import project_child_run_row, run_row_identity

    if not isinstance(lifecycle, dict):
        lifecycle = getattr(lifecycle, "value", None)
    if not isinstance(lifecycle, dict) or lifecycle.get("handle") != run_id:
        return
    if lifecycle.get("finished_at") is None:
        _LOGGER.error("child_ended for %s before its lifecycle is final", run_id)
        return
    session_id, parent_run_id = run_row_identity(run_id)
    row = project_child_run_row({**lifecycle, "model": resolve_recorded_child_model(lifecycle).model}, session_id=session_id, parent_run_id=parent_run_id, accepts_follow_ups=False)
    with _lock:
        for sink in tuple(_sinks):
            sink("ended", run_id, row, receipt_sequence, None)


def publish_live_agent_lifecycle(path: Path, lifecycle: dict[str, Any]) -> None:
    """Publish a detached lifecycle snapshot without touching disk."""

    global _lifecycles, _live_revision
    key = os.path.abspath(path)
    snapshot = copy.deepcopy(lifecycle)
    with _lock:
        _lifecycles = {**_lifecycles, key: snapshot}
        _live_revision += 1


def live_agent_lifecycle(path: str | Path) -> dict[str, Any] | None:
    """Return live progress for this process, when it owns the child."""

    lifecycle = _lifecycles.get(os.path.abspath(path))
    return copy.deepcopy(lifecycle) if lifecycle is not None else None


def overlay_agent_progress(
    durable: dict[str, Any], live: dict[str, Any] | None,
) -> dict[str, Any]:
    """Overlay progress only; durable identity and terminal state win."""

    if (
        live is None or durable.get("handle") != live.get("handle")
        or durable.get("state") not in ("running", "idle", "parked", "finishing")
    ):
        return durable
    return {
        **durable,
        **{key: live[key] for key in ("state", "current_step", "turns_used", "tool_calls", "last_progress_at") if key in live},
    }


def read_agent_lifecycle(path: str | Path) -> object:
    """Read one legacy projection with durable terminal precedence."""

    lifecycle_path = Path(path)
    live = live_agent_lifecycle(lifecycle_path)
    try:
        durable = load_session_json(lifecycle_path)
    except (OSError, ValueError):
        if live is not None:
            return live
        raise
    selected = select_legacy_child_lifecycle(durable, live)
    return selected if selected is not None else {}


def remove_live_agent_lifecycle(path: str | Path) -> None:
    """Stop publishing a child after its terminal transition is durable."""

    global _lifecycles, _live_revision
    key = os.path.abspath(path)
    with _lock:
        if key in _lifecycles:
            remaining = _lifecycles.copy()
            del remaining[key]
            _lifecycles = remaining
            _live_revision += 1


def live_agent_lifecycle_revision(agents_dir: str | Path) -> int:
    """Monotonic revision when any live snapshot lives under ``agents_dir``, else 0."""

    prefix = os.path.abspath(agents_dir) + os.sep
    with _lock:
        if any(key.startswith(prefix) for key in _lifecycles):
            return _live_revision
        return 0


def live_subtree_progress(session_dir: str | Path) -> list[object]:
    """``last_progress_at`` of every live descendant of the child at ``session_dir``; no disk."""

    prefix = os.path.join(os.path.abspath(session_dir), "agents") + os.sep
    return [
        lifecycle.get("last_progress_at")
        for key, lifecycle in _lifecycles.items()
        if key.startswith(prefix)
    ]
