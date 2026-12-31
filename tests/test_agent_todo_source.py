"""Child todo snapshots come from session_state.json alone (ZETA-625)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from zeta.core.checkpoints import ConversationIntegrityError
from zeta.core.session_files import SessionError
from zeta.core.store import ConversationStore
from zeta.core.store._observer import ObserverSnapshotMixin
from zeta.tui.agent_card import AgentNavigation
from zeta.tui.cards.agent_sync import AgentTodoSource, TodoStateNotWritten

_ITEMS = [
    {"content": "plan", "status": "completed"},
    {"content": "build", "status": "in_progress"},
    {"content": "ship", "status": "pending"},
]

# name -> session_state.json bytes; None deletes the file.
_STATES: dict[str, bytes | None] = {
    "missing": None,
    "empty": json.dumps({"bash_cwd": "/work"}).encode(),
    "empty_list": json.dumps({"bash_cwd": "/work", "todo_items": []}).encode(),
    "several": json.dumps({"bash_cwd": "/work", "todo_items": _ITEMS}).encode(),
    "dismissed": json.dumps(
        {"bash_cwd": "/work", "todo_items": _ITEMS[:1], "todo_dismissed": True}
    ).encode(),
    "malformed_json": b"not json\n",
    "truncated_json": json.dumps({"bash_cwd": "/work", "todo_items": _ITEMS}).encode()[:-7],
    "not_object": b"[]",
    "bad_cwd": json.dumps({"bash_cwd": "", "todo_items": _ITEMS}).encode(),
    "bad_item_status": json.dumps(
        {"bash_cwd": "/work", "todo_items": [{"content": "x", "status": "later"}]}
    ).encode(),
    "bad_items_type": json.dumps({"bash_cwd": "/work", "todo_items": {"a": 1}}).encode(),
    "bad_dismissed": json.dumps(
        {"bash_cwd": "/work", "todo_items": [], "todo_dismissed": "yes"}
    ).encode(),
    "bad_agent_children": json.dumps(
        {"bash_cwd": "/work", "todo_items": _ITEMS, "agent_children": []}
    ).encode(),
}

_REPORTED_ERRORS = (SessionError, ConversationIntegrityError, OSError)


def _child(root: Path, name: str, state: bytes | None) -> Path:
    store = ConversationStore(root, session_id=name)
    path = store.session_dir
    store.close()
    state_path = path / "session_state.json"
    if state is None:
        state_path.unlink()
    else:
        state_path.write_bytes(state)
    return path


def _store_read(path: Path) -> tuple[object, ...]:
    """The superseded read: a full observer store, then its todo fields."""
    if not (path / "session_state.json").exists():
        return ("empty",)
    try:
        store = ConversationStore(
            path.parent,
            session_id=path.name,
            cwd="/work",
            _read_only=True,
            _observer_snapshot=True,
            _must_exist=True,
        )
    except _REPORTED_ERRORS:
        return ("unavailable",)
    try:
        return ("ok", tuple(store.todo_items()), store.todo_dismissed)
    finally:
        store.close()


def _source_read(path: Path) -> tuple[object, ...]:
    source = AgentTodoSource(path)
    try:
        snapshot = source.refresh()
    except TodoStateNotWritten:
        return ("empty",)
    except _REPORTED_ERRORS:
        return ("unavailable",)
    finally:
        source.close()
    return ("ok", snapshot.items, snapshot.dismissed)


@pytest.mark.parametrize("name", sorted(_STATES))
def test_todo_source_matches_store_read(tmp_path: Path, name: str) -> None:
    path = _child(tmp_path / "sessions", "child", _STATES[name])
    expected = _store_read(path)
    assert _source_read(path) == expected, name
    if name in {"several", "dismissed"}:
        assert expected[0] == "ok" and expected[1], expected


def _todo_child(root: ConversationStore) -> Path:
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    child.set_todo_items(_ITEMS)
    child.agent_lifecycle_path.write_text(
        json.dumps({"description": "live", "agent_type": "general", "state": "running"})
    )
    path = child.session_dir
    child.close()
    return path


def _open_child_todos(root: ConversationStore, child_path: Path) -> list[str]:
    navigation = AgentNavigation(root)
    try:
        navigation.selected_index = 1
        navigation.open_selected()
        assert navigation.current_path == child_path
        snapshot = navigation.todo_snapshot()
        assert snapshot is not None and not snapshot.unavailable, snapshot
        return [item["content"] for item in snapshot.items]
    finally:
        asyncio.run(navigation.close())


def test_child_todo_open_validates_no_conversation_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    try:
        child_path = _todo_child(root)
        validations: list[Path] = []
        real_sync = ObserverSnapshotMixin._sync_observer_snapshot

        def counting_sync(store: ConversationStore, **kwargs: object) -> None:
            validations.append(store.session_dir)
            real_sync(store, **kwargs)

        # test-contract: seam observer log validation is the cost this test guards
        monkeypatch.setattr(ObserverSnapshotMixin, "_sync_observer_snapshot", counting_sync)
        navigation = AgentNavigation(root)
        try:
            navigation.selected_index = 1
            navigation.open_selected()
            assert navigation.current_path == child_path
            assert validations == [], "child todo open validated the conversation log"
        finally:
            asyncio.run(navigation.close())
        assert _open_child_todos(root, child_path) == ["plan", "build", "ship"]
    finally:
        root.close()


def test_child_with_corrupt_log_still_shows_todos(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    try:
        child_path = _todo_child(root)
        with (child_path / "conversation.jsonl").open("ab") as log:
            log.write(b'{"not": "a conversation row"}\n')
        assert _open_child_todos(root, child_path) == ["plan", "build", "ship"]
    finally:
        root.close()
