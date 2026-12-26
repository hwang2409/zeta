from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import shutil
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from rich.console import Console
from rich.text import Text

from tests.support.approval_seed import seed_approval_request
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from zeta.agent.child_stream import ChildStream
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core import agent_progress
from zeta.core.agent_progress import remove_live_agent_lifecycle
from zeta.core.approval import ApprovalPolicy, ApprovalRequest
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    FAILED_TURN_ERROR,
    FAILED_TURN_MARKER,
    MESSAGE_ORIGIN_METADATA,
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    harness_notice,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui import agent_card, agent_view_state
from zeta.tui.agent_card import (
    AGENT_LIST_PAGE_SIZE,
    MAX_AGENT_LIST_ROWS,
    MAX_AGENT_SCAN_BYTES,
    MAX_AGENT_VIEW_LINES,
    AgentNavigation,
    AgentTranscriptControl,
    read_agent_transcript,
)
from zeta.tui.app import FullScreenPromptSession, TUIApp
from zeta.tui.cards import agent as agent_runtime
from zeta.tui.cards.agent_sync import AgentTodoSource
from zeta.tui.checkpoints import render_replayed_message
from zeta.tui.render import render_event
from zeta.tui.todo import TodoWidget

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


@pytest.fixture(autouse=True)
async def close_direct_agent_navigation_owners(monkeypatch: pytest.MonkeyPatch):
    navigations: list[AgentNavigation] = []
    controls: list[AgentTranscriptControl] = []
    navigation_init = AgentNavigation.__init__
    control_init = AgentTranscriptControl.__init__

    def tracked_navigation_init(navigation, *args, **kwargs):
        navigation_init(navigation, *args, **kwargs)
        navigations.append(navigation)

    def tracked_control_init(control, *args, **kwargs):
        control_init(control, *args, **kwargs)
        controls.append(control)

    monkeypatch.setattr(AgentNavigation, "__init__", tracked_navigation_init)
    monkeypatch.setattr(AgentTranscriptControl, "__init__", tracked_control_init)
    yield
    for navigation in reversed(navigations):
        await navigation.close()
    for control in reversed(controls):
        if not control._closed:
            await control.close()


def _child(
    store: ConversationStore,
    number: int,
    *,
    description: str,
    agent_type: str = "general",
    state: str = "running",
) -> Path:
    child = ConversationStore(store.session_dir / "agents", session_id=str(number))
    child.agent_lifecycle_path.write_text(
        json.dumps(
            {
                "description": description,
                "agent_type": agent_type,
                "state": state,
            }
        )
    )
    path = child.session_dir
    child.close()
    return path


def _message(path: Path, role: str, blocks: list[dict[str, object]]) -> None:
    path.joinpath("conversation.jsonl").write_text(
        json.dumps(
            {
                "type": "message",
                "data": {"message": {"role": role, "content": blocks}},
            }
        )
        + "\n"
    )


def _write_todos(path: Path, items: list[dict[str, str]]) -> None:
    store = ConversationStore(path.parent, session_id=path.name)
    store.set_todo_items(items)
    store.close()


def _todo_text(widget: TodoWidget) -> str:
    content = widget.create_content(80, 20)
    return "".join(text for index in range(content.line_count) for _, text in content.get_line(index))


def test_agent_metadata_cache_reads_only_changed_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    first = _child(root, 1, description="first")
    second = _child(root, 2, description="second")
    navigation = AgentNavigation(root)
    reads: list[Path] = []
    original = agent_view_state._read_json

    def record(path: Path) -> dict[str, object]:
        if path.name == "agent_lifecycle.json":
            reads.append(path)
        return original(path)

    # test-contract: seam counts lifecycle reads at the metadata json reader
    monkeypatch.setattr(agent_view_state, "_read_json", record)
    navigation.refresh(force=True)
    assert reads == []

    lifecycle = first / "agent_lifecycle.json"
    lifecycle.write_text(
        json.dumps({"description": "changed", "agent_type": "general", "state": "running"})
        + " "
    )
    navigation.refresh(force=True)

    assert reads == [lifecycle]
    assert next(entry for entry in navigation.entries if entry.path == first).label == "changed"
    assert next(entry for entry in navigation.entries if entry.path == second).label == "second"


def test_a_listed_child_takes_its_description_when_the_parent_marker_appears(
    tmp_path: Path,
) -> None:
    # Child setup writes the child's own state before the parent's marker that names it.
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    child.mark_agent_parent("child-1", agent_type="general")
    navigation = AgentNavigation(root)
    try:
        navigation._last_refresh_at = float("-inf")
        assert navigation.refresh()
        assert any("child 1 · general · running" in line for line in _list_lines(navigation))

        root.register_agent_child(
            ToolCall("child-1", "agent", {"prompt": "work"}),
            child_session_path=str(child.session_dir),
            description="quiet",
            agent_type="general",
        )
        navigation._last_refresh_at = float("-inf")
        navigation.refresh()

        lines = _list_lines(navigation)
        assert any("quiet · general · running" in line for line in lines), (
            f"the parent marker's description did not replace the fallback label: {lines}"
        )
    finally:
        child.close()
        root.close()


def test_agent_signature_avoids_per_child_stats_for_terminal_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    agents = root.session_dir / "agents"
    agents.mkdir()
    for number in range(88):
        child = agents / str(number)
        child.mkdir()
        child.joinpath("agent_lifecycle.json").write_text(
            json.dumps({"description": f"done {number}", "state": "completed"})
        )
    navigation = AgentNavigation(root)
    child_stats: list[Path] = []
    original = navigation._path_signature

    def record(path: Path):
        if path.parent.parent == root.session_dir / "agents":
            child_stats.append(path)
        return original(path)

    monkeypatch.setattr(navigation, "_path_signature", record)
    navigation._agent_tree_signature()

    assert child_stats == []
    root.close()


def test_agent_signature_stats_only_running_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    agents = root.session_dir / "agents"
    agents.mkdir()
    running = agents / "1"
    running.mkdir()
    running.joinpath("agent_lifecycle.json").write_text(
        json.dumps({"description": "live", "state": "running"})
    )
    for number in range(2, 89):
        child = agents / str(number)
        child.mkdir()
        child.joinpath("agent_lifecycle.json").write_text(
            json.dumps({"description": f"done {number}", "state": "completed"})
        )
    navigation = AgentNavigation(root)
    child_stats: list[Path] = []
    original = navigation._path_signature

    def record(path: Path):
        if path.parent.parent == root.session_dir / "agents":
            child_stats.append(path)
        return original(path)

    monkeypatch.setattr(navigation, "_path_signature", record)
    navigation._agent_tree_signature()

    assert child_stats == [running / "agent_lifecycle.json"]
    root.close()


def test_agent_refresh_is_debounced_unless_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    _child(root, 1, description="first")
    now = 100.0
    monkeypatch.setattr(agent_card, "_monotonic", lambda: now)
    navigation = AgentNavigation(root)
    scans = 0
    original = navigation._children

    def count(*args: object, **kwargs: object):
        nonlocal scans
        scans += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(navigation, "_children", count)
    navigation.refresh()
    navigation.refresh()
    assert scans == 0

    navigation.refresh(force=True)
    assert scans == 1


def test_bound_navigation_recurs_and_repaints_only_on_agent_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    now = [100.0]
    monkeypatch.setattr(agent_card, "_monotonic", lambda: now[0])
    navigation = AgentNavigation(root)
    callbacks: list[object] = []
    delays: list[float] = []
    invalidations: list[None] = []
    lifecycle_reads: list[Path] = []
    original_read = agent_view_state._read_json

    class Handle:
        canceled = False

        def cancel(self) -> None:
            self.canceled = True

    class Loop:
        def call_later(self, delay: float, callback: object) -> Handle:
            delays.append(delay)
            callbacks.append(callback)
            return Handle()

    def record_read(path: Path) -> dict[str, object]:
        if path.name == "agent_lifecycle.json":
            lifecycle_reads.append(path)
        return original_read(path)

    monkeypatch.setattr(
        agent_card, "asyncio", SimpleNamespace(**{**vars(asyncio), "get_running_loop": Loop})
    )
    # test-contract: seam counts lifecycle reads at the metadata json reader
    monkeypatch.setattr(agent_view_state, "_read_json", record_read)
    navigation.bind_layout(None, None, lambda: invalidations.append(None))
    assert len(callbacks) == 1
    assert delays == [pytest.approx(1.0)]

    now[0] += 1.0
    idle_tick = callbacks.pop()
    assert callable(idle_tick)
    idle_tick()
    assert lifecycle_reads == []
    assert invalidations == []
    assert len(callbacks) == 1
    assert delays[-1] == pytest.approx(4.0)

    child = _child(root, 1, description="first")
    now[0] += 4.0
    changed_tick = callbacks.pop()
    assert callable(changed_tick)
    changed_tick()
    assert child / "agent_lifecycle.json" in lifecycle_reads
    assert invalidations == [None]
    assert [entry.path for entry in navigation.entries] == [root.session_dir, child]
    assert delays[-1] == pytest.approx(1.0)

    child.joinpath("agent_lifecycle.json").write_text(
        json.dumps({"description": "first", "state": "completed"})
    )
    now[0] += 1.0
    terminal_tick = callbacks.pop()
    assert callable(terminal_tick)
    terminal_tick()
    assert invalidations == [None, None]
    assert navigation.entries == []


def test_unbind_navigation_cancels_recurring_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    handles: list[object] = []
    callbacks: list[object] = []
    invalidations: list[None] = []

    class Handle:
        canceled = False

        def cancel(self) -> None:
            self.canceled = True

    class Loop:
        def call_later(self, _delay: float, callback: object) -> Handle:
            handle = Handle()
            handles.append(handle)
            callbacks.append(callback)
            return handle

    monkeypatch.setattr(
        agent_card, "asyncio", SimpleNamespace(**{**vars(asyncio), "get_running_loop": Loop})
    )
    navigation = AgentNavigation(root)
    navigation.bind_layout(None, None, lambda: invalidations.append(None))
    navigation.unbind_layout()

    assert handles and handles[0].canceled
    callback = callbacks.pop()
    assert callable(callback)
    callback()
    assert invalidations == []
    assert callbacks == []


def test_todo_follows_selected_session_without_inheritance_or_stale_siblings(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    root.set_todo_items([{"content": "root work", "status": "pending"}])
    child_without_todos = _child(root, 1, description="empty")
    child_with_todos = _child(root, 2, description="planned")
    sibling = _child(root, 3, description="sibling")
    _write_todos(child_with_todos, [{"content": "child work", "status": "in_progress"}])
    _write_todos(sibling, [{"content": "sibling work", "status": "pending"}])

    navigation = AgentNavigation(root)
    widget = TodoWidget(root, selected_snapshot=navigation.todo_snapshot)

    assert widget.visible
    assert "root work" in _todo_text(widget)
    navigation.selected_index = next(
        index for index, entry in enumerate(navigation.entries) if entry.path == child_without_todos
    )
    navigation.open_selected()
    assert not widget.visible
    assert _todo_text(widget) == ""

    navigation.back_to_parent()
    navigation.selected_index = next(
        index for index, entry in enumerate(navigation.entries) if entry.path == child_with_todos
    )
    navigation.open_selected()
    assert widget.visible
    assert "child work" in _todo_text(widget)
    assert "root work" not in _todo_text(widget)

    navigation.back_to_parent()
    navigation.selected_index = next(
        index for index, entry in enumerate(navigation.entries) if entry.path == sibling
    )
    navigation.open_selected()
    assert widget.visible
    assert "sibling work" in _todo_text(widget)
    assert "child work" not in _todo_text(widget)

    navigation.back_to_parent()
    assert "root work" in _todo_text(widget)
    assert "sibling work" not in _todo_text(widget)
    root.close()


def test_turn_boundary_dismisses_root_todos_while_child_is_selected(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    root.set_todo_items([{"content": "done", "status": "completed"}])
    _child(root, 1, description="live")
    navigation = AgentNavigation(root)
    navigation.selected_index = 1
    navigation.open_selected()
    widget = TodoWidget(root, selected_snapshot=navigation.todo_snapshot)

    widget.turn_boundary()

    assert root.todo_dismissed
    root.close()


def test_selected_child_todo_render_performs_no_file_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="live")
    _write_todos(child, [{"content": "child work", "status": "pending"}])
    navigation = AgentNavigation(root)
    navigation.selected_index = 1
    navigation.open_selected()
    widget = TodoWidget(root, selected_snapshot=navigation.todo_snapshot)
    render_thread = threading.get_ident()
    stat_threads: list[int] = []
    original_stat = Path.stat

    def record_stat(path: Path, *args: object, **kwargs: object):
        stat_threads.append(threading.get_ident())
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", record_stat)
    widget.create_content(80, 20)
    widget.create_content(80, 20)

    assert render_thread not in stat_threads
    root.close()


@pytest.mark.asyncio
async def test_child_todo_refresh_detects_same_size_same_mtime_atomic_replacement(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="live")
    _write_todos(child, [{"content": "old child", "status": "pending"}])
    navigation = AgentNavigation(root)
    navigation.selected_index = 1
    navigation.open_selected()
    await navigation.wait_for_publication()
    widget = TodoWidget(root, selected_snapshot=navigation.todo_snapshot)
    assert "old child" in _todo_text(widget)

    state_path = child / "session_state.json"
    original_stat = state_path.stat()
    replacement = child / "replacement.json"
    replacement.write_bytes(state_path.read_bytes().replace(b"old child", b"new child"))
    os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    os.replace(replacement, state_path)
    assert state_path.stat().st_size == original_stat.st_size
    assert state_path.stat().st_mtime_ns == original_stat.st_mtime_ns

    navigation.refresh(force=True)
    await navigation.wait_for_publication()

    assert "new child" in _todo_text(widget)
    assert "old child" not in _todo_text(widget)
    root.close()


@pytest.mark.asyncio
async def test_child_todo_refresh_coalesces_pending_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="live")
    _write_todos(child, [{"content": "child work", "status": "pending"}])
    started = threading.Event()
    release = threading.Event()
    refreshes = 0
    original_refresh = AgentTodoSource.refresh

    def blocked_refresh(source: AgentTodoSource):
        nonlocal refreshes
        refreshes += 1
        started.set()
        assert release.wait(5)
        return original_refresh(source)

    monkeypatch.setattr(AgentTodoSource, "refresh", blocked_refresh)
    navigation = AgentNavigation(root)
    navigation.selected_index = 1
    navigation.open_selected()
    for _ in range(100):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    assert started.is_set()
    task = navigation._todo_control._task
    assert task is not None

    for _ in range(20):
        navigation._todo_control.request(child)
    assert navigation._todo_control._task is task
    release.set()
    await task

    assert refreshes == 2
    root.close()


def test_navigation_close_releases_selected_child_todo_lease(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    _child(root, 1, description="live")
    navigation = AgentNavigation(root)
    navigation.selected_index = 1
    navigation.open_selected()
    source = navigation._todo_control._source
    assert source is not None
    child_store = source._store
    assert child_store is not None

    asyncio.run(navigation.close())
    asyncio.run(navigation.close())

    assert child_store._closed
    root.close()


def test_todo_child_refresh_and_corruption_is_visible_and_recovers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    root.set_todo_items([{"content": "initial parent", "status": "pending"}])
    child = _child(root, 1, description="live")
    _write_todos(child, [{"content": "old child", "status": "pending"}])
    navigation = AgentNavigation(root)
    navigation.selected_index = 1
    navigation.open_selected()
    widget = TodoWidget(root, selected_snapshot=navigation.todo_snapshot)
    assert "old child" in _todo_text(widget)

    navigation.back_to_parent()
    state_path = child.joinpath("session_state.json")
    valid_state = state_path.read_bytes()
    state_path.write_text("not json\n")
    navigation.selected_index = 1
    with caplog.at_level(logging.WARNING):
        navigation.open_selected()
        navigation.refresh(force=True)
    assert "initial parent" in _todo_text(widget)
    assert not any("agent todo refresh failed" in record.message for record in caplog.records)

    state_path.write_bytes(valid_state)
    navigation.open_selected()
    navigation.refresh(force=True)
    assert "old child" in _todo_text(widget)

    root.set_todo_items([{"content": "updated parent", "status": "in_progress"}])
    navigation.back_to_parent()
    assert "updated parent" in _todo_text(widget)
    assert "old child" not in _todo_text(widget)
    root.close()


def test_todo_child_without_state_yet_shows_no_todos(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="new")
    child.joinpath("session_state.json").unlink(missing_ok=True)
    navigation = AgentNavigation(root)
    navigation.selected_index = 1
    with caplog.at_level(logging.WARNING):
        navigation.open_selected()
        navigation.refresh(force=True)
    snapshot = navigation.todo_snapshot()
    assert snapshot is None or not snapshot.unavailable
    assert not any("agent todo refresh failed" in r.message for r in caplog.records)

    # Once state was seen, a disappeared state file is a failure.
    _write_todos(child, [{"content": "child task", "status": "pending"}])
    navigation.refresh(force=True)
    assert not navigation.todo_snapshot().unavailable
    child.joinpath("session_state.json").unlink()
    navigation.refresh(force=True)
    assert navigation.todo_snapshot().unavailable
    asyncio.run(navigation.close())
    root.close()


def test_todo_missing_child_directory_is_unavailable(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="gone")
    navigation = AgentNavigation(root)
    navigation.selected_index = 1
    shutil.rmtree(child)
    navigation.open_selected()
    navigation.refresh(force=True)
    assert navigation.current_path == navigation.root_path
    snapshot = navigation.todo_snapshot()
    assert snapshot is not None and not snapshot.unavailable
    asyncio.run(navigation.close())
    root.close()


def test_list_is_quiet_without_children(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")

    navigation = AgentNavigation(store)

    assert not navigation.list_visible
    assert navigation.entries == []


@pytest.mark.parametrize("state", ["completed", "failed", "canceled"])
def test_terminal_children_are_removed_from_the_list(
    tmp_path: Path, state: str
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    _child(store, 1, description="Finished", state=state)
    _child(store, 2, description="Live", state="running")

    navigation = AgentNavigation(store)

    assert [entry.label for entry in navigation.entries] == ["main", "Live"]


def test_all_terminal_children_hide_the_list(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number, state in enumerate(("completed", "failed", "canceled"), start=1):
        _child(store, number, description=state, state=state)

    navigation = AgentNavigation(store)

    assert not navigation.list_visible
    assert navigation.entries == []


def test_idle_refresh_does_not_scan_historical_child_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number in range(100):
        _child(store, number, description=f"done {number}", state="completed")
    navigation = AgentNavigation(store)
    scans = 0
    original_scandir = os.scandir

    def count_scandir(path: object):
        nonlocal scans
        if Path(path) == store.session_dir / "agents":
            scans += 1
        return original_scandir(path)

    monkeypatch.setattr(os, "scandir", count_scandir)
    navigation._last_refresh_at = float("-inf")

    assert not navigation.refresh()
    assert scans == 0
    store.close()


def test_registered_child_is_discovered_when_agents_directory_stat_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    navigation = AgentNavigation(store)
    agents = store.session_dir / "agents"
    agents.mkdir(exist_ok=True)
    original_stat = Path.stat
    unchanged = original_stat(agents)

    def fixed_agents_stat(path: Path, *args: object, **kwargs: object):
        if path == agents:
            return unchanged
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fixed_agents_stat)
    scans = 0
    original_scandir = os.scandir

    def count_scandir(path: object):
        nonlocal scans
        if Path(path) == agents:
            scans += 1
        return original_scandir(path)

    monkeypatch.setattr(os, "scandir", count_scandir)
    child = _child(store, 1, description="new child")
    store.register_agent_child(
        ToolCall("child-1", "agent", {"prompt": "work"}),
        child_session_path=str(child),
        description="new child",
    )
    navigation._last_refresh_at = float("-inf")

    assert navigation.refresh()
    assert [entry.path for entry in navigation.entries] == [store.session_dir, child]
    assert scans == 0
    store.close()


def test_registered_child_from_another_store_is_discovered_at_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "sessions"
    navigation_store = ConversationStore(root, session_id="root")
    writer_store = ConversationStore(root, session_id="root")
    navigation = AgentNavigation(navigation_store)
    scans = 0
    original_scandir = os.scandir

    def count_scandir(path: object):
        nonlocal scans
        if Path(path) == navigation_store.session_dir / "agents":
            scans += 1
        return original_scandir(path)

    monkeypatch.setattr(os, "scandir", count_scandir)
    child = _child(writer_store, 1, description="cross-process child")
    writer_store.register_agent_child(
        ToolCall("child-1", "agent", {"prompt": "work"}),
        child_session_path=str(child),
        description="cross-process child",
    )
    navigation._last_refresh_at = float("-inf")

    assert navigation.refresh()
    assert [entry.path for entry in navigation.entries] == [navigation_store.session_dir, child]
    assert scans == 0

    navigation._last_refresh_at = float("-inf")
    navigation.refresh()
    assert [entry.path for entry in navigation.entries] == [navigation_store.session_dir, child]
    writer_store.close()
    navigation_store.close()


def test_nested_registered_child_is_discovered(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    parent = _child(store, 1, description="parent")
    navigation = AgentNavigation(store)
    navigation.selected_index = 1
    navigation.open_selected()
    parent_store = ConversationStore(parent.parent, session_id=parent.name)
    nested = _child(parent_store, 1, description="nested")
    parent_store.register_agent_child(
        ToolCall("nested-1", "agent", {"prompt": "work"}),
        child_session_path=str(nested),
        description="nested",
    )
    navigation._last_refresh_at = float("-inf")

    assert navigation.refresh()
    assert [entry.path for entry in navigation.entries] == [store.session_dir, nested]
    parent_store.close()
    store.close()


@pytest.mark.parametrize("change", ["finish", "remove"])
def test_finished_or_removed_known_child_updates_without_registration_change(
    tmp_path: Path, change: str
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(
        store,
        1,
        description="running",
        state="starting" if change == "finish" else "running",
    )
    navigation = AgentNavigation(store)
    if change == "finish":
        lifecycle = child / "agent_lifecycle.json"
        original = lifecycle.stat()
        replacement = child / "replacement.json"
        replacement.write_bytes(lifecycle.read_bytes().replace(b"starting", b"canceled"))
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        os.replace(replacement, lifecycle)
        assert lifecycle.stat().st_size == original.st_size
        assert lifecycle.stat().st_mtime_ns == original.st_mtime_ns
    else:
        shutil.rmtree(child)
    navigation._last_refresh_at = float("-inf")

    assert navigation.refresh()
    assert navigation.entries == []
    store.close()


def test_refresh_rescans_after_lifecycle_replaced_during_tree_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Live")
    navigation = AgentNavigation(store)
    original_children = navigation._children
    replaced = False

    def children_with_replacement(
        path: Path,
        fallback: dict[Path, dict[str, object]],
        **kwargs: object,
    ) -> list[agent_card.AgentEntry]:
        nonlocal replaced
        entries = original_children(path, fallback, **kwargs)
        if not replaced:
            child.joinpath("agent_lifecycle.json").write_text(
                json.dumps({"description": "Live", "state": "completed"})
            )
            replaced = True
        return entries

    monkeypatch.setattr(navigation, "_children", children_with_replacement)
    navigation._refresh_signature = None
    navigation._last_refresh_at = float("-inf")
    navigation.refresh()
    assert [entry.label for entry in navigation.entries] == ["main", "Live"]

    navigation._last_refresh_at = float("-inf")
    navigation.refresh()
    assert navigation.entries == []
    store.close()


def test_refresh_rescans_after_child_created_during_tree_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    navigation = AgentNavigation(store)
    original_children = navigation._children
    created = False

    def children_with_creation(
        path: Path,
        fallback: dict[Path, dict[str, object]],
        **kwargs: object,
    ) -> list[agent_card.AgentEntry]:
        nonlocal created
        entries = original_children(path, fallback, **kwargs)
        if not created:
            _child(store, 1, description="New child")
            os.utime(store.session_dir / "agents", None)
            created = True
        return entries

    monkeypatch.setattr(navigation, "_children", children_with_creation)
    navigation._refresh_signature = None
    navigation._last_refresh_at = float("-inf")
    navigation.refresh()
    assert created
    assert navigation.entries == []
    assert navigation._agent_tree_signature() != navigation._refresh_signature

    navigation._last_refresh_at = float("-inf")
    navigation.refresh()
    assert [entry.label for entry in navigation.entries] == ["main", "New child"]
    store.close()


def test_selection_keeps_surviving_agent_when_entries_shift(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    children = [
        _child(store, number, description=f"Agent {number}") for number in range(1, 4)
    ]
    navigation = AgentNavigation(store)
    navigation.selected_index = 2
    selected_path = children[1]

    children[0].joinpath("agent_lifecycle.json").write_text(
        json.dumps({"description": "Agent 1", "state": "completed"})
    )
    navigation.refresh(force=True)

    assert navigation.selected_index == 1
    assert navigation.entries[navigation.selected_index].path == selected_path


def test_selection_clamps_when_selected_agent_is_removed(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    children = [
        _child(store, number, description=f"Agent {number}") for number in range(1, 7)
    ]
    navigation = AgentNavigation(store)
    navigation.selected_index = len(navigation.entries) - 1

    children[-1].joinpath("agent_lifecycle.json").write_text(
        json.dumps({"description": "Agent 6", "state": "failed"})
    )
    navigation.refresh(force=True)

    assert navigation.selected_index == len(navigation.entries) - 1
    assert navigation.entries[navigation.selected_index].label == "Agent 5"


def test_open_child_view_survives_completion_until_back(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Live")
    navigation = AgentNavigation(store)
    navigation.selected_index = 1
    navigation.open_selected()

    child.joinpath("agent_lifecycle.json").write_text(
        json.dumps({"description": "Live", "state": "completed"})
    )
    navigation.refresh(force=True)

    assert navigation.child_view_active
    assert navigation.current_path == child

    navigation.back_to_parent()
    assert not navigation.list_visible


def _list_lines(navigation: AgentNavigation, width: int = 80) -> list[str]:
    content = navigation.list_control.create_content(width, MAX_AGENT_LIST_ROWS)
    output = StringIO()
    console = Console(
        file=output,
        force_terminal=True,
        color_system="truecolor",
        width=width,
    )
    for index in range(content.line_count):
        fragments = content.get_line(index)
        text = "".join(fragment for _, fragment in fragments)
        console.print(Text(text))
    return output.getvalue().splitlines()


def test_agent_list_refresh_shows_live_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    # test-contract: seam advances list debounce without sleeping
    monkeypatch.setattr(agent_card, "_monotonic", lambda: now)
    with (
        ConversationStore(tmp_path / "sessions", session_id="root") as root,
        ConversationStore(root.session_dir / "agents", session_id="1") as child,
    ):
        try:
            child.start_agent_lifecycle(
                model="offline", handle="root:1", started_at="2026-11-19T00:00:00+00:00",
                depth=1, agent_type="worker", description="test child",
            )
            navigation = AgentNavigation(root)
            assert any("test child · worker · running" in line for line in _list_lines(navigation))
            for state in ("idle", "finishing"):
                child.update_agent_lifecycle(state=state)
                now += 2
                assert any(f"test child · worker · {state}" in line for line in _list_lines(navigation))
        finally:
            remove_live_agent_lifecycle(child.agent_lifecycle_path)


def test_agent_list_refresh_does_not_wait_for_progress_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    # test-contract: seam advance the refresh debounce without sleeping
    monkeypatch.setattr(agent_card, "_monotonic", lambda: now)
    with (
        ConversationStore(tmp_path / "sessions", session_id="root") as root,
        ConversationStore(root.session_dir / "agents", session_id="1") as child,
    ):
        try:
            child.start_agent_lifecycle(
                model="offline", handle="root:1", started_at="2026-11-19T00:00:00+00:00",
                depth=1, agent_type="worker", description="test child",
            )
            navigation = AgentNavigation(root)
            assert any("test child · worker · running" in line for line in _list_lines(navigation))
            child.update_agent_lifecycle(state="idle")
            now += 2

            resolved: list[Path] = []
            original_resolve = Path.resolve

            def record_resolve(path: Path, *args, **kwargs) -> Path:
                resolved.append(path)
                return original_resolve(path, *args, **kwargs)

            locked = threading.Event()
            refreshed = threading.Event()

            def hold_progress_lock() -> bool:
                # test-contract: seam hold the publication lock across the real render
                with agent_progress._lock:
                    locked.set()
                    return refreshed.wait(10)

            with ThreadPoolExecutor(max_workers=1) as pool:
                publisher = pool.submit(hold_progress_lock)
                try:
                    assert locked.wait(10), "publisher did not acquire the lock"
                    with monkeypatch.context() as patch:
                        patch.setattr(Path, "resolve", record_resolve)
                        lines = _list_lines(navigation)
                finally:
                    refreshed.set()
                assert publisher.result(timeout=10), "TUI refresh waited for the progress lock"
            assert not resolved, "TUI refresh called Path.resolve"
            assert any("test child · worker · idle" in line for line in lines)
        finally:
            remove_live_agent_lifecycle(child.agent_lifecycle_path)


def _list_fragments(
    navigation: AgentNavigation, width: int = 80
) -> list[list[tuple[str, str]]]:
    content = navigation.list_control.create_content(width, MAX_AGENT_LIST_ROWS)
    return [content.get_line(index) for index in range(content.line_count)]


def test_agent_list_selection_is_plain_without_layout(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number in range(1, 3):
        _child(store, number, description=f"Agent {number}")
    navigation = AgentNavigation(store)
    navigation.selected_index = 1

    fragments = _list_fragments(navigation)

    assert navigation.selected_index == 1
    assert all(
        style == "class:agent-list" and ">" not in text
        for line in fragments
        for style, text in line
    )


def test_agent_list_selection_highlight_follows_focus(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number in range(1, 3):
        _child(store, number, description=f"Agent {number}")
    navigation = AgentNavigation(store)

    class Layout:
        def __init__(self) -> None:
            self.focused: object | None = None

        def focus(self, control: object) -> None:
            self.focused = control

        def has_focus(self, control: object) -> bool:
            return self.focused is control

    layout = Layout()
    navigation.bind_layout(layout, Buffer())
    navigation.selected_index = 2

    navigation.focus_list()
    focused = _list_fragments(navigation)
    assert any(
        style == "class:agent-list.selected" and text.startswith("> ")
        for line in focused
        for style, text in line
    )

    # Down from the composer lands on the first row under the root row.
    assert navigation.selected_index == 1
    navigation.focus_composer()
    unfocused = _list_fragments(navigation)
    assert navigation.selected_index == 1
    assert all(
        style == "class:agent-list" and ">" not in text
        for line in unfocused
        for style, text in line
    )

    navigation.focus_list()
    refocused = _list_fragments(navigation)
    assert any(
        style == "class:agent-list.selected" and text.startswith("> ")
        for line in refocused
        for style, text in line
    )


def test_unfocused_paginated_agent_list_keeps_selected_page(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number in range(1, AGENT_LIST_PAGE_SIZE + 1):
        _child(store, number, description=f"Agent {number}")
    navigation = AgentNavigation(store)
    navigation.selected_index = AGENT_LIST_PAGE_SIZE

    fragments = _list_fragments(navigation)
    rendered = "\n".join(text for line in fragments for _, text in line)

    assert "Agent 5" in rendered
    assert "page 2/2 · 6 agents" in rendered
    assert "> " not in rendered
    assert all(style == "class:agent-list" for line in fragments for style, _ in line)


@pytest.mark.parametrize("child_count", [1, 2, 3, 4])
def test_agent_list_shows_all_rows_without_pager(
    tmp_path: Path, child_count: int
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number in range(1, child_count + 1):
        _child(store, number, description=f"Agent {number}")
    navigation = AgentNavigation(store)

    lines = _list_lines(navigation)

    assert len(lines) == child_count + 1
    assert not any("page " in line for line in lines)
    assert navigation.list_window.preferred_height(80, 20).preferred == len(lines)


def test_agent_list_paginates_six_entries_and_flips_with_selection(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number in range(1, AGENT_LIST_PAGE_SIZE + 1):
        _child(store, number, description=f"Agent {number}")
    navigation = AgentNavigation(store)

    first_page = _list_lines(navigation)
    assert len(first_page) == MAX_AGENT_LIST_ROWS
    assert "Agent 5" not in "\n".join(first_page)
    assert "page 1/2 · 6 agents" in first_page[-1]
    assert navigation.list_window.preferred_height(80, 20).preferred == 6

    navigation.selected_index = AGENT_LIST_PAGE_SIZE
    second_page = _list_lines(navigation)
    assert len(second_page) == 2
    assert "Agent 5" in second_page[0]
    assert "page 2/2 · 6 agents" in second_page[-1]
    assert navigation.page_index == 1
    assert navigation.list_window.preferred_height(80, 20).preferred == 2


def test_agent_list_selection_crossing_page_boundary_updates_page(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    for number in range(1, AGENT_LIST_PAGE_SIZE + 1):
        _child(store, number, description=f"Agent {number}")
    navigation = AgentNavigation(store)
    navigation.selected_index = AGENT_LIST_PAGE_SIZE - 1

    navigation.move_selection(1)

    assert navigation.page_index == 1
    assert "page 2/2 · 6 agents" in _list_lines(navigation)[-1]


async def _child_send_app(tmp_path: Path) -> tuple[TUIApp, ConversationStore, ConversationStore, object, list[str]]:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child_path = _child(store, 1, description="Worker", agent_type="worker")
    call = ToolCall("worker-call", "agent", {"prompt": "work"})
    store.register_agent_child(
        call,
        child_session_path=str(child_path),
        description="Worker",
        agent_type="worker",
        background=True,
        accepts_follow_ups=True,
        child_instance_id="root:worker",
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skip_mcp_mount=True, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app.loop.store.register_agent_child(
        call,
        child_session_path=str(child_path),
        description="Worker",
        agent_type="worker",
        background=True,
        accepts_follow_ups=True,
        child_instance_id="root:worker",
    )
    child = ConversationStore(child_path.parent, session_id=child_path.name)
    channel = app.loop._background_owner.conversation_channel
    delivery_flow = StepDeliveryFlow(
        child,
        wake_sink=lambda _source: channel.wake("root:worker"),
    )
    await delivery_flow.initialize()
    channel.register_delivery_flow("root:worker", delivery_flow)
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    app.loop._background_owner.register(
        "root:worker", watcher.cancel, watcher, parent_store=store
    )
    notices: list[str] = []
    app._print_system = notices.append
    app._agent_navigation.current_path = child_path
    app._agent_navigation.child_instance_id = lambda: "root:worker"
    session = app._make_session()
    app._active_session = session
    return app, store, child, session, notices


@pytest.mark.asyncio
async def test_child_send_rejection_preserves_text_and_does_not_submit_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, store, child, session, notices = await _child_send_app(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    async def reject(*args: object, **kwargs: object) -> str:
        del args, kwargs
        started.set()
        await asyncio.wait_for(release.wait(), 10)
        return "child finished"

    monkeypatch.setattr(agent_runtime, "send_to_run", reject)
    session.default_buffer.text = "keep me"
    assert app._submit_input(session.default_buffer.text) is False
    await asyncio.wait_for(started.wait(), 1)
    release.set()
    await asyncio.sleep(0.05)
    assert session.default_buffer.text == "keep me"
    assert any("child finished" in notice for notice in notices)
    assert await asyncio.to_thread(child.pending_prompts) == []
    assert branch_messages(store) == []
    await app.close()


@pytest.mark.asyncio
async def test_child_send_exception_preserves_text_and_shows_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, store, _child, session, notices = await _child_send_app(tmp_path)

    async def fail(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("send failed")

    monkeypatch.setattr(agent_runtime, "send_to_run", fail)
    session.default_buffer.text = "keep me"
    assert app._submit_input(session.default_buffer.text) is False
    await asyncio.sleep(0.05)
    assert session.default_buffer.text == "keep me"
    assert any("send failed" in notice for notice in notices)
    assert branch_messages(store) == []
    await app.close()


@pytest.mark.asyncio
async def test_child_send_success_keeps_same_text_typed_after_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, store, child, session, _notices = await _child_send_app(tmp_path)
    started = asyncio.Event()
    release = threading.Event()
    real_send = agent_runtime.send_to_run

    async def send(*args: object, **kwargs: object) -> str | None:
        started.set()
        await asyncio.to_thread(release.wait, 5)
        return await real_send(*args, **kwargs)

    monkeypatch.setattr(agent_runtime, "send_to_run", send)
    buffer = session.default_buffer
    buffer.text = "same"
    assert app._submit_input(buffer.text) is False
    await asyncio.wait_for(started.wait(), 1)
    buffer.text = "something else"
    buffer.text = "same"
    release.set()
    for _ in range(100):
        if not app._child_send_tasks:
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    def persisted_prompts() -> list[str]:
        with ConversationStore(
            child.session_dir.parent, session_id=child.session_id
        ) as persisted:
            return [entry.data["text"] for entry in persisted.pending_prompts()]

    assert await asyncio.to_thread(persisted_prompts) == ["same"]
    assert buffer.text == "same"
    assert branch_messages(store) == []
    await app.close()


@pytest.mark.asyncio
async def test_close_waits_for_in_flight_child_send_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, store, child, session, notices = await _child_send_app(tmp_path)
    started = asyncio.Event()
    release = threading.Event()
    real_send = agent_runtime.send_to_run

    async def send(*args: object, **kwargs: object) -> str | None:
        started.set()
        await asyncio.to_thread(release.wait, 5)
        return await real_send(*args, **kwargs)

    monkeypatch.setattr(agent_runtime, "send_to_run", send)
    session.default_buffer.text = "at exit"
    assert app._submit_input(session.default_buffer.text) is False
    await asyncio.wait_for(started.wait(), 1)
    closing = asyncio.create_task(app.close())
    await asyncio.sleep(0.05)
    assert not closing.done()
    notices_before_release = list(notices)
    release.set()
    await asyncio.wait_for(closing, 5)
    assert [entry.data["text"] for entry in await asyncio.to_thread(child.pending_prompts)] == ["at exit"]
    assert branch_messages(store) == []
    assert notices == notices_before_release


@pytest.mark.asyncio
async def test_send_to_run_ends_within_its_deadline_when_the_append_lock_is_held(
    tmp_path: Path,
) -> None:
    app, store, child, _session, _notices = await _child_send_app(tmp_path)
    lock_fd = os.open(child.session_dir / ".lock", os.O_RDWR)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        result = await agent_runtime.send_to_run(
            store,
            "root:worker",
            "blocked",
            owner=app.loop._background_owner,
            channel=app.loop._background_owner.conversation_channel,
        )
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
    assert result is not None and "timed out" in result
    assert await asyncio.to_thread(child.pending_prompts) == []
    await app.close()


@pytest.mark.parametrize("missing", ["conversation", "session"])
@pytest.mark.asyncio
async def test_send_to_run_rejects_a_missing_child_cleanly(
    tmp_path: Path, missing: str
) -> None:
    app, store, child, _session, _notices = await _child_send_app(tmp_path)
    child.close()
    if missing == "conversation":
        (child.session_dir / "conversation.jsonl").unlink()
    else:
        shutil.rmtree(child.session_dir)
    result = await agent_runtime.send_to_run(
        store,
        "root:worker",
        "anyone there",
        owner=app.loop._background_owner,
        channel=app.loop._background_owner.conversation_channel,
    )
    assert result is not None and "no live run/child" in result


@pytest.mark.asyncio
async def test_send_to_run_is_not_blocked_by_a_held_child_root_lock(tmp_path: Path) -> None:
    app, store, child, _session, _notices = await _child_send_app(tmp_path)
    root_fd = os.open(child.session_dir.parent, os.O_RDONLY)
    fcntl.flock(root_fd, fcntl.LOCK_EX)
    try:
        result = await agent_runtime.send_to_run(
            store,
            "root:worker",
            "while locked",
            owner=app.loop._background_owner,
            channel=app.loop._background_owner.conversation_channel,
        )
    finally:
        fcntl.flock(root_fd, fcntl.LOCK_UN)
        os.close(root_fd)
    assert isinstance(result, agent_runtime.FollowUpQueued)
    assert [
        entry.data["text"]
        for entry in await asyncio.to_thread(child.pending_prompts)
    ] == ["while locked"]
    await app.close()


@pytest.mark.asyncio
async def test_child_send_finishing_after_its_session_left_does_not_touch_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, store, child, session, notices = await _child_send_app(tmp_path)
    started = asyncio.Event()
    release = threading.Event()
    real_send = agent_runtime.send_to_run

    async def send(*args: object, **kwargs: object) -> str | None:
        started.set()
        await asyncio.to_thread(release.wait, 5)
        return await real_send(*args, **kwargs)

    monkeypatch.setattr(agent_runtime, "send_to_run", send)
    session.default_buffer.text = "during exit"
    assert app._submit_input(session.default_buffer.text) is False
    await asyncio.wait_for(started.wait(), 1)
    # run() releases UI ownership right before it restores the terminal; the
    # session stays the rendering context during a fork suspension.
    app._release_ui_ownership()
    notices_before = list(notices)
    send_tasks = tuple(task for task, _, _ in app._child_send_tasks.values())
    assert len(send_tasks) == 1
    release.set()
    await asyncio.wait_for(asyncio.gather(*send_tasks), 2)
    assert not app._child_send_tasks
    assert [
        entry.data["text"] for entry in await asyncio.to_thread(child.pending_prompts)
    ] == ["during exit"]
    assert session.default_buffer.text == "during exit"
    assert notices == notices_before
    assert branch_messages(store) == []
    assert app._active_session is session
    await app.close()


@pytest.mark.asyncio
async def test_child_send_double_enter_queues_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, store, child, session, _notices = await _child_send_app(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0
    real_send = agent_runtime.send_to_run

    async def send(*args: object, **kwargs: object) -> str | None:
        nonlocal calls
        calls += 1
        started.set()
        await asyncio.wait_for(release.wait(), 10)
        return await real_send(*args, **kwargs)

    monkeypatch.setattr(agent_runtime, "send_to_run", send)
    session.default_buffer.text = "once"
    assert app._submit_input(session.default_buffer.text) is False
    assert app._submit_input(session.default_buffer.text) is False
    await asyncio.wait_for(started.wait(), 1)
    release.set()
    await asyncio.sleep(0.05)
    assert calls == 1
    assert len(await asyncio.to_thread(child.pending_prompts)) == 1
    assert branch_messages(store) == []
    await app.close()


@pytest.mark.asyncio
async def test_enter_in_eligible_child_view_queues_for_child_not_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Worker", agent_type="worker")
    child.joinpath("agent_lifecycle.json").write_text(
        json.dumps({"description": "Worker", "agent_type": "worker", "state": "running", "handle": "root:worker"})
    )
    call = ToolCall("worker-call", "agent", {"prompt": "work"})
    store.register_agent_child(
        call,
        child_session_path=str(child),
        description="Worker",
        agent_type="worker",
        background=True,
        accepts_follow_ups=True,
        child_instance_id="root:worker",
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skip_mcp_mount=True, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app.loop.store.register_agent_child(
        call,
        child_session_path=str(child),
        description="Worker",
        agent_type="worker",
        background=True,
        accepts_follow_ups=True,
        child_instance_id="root:worker",
    )
    child_store = ConversationStore(child.parent, session_id=child.name)
    channel = app.loop._background_owner.conversation_channel
    channel.register_delivery_flow(
        "root:worker",
        StepDeliveryFlow(
            child_store,
            wake_sink=lambda _source: channel.wake("root:worker"),
        ),
    )
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    app.loop._background_owner.register(
        "root:worker", watcher.cancel, watcher, parent_store=app.loop.store
    )
    notices: list[str] = []
    loop = asyncio.get_running_loop()
    queued = asyncio.Event()

    def print_system(message: str) -> None:
        notices.append(message)
        if message.startswith("queued message for "):
            loop.call_soon_threadsafe(queued.set)

    app._print_system = print_system
    app._agent_navigation.current_path = child
    app._agent_navigation.child_instance_id = lambda: "root:worker"
    assert app._agent_navigation.child_view_active
    session = app._make_session()
    app._active_session = session
    started = asyncio.Event()
    release = threading.Event()
    real_send = agent_runtime.send_to_run

    async def send(*args: object, **kwargs: object) -> str | None:
        started.set()
        assert await asyncio.to_thread(release.wait, 10)
        return await real_send(*args, **kwargs)

    monkeypatch.setattr(agent_runtime, "send_to_run", send)
    session.default_buffer.text = "follow up"
    assert app._submit_input(session.default_buffer.text) is False
    await asyncio.wait_for(started.wait(), timeout=2)
    assert session.default_buffer.text == "follow up"
    release.set()
    await asyncio.wait_for(queued.wait(), timeout=2)
    assert session.default_buffer.text == ""
    assert [entry.data["text"] for entry in await asyncio.to_thread(ConversationStore(child.parent, session_id=child.name).pending_prompts)] == ["follow up"]
    assert branch_messages(store) == []
    assert "queued message for root:worker" in notices
    await app.close()


@pytest.mark.asyncio
async def test_enter_in_ineligible_child_view_keeps_text_and_does_not_submit(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Foreground")
    child.joinpath("agent_lifecycle.json").write_text(
        json.dumps({"description": "Foreground", "state": "running", "handle": "root:foreground"})
    )
    call = ToolCall("foreground-call", "agent", {"prompt": "work"})
    store.register_agent_child(
        call,
        child_session_path=str(child),
        description="Foreground",
        background=False,
        child_instance_id="root:foreground",
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skip_mcp_mount=True, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    app.loop.store.register_agent_child(
        call,
        child_session_path=str(child),
        description="Foreground",
        background=False,
        child_instance_id="root:foreground",
    )
    notices: list[str] = []
    app._print_system = notices.append
    app._agent_navigation.current_path = child
    app._agent_navigation.child_instance_id = lambda: "root:foreground"
    session = app._make_session()
    app._active_session = session
    session.default_buffer.text = "keep this"
    assert app._agent_navigation.child_view_active
    assert app._submit_input(session.default_buffer.text) is False
    assert session.default_buffer.text == "keep this"
    assert await asyncio.to_thread(ConversationStore(child.parent, session_id=child.name).pending_prompts) == []
    assert not any(message.role is MessageRole.USER for message in branch_messages(store))
    assert any("return to main" in notice for notice in notices)
    await app.close()


@pytest.mark.asyncio
async def test_child_view_keeps_main_route_visible(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    _child(store, 1, description="Leaf")
    navigation = AgentNavigation(store)

    class Layout:
        def __init__(self) -> None:
            self.focused: object | None = None

        def focus(self, control: object) -> None:
            self.focused = control

        def has_focus(self, control: object) -> bool:
            return self.focused is control

        @property
        def current_window(self) -> object | None:
            return self.focused

    layout = Layout()
    navigation.bind_layout(layout, Buffer())
    navigation.selected_index = 1
    navigation.open_selected()
    await navigation.wait_for_publication()

    assert navigation.list_visible
    assert [entry.label for entry in navigation.entries] == ["main"]
    assert layout.focused is navigation.transcript_window
    navigation.focus_child_list()
    assert layout.focused is navigation.list_window


def test_list_shows_child_state_and_recursive_breadcrumb(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore", agent_type="research")
    grandchild_store = ConversationStore(child / "agents", session_id="1")
    grandchild_store.agent_lifecycle_path.write_text(
        json.dumps(
            {
                "description": "Inspect",
                "agent_type": "code",
                "state": "running",
            }
        )
    )
    grandchild = grandchild_store.session_dir

    navigation = AgentNavigation(store)

    # the root records no state; its row takes the live turn state (entry_state)
    assert [(entry.label, entry.state) for entry in navigation.entries] == [
        ("main", ""),
        ("Explore", "running"),
    ]

    navigation.selected_index = 1
    navigation.open_selected()
    assert "".join(text for _, text in navigation._breadcrumb_fragments()) == "main > Explore · model: default"
    assert [(entry.label, entry.state) for entry in navigation.entries] == [
        ("main", ""),
        ("Inspect", "running"),
    ]

    navigation.selected_index = 1
    navigation.open_selected()
    assert "".join(text for _, text in navigation._breadcrumb_fragments()) == (
        "main > Explore · model: default > Inspect · model: default"
    )
    assert navigation.current_path == grandchild


def test_breadcrumb_colours_main_and_subagent_crumbs(tmp_path: Path) -> None:
    from zeta.tui import theme

    store = ConversationStore(tmp_path / "sessions", session_id="root")
    _child(store, 1, description="Explore")
    navigation = AgentNavigation(store)
    navigation._breadcrumb_labels[:] = ["main", "Explore", "Inspect"]

    fragments = navigation._breadcrumb_fragments()
    crumbs = [
        (style, text)
        for style, text in fragments
        if style != "class:agent-breadcrumb"
    ]

    assert crumbs[0] == ("class:agent-breadcrumb.main", "main")
    assert all(
        style == "class:agent-breadcrumb.child" for style, _ in crumbs[1:]
    )
    assert [text for _, text in crumbs[1:]] == ["Explore", "Inspect"]
    # The breadcrumb classes resolve to distinct identity colours.
    rules = agent_card.agent_navigation_style_rules()
    assert rules["agent-breadcrumb.main"] != rules["agent-breadcrumb.child"]
    assert theme.AGENT_MAIN in rules["agent-breadcrumb.main"]


def test_main_row_is_first_and_is_a_back_route(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    grandchild_store = ConversationStore(child / "agents", session_id="1")
    grandchild_store.agent_lifecycle_path.write_text(
        json.dumps({"description": "Inspect", "state": "running"})
    )
    grandchild = grandchild_store.session_dir
    navigation = AgentNavigation(store)

    assert navigation.entries[0].label == "main"
    navigation.open_selected()
    assert navigation.current_path == child
    navigation.move_selection(-1)
    assert navigation.entries[navigation.selected_index].label == "main"
    navigation.open_selected()
    assert navigation.current_path == store.session_dir
    assert navigation.selected_index == 1
    assert grandchild.exists()


def test_child_view_reuses_markdown_and_tool_card_rendering(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    read = ToolCall("read-1", "read", {"path": "app.py"})
    edit = ToolCall(
        "edit-1",
        "edit",
        {"path": "app.py", "old_string": "before", "new_string": "after"},
    )
    child_store = ConversationStore(child.parent, session_id=child.name)
    for index in range(MAX_AGENT_VIEW_LINES):
        child_store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"older {index}")])
        )
    child_store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("**markdown answer**"), ToolUseContent(read)],
        )
    )
    child_store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(read.id, "print('safe')"),
        )
    )
    child_store.append_message(
        Message(MessageRole.ASSISTANT, [ToolUseContent(edit)])
    )
    child_store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(edit.id, "<!DOCTYPE HTML>" + " dump" * 10_000),
        )
    )

    navigation = AgentNavigation(store)
    navigation.open_selected()
    rendered = Text.from_ansi(
        navigation.transcript_control.transcript.render(120)
    ).plain

    assert read_agent_transcript(child)[0].endswith("older lines omitted]")
    assert "markdown answer" in rendered
    assert "read app.py" in rendered
    assert "edit app.py" in rendered
    assert "tool result:" not in rendered
    assert "<!DOCTYPE HTML>" not in rendered
    assert any(
        type(unit).__name__ == "_ToolUnit"
        for unit in navigation.transcript_control.transcript.units
    )


def test_child_replay_bounds_thoughts_and_text_before_rendering(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    child_store = ConversationStore(child.parent, session_id=child.name)
    long_text = "x" * 3_000
    child_store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [
                ThinkingContent("\n".join(f"thought {index}" for index in range(400))),
            ],
        )
    )
    child_store.append_message(Message(MessageRole.ASSISTANT, [TextContent(long_text)]))

    navigation = AgentNavigation(store)
    navigation.open_selected()
    assert navigation.transcript_control.transcript.toggle_all_folds()
    rendered_lines = navigation.transcript_control.transcript.lines(120)
    rendered = "\n".join(rendered_lines)

    assert len(rendered_lines) > MAX_AGENT_VIEW_LINES
    assert "thought 0" in rendered
    assert "thought 399" in rendered
    assert long_text not in rendered
    assert "x" * 2_001 not in rendered
    assert rendered.count("x") <= 2_000
    assert "older lines omitted" not in rendered


def test_child_replay_caps_rendered_rows_at_multiple_widths(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Wide thought")
    child_store = ConversationStore(child.parent, session_id=child.name)
    child_store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ThinkingContent("\n".join(f"thought {index} " + "x" * 1_980 for index in range(100)))],
        )
    )

    navigation = AgentNavigation(store)
    navigation.open_selected()
    assert navigation.transcript_control.transcript.toggle_all_folds()

    for width in (40, 80, 120):
        rendered_lines = navigation.transcript_control.transcript.lines(width)
        rendered = "\n".join(rendered_lines)
        assert len(rendered_lines) > MAX_AGENT_VIEW_LINES
        assert Text.from_ansi(rendered_lines[0]).plain == "✱ thought"
        assert "thought 0" in rendered
        assert "thought 99" in rendered
        assert "older lines omitted" not in rendered
        transcript = navigation.transcript_control.transcript
        transcript.create_content(width, 10)
        assert transcript._locations(width)[0] == (transcript._units[0], 0)


def test_child_replay_caps_mixed_tool_rows_at_multiple_widths(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Mixed rows")
    child_store = ConversationStore(child.parent, session_id=child.name)
    for index in range(30):
        child_store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [ThinkingContent(f"thought {index} " + "x" * 300)],
            )
        )
        call = ToolCall(
            f"call-{index}",
            "read",
            {"path": "src/example.py", "detail": "x" * 150},
        )
        child_store.append_message(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)])
        )
        child_store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [],
                tool_result=ToolResult(call.id, "result " + "y" * 500),
            )
        )

    navigation = AgentNavigation(store)
    navigation.open_selected()
    assert navigation.transcript_control.transcript.toggle_all_folds()
    for width in (40, 80, 120):
        rendered_lines = navigation.transcript_control.transcript.lines(width)
        rendered = "\n".join(rendered_lines)
        assert len(rendered_lines) > MAX_AGENT_VIEW_LINES
        assert Text.from_ansi(rendered_lines[0]).plain == "✱ thought"
        assert "thought 0" in rendered
        assert "thought 29" in rendered
        assert "older lines omitted" not in rendered
        transcript = navigation.transcript_control.transcript
        transcript.create_content(width, 10)
        locations = transcript._locations(width)
        assert locations[0] == (transcript._units[0], 0)


def test_child_replay_sanitizes_markdown_and_thought_controls() -> None:
    controls = "\x9b31mCSI\x9b0m \x9dOSC\x9c \x90DCS\x9c"
    control = agent_card.AgentTranscriptControl()
    control.presenter.console = Console(
        file=StringIO(), force_terminal=True, color_system="truecolor"
    )
    transcript = control.transcript
    presenter = control.presenter
    message = Message(
        MessageRole.ASSISTANT,
        [ThinkingContent(controls), TextContent(controls)],
    )

    render_replayed_message(
        message,
        presenter=presenter,
        print_unit=presenter.print_unit,
        tool_calls={},
        include_thoughts=True,
        entry_id="a1",
    )
    rendered = transcript.render(80)

    assert "\x9b" not in rendered
    assert "\x9d" not in rendered
    assert "\x90" not in rendered
    assert "OSC" not in rendered
    assert "DCS" not in rendered


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("codex", "child thought"),
        ("claude", "**child thought**"),
        (None, "**child thought**"),
    ],
)
def test_child_replay_uses_child_provider_metadata(
    tmp_path: Path,
    provider: str | None,
    expected: str,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    if provider is not None:
        child.joinpath("meta.json").write_text(
            json.dumps(
                {
                    "provider": provider,
                    "model": "gpt-5.4" if provider == "codex" else "claude-sonnet-4-6",
                    "override_audit": [],
                }
            )
        )
    child_store = ConversationStore(child.parent, session_id=child.name)
    child_store.append_message(
        Message(MessageRole.ASSISTANT, [ThinkingContent("**child thought**")])
    )

    navigation = AgentNavigation(store)
    navigation.open_selected()
    assert navigation.transcript_control.transcript.toggle_all_folds()
    rendered = Text.from_ansi(
        navigation.transcript_control.transcript.render(120)
    ).plain

    assert expected in rendered
    if provider == "codex":
        assert "**child thought**" not in rendered


def test_child_replay_renders_a_tool_start_only_after_the_call_started(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    child_store = ConversationStore(child.parent, session_id=child.name)
    call = ToolCall("pending-1", "read", {"path": "app.py"})
    child_store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    stream = ChildStream(str(child), "root:1")
    navigation = AgentNavigation(store)
    try:
        navigation.open_selected()
        control = navigation.transcript_control
        assert "read app.py" not in Text.from_ansi(control.transcript.render(120)).plain

        stream.observe(StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call))
        control.render_live_text()
        assert "read app.py" in Text.from_ansi(control.transcript.render(120)).plain
        assert any(type(unit).__name__ == "_ToolUnit" for unit in control.transcript.units)
    finally:
        stream.close()
        asyncio.run(navigation.close())
        child_store.close()
        store.close()


def test_truncated_tool_result_keeps_card_and_sanitizes_output(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Shell")
    call = ToolCall("bash-1", "bash", {"command": "printf output"})
    child_store = ConversationStore(child.parent, session_id=child.name)
    child_store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    child_store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(
                call.id,
                "\n".join(f"\x1b[41mline-{index}\x1b[0m" for index in range(300)),
            ),
        )
    )

    navigation = AgentNavigation(store)
    navigation.open_selected()
    rendered = navigation.transcript_control.transcript.render(120)
    plain = Text.from_ansi(rendered).plain

    assert "bash" in plain
    assert "tool result:" not in plain
    assert "\x1b[41m" not in rendered
    assert any(
        type(unit).__name__ == "_ToolUnit"
        for unit in navigation.transcript_control.transcript.units
    )


def test_replay_defaults_keep_main_transcript_presentation() -> None:
    call = ToolCall("read-1", "read", {"path": "main.py"})
    assistant = Message(
        MessageRole.ASSISTANT,
        [ThinkingContent("private plan"), TextContent("visible answer"), ToolUseContent(call)],
    )
    result = Message(
        MessageRole.TOOL_RESULT,
        [],
        tool_result=ToolResult(call.id, "output"),
    )
    units: list[object] = []
    tool_calls: dict[str, ToolCall] = {}

    render_replayed_message(
        assistant,
        presenter=object(),
        print_unit=units.append,
        tool_calls=tool_calls,
        entry_id=None,
    )
    render_replayed_message(
        result,
        presenter=SimpleNamespace(render_event=render_event),
        print_unit=units.append,
        tool_calls=tool_calls,
        entry_id=None,
    )

    plain = "\n".join(getattr(unit, "plain", "") for unit in units)
    assert "visible answer" in plain
    assert "private plan" not in plain
    assert len(units) == 2


def test_child_transcript_excludes_nested_child_calls_and_is_bounded(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    nested_store = ConversationStore(child / "agents", session_id="1")
    nested_store.agent_lifecycle_path.write_text(
        json.dumps({"description": "Nested", "agent_type": "general", "state": "completed"})
    )
    nested = nested_store.session_dir
    _message(
        child,
        "assistant",
        [
            {"type": "text", "text": "direct output"},
            {
                "type": "tool_use",
                "tool_call": {"name": "websearch", "arguments": {"query": "direct"}},
            },
        ],
    )
    _message(
        nested,
        "assistant",
        [
            {
                "type": "tool_use",
                "tool_call": {"name": "websearch", "arguments": {"query": "nested"}},
            }
        ],
    )
    with child.joinpath("conversation.jsonl").open("a") as handle:
        for index in range(MAX_AGENT_VIEW_LINES + 20):
            handle.write(
                json.dumps(
                    {
                        "type": "message",
                        "data": {
                            "message": {
                                "role": "assistant",
                                "content": [{"type": "text", "text": f"line {index}"}],
                            }
                        },
                    }
                )
                + "\n"
            )

    lines = read_agent_transcript(child)

    assert len(lines) == MAX_AGENT_VIEW_LINES + 1
    assert "query=nested" not in "\n".join(lines)
    assert lines[0] == "[older lines omitted]"




def test_child_transcript_exact_fit_has_no_truncation_marker(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Exact")
    with child.joinpath("conversation.jsonl").open("w") as handle:
        for index in range(MAX_AGENT_VIEW_LINES):
            handle.write(
                json.dumps(
                    {
                        "type": "message",
                        "data": {
                            "message": {
                                "role": "assistant",
                                "content": [{"type": "text", "text": f"line {index}"}],
                            }
                        },
                    }
                )
                + "\n"
            )

    lines = read_agent_transcript(child)

    assert len(lines) == MAX_AGENT_VIEW_LINES
    assert lines[0] == "assistant: line 0"


def test_child_transcript_reports_boundary_byte_omission(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Boundary")
    row_size = MAX_AGENT_SCAN_BYTES // MAX_AGENT_VIEW_LINES
    with child.joinpath("conversation.jsonl").open("w") as handle:
        for index in range(MAX_AGENT_VIEW_LINES + 132):
            message = {
                "type": "message",
                "data": {
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"line {index}"}],
                    }
                },
            }
            encoded = json.dumps(message)
            message["data"]["message"]["content"][0]["text"] += "x" * (
                row_size - len(encoded.encode()) - 1
            )
            encoded = json.dumps(message)
            assert len(encoded.encode()) + 1 == row_size
            handle.write(encoded + "\n")

    lines = read_agent_transcript(child)

    assert lines[0] == "[older lines omitted]"
    assert lines[1].startswith("assistant: line 132")


def test_child_transcript_reports_overflow_count(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Overflow")
    with child.joinpath("conversation.jsonl").open("w") as handle:
        for index in range(MAX_AGENT_VIEW_LINES + 132):
            handle.write(
                json.dumps(
                    {
                        "type": "message",
                        "data": {
                            "message": {
                                "role": "assistant",
                                "content": [{"type": "text", "text": f"line {index}"}],
                            }
                        },
                    }
                )
                + "\n"
            )

    lines = read_agent_transcript(child)

    assert lines[0] == "[older lines omitted]"
    assert lines[-1] == f"assistant: line {MAX_AGENT_VIEW_LINES + 131}"


def test_child_transcript_scans_only_a_bounded_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    row = {
        "type": "message",
        "data": {
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "tail"}],
            }
        },
    }
    path = child / "conversation.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for _ in range(10_000)))
    parsed_rows = 0
    load_session_json = agent_view_state.load_session_json

    def count_rows(raw_line: bytes) -> object:
        nonlocal parsed_rows
        parsed_rows += 1
        return load_session_json(raw_line)

    monkeypatch.setattr(agent_view_state, "load_session_json", count_rows)
    lines = read_agent_transcript(child)

    assert lines[-1] == "assistant: tail"
    assert parsed_rows < 10_000


_TRUNCATION_SWEEP_CASES = tuple(
    product(
        (False, True),
        (1, 2, 5),
        ("uniform", "mixed"),
        ("below", "at", "above"),
        ("start", "boundary", "mid-row"),
        ("single", "mixed-pair"),
    )
)


@pytest.mark.parametrize(
    "header,line_count,byte_sizes,total_size,landing,message_layout",
    _TRUNCATION_SWEEP_CASES,
)
def test_child_transcript_truncation_accounting_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    header: bool,
    line_count: int,
    byte_sizes: str,
    total_size: str,
    landing: str,
    message_layout: str,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Sweep")
    limit = MAX_AGENT_VIEW_LINES
    group_lines = line_count if message_layout == "single" else line_count * 2 + 1
    if total_size == "below":
        message_count = max(1, (limit - group_lines) // group_lines)
    elif total_size == "at":
        message_count = max(1, limit // group_lines)
    else:
        message_count = limit // group_lines + 132

    rows: list[bytes] = []
    if header:
        rows.append(
            (
                json.dumps(
                    {"type": "header", "data": {"schema": "test"}},
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()
        )
    rendered: list[str] = []
    for index in range(message_count):
        parts = (
            ((line_count, ""),)
            if message_layout == "single"
            else ((line_count, "a"), (line_count + 1, "b"))
        )
        for part_index, (part_lines, suffix) in enumerate(parts):
            target_size = 512 if byte_sizes == "uniform" else 384 + (index % 2) * 256
            text_lines = [
                f"message {index}{suffix} line {line}" for line in range(part_lines)
            ]
            message = {
                "type": "message",
                "data": {
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "\n".join(text_lines)}],
                    }
                },
            }
            while len(json.dumps(message, separators=(",", ":")).encode()) + 1 < target_size:
                text_lines[-1] += "x"
                message["data"]["message"]["content"][0]["text"] = "\n".join(text_lines)
            if (
                total_size == "above"
                and landing == "mid-row"
                and index == (100 if message_layout == "mixed-pair" else 131)
                and part_index == 0
            ):
                message["padding"] = "x" * 200_000
            encoded = json.dumps(message, separators=(",", ":")).encode() + b"\n"
            rows.append(encoded)
            rendered.extend(f"assistant: {line}" for line in text_lines)

    file_size = sum(len(row) for row in rows)
    prefix_message_count = 0
    if total_size == "above":
        prefix_message_count = (
            100 if message_layout == "mixed-pair" else 131
            if landing == "mid-row"
            else 132
        )
    elif total_size == "at" and header and landing == "boundary":
        prefix_message_count = 0
    elif total_size in {"below", "at"}:
        landing = "start"

    prefix_rows = (1 if header else 0) + prefix_message_count * (
        1 if message_layout == "single" else 2
    )
    prefix_end = sum(len(row) for row in rows[:prefix_rows])
    if total_size == "above" and landing == "mid-row":
        partial_row_end = sum(len(row) for row in rows[: prefix_rows + 1])
        scan_bytes = file_size - partial_row_end + 1
    elif landing == "boundary":
        scan_bytes = file_size - prefix_end
    else:
        scan_bytes = file_size + 1
    monkeypatch.setattr(agent_view_state, "MAX_AGENT_SCAN_BYTES", scan_bytes)
    child.joinpath("conversation.jsonl").write_bytes(b"".join(rows))

    lines = read_agent_transcript(child, limit=limit)

    if total_size == "above" or (
        total_size == "at" and header and landing == "boundary"
    ):
        expected_marker = "[older lines omitted]"
    else:
        expected_marker = None
    expected_tail = rendered[-limit:]
    assert lines == ([expected_marker] if expected_marker else []) + expected_tail


def test_child_transcript_keeps_tail_of_one_oversized_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    child.agent_lifecycle_path.write_text(
        json.dumps({"description": "Explore", "agent_type": "general", "state": "running"})
    )
    child.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("\n".join(f"line {index}" for index in range(100_000)))],
        )
    )

    raw_tail_sizes: list[int] = []
    recover_oversized_message = agent_view_state._oversized_message

    def record_raw_tail(raw_tail: bytes) -> object:
        raw_tail_sizes.append(len(raw_tail))
        return recover_oversized_message(raw_tail)

    # test-contract: seam measures the raw tail handed to the oversized-row parser
    monkeypatch.setattr(agent_view_state, "_oversized_message", record_raw_tail)
    lines = read_agent_transcript(child.session_dir)

    assert len(raw_tail_sizes) == 1
    assert raw_tail_sizes[0] <= MAX_AGENT_SCAN_BYTES
    assert lines[-1] == "assistant: line 99999"
    assert lines[0] == "[older lines omitted]"
    assert "transcript unavailable" not in lines


def test_transcript_control_scrolls_with_bounded_content(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    _append_child_line(child, "one  \ntwo  \nthree")
    navigation = AgentNavigation(store)
    navigation.selected_index = 1
    navigation.open_selected()

    content = navigation.transcript_control.create_content(80, 2)
    assert content.line_count == 3
    navigation.child_top()
    assert navigation.transcript_control.offset == 0
    navigation.child_bottom()
    assert navigation.transcript_control.offset == 1


def _append_child_lines(path: Path, lines: Iterable[str]) -> None:
    child_store = ConversationStore(path.parent, session_id=path.name)
    child_store.append_many(
        (
            "message",
            {
                "message": Message(
                    MessageRole.ASSISTANT, [TextContent(text)]
                ).to_dict()
            },
        )
        for text in lines
    )
    child_store.close()


def _append_child_line(path: Path, text: str) -> None:
    _append_child_lines(path, (text,))


def _visible_text(content: object) -> str:
    return "\n".join(
        "".join(text for _, text in content.get_line(index))
        for index in range(content.line_count)
    )


def _wheel(event_type: MouseEventType) -> MouseEvent:
    return MouseEvent(
        position=Point(x=0, y=0),
        event_type=event_type,
        button=MouseButton.NONE,
        modifiers=frozenset(),
    )




@pytest.mark.asyncio
async def test_subagent_view_does_not_jump_to_bottom_when_scrolled_up(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Running")
    for index in range(80):
        _append_child_line(child, f"line {index}")
    navigation = AgentNavigation(store)
    control = navigation.transcript_control
    load = control.activate(child)
    assert load is not None
    await await_or_fail(load, what="child transcript activation")
    control.create_content(80, 8)
    for _ in range(5):
        control.mouse_handler(_wheel(MouseEventType.SCROLL_UP))
    before = _visible_text(control.create_content(80, 8))

    _append_child_line(child, "new live output")
    refresh = control.activate(child)
    assert refresh is not None
    await await_or_fail(refresh, what="child transcript refresh")
    after = _visible_text(control.create_content(80, 8))

    assert after == before
    assert "new live output" in "\n".join(control.transcript.lines(80))
    assert not control.transcript.follow_tail


@pytest.mark.asyncio
async def test_subagent_view_follows_tail_when_at_bottom(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Running")
    for index in range(20):
        _append_child_line(child, f"line {index}")
    navigation = AgentNavigation(store)
    control = navigation.transcript_control
    load = control.activate(child)
    assert load is not None
    await await_or_fail(load, what="child transcript activation")
    control.create_content(80, 6)
    assert control.transcript.follow_tail

    _append_child_line(child, "new live output")
    refresh = control.activate(child)
    assert refresh is not None
    await await_or_fail(refresh, what="child transcript refresh")
    visible = _visible_text(control.create_content(80, 6))

    assert "new live output" in visible
    assert control.transcript.follow_tail


@pytest.mark.asyncio
async def test_subagent_view_renders_stored_non_message_rows_like_root(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="Rows")
    store = ConversationStore(child.parent, session_id=child.name)
    try:
        store.append_message(
            Message(
                MessageRole.USER,
                [TextContent("do the work")],
                metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value},
            )
        )
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [],
                metadata={
                    FAILED_TURN_MARKER: True,
                    FAILED_TURN_ERROR: ErrorInfo("auth_error", "login expired").to_dict(),
                },
            )
        )
        store.append_message(harness_notice("budget", "half the budget is used", event="budget"))
        store.append_task_notification(task_id="t1", command="sleep 9", exit_code=0)
        await store.append_turn_end_async("0" * 32, "user_stop")
    finally:
        store.close()
        root.close()
    control = agent_card.AgentTranscriptControl()
    try:
        load = control.activate(child)
        assert load is not None
        await await_or_fail(load, what="child transcript activation")
        rendered = Text.from_ansi(control.transcript.render(120)).plain
    finally:
        await control.close()

    assert "do the work" in rendered
    assert "login expired" in rendered
    # ctrl+y retries the root's turn, so the child card must not offer it.
    assert "retry: ctrl+y" not in rendered
    assert "[zeta] budget: half the budget is used" in rendered
    assert "sleep 9" in rendered
    assert "turn stopped by the user" in rendered


def _replacement_transcript(
    tmp_path: Path, session_id: str, text: str
) -> bytes:
    root = tmp_path / f"replacement-{text}"
    replacement = ConversationStore(root, session_id=session_id)
    replacement.append_message(
        Message(MessageRole.ASSISTANT, [TextContent(text)])
    )
    replacement.close()
    return (root / session_id / "conversation.jsonl").read_bytes()


@pytest.mark.asyncio
async def test_subagent_sync_rebuilds_after_file_replacement(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="Replace")
    _append_child_lines(child, (f"stale {index}" for index in range(20)))
    control = agent_card.AgentTranscriptControl()
    load = control.activate(child)
    assert load is not None
    await await_or_fail(load, what="child transcript activation")
    replacement = child / "replacement.jsonl"
    replacement.write_bytes(_replacement_transcript(tmp_path, child.name, "replacement"))

    os.replace(replacement, child / "conversation.jsonl")

    refresh = control.activate(child)
    assert refresh is not None
    await await_or_fail(refresh, what="child transcript refresh")
    assert control.transcript.units
    rendered = "\n".join(control.transcript.lines(80))
    assert "replacement" in rendered
    assert "stale" not in rendered


@pytest.mark.asyncio
async def test_inactive_child_views_keep_eight_scalar_states_and_reject_huge_drafts(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    children = [_child(root, index, description=f"Child {index}") for index in range(11)]
    for child in children:
        _append_child_lines(child, (f"line {child.name}",))
    control = agent_card.AgentTranscriptControl()
    try:
        for child in children:
            load = control.activate(child)
            assert load is not None
            await await_or_fail(load, what="child transcript activation")
        # The active child is not parked; the oldest two parked children were evicted.
        assert list(control._child_view_states) == children[2:10]
        assert all(
            isinstance(state, agent_view_state.InactiveViewState)
            for state in control._child_view_states.values()
        )

        control._composer_buffer = Buffer()
        control._composer_buffer.text = "x" * (256 * 1024 + 1)
        assert control.activate(children[0]) is None
        assert control._path == children[10]
        assert list(control._child_view_states) == children[2:10]
    finally:
        await control.close()
        root.close()


@pytest.mark.asyncio
async def test_subagent_sync_rebuilds_after_truncation(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="Truncate")
    _append_child_lines(child, (f"stale {index}" for index in range(20)))
    control = agent_card.AgentTranscriptControl()
    load = control.activate(child)
    assert load is not None
    await await_or_fail(load, what="child transcript activation")

    (child / "conversation.jsonl").write_bytes(
        _replacement_transcript(tmp_path, child.name, "short")
    )

    refresh = control.activate(child)
    assert refresh is not None
    await await_or_fail(refresh, what="child transcript refresh")
    assert control.transcript.units
    rendered = "\n".join(control.transcript.lines(80))
    assert "short" in rendered
    assert "stale" not in rendered


@pytest.mark.asyncio
async def test_subagent_sync_rebuilds_after_same_inode_rewrite(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="Rewrite")
    _append_child_lines(child, ("old content",))
    control = agent_card.AgentTranscriptControl()
    load = control.activate(child)
    assert load is not None
    await await_or_fail(load, what="child transcript activation")
    transcript = child / "conversation.jsonl"
    inode = transcript.stat().st_ino

    rows = [json.loads(line) for line in transcript.read_text().splitlines()]
    rows[1]["data"]["message"]["content"][0]["text"] = "new content"
    rewritten = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    with transcript.open("r+b") as handle:
        handle.seek(0)
        handle.write(rewritten.encode())
        handle.truncate()
    assert transcript.stat().st_ino == inode

    refresh = control.activate(child)
    assert refresh is not None
    await await_or_fail(refresh, what="child transcript refresh")
    assert control.transcript.units
    rendered = "\n".join(control.transcript.lines(80))
    assert "new content" in rendered
    assert "old content" not in rendered


@pytest.mark.asyncio
async def test_subagent_sync_rebuilds_active_branch_and_preserves_anchor(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(root, 1, description="Fork")
    child_store = ConversationStore(child.parent, session_id=child.name)
    entries = [
        child_store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"line {index}")])
        )
        for index in range(60)
    ]
    control = agent_card.AgentTranscriptControl()
    load = control.activate(child)
    assert load is not None
    await await_or_fail(load, what="child transcript activation")
    control.create_content(80, 8)
    control.top()
    control.scroll(10)
    before_content = control.create_content(80, 8)
    before = "\n".join(
        "".join(text for _, text in before_content.get_line(index))
        for index in range(control.offset, control.offset + 8)
    )
    assert "line 5" in before

    child_store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("new branch")]),
        parent_id=entries[39].id,
    )
    child_store.close()

    refresh = control.activate(child)
    assert refresh is not None
    await await_or_fail(refresh, what="child transcript refresh")
    assert control.transcript.units
    after_content = control.create_content(80, 8)
    after = "\n".join(
        "".join(text for _, text in after_content.get_line(index))
        for index in range(control.offset, control.offset + 8)
    )
    rendered = "\n".join(control.transcript.lines(80))
    assert after == before
    assert "new branch" in rendered
    assert "line 59" not in rendered


def test_nested_tool_events_stay_out_of_the_parent_transcript(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skip_mcp_mount=True, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    calls: list[object] = []
    app._presenter.handle_tool_event = lambda *args, **kwargs: calls.append(args)  # type: ignore[method-assign]

    handled = app._handle_tool_event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=ToolCall("nested", "read", {"path": "README.md"}),
            data={"agent_instance_id": "root:1"},
        )
    )

    assert not handled
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("open_child", [False, True])
async def test_child_approval_surfaces_when_view_is_closed_or_open(
    tmp_path: Path, open_child: bool
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    child_store = ConversationStore(child.parent, session_id=child.name)
    call = ToolCall("approval-1", "danger", {})
    seed_approval_request(child_store, call.id, call)
    child_instance_id = "root:1"
    policy = ApprovalPolicy(default="ask", store=store)
    policy.register_delegated(
        ApprovalRequest(call.id, call, child_instance_id=child_instance_id),
        child_store,
        child_instance_id=child_instance_id,
    )
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            store,
            approval_policy=policy,
            skip_mcp_mount=True,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
        console=Console(file=output, force_terminal=False),
    )
    if open_child:
        app._agent_navigation.selected_index = 1
        app._agent_navigation.open_selected()

    app._handle_background_event(
        StreamEvent(
            StreamEventType.TOOL_APPROVAL_START,
            tool_call=call,
            data={"agent_instance_id": child_instance_id},
        )
    )

    assert app.pending_approvals
    assert "danger" in output.getvalue()
    await app._handle_prompt_value(f"/approve {app.pending_approvals[0].key}")
    assert not app.pending_approvals
    assert (await child_store.approval_state(call.id))[1] == "allow"
    await app.close()
    child_store.close()


@pytest.mark.asyncio
async def test_child_approval_exits_navigation_in_full_screen(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    child = _child(store, 1, description="Explore")
    child_store = ConversationStore(child.parent, session_id=child.name)
    call = ToolCall("approval-full-screen", "danger", {})
    seed_approval_request(child_store, call.id, call)
    instance_id = "root:1"
    policy = ApprovalPolicy(default="ask", store=store)
    policy.register_delegated(
        ApprovalRequest(call.id, call, child_instance_id=instance_id),
        child_store,
        child_instance_id=instance_id,
    )
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            store,
            approval_policy=policy,
            skip_mcp_mount=True,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
        console=Console(force_terminal=False),
    )
    session = app._make_session()
    assert isinstance(session, FullScreenPromptSession)
    app._active_session = session
    app._install_full_screen_layout(session)
    app._agent_navigation.selected_index = 1
    app._agent_navigation.open_selected()
    assert app._agent_navigation.transcript_control._load_task is not None
    await asyncio.wait_for(
        app._agent_navigation.transcript_control._load_task, 10
    )
    assert app._agent_navigation.child_view_active

    app._handle_background_event(
        StreamEvent(
            StreamEventType.TOOL_APPROVAL_START,
            tool_call=call,
            data={"agent_instance_id": instance_id},
        )
    )
    assert app._agent_navigation.transcript_control._load_task is not None
    await asyncio.wait_for(
        app._agent_navigation.transcript_control._load_task, 10
    )

    assert app._agent_navigation.current_path == store.session_dir
    assert session.layout.has_focus(session.default_buffer)
    assert "danger" in app._transcript._base_render(80)
    await app._handle_prompt_value(f"/approve {app.pending_approvals[0].key}")
    assert not app.pending_approvals
    await app.close()
    child_store.close()


@pytest.mark.asyncio
async def test_child_views_hold_only_the_viewed_childs_descriptors(tmp_path: Path) -> None:
    """#1351: per-child stores ran the orchestrator out of descriptors. Across
    ten children (more than the eight parked views), a nested child, and three
    rounds of enter and leave, the viewed child alone holds descriptors: the
    count is the same for every child and every round, and leaving to main or
    closing the navigation gives them all back."""

    def open_fds() -> int:
        return len(os.listdir("/dev/fd"))

    store = ConversationStore(tmp_path / "sessions", session_id="root")
    children = [_child(store, number, description=f"child {number}") for number in range(1, 11)]
    parent = ConversationStore(children[0].parent, session_id=children[0].name)
    nested = _child(parent, 11, description="nested")
    parent.close()
    for path in (*children, nested):
        writer = ConversationStore(path.parent, session_id=path.name)
        writer.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"from {path.name}")]))
        writer.close()

    before_navigation = open_fds()
    navigation = AgentNavigation(store)
    try:
        await navigation.wait_for_publication()
        at_main = open_fds()

        async def go(path: Path) -> int:
            if path in navigation._path_stack:
                navigation.back_to_parent()
            else:
                navigation.selected_index = next(
                    index for index, entry in enumerate(navigation.entries) if entry.path == path
                )
                navigation.open_selected()
            await navigation.wait_for_publication()
            assert navigation.current_path == path
            return open_fds()

        viewing: dict[str, int] = {}
        for round_number in range(3):
            for child in children:
                viewing[f"round {round_number} {child.name}"] = await go(child)
                if child == children[0]:
                    viewing[f"round {round_number} nested"] = await go(nested)
                    viewing[f"round {round_number} back to {child.name}"] = await go(child)
                after_leave = await go(store.session_dir)
                assert after_leave == at_main, (
                    f"leaving {child.name} in round {round_number} kept "
                    f"{after_leave - at_main} descriptors open"
                )
        assert len(set(viewing.values())) == 1, f"descriptors differ per view: {viewing}"
        held = next(iter(viewing.values())) - at_main
        assert 0 < held <= 4, f"one child view holds {held} descriptors"
        await go(children[-1])
    finally:
        await navigation.close()
        after_close = open_fds()
        store.close()
    assert after_close == before_navigation, "closing navigation left a child's descriptors open"


def test_rebuilt_layout_follows_the_open_view(tmp_path: Path) -> None:
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl

    from zeta.tui.layout import TranscriptMargins

    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        navigation = AgentNavigation(store)
        navigation.current_path = store.session_dir / "agents" / "1"

        def bind() -> tuple[Layout, list[object]]:
            main = Window(FormattedTextControl("main", focusable=True))
            buffer = Buffer()
            margins = TranscriptMargins([Window(width=1), main, Window(width=1)])
            content = HSplit([margins, Window(BufferControl(buffer))])
            navigation.bind_transcript_layout(content, main)
            layout = Layout(content)
            navigation.bind_layout(layout, buffer, lambda: None)
            return layout, margins.children

        try:
            layout, slot = bind()
            assert slot[1] is navigation.view_container
            assert layout.has_focus(navigation.transcript_window)
            navigation.unbind_layout()
            # A remote view over the child holds the slot; the child transcript is not in the layout.
            remote = HSplit([Window(FormattedTextControl("remote", focusable=True))])
            navigation.show_external_view(remote, object())
            layout, slot = bind()
            assert slot[1] is remote
        finally:
            navigation.unbind_layout()
