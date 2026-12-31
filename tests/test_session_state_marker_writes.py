"""Child-marker writes keep the session_state.json bytes and the marker reads of base."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json

import pytest

from tests.support.owned import await_or_fail
from zeta.core.checkpoints import ConversationIntegrityError
from zeta.core.store import ConversationStore
from zeta.protocol.types import ToolCall

# sha256 of the normalized trace below, recorded on base ad8a89068 (before markers were
# copied on write), then with one change: allocate_agent_index no longer writes the file, so
# the "allocate" step lacks "agent_counter" until register writes it. A different value means
# the stored bytes or the marker reads changed.
_BASE_TRACE_SHA256 = "c005790a2a4094189b867900e52040a996ee4665ac0b6846be8428d43eaa0694"


def _resume(cwd: str) -> dict[str, object]:
    return {
        "account_pins": "pending",
        "background": True,
        "cwd": cwd,
        "depth": 1,
        "description": "resumable child",
        "effective_max_turns": None,
        "explicit_finish": False,
        "follow_up": False,
        "model": "gpt-5.6-sol",
        "preset": {
            "accepts_follow_ups": False,
            "allow_delegation": False,
            "explicit_finish": False,
            "max_child_depth": None,
            "max_turns": None,
            "name": "general",
            "preamble": "",
            "prompt_suffix": "",
            "source": "builtin",
            "tool_names": None,
        },
        "provider": "codex",
        "requested_max_turns": None,
        "requested_model": None,
        "selected_accounts": {},
    }


def _register(store: ConversationStore, index: int, **kwargs: object) -> None:
    store.register_agent_child(
        ToolCall(f"call-{index}", "agent", {"prompt": f"task {index}"}),
        child_session_path=f"agents/{index}",
        description=f"child {index}",
        **kwargs,
    )


def test_marker_sequence_writes_base_bytes_and_reads_base_markers(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    cwd = str(project)
    trace: list[str] = []
    owner = ConversationStore(tmp_path / "sessions", cwd=project)
    other = None
    try:

        def record(step: str, store: ConversationStore) -> None:
            raw = (owner.session_dir / "session_state.json").read_text()
            trace.append(f"{step}\n{raw}{json.dumps(store.agent_children(), sort_keys=True)}\n")

        for _ in range(4):
            owner.allocate_agent_index()
        record("allocate", owner)
        _register(owner, 1, background=True, child_instance_id="run-1", resume=_resume(cwd))
        _register(owner, 2, background=True, child_instance_id="run-2", agent_type="worker")
        _register(owner, 3, accepts_follow_ups=True, explicit_finish=True, turns_used=1)
        record("register", owner)
        owner.select_child_accounts("run-1", {"codex": "codex:me"})
        record("select", owner)
        owner.update_agent_child_turns("call-3", 4)
        record("turns in memory", owner)
        owner.persist_agent_child_turns("run-1", 2)
        record("turns persisted", owner)
        owner.set_todo_items([{"content": "wait for children", "status": "in_progress"}])
        record("todo", owner)

        # A second store object of the same session writes; the first must see it.
        other = ConversationStore(tmp_path / "sessions", session_id=owner.session_id)
        _register(other, 4, background=True, child_instance_id="run-4")
        other.finish_agent_child("run-2")
        record("other writer", other)
        owner.finish_agent_child("call-3")
        record("finish after other writer", owner)
        _register(owner, 5)
        record("register after other writer", owner)

        reopened = ConversationStore(tmp_path / "sessions", session_id=owner.session_id)
        try:
            assert reopened.agent_children() == owner.agent_children()
            trace.append(json.dumps(reopened.agent_children(), sort_keys=True))
        finally:
            reopened.close()
    finally:
        if other is not None:
            other.close()
        owner.close()

    normalized = "".join(trace).replace(cwd, "<project>")
    assert set(owner.agent_children()) == {"run-1", "run-4", "call-5"}
    assert owner.agent_children()["run-1"]["turns_used"] == 2
    assert owner.agent_children()["run-1"]["resume"]["account_pins"] == "selected"
    assert hashlib.sha256(normalized.encode()).hexdigest() == _BASE_TRACE_SHA256, normalized


def test_returned_markers_do_not_alias_the_store(tmp_path) -> None:
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    try:
        _register(store, 1, background=True, child_instance_id="run-1")
        returned = store.agent_children()
        returned["run-1"]["description"] = "corrupted"
        returned["run-1"]["tool_call"]["arguments"]["prompt"] = "corrupted"
        returned.pop("run-1")
        # Before any reload, which would replace memory from the file and hide aliasing.
        live = store._child_markers.get("run-1")
        assert live is not None
        live["resume"] = live["tool_call"]["arguments"]["prompt"] = "corrupted"
        live = store._child_markers.get("run-1")
        assert live is not None
        assert live["description"] == "child 1"
        assert live["tool_call"]["arguments"] == {"prompt": "task 1"}
        _register(store, 2)

        marker = store.agent_children()["run-1"]
        assert marker["description"] == "child 1"
        assert marker["tool_call"]["arguments"] == {"prompt": "task 1"}
        state = json.loads((store.session_dir / "session_state.json").read_text())
        assert state["agent_children"]["run-1"]["description"] == "child 1"
    finally:
        store.close()


def test_external_json_type_change_in_a_known_marker_is_reported(tmp_path) -> None:
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    try:
        _register(store, 1, turns_used=1)
        path = store.session_dir / "session_state.json"
        state = json.loads(path.read_text())
        # Equal under Python ``==`` (True == 1) but not a valid turn count.
        state["agent_children"]["call-1"]["turns_used"] = True
        path.write_text(json.dumps(state))

        with pytest.raises(ConversationIntegrityError, match="child marker is invalid"):
            _register(store, 2)
    finally:
        store.close()


def test_marker_writes_never_mutate_a_marker_in_place(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    owner = ConversationStore(tmp_path / "sessions", cwd=project)
    other = ConversationStore(tmp_path / "sessions", session_id=owner.session_id)
    seen: list[tuple[dict[str, object], str]] = []

    def observe(store: ConversationStore) -> None:
        markers = list(store._child_markers.baseline().values())
        if store._session_state_cache is not None:
            markers += store._session_state_cache[1][3]["agent_children"].values()
        seen.extend((marker, json.dumps(copy.deepcopy(marker), sort_keys=True)) for marker in markers)

    try:
        _register(owner, 1, background=True, child_instance_id="run-1", resume=_resume(str(project)))
        _register(owner, 2, turns_used=1)
        observe(owner)
        owner.select_child_accounts("run-1", {"codex": "codex:me"})
        observe(owner)
        owner.update_agent_child_turns("call-2", 3)
        observe(owner)
        owner.persist_agent_child_turns("run-1", 2)
        observe(owner)
        _register(other, 3)
        observe(other)
        other.update_agent_child_turns("call-3", 5)
        other.finish_agent_child("call-2")
        observe(other)
        owner.update_agent_child_turns("run-1", 4)
        owner.finish_agent_child("call-3")
        observe(owner)
    finally:
        other.close()
        owner.close()

    assert len(seen) > 10
    for marker, snapshot in seen:
        assert json.dumps(marker, sort_keys=True) == snapshot


@pytest.mark.asyncio
async def test_marker_commit_installs_when_the_owner_appended_before_install(tmp_path) -> None:
    from zeta.core.store._async_writes import _RegisterAgentChildCommand
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    try:

        async def owner_appends() -> None:
            # A tool result the owner appends on the loop while the marker write is durable.
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent("owner row")]))

        # test-contract: seam append on the owner between the durable write and its install.
        store._before_committed_install = owner_appends
        await asyncio.wait_for(
            store._commit_storage_command(
                _RegisterAgentChildCommand(
                    tool_call=ToolCall("call-1", "agent", {"prompt": "task"}),
                    child_session_path="agents/1",
                    description="child 1",
                    agent_type=None,
                    background=True,
                    child_instance_id="run-1",
                    accepts_follow_ups=False,
                    explicit_finish=False,
                    turns_used=0,
                )
            ),
            10,
        )
        del store._before_committed_install
        assert list(store.agent_children()) == ["run-1"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_cancel_reaches_child_ended_when_live_progress_lands_before_its_install(tmp_path) -> None:
    from zeta.core.agent_progress import (
        live_agent_lifecycle,
        publish_child_ended,
        register_child_run_sink,
    )

    child = ConversationStore(tmp_path / "sessions" / "agents", session_id="1")
    ended: list[tuple[str, object]] = []
    unregister = register_child_run_sink(
        lambda kind, run_id, row, _number, _store: kind == "ended" and ended.append((run_id, row["status"]))
    )
    try:
        child.start_agent_lifecycle(
            model="offline", handle="parent:1", started_at="2026-12-07T00:00:00+00:00",
            depth=1, agent_type="general", description="child",
        )

        async def turn_end_rests_child() -> None:
            # The child's turn ends on the loop (run_consumer._transition_idle) while the cancel is durable.
            child.update_agent_lifecycle(state="idle", current_step="idle, waiting for follow-up")

        # test-contract: seam a live progress write between the durable cancel and its install.
        child._before_committed_install = turn_end_rests_child
        await await_or_fail(child.mark_agent_canceled_async("call-1", reason="unspecified", current_step="canceled"), what="cancel write")
        del child._before_committed_install
        # conversation_channel.publish_completion publishes from this resident snapshot.
        publish_child_ended("parent:1", 1, child.agent_lifecycle())
        assert ended == [("parent:1", "canceled")], child.agent_lifecycle()
        # The TUI card reads the live snapshot first; the raced idle snapshot must not outlive the cancel.
        assert live_agent_lifecycle(child.agent_lifecycle_path) is None
    finally:
        unregister()
        child.close()


@pytest.mark.asyncio
async def test_progress_writes_after_a_terminal_install_leave_the_lifecycle_final(tmp_path) -> None:
    from zeta.core.agent_progress import (
        live_agent_lifecycle,
        publish_child_ended,
        register_child_run_sink,
    )

    child = ConversationStore(tmp_path / "sessions" / "agents", session_id="1")
    ended: list[tuple[str, object]] = []
    unregister = register_child_run_sink(
        lambda kind, run_id, row, _number, _store: kind == "ended" and ended.append((run_id, row["status"]))
    )
    try:
        child.start_agent_lifecycle(
            model="offline", handle="parent:1", started_at="2026-12-07T00:00:00+00:00",
            depth=1, agent_type="general", description="child",
        )
        await await_or_fail(child.mark_agent_canceled_async("call-1", reason="unspecified", current_step="canceled"), what="cancel write")
        terminal = child.agent_lifecycle()
        # The turn ends after the cancel returns (_abort_runtime, run_consumer._transition_idle), then late progress.
        child.update_agent_lifecycle(state="idle", current_step="idle, waiting for follow-up", idle_since="2026-12-07T00:00:01+00:00")
        child.update_agent_lifecycle(current_step="late step", turns_used=3, tool_calls=1, progress=True)
        child.update_agent_lifecycle()
        assert child.agent_lifecycle() == terminal
        assert live_agent_lifecycle(child.agent_lifecycle_path) is None
        publish_child_ended("parent:1", 1, child.agent_lifecycle())
        assert ended == [("parent:1", "canceled")]
    finally:
        unregister()
        child.close()
