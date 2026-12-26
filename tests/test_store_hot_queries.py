from __future__ import annotations

import asyncio
import fcntl
import json
import multiprocessing
import os
import sqlite3
from pathlib import Path

import pytest

from tests.support.branch_reads import branch_entries
from tests.support.notification_fixtures import seed_completion
from tests.support.processes import wait_ready
from zeta.core.store import ConversationStore
from zeta.core.store._history_index import HistoryIndex
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)


@pytest.mark.parametrize("old_version", [3, 999])
def test_approval_index_rebuilds_noncurrent_schema_without_changing_authority(
    tmp_path: Path, old_version: int
) -> None:
    store = ConversationStore(tmp_path, session_id=f"schema-{old_version}")
    call = ToolCall(f"call-{old_version}", "bash", {"cmd": "pwd"})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    transcript = store.path.read_bytes()
    sidecar = store.session_dir / "history-index.sqlite3"
    store.close()

    with sqlite3.connect(sidecar) as connection:
        facts = json.loads(
            connection.execute("SELECT value FROM meta WHERE key='facts'").fetchone()[0]
        )
        facts["schema_version"] = old_version
        connection.execute(
            "UPDATE meta SET value=? WHERE key='facts'",
            (json.dumps(facts, separators=(",", ":"), sort_keys=True),),
        )

    reopened = ConversationStore(tmp_path, session_id=f"schema-{old_version}")
    try:
        assert asyncio.run(reopened.approval_state(call.id)) == (call, None)
        assert reopened.path.read_bytes() == transcript
    finally:
        reopened.close()
    with sqlite3.connect(sidecar) as connection:
        rebuilt = json.loads(
            connection.execute("SELECT value FROM meta WHERE key='facts'").fetchone()[0]
        )
        assert rebuilt["schema_version"] == HistoryIndex.SCHEMA_VERSION
        assert connection.execute(
            "SELECT request_entry_id FROM active_approval_requests WHERE request_id=?",
            (call.id,),
        ).fetchone()


def _unexpected_history_scan(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("hot state query scanned conversation history")


def _hold_append_lock(lock_path: Path, ready: object, release: object) -> None:
    with lock_path.open("r+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        ready.set()  # type: ignore[attr-defined]
        if not release.wait(timeout=30):  # type: ignore[attr-defined]
            raise TimeoutError("append lock release was not signaled")


def _append_approval_while_holding_lock(
    root: Path,
    ready: object,
    release: object,
) -> None:
    writer = ConversationStore(root, session_id="shared")
    request = ToolCall("mid-append", "read", {"path": "README.md"})
    with writer._append_lock():
        writer._append_row_unlocked(
            "message",
            {
                "message": Message(
                    MessageRole.ASSISTANT, [ToolUseContent(request)]
                ).to_dict(),
                "approval_requests": [
                    {"request_id": request.id, "tool_call": request.to_dict()}
                ],
            },
        )
        ready.set()  # type: ignore[attr-defined]
        if not release.wait(timeout=30):  # type: ignore[attr-defined]
            raise TimeoutError("approval append release was not signaled")


def test_approval_queries_use_incremental_state_without_replay(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    pending = ToolCall("pending", "read", {"path": "README.md"})
    resolved = ToolCall("resolved", "bash", {"command": "pwd"})
    store.append_message_with_approval_requests(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(pending), ToolUseContent(resolved)],
        ),
        [(pending.id, pending), (resolved.id, resolved)],
    )
    assert store.resolve_approval(resolved.id, "deny")
    store.branch_refs = _unexpected_history_scan  # type: ignore[method-assign]

    page = asyncio.run(store.pending_approval_page())
    assert page.items == ((pending.id, pending.to_dict()),)
    assert asyncio.run(store.approval_state(pending.id)) == (pending, None)
    assert asyncio.run(store.approval_state(resolved.id)) == (resolved, "deny")


def test_pending_approvals_sees_external_append(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    reader = ConversationStore(root, session_id="shared")
    writer = ConversationStore(root, session_id="shared")
    request = ToolCall("external", "read", {"path": "README.md"})

    writer.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(request)]),
        [(request.id, request)],
    )

    assert asyncio.run(reader.pending_approval_page()).items == ((request.id, request.to_dict()),)


def test_pending_approvals_does_not_wait_for_held_lock_when_unchanged(
    tmp_path: Path,
) -> None:
    root = tmp_path / "sessions"
    reader = ConversationStore(root, session_id="shared")
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    release = context.Event()
    process = context.Process(
        target=_hold_append_lock,
        args=(reader.lock_path, ready, release),
    )
    process.start()
    try:
        wait_ready(ready, what="forked append lock holder")
        reader._append_lock = _unexpected_history_scan  # type: ignore[method-assign]
        assert asyncio.run(reader.pending_approval_page()).items == ()
    finally:
        release.set()
        process.join(timeout=2)
    assert process.exitcode == 0


def test_pending_approvals_does_not_block_on_writer_mid_append(
    tmp_path: Path,
) -> None:
    root = tmp_path / "sessions"
    with ConversationStore(root, session_id="shared"):
        pass
    reader = ConversationStore(root, session_id="shared", _read_only=True)
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    release = context.Event()
    process = context.Process(
        target=_append_approval_while_holding_lock,
        args=(root, ready, release),
    )
    process.start()
    try:
        wait_ready(ready, what="forked append lock holder")
        reader._load = _unexpected_history_scan  # type: ignore[method-assign]
        assert asyncio.run(reader.pending_approval_page()).items == ()
    finally:
        release.set()
        process.join(timeout=2)
    assert process.exitcode == 0
    del reader._load
    request = ToolCall("mid-append", "read", {"path": "README.md"})
    assert asyncio.run(reader.pending_approval_page()).items == ((request.id, request.to_dict()),)


def test_fast_path_detects_same_size_rewrite_with_restored_mtime(
    tmp_path: Path,
) -> None:
    root = tmp_path / "sessions"
    store = ConversationStore(root, session_id="shared")
    request = ToolCall("rewrite", "read", {"path": "README.md"})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(request)]),
        [(request.id, request)],
    )
    assert store.resolve_approval(request.id, "allow")
    original_stat = store.path.stat()
    original = store.path.read_bytes()
    rewritten = original.replace(b'"decision":"allow"', b'"decision":"abort"')
    assert rewritten != original
    assert len(rewritten) == len(original)

    store.path.write_bytes(rewritten)
    os.utime(
        store.path,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )
    rewritten_stat = store.path.stat()
    assert (
        rewritten_stat.st_ino,
        rewritten_stat.st_size,
        rewritten_stat.st_mtime_ns,
    ) == (original_stat.st_ino, original_stat.st_size, original_stat.st_mtime_ns)
    # Linux stamps ctime from the coarse kernel clock, so a rewrite in the same
    # tick keeps the observed ctime. Date the store's observation before the
    # rewrite so only ctime tells them apart on every filesystem.
    device, inode, ctime_ns = store._log_identity
    store._log_identity = (device, inode, ctime_ns - 1)

    store._sync_log_without_waiting()

    assert asyncio.run(store.approval_state(request.id))[1] == "abort"


def test_compaction_marker_count_does_not_snapshot_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    for index in range(100):
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(f"row {index}")]),
                MessageOrigin.USER,
            )
        )
    store.append_compaction_marker("summary", 1, 2)

    def unexpected_snapshot(_entry: object) -> object:
        raise AssertionError("marker count copied an entry payload")

    monkeypatch.setattr(ConversationStore, "_snapshot_entry", unexpected_snapshot)

    assert store.compaction_marker_count() == 1


def test_compaction_marker_count_includes_replaced_markers(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    first = store.append_compaction_marker("first", 1, 2)
    second = store.append_compaction_marker(
        "second", 1, 2, replaces=[first.id]
    )
    store.append_compaction_marker("third", 1, 2, replaces=[second.id])

    assert store.compaction_marker_count() == 3


def test_tool_result_query_uses_incremental_state_without_replay(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    result = ToolResult("call-1", "done")
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("history")]), MessageOrigin.USER))
    store.append_message(with_message_origin(Message(MessageRole.USER, [], tool_result=result), MessageOrigin.USER))
    store.branch_refs = _unexpected_history_scan  # type: ignore[method-assign]

    assert store.tool_result("call-1") == result
    assert store.tool_result("missing") is None


def test_notification_queries_use_incremental_state_without_branch_scan(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("history")]), MessageOrigin.USER))
    notification = seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    store.mark_agent_notification_presented_to_tui(notification.id)
    store.append_many([("notification_ack", {"notification_id": notification.id})])
    assert [entry.id for entry in store.agent_notifications(pending_only=False)] == [
        notification.id
    ]
    store.branch_refs = _unexpected_history_scan  # type: ignore[method-assign]

    assert store.agent_notifications() == []
    assert store.is_agent_notification_presented_to_tui(notification.id)


def _approval_states(branch: list) -> dict[str, tuple[ToolCall, str | None]]:
    """Replay the active branch's approval rows: the reference for the indexes."""
    states: dict[str, tuple[ToolCall, str | None]] = {}
    for entry in branch:
        if entry.type == "message":
            for request in entry.data.get("approval_requests", []):
                states[request["request_id"]] = (
                    ToolCall.from_dict(request["tool_call"]),
                    None,
                )
        elif entry.type == "approval_resolution":
            request_id = entry.data["request_id"]
            if request_id in states:
                states[request_id] = (states[request_id][0], entry.data["decision"])
    return states


def test_index_parity_with_replay(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    store = ConversationStore(root, session_id="parity")

    def assert_parity(operation: str) -> None:
        indexed_page = asyncio.run(store.pending_approval_page())
        indexed_pending = [
            (request_id, ToolCall.from_dict(dict(tool_call)))
            for request_id, tool_call in indexed_page.items
        ]
        branch = branch_entries(store)
        approval_states = _approval_states(branch)
        expected_pending = [
            (request_id, call)
            for request_id, (call, decision) in approval_states.items()
            if decision is None
        ]
        assert indexed_pending == expected_pending, operation
        assert {
            request_id: asyncio.run(store.approval_state(request_id))
            for request_id in approval_states
        } == approval_states, operation

        notifications = {
            entry.id: entry for entry in branch if entry.type == "notification"
        }
        acknowledgements = {
            entry.data["notification_id"]
            for entry in branch
            if entry.type == "notification_ack"
        }
        presentations = {
            entry.data["notification_id"]
            for entry in branch
            if entry.type == "notification_tui_presented"
        }
        assert list(store.delivery_fold.active_notifications) == [
            notification_id
            for notification_id in notifications
            if notification_id not in acknowledgements
        ], operation
        assert store.delivery_fold.presented == presentations, operation
        assert [
            entry.id for entry in store.agent_notifications(pending_only=False)
        ] == list(notifications), operation
        assert [entry.id for entry in store.agent_notifications()] == [
            notification_id
            for notification_id in notifications
            if notification_id not in acknowledgements
        ], operation
        assert all(
            store.is_agent_notification_presented_to_tui(notification_id)
            == (notification_id in presentations)
            for notification_id in notifications
        ), operation

        expected_results: dict[str, ToolResult] = {}
        expected_result_seqs: dict[str, int] = {}
        for entry in reversed(branch):
            if entry.type != "message":
                continue
            result = Message.from_dict(entry.data["message"]).tool_result
            if result is not None:
                expected_results.setdefault(result.tool_call_id, result)
                expected_result_seqs.setdefault(result.tool_call_id, entry.seq)
        assert store.delivery_fold.tool_result_seqs == expected_result_seqs, operation
        assert all(
            store.tool_result(tool_call_id) == result
            for tool_call_id, result in expected_results.items()
        ), operation
        assert store.tool_result("missing-result") is None, operation

    def apply(operation: str, action: object) -> object:
        result = action()  # type: ignore[operator]
        assert_parity(operation)
        return result

    apply(
        "linear user append",
        lambda: store.append_message(
            with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER)
        ),
    )
    apply(
        "linear assistant append",
        lambda: store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent("ready")])
        ),
    )
    checkpoint = apply("checkpoint", lambda: store.append_checkpoint("safe"))

    call = ToolCall("branch-call", "read", {"path": "README.md"})
    apply(
        "approval request append",
        lambda: store.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
            [(call.id, call)],
        ),
    )
    apply("approval resolution", lambda: store.resolve_approval(call.id, "allow"))
    apply(
        "first result for duplicate id",
        lambda: store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [],
                tool_result=ToolResult(call.id, "first"),
            )
        ),
    )
    apply(
        "last result for duplicate id",
        lambda: store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [],
                tool_result=ToolResult(call.id, "last"),
            )
        ),
    )
    apply(
        "canceled result",
        lambda: store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [],
                tool_result=ToolResult(
                    "canceled-call",
                    "tool execution canceled",
                    is_error=True,
                    is_canceled=True,
                ),
            )
        ),
    )
    notification = apply(
        "notification append",
        lambda: seed_completion(store,
            "child-1",
            child_session_path="/tmp/child-1",
            description="child",
            status="completed",
            text="done",
        ),
    )
    apply(
        "notification presentation",
        lambda: store.mark_agent_notification_presented_to_tui(notification.id),
    )
    apply(
        "notification acknowledgement",
        lambda: store.append_many([("notification_ack", {"notification_id": notification.id})]),
    )
    apply(
        "compaction marker",
        lambda: store.append_compaction_marker("summary", 1, 2),
    )
    eviction_message = Message(MessageRole.ASSISTANT, [TextContent("retained")])
    apply(
        "eviction marker",
        lambda: store.append_compaction_marker(
            "eviction",
            1,
            2,
            kind="evict",
            view=[{"seq": 2, "message": eviction_message.to_dict()}],
            telemetry={"items_evicted": 1},
        ),
    )
    apply("fork branch replacement", lambda: store.append_fork(str(checkpoint.seq)))

    store.close()
    store = ConversationStore(root, session_id="parity")
    assert_parity("reopen")
    apply("explicit refresh", store.refresh)

    writer = ConversationStore(root, session_id="parity")
    external = ToolCall("external-call", "bash", {"command": "pwd"})
    apply(
        "external writer approval append",
        lambda: writer.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(external)]),
            [(external.id, external)],
        ),
    )
    apply(
        "external writer approval resolution",
        lambda: writer.resolve_approval(external.id, "deny"),
    )
    writer.close()

    with store.path.open("ab") as handle:
        handle.write(b'{"seq":999,"id":"torn"')
    with pytest.warns(RuntimeWarning, match="dropped torn final"):
        apply("torn-tail repair", store.refresh)
