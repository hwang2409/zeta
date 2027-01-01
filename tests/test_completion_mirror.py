"""Compact root display mirrors of descendant completions (ZETA-625).

A grandchild's completion lands as a full receipt in its parent and as a
display-only mirror in the root. The root mirror stores only the folded facts
and a pointer; every reader that shows the report reads it from the receipt.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path

import pytest

from tests.support.notification_fixtures import bind_notice_owner
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.agent.conversation_channel import recover_completion_mirrors
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.agent.receipt import encode_json
from zeta.core.checkpoints import ConversationEntry, load_session_json
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.protocol import MAX_FRAME_BYTES
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    with_message_origin,
)
from zeta.server.handlers.history import _fit_history_groups
from zeta.server.handlers.history_projection import (
    HistoryProjection,
    _history_raw_group,
    _notification_row,
    history_projection,
)
from zeta.storage_format import advance
from zeta.transcript_search.source import _read_transcript

TEXT = "grandchild report line. " * 108  # 2,592 chars, a typical real report
SUMMARY = "finish summary for the lead. " * 90
FEATURES = {
    "include_delivery_id": False, "fidelity": False, "content_read": False, "approval_origin": False,
    "delivery_policy": False, "window_budget": False, "notification_context": False,
}


class _Tree:
    """Root, one lead (agents/1), one grandchild root:1:1, both recipients live."""

    def __init__(self, sessions: Path, root_id: str = "root") -> None:
        self.root = ConversationStore(sessions, session_id=root_id)
        self.lead = ConversationStore(self.root.session_dir / "agents", session_id="1")
        self.owner = BackgroundAgentOwner(self.root)
        watcher = asyncio.current_task()
        assert watcher is not None
        self.owner.register("root:1", lambda: None, watcher, parent_store=self.root)
        self.owner.register(
            "root:1:1", lambda: None, watcher, parent_store=self.lead, parent_instance_id="root:1",
        )
        channel = self.owner.conversation_channel
        channel.register_loop("root:1")
        channel.register_delivery_flow("root:1", StepDeliveryFlow(
            self.lead, wake_sink=lambda _source: channel.wake("root:1"),
        ))
        channel.register_delivery_flow(None, StepDeliveryFlow(
            self.root, wake_sink=lambda _source: channel.wake(None),
        ))

    async def complete(self) -> tuple[ConversationEntry, ConversationEntry]:
        bind_notice_owner(self.owner, self.root, "root:1:1")
        await self.owner.conversation_channel.publish_completion(
            child_instance_id="root:1:1",
            marker_key="child-call",
            child_session_path=str(self.lead.session_dir / "agents" / "1"),
            description="nested work",
            status="completed",
            text=TEXT,
            stats={"turns_used": 3, "elapsed": 12.5, "tool_calls": 7, "error": False, "canceled": False},
            killed_task_ids=None,
            killed_task_count=None,
            killed_task_ids_truncated=False,
            report={"status": "done", "summary": SUMMARY, "head_sha": "abc1234"},
        )
        (receipt,) = self.lead.agent_notifications(pending_only=False)
        (mirror,) = self.root.agent_notifications(pending_only=False)
        return receipt, mirror

    def close(self) -> None:
        self.lead.close()
        self.root.close()


def _full_mirror(receipt: ConversationEntry) -> dict[str, object]:
    """The row the root stored before compact mirrors: the receipt, display-only, root-admitted."""
    return {**receipt.data, "display_only": True, "child_disposition": "board_only"}


def _stored_line(store: ConversationStore, entry_id: str) -> bytes:
    (line,) = [line for line in store.path.read_bytes().splitlines() if f'"id":"{entry_id}"'.encode() in line
               and json.loads(line)["id"] == entry_id]
    return line


def _manager_session(home: Path) -> tuple[SessionManager, str]:
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=str(home))
    opened.store.close()
    return manager, opened.store.session_id


def _history_row(store: ConversationStore, entry_id: str) -> dict[str, object]:
    projection = history_projection(store)
    rows = [
        row for index in range(len(projection.entry_groups))
        for row in _history_raw_group(projection, index, **FEATURES) if row.get("id") == entry_id
    ]
    (row,) = rows
    return row


@pytest.mark.asyncio
async def test_root_stores_a_compact_mirror_that_points_at_the_receipt(tmp_path: Path) -> None:
    tree = _Tree(tmp_path)
    try:
        receipt, mirror = await tree.complete()
        line = _stored_line(tree.root, mirror.id)
        # main stored the whole receipt again: 5.9 KB for this report
        assert "text" not in mirror.data and "summary" not in mirror.data, "root mirror repeats the report"
        assert mirror.data["mirror_of"] == {"session": "agents/1", "id": receipt.id, "seq": receipt.seq}
        assert len(line) < 1024, f"root mirror row is {len(line)} bytes"
        # the folded facts the root model's tools read stay in the row
        assert tree.root.active_agent_receipts()[-1] == ("root:1:1", mirror.data["child_session_path"])
        assert tree.root.delivery_fold.report_status_by_child == {"root:1:1": "done"}
        assert mirror.data["child_category"] == "completed" and mirror.data["child_disposition"] == "board_only"
        assert tree.root.completion_mirror_payload(mirror.data) == _full_mirror(receipt)
    finally:
        tree.close()


@pytest.mark.asyncio
async def test_serve_and_tui_show_a_compact_mirror_as_the_full_mirror(tmp_path: Path) -> None:
    from zeta.server.event_contract import notification_payload
    from zeta.tui.render import render_event

    tree = _Tree(tmp_path)
    try:
        receipt, mirror = await tree.complete()
        golden = _notification_row(mirror.id, _full_mirror(receipt))
        served = await asyncio.to_thread(_history_row, tree.root, mirror.id)
        assert json.dumps(served, sort_keys=True) == json.dumps(golden, sort_keys=True)
        assert served["content"] == [{"type": "text", "text": TEXT}]
        assert served["notification"] == notification_payload(_full_mirror(receipt))
        for data in (mirror.data, _full_mirror(receipt)):
            # the TUI suppresses every display-only completion before it reads a field
            assert render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=dict(data))) is None
        # no live client frame is owed for the mirror; its recipient's receipt shows the end
        from zeta.agent.conversation_channel import owes_client_frame

        assert not owes_client_frame(mirror)
    finally:
        tree.close()


@pytest.mark.asyncio
async def test_home_below_the_feature_epoch_keeps_full_mirrors_with_the_same_history(tmp_path: Path) -> None:
    advance(tmp_path, expected_epoch=0, target_epoch=34)
    old = _Tree(tmp_path / "sessions")
    try:
        assert not old.root.compact_completion_mirrors_enabled
        receipt, mirror = await old.complete()
        # an old home writes (and an old session holds) the full mirror row
        assert mirror.data == _full_mirror(receipt)
        old_row = await asyncio.to_thread(_history_row, old.root, mirror.id)
        old_dir = str(old.root.session_dir)
    finally:
        old.close()
    new = _Tree(tmp_path / "new" / "sessions")
    try:
        _new_receipt, new_mirror = await new.complete()
        new_row = await asyncio.to_thread(_history_row, new.root, new_mirror.id)
        new_dir = str(new.root.session_dir)
    finally:
        new.close()
    assert old_row["content"] == new_row["content"] == [{"type": "text", "text": TEXT}]
    assert json.dumps({**old_row, "id": None}, sort_keys=True).replace(old_dir, "ROOT") == (
        json.dumps({**new_row, "id": None}, sort_keys=True).replace(new_dir, "ROOT")
    )


def test_compact_mirror_write_needs_the_feature_epoch(tmp_path: Path) -> None:
    from zeta.storage_format import StorageFormatError

    advance(tmp_path, expected_epoch=0, target_epoch=34)
    with ConversationStore(tmp_path / "sessions", session_id="root") as root:
        compact = {
            "origin": "notification", "kind": "agent_completion", "child_instance_id": "root:1:1",
            "child_session_path": "/s", "description": "d", "status": "completed", "display_only": True,
            "mirror_of": {"session": "agents/1", "id": "a" * 32, "seq": 1},
        }
        with pytest.raises(StorageFormatError, match="compact completion mirrors"):
            root.append_agent_notification_if_absent(compact)


@pytest.mark.asyncio
async def test_export_carries_the_report_a_full_mirror_held(tmp_path: Path) -> None:
    manager, session_id = await asyncio.to_thread(_manager_session, tmp_path)
    tree = _Tree(tmp_path / "sessions", root_id=session_id)
    try:
        receipt, mirror = await tree.complete()
        full_row = load_session_json(encode_json(ConversationEntry(
            mirror.seq, mirror.id, mirror.parent_id, mirror.lane, mirror.type, _full_mirror(receipt),
        ).to_dict()))
    finally:
        tree.close()
    sink = io.StringIO()
    await asyncio.to_thread(manager.export, session_id, sink)
    lines = sink.getvalue().splitlines()
    (exported,) = [line for line in lines[1:] if json.loads(line).get("id") == mirror.id]
    # the bytes the export wrote when the root stored the full mirror row
    assert exported == json.dumps(full_row, separators=(",", ":"))
    assert TEXT in exported and SUMMARY in exported


@pytest.mark.asyncio
async def test_receipt_on_a_rewound_branch_still_hydrates(tmp_path: Path) -> None:
    tree = _Tree(tmp_path)
    try:
        anchor = tree.lead.append_message(
            with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER),
        )
        receipt, mirror = await tree.complete()
        # the lead rewinds to before the receipt: the row stays in its log, off-branch
        tree.lead.append_message_fork(anchor.id)
        assert receipt.id not in {ref.id for ref in tree.lead.branch_refs()}
        served = await asyncio.to_thread(_history_row, tree.root, mirror.id)
        assert served["content"] == [{"type": "text", "text": TEXT}]
    finally:
        tree.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["hard link", "directory"])
async def test_unreadable_or_malformed_compact_mirror_renders_unavailable(tmp_path: Path, broken: str) -> None:
    manager, session_id = await asyncio.to_thread(_manager_session, tmp_path)
    tree = _Tree(tmp_path / "sessions", root_id=session_id)
    try:
        _receipt, mirror = await tree.complete()
        payload = tree.root.completion_mirror_payload
        bad = {
            "missing session": {**mirror.data, "mirror_of": {**mirror.data["mirror_of"], "session": "agents/9"}},
            "wrong id": {**mirror.data, "mirror_of": {**mirror.data["mirror_of"], "id": "f" * 32}},
            "escape": {**mirror.data, "mirror_of": {**mirror.data["mirror_of"], "session": "../root"}},
            "not a pointer": {**mirror.data, "mirror_of": "agents/1"},
            "no session": {**mirror.data, "mirror_of": {"id": "a", "seq": 1}},
        }
        for case, data in bad.items():
            row = await asyncio.to_thread(_notification_row, mirror.id, data, payload)
            text = row["content"][0]["text"]
            assert text.startswith("child report unavailable: "), case
            assert "mirror_of" not in row["notification"], case
        # a valid pointer to the receipt of another child
        other = await asyncio.to_thread(
            _notification_row, mirror.id, {**mirror.data, "child_instance_id": "root:1:2"}, payload,
        )
        assert other["content"][0]["text"] == "child report unavailable: receipt does not match"
        # no session to read from (a projection built without one)
        assert _notification_row(mirror.id, mirror.data)["content"][0]["text"] == (
            "child report unavailable: no session"
        )
        # a stored row with a malformed pointer still loads, and the page is served
        last = json.loads(tree.root.path.read_bytes().splitlines()[-1])
        malformed = ConversationEntry(last["seq"] + 1, "b" * 32, last["id"], "main", "notification", {
            **mirror.data, "child_instance_id": "root:1:2", "mirror_of": {"session": ""},
        })
        # a valid pointer into the receipt log that breaks below
        pointed = ConversationEntry(last["seq"] + 2, "c" * 32, "b" * 32, "main", "notification", {
            **mirror.data, "child_instance_id": "root:1:3",
            "mirror_of": {**mirror.data["mirror_of"], "id": "e" * 32},
        })
        with tree.root.path.open("ab") as handle:
            handle.write(encode_json(malformed.to_dict()) + b"\n" + encode_json(pointed.to_dict()) + b"\n")
        log = tree.lead.path
    finally:
        tree.close()
    # a receipt log the session-file integrity checks refuse
    if broken == "hard link":
        os.link(log, tmp_path / "copy.jsonl")
    else:
        log.rename(log.with_name("moved.jsonl"))
        log.mkdir()
    with ConversationStore(tmp_path / "sessions", session_id=session_id, _read_only=True) as reopened:
        served = await asyncio.to_thread(_history_row, reopened, "b" * 32)
        assert served["content"][0]["text"] == "child report unavailable: invalid receipt pointer"
        served = await asyncio.to_thread(_history_row, reopened, "c" * 32)
        assert served["content"][0]["text"] == "child report unavailable: receipt session unreadable"
    sink = io.StringIO()
    await asyncio.to_thread(manager.export, session_id, sink)
    (exported,) = [json.loads(line) for line in sink.getvalue().splitlines()[1:] if '"id":"' + "c" * 32 in line]
    assert exported["data"]["text"] == "child report unavailable: receipt session unreadable"


def test_a_group_alone_on_a_backward_page_is_refit_with_the_report() -> None:
    compact = {
        "origin": "notification", "kind": "agent_completion", "child_instance_id": "root:1:1",
        "child_session_path": "/s", "description": "d", "status": "completed", "display_only": True,
        "mirror_of": {"session": "agents/1", "id": "a" * 32, "seq": 1},
    }
    full = {key: value for key, value in compact.items() if key != "mirror_of"} | {"text": TEXT}
    entry = ConversationEntry(5, "m" * 32, None, "main", "notification", compact)
    projection = HistoryProjection(((entry,), ()), {}, mirror_payload=lambda _data: full)
    (group,) = _history_raw_group(projection, 0, **FEATURES)
    # a cached group measured at a whole frame: alone on its page, the fitter projects it again
    sized = HistoryProjection(
        projection.entry_groups, {}, groups=((group,),), body_sizes=(MAX_FRAME_BYTES,),
        mirror_payload=projection.mirror_payload,
    )
    rows, selected, _groups, _cache = _fit_history_groups(
        sized, range(0, -1, -1), end=1, backward=True, child_runs=True, **FEATURES,
    )
    assert selected == [0]
    assert [row["content"] for row in rows] == [[{"type": "text", "text": TEXT}]]


@pytest.mark.asyncio
async def test_recovery_never_uses_a_compact_mirror_as_the_source(tmp_path: Path) -> None:
    tree = _Tree(tmp_path)
    try:
        receipt, _mirror = await tree.complete()
        # a compact root row whose receipt is gone (no such row in agents/1)
        lost, _created = tree.root.append_agent_notification_if_absent({
            **{key: value for key, value in tree.root.agent_notifications(pending_only=False)[0].data.items()},
            "child_instance_id": "root:1:2", "mirror_of": {"session": "agents/1", "id": "f" * 32, "seq": 1},
        })
        texts: list[str] = []
        assert recover_completion_mirrors(
            tree.root, tree.lead, "root:1:2", finalize=lambda data: texts.append(str(data["text"])),
        ) is None
        assert texts == [] and len(tree.lead.agent_notifications(pending_only=False)) == 1
        # the caller then rebuilds the receipt from the child's lifecycle
        fallback = {
            key: value for key, value in receipt.data.items() if key not in {"child_category", "report_status",
                                                                              "summary", "head_sha"}
        }
        fallback.update(child_instance_id="root:1:2", text="rebuilt from the lifecycle", child_category="completed")
        assert recover_completion_mirrors(
            tree.root, tree.lead, "root:1:2", fallback, finalize=lambda data: texts.append(str(data["text"])),
        ) == lost
        assert texts == ["rebuilt from the lifecycle"]
        rebuilt = tree.lead.sync_agent_completion_notification("root:1:2")
        assert rebuilt is not None and rebuilt.data["text"] == "rebuilt from the lifecycle"
    finally:
        tree.close()


@pytest.mark.asyncio
async def test_transcript_search_indexes_the_report_of_a_compact_mirror(tmp_path: Path) -> None:
    tree = _Tree(tmp_path)
    try:
        _receipt, mirror = await tree.complete()
        read = await asyncio.to_thread(_read_transcript, tree.root.path, None, session_id="root")
    finally:
        tree.close()
    (row,) = [row for row in read.rows if row["id"] == mirror.id]
    assert row["data"]["text"] == TEXT
    assert row["data"]["status"] == "completed" and row["data"]["description"] == "nested work"


def test_receipt_lookup_by_seq_finds_every_row_of_a_long_log(tmp_path: Path) -> None:
    import uuid

    from zeta.core.store.completion_mirror import mirror_payload

    (tmp_path / "agents" / "1").mkdir(parents=True)
    header = {"data": {"schema": "header"}, "type": "header"}
    lines = [encode_json(header)]
    receipts = {}
    for seq in range(1, 401):
        entry_id = uuid.uuid4().hex
        if seq % 97 == 0:  # a large row of another type between receipts
            big = ConversationEntry(seq, entry_id, None, "main", "warning", {"blob": "y" * 300_000})
            lines.append(encode_json(big.to_dict()))
            continue
        # rows of different sizes, with a nested "seq" and "id" inside data
        text = "x" * (seq * 7) + ',"seq":1,"id":"' + entry_id + '"'
        data = {
            "origin": "notification", "kind": "agent_completion", "child_instance_id": f"root:1:{seq}",
            "child_session_path": "/s", "description": "d", "status": "completed", "text": text,
        }
        lines.append(encode_json(ConversationEntry(seq, entry_id, None, "main", "notification", data).to_dict()))
        receipts[seq] = (entry_id, text)
    # a torn tail row: not committed, never found
    torn = encode_json(ConversationEntry(401, "t" * 32, None, "main", "notification", data).to_dict())[:-9]
    (tmp_path / "agents" / "1" / "conversation.jsonl").write_bytes(b"\n".join(lines) + b"\n" + torn)
    root_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        def read(seq: int, entry_id: str) -> object:
            mirror = {
                "origin": "notification", "kind": "agent_completion", "child_instance_id": f"root:1:{seq}",
                "child_session_path": "/s", "description": "d", "status": "completed", "display_only": True,
                "mirror_of": {"session": "agents/1", "id": entry_id, "seq": seq},
            }
            return mirror_payload(root_fd, mirror)["text"]

        for seq, (entry_id, text) in receipts.items():
            assert read(seq, entry_id) == text, seq
        assert read(401, "t" * 32) == "child report unavailable: receipt not found"
        assert read(7, receipts[8][0]) == "child report unavailable: receipt not found"
    finally:
        os.close(root_fd)
