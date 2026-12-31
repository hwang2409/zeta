from __future__ import annotations

import asyncio
import json
import random
import threading
from types import SimpleNamespace

import pytest

from tests.support.notification_fixtures import seed_completion
from zeta.core.delivery_tool_policy import PolicyRequest, PolicyRevision
from zeta.core.store import ConversationEntry, ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.server.connections import ConnectionRegistry
from zeta.server.handlers import history, history_projection
from zeta.server.protocol import MAX_FRAME_BYTES, MAX_REQUEST_ID_BYTES, FrameCodec


def _entry(number: int, text: str = "text") -> SimpleNamespace:
    return SimpleNamespace(
        seq=0,
        id=f"message-{number}",
        type="message",
        data={
            "message": {
                "role": "user" if number % 2 else "assistant",
                "content": [{"type": "text", "text": text}],
            }
        },
    )


def _runtime(store: object) -> SimpleNamespace:
    return SimpleNamespace(opened=SimpleNamespace(store=store))


class _RefStore:
    def entry(self, ref):
        return ref


class _HistoryStore(_RefStore):
    repair_generation = None
    closed = False

    def active_branch_head_id(self):
        return self.entries[-1].id

    def active_branch_head_sequence(self):
        return self.entries[-1].seq

    def __init__(self, entries: list[object]) -> None:
        self.entries = entries
        self._log_offset = len(entries)
        self._entry_prefix_digest = bytes([len(entries)])

    def branch_refs(self) -> list[object]:
        return list(self.entries)


def _backward_history(store: _HistoryStore, params: dict[str, object]) -> dict[str, object]:
    return history.history(_runtime(store), params, backward_enabled=True)


def test_session_history_full_paging_visits_each_entry_once() -> None:
    entries = tuple(_entry(i) for i in range(300))
    visits = 0

    class Snapshot(tuple):
        def __iter__(self):
            nonlocal visits
            for entry in super().__iter__():
                visits += 1
                yield entry

    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            return Snapshot(entries)

    runtime = _runtime(Store())
    offset = 0
    while True:
        result = history.history(runtime, {"offset": offset})
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert visits == len(entries)


def test_session_history_first_page_is_entry_capped() -> None:
    entries = tuple(_entry(i) for i in range(2_000))

    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            return entries

    runtime = _runtime(Store())
    first = history.history(runtime, {"offset": 0})
    second = history.history(runtime, {"offset": first["next_offset"]})

    assert len(first["messages"]) <= 128
    assert len(second["messages"]) > len(first["messages"])


def test_session_history_oversized_store_row_returns_truncated_page(tmp_path) -> None:
    store = ConversationStore(tmp_path)
    oversized = "x" * MAX_FRAME_BYTES
    store.append_approval_history(
        {
            "event": "approval_request",
            "request_id": "request-1",
            "tool_call": {
                "id": "call-1",
                "name": "bash",
                "arguments": {"command": oversized},
            },
            "delegated": True,
            "agent_instance_id": "child-1",
        }
    )
    try:
        result = history.history(_runtime(store), {})
        response = json.loads(FrameCodec().response("request-1", result))
    finally:
        store.close()

    assert "error" not in response
    command = response["result"]["messages"][0]["tool_call"]["arguments"]["command"]
    assert "[truncated:" in command


def test_session_history_keeps_frame_fitting_approval_and_notification_bytes() -> None:
    command = "c" * 16_000
    payload = "p" * 16_000
    entries = (
        SimpleNamespace(
            seq=0,
            id="approval-1",
            type="message",
            data={
                "message": {
                    "role": "assistant",
                    "content": [],
                    "tool_result": {
                        "tool_call_id": "call-1",
                        "content": "r" * 16_000,
                        "is_error": False,
                    },
                },
                "approval_requests": [
                    {
                        "request_id": "request-1",
                        "tool_call": {
                            "id": "call-1",
                            "name": "bash",
                            "arguments": {"command": command},
                        },
                    }
                ],
            },
        ),
        SimpleNamespace(
            seq=0,
            id="notification-1",
            type="notification",
            data={"kind": "agent_completion", "text": "done", "payload": payload},
        ),
    )

    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            return entries

    result = history.history(_runtime(Store()), {})
    messages = result["messages"]
    approval = next(row for row in messages if row.get("event") == "approval_request")
    notification = next(row for row in messages if row.get("notification") is not None)
    assert approval["tool_call"]["arguments"]["command"] == command
    assert notification["notification"]["payload"] == payload


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "resident"])
@pytest.mark.parametrize(
    ("presented_later", "expected"),
    [
        (False, ["prompt", "turn_start", "card", "answer"]),
        # A presentation marker wins over the earlier ack, as in the TUI rebuild.
        (True, ["prompt", "turn_start", "answer", "next", "card"]),
    ],
    ids=["ack", "presented-wins"],
)
def test_session_history_shows_a_delivered_card_at_its_settling_marker(
    tmp_path, monkeypatch: pytest.MonkeyPatch, indexed: bool,
    presented_later: bool, expected: list[str],
) -> None:
    store = ConversationStore(tmp_path)
    try:
        store.append_message(with_message_origin(
            Message(MessageRole.USER, [TextContent("prompt")]), MessageOrigin.USER
        ))
        card = seed_completion(
            store, "root:1", child_session_path=str(tmp_path / "child"),
            description="worker", status="completed", text="child done",
        )
        # The wake turn writes its start, then acks the card it delivers, then answers.
        store.append_many([
            ("warning", {"kind": "wake_start", "message": "turn started by a wake",
                         "cause": [{"notification_id": card.id}]}),
            ("notification_ack", {"notification_id": card.id}),
        ])
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("answer")]))
        if presented_later:
            store.append_message(with_message_origin(
                Message(MessageRole.USER, [TextContent("next")]), MessageOrigin.USER
            ))
            store.append_many([("notification_tui_presented", {"notification_id": card.id})])
        if not indexed:
            monkeypatch.setattr(store, "history_index_page", lambda request: None)
        else:
            monkeypatch.setattr(history, "history_projection", None)
        rows = history.history(_runtime(store), {"offset": 0})["messages"]
    finally:
        store.close()

    order = [
        "card" if row.get("notification") else row.get("event") or row["content"][0]["text"]
        for row in rows
    ]
    assert order == expected, order
    assert next(row for row in rows if row.get("notification"))["id"] == card.id


def test_session_history_oversized_group_uses_group_marker(tmp_path) -> None:
    store = ConversationStore(tmp_path)
    store.append_approval_history(
        {
            "event": "approval_request",
            "request_id": "request-1",
            "tool_call": {
                "id": "call-1",
                "name": "bash",
                "arguments": {f"field-{i}": "x" * 8_000 for i in range(140)},
            },
            "delegated": True,
            "agent_instance_id": "child-1",
        }
    )
    try:
        result = history.history(_runtime(store), {})
        response = json.loads(FrameCodec().response("request-1", result))
    finally:
        store.close()

    assert "error" not in response
    assert response["result"]["messages"][0]["content"][0]["text"] == (
        history_projection.HISTORY_GROUP_TRUNCATED
    )


@pytest.mark.parametrize(
    "entries",
    [
        (
            SimpleNamespace(
                seq=0,
                id="message-result",
                type="message",
                data={
                    "message": {
                        "role": "tool_result",
                        "content": [],
                        "tool_result": {
                            "tool_call_id": "call-1",
                            "content": "x" * MAX_FRAME_BYTES,
                            "is_error": False,
                        },
                    }
                },
            ),
        ),
        (
            SimpleNamespace(
                seq=0,
                id="notification-1",
                type="notification",
                data={
                    "kind": "agent_completion",
                    "text": "done",
                    "payload": "x" * MAX_FRAME_BYTES,
                },
            ),
        ),
        (
            SimpleNamespace(
                seq=0,
                id="approval-request-1",
                type="message",
                data={
                    "message": {"role": "assistant", "content": []},
                    "approval_requests": [
                        {
                            "request_id": "request-1",
                            "tool_call": {
                                "id": "call-1",
                                "name": "bash",
                                "arguments": {"command": "x" * MAX_FRAME_BYTES},
                            },
                            "approval_facts": {"action": "x" * MAX_FRAME_BYTES},
                        }
                    ],
                },
            ),
        ),
        (
            SimpleNamespace(
                seq=0,
                id="approval-request-2",
                type="message",
                data={
                    "message": {"role": "assistant", "content": []},
                    "approval_requests": [
                        {
                            "request_id": "request-2",
                            "tool_call": {
                                "id": "call-2",
                                "name": "bash",
                                "arguments": {"command": "x" * MAX_FRAME_BYTES},
                            },
                        }
                    ],
                },
            ),
            SimpleNamespace(
                seq=0,
                id="approval-end-2",
                type="approval_resolution",
                data={"request_id": "request-2", "decision": "allow"},
            ),
        ),
        (
            SimpleNamespace(
                seq=0,
                id="approval-history-end",
                type="approval_history",
                data={
                    "event": "approval_end",
                    "request_id": "request-3",
                    "tool_call": {
                        "id": "call-3",
                        "name": "bash",
                        "arguments": {"command": "x" * MAX_FRAME_BYTES},
                    },
                    "data": {"decision": "allow", "payload": "x" * MAX_FRAME_BYTES},
                },
            ),
        ),
    ],
    ids=[
        "tool-result",
        "notification-payload",
        "approval-request",
        "approval-end",
        "approval-history",
    ],
)
def test_session_history_marks_every_large_projected_field(
    entries: tuple[object, ...],
) -> None:
    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            return entries

    result = history.history(_runtime(Store()), {})
    response = json.loads(FrameCodec().response("request-1", result))

    assert "error" not in response
    assert "[truncated:" in json.dumps(response["result"], ensure_ascii=False)


def test_session_history_page_construction_is_linear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = tuple(_entry(i) for i in range(128))
    serialized_rows = 0
    original = FrameCodec._json_bytes

    def counting_json_bytes(value: object) -> bytes:
        nonlocal serialized_rows
        if isinstance(value, list):
            serialized_rows += len(value)
        elif isinstance(value, dict):
            result = value.get("result")
            if isinstance(result, dict) and isinstance(result.get("messages"), list):
                serialized_rows += len(result["messages"])
        return original(value)

    monkeypatch.setattr(FrameCodec, "_json_bytes", staticmethod(counting_json_bytes))

    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            return entries

    result = history.history(_runtime(Store()), {})
    assert len(result["messages"]) == len(entries)
    assert serialized_rows <= len(entries)


def test_session_history_sizes_each_group_once_per_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = tuple(_entry(i, "é" * 8_000) for i in range(1_000))
    size_computations = 0
    original = FrameCodec._json_bytes

    def counting_json_bytes(value: object) -> bytes:
        nonlocal size_computations
        if isinstance(value, (list, tuple)):
            size_computations += 1
        return original(value)

    monkeypatch.setattr(FrameCodec, "_json_bytes", staticmethod(counting_json_bytes))

    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            return entries

    runtime = _runtime(Store())
    offset = 0
    while True:
        result = history.history(runtime, {"offset": offset})
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]

    assert size_computations == len(entries) + 1


def test_session_history_exact_size_and_real_frame_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_id = "\x00" * MAX_REQUEST_ID_BYTES
    codec = FrameCodec()
    fixtures = [
        [[{"id": "one", "text": "plain"}]],
        [[{"id": "日本語", "text": "naïve café"}], [{"id": "two", "text": "🙂"}]],
        [[{"id": "large", "text": "x" * 250_000}]],
    ]
    serialized_size = getattr(
        codec, "serialized_size", lambda value: len(codec._json_bytes(value))
    )
    response_size = getattr(
        codec,
        "response_size",
        lambda request_id, result: len(
            codec._json_bytes({"jsonrpc": "2.0", "id": request_id, "result": result})
        ),
    )
    frame_size = getattr(
        history_projection,
        "_history_frame_size",
        lambda codec, request_id, *, messages_body_size, next_offset: response_size(
            request_id, {"messages": [], "next_offset": next_offset}
        )
        + messages_body_size,
    )
    for groups in fixtures:
        messages: list[dict[str, object]] = []
        messages_body_size = 0
        for group in groups:
            group_body_size = serialized_size(group) - len(b"[]\n")
            if messages and group:
                messages_body_size += len(b",")
            messages_body_size += group_body_size
            messages.extend(group)
        page = {"messages": messages, "next_offset": 123}
        computed = frame_size(
            codec,
            request_id,
            messages_body_size=messages_body_size,
            next_offset=123,
        )
        assert computed == len(
            codec._json_bytes(
                {"jsonrpc": "2.0", "id": request_id, "result": page}
            )
        )

    entries = tuple(_entry(i, "é" * 8_000) for i in range(1_200))

    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            return entries

    # The page builder must use incremental accounting, not whole-page probes.
    whole_page_probes = 0
    original_response_fits = FrameCodec.response_fits

    def count_response_fits(*args: object, **kwargs: object) -> bool:
        nonlocal whole_page_probes
        whole_page_probes += 1
        return original_response_fits(*args, **kwargs)

    monkeypatch.setattr(FrameCodec, "response_fits", count_response_fits)
    offset = 0
    runtime = _runtime(Store())
    while True:
        result = history.history(runtime, {"offset": offset})
        encoded_size = response_size(request_id, result)
        assert encoded_size <= MAX_FRAME_BYTES
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert whole_page_probes == 0


def test_session_history_applies_entry_cap_only_at_offset_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = tuple(_entry(i, f"row {i} 日本語") for i in range(19))
    snapshot_calls = 0

    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            nonlocal snapshot_calls
            snapshot_calls += 1
            return entries

    runtime = _runtime(Store())
    target = 8
    monkeypatch.setattr(history, "HISTORY_FIRST_PAGE_ENTRIES", target)
    for offset in range(len(entries) + 1):
        result = history.history(runtime, {"offset": offset})
        stop = min(target, len(entries)) if offset == 0 else len(entries)
        expected_rows = [
            row
            for entry in entries[offset:stop]
            for row in history_projection._history_entry_rows(entry, {})
        ]
        expected = {
            "messages": expected_rows,
            "next_offset": stop if stop < len(entries) else None,
        }
        assert result == expected
    assert snapshot_calls == 1


@pytest.mark.asyncio
async def test_session_history_projection_constructed_once_off_event_loop() -> None:
    snapshot_threads: list[threading.Thread] = []

    class Store(_RefStore):
        _log_offset = 1
        _entry_prefix_digest = b"one"

        def branch_refs(self):
            snapshot_threads.append(threading.current_thread())
            return tuple(_entry(i) for i in range(300))

    runtime = _runtime(Store())
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    try:
        offset = 0
        while True:
            result = await registry.run_blocking(
                lambda offset=offset: history.history(runtime, {"offset": offset})
            )
            if result["next_offset"] is None:
                break
            offset = result["next_offset"]
    finally:
        await registry.aclose()

    assert len(snapshot_threads) == 1
    assert snapshot_threads[0] is not threading.main_thread()


_CALLER = history.LegacyJoinCaller("1.2", "controller", "session", frozenset())


def _legacy_join(store, **options):
    return history.replay_history(_runtime(store), **{
        "include_delivery_id": False, "fidelity": True, "content_read": False,
        "served_turn_end": True, "legacy_caller": _CALLER, **options,
    })


def _large_history_store(entries, *, parent_linked=False):
    class Store(_HistoryStore):
        def branch_refs(self):
            branch = self.entries
            if parent_linked:
                by_id = {entry.id: entry for entry in self.entries}
                leaf = self.entries[-1]
                ancestry = [leaf]
                while leaf.parent_id is not None:
                    leaf = by_id[leaf.parent_id]
                    ancestry.append(leaf)
                branch = reversed(ancestry)
            return [
                SimpleNamespace(length=self._log_offset if index == 0 else 0, entry=entry)
                for index, entry in enumerate(branch)
            ]

        def entry(self, ref):
            return ref.entry

    store = Store(entries)
    store._log_offset = 64 * 1024 * 1024
    return store


@pytest.fixture
def small_history_frame(monkeypatch):
    # Keep a real backward cursor and frame sizing without megabytes of fixture rows.
    monkeypatch.setattr(history_projection, "MAX_FRAME_BYTES", 32_000)


def test_large_legacy_join_preserves_reference_page(small_history_frame):
    entries = [_entry(i, "older " * 8_000) for i in range(24)]
    entries.extend([
        ConversationEntry(
            25, "card", None, "main", "notification",
            {"kind": "agent_completion", "text": "done", "payload": "payload"},
        ),
        ConversationEntry(26, "ack", "card", "main", "notification_ack", {"notification_id": "card"}),
        ConversationEntry(27, "compact", "ack", "main", "compaction", {"summary": "older context"}),
        SimpleNamespace(
            seq=28, id="tool", type="message", data={"message": {
                "role": "tool_result", "content": [],
                "tool_result": {"tool_call_id": "call", "content": "result", "is_error": False},
            }},
        ),
    ])
    reference_store = _HistoryStore(entries.copy())
    reference = _legacy_join(reference_store)
    store = _large_history_store(entries)
    result = _legacy_join(store)
    page, seq, row_id = result
    assert page["next_before"] is not None
    assert [row["id"] for row in page["messages"]][-2:] == ["card", "tool"]
    assert (seq, row_id) == (28, "tool")
    assert FrameCodec().response(1, reference[0]) == FrameCodec().response(1, page)
    assert result[1:] == reference[1:]
    assert _legacy_join(store, supplied_validator=page["history_validator"]) == result

    new_entry = _entry(29, "new head")
    store.entries.append(new_entry)
    store._log_offset += 1
    assert _legacy_join(store)[0]["messages"][-1]["id"] == new_entry.id
    reference_store.entries.append(new_entry)
    reference_store._log_offset += 1
    validator = page["history_validator"]
    assert _legacy_join(store, supplied_validator=validator) == _legacy_join(
        reference_store, supplied_validator=validator,
    )
    assert _legacy_join(store)[0]["messages"][-1]["id"] == new_entry.id


def test_large_legacy_join_sizes_only_tail_then_reuses_page(monkeypatch, small_history_frame):
    entries = [_entry(i, "text " * 8_000) for i in range(100)]
    store = _large_history_store(entries)
    calls = 0
    encode = history_projection._history_group_body_size

    def count(*args):
        nonlocal calls
        calls += 1
        return encode(*args)

    # test-contract: complexity count real group sizing encodes through the join path
    monkeypatch.setattr(history_projection, "_history_group_body_size", count)
    result = _legacy_join(store)
    # One sized group per row, plus the open group and the first non-fitting group.
    assert 0 < calls <= len(result[0]["messages"]) + 2
    calls = 0
    assert _legacy_join(store) == result
    assert calls == 0


def test_seeded_legacy_join_tail_matches_full_projection(small_history_frame):
    rng = random.Random(2627)
    for case in range(64):
        entries = []

        def add(kind, data, *, fork_parent=None, entries=entries):
            seq = len(entries) + 1
            row_id = f"row-{seq}"
            previous = entries[-1] if entries else None
            parent = fork_parent or (previous.id if previous else None)
            branch = "side" if fork_parent else (previous.lane if previous else "main")
            entries.append(ConversationEntry(seq, row_id, parent, branch, kind, data))
            return row_id

        group_count = rng.randint(8, 36)
        fork_at = rng.randrange(2, group_count - 1) if case % 2 == 0 else None
        if fork_at is not None:
            add("compaction", {"summary": "shared context"})
            forkpoint = add("message", {"message": {"role": "user", "content": [
                {"type": "text", "text": "fork here"},
            ]}})
            add("compaction", {"summary": "abandoned context"})
        for group in range(group_count):
            if group == fork_at:
                add(
                    "fork", {"from_entry_id": forkpoint, "from_seq": 2, "source_type": "message"},
                    fork_parent=forkpoint,
                )
                add("compaction", {"summary": "side context"})
            match rng.randrange(5):
                case 0:
                    call_id = f"call-{len(entries)}"
                    add("message", {"message": {"role": "assistant", "content": [
                        {"type": "tool_use", "tool_call": {"id": call_id, "name": "read", "arguments": {}}},
                    ]}})
                    add("message", {"message": {"role": "tool_result", "content": [], "tool_result": {
                        "tool_call_id": call_id, "content": "result" * rng.randrange(100), "is_error": False,
                    }}})
                case 1:
                    card = add("notification", {
                        "kind": "agent_completion", "text": "done", "payload": "payload",
                    })
                    if rng.getrandbits(1):
                        add("notification_ack", {"notification_id": card})
                case 2:
                    add("compaction", {"summary": "older context"})
                case _:
                    size = rng.choice((rng.randrange(1024), rng.randrange(29_000, 33_000)))
                    text = rng.choice(("a", "é", "\n")) * size
                    add("message", {"message": {"role": rng.choice(("user", "assistant")), "content": [
                        {"type": "text", "text": text[i:i + 7900]} for i in range(0, size, 7900)
                    ]}})

        # Same large store class and generation on both sides. No known claim
        # forces the old prefix-retaining fitter even on a large branch.
        store = _large_history_store(entries, parent_linked=True)
        reference = _large_history_store(entries, parent_linked=True)
        flags = {name: bool(rng.getrandbits(1)) for name in (
            "include_delivery_id", "fidelity", "content_read", "served_turn_end",
            "approval_origin", "delivery_policy", "window_budget", "notification_context",
        )}
        expected = _legacy_join(reference, legacy_caller=None, **flags)
        cold = _legacy_join(store, **flags)
        warm = _legacy_join(store, **flags)
        assert cold == warm == expected, f"seed=2627 case={case}"
        assert warm is cold, f"seed=2627 case={case} did not hit the page slot"
        assert FrameCodec().response(1, cold[0]) == FrameCodec().response(1, expected[0])


def test_large_legacy_join_replaces_main_page_after_real_fork(monkeypatch, small_history_frame, tmp_path):
    # test-contract: seam qualify real refs without writing a 32 MiB transcript
    monkeypatch.setattr(history, "_MAX_CACHED_TRANSCRIPT_BYTES", 0)
    # test-contract: seam use the same large-branch threshold in the projection
    monkeypatch.setattr(history_projection, "_MAX_CACHED_TRANSCRIPT_BYTES", 0)
    with ConversationStore(tmp_path) as store:
        def message(role, text):
            row = Message(role=role, content=[TextContent(text=text)])
            if role is MessageRole.USER:
                row = with_message_origin(row, MessageOrigin.USER)
            return store.append_message(row)

        initial = message(MessageRole.USER, "start")
        store.append_compaction_marker("shared context", initial.seq, initial.seq)
        forkpoint = message(MessageRole.USER, "fork here")
        main = message(MessageRole.ASSISTANT, "abandoned reply")
        main_page = _legacy_join(store)
        assert main_page[1:] == (main.seq, main.id)
        assert _legacy_join(store) is main_page

        fork = store.append_message_fork(forkpoint.id)
        assert fork.parent_id == forkpoint.id
        store.append_compaction_marker("side context", forkpoint.seq, forkpoint.seq)
        for _ in range(6):
            side = message(MessageRole.ASSISTANT, "s" * 7900)

        side_page = _legacy_join(store)
        expected = _legacy_join(store, legacy_caller=None)
        assert side_page == expected
        assert side_page[1:] == (side.seq, side.id)
        assert side_page[0]["next_before"] is not None
        assert _legacy_join(store, supplied_validator=side_page[0]["history_validator"]) is side_page
        assert FrameCodec().response(1, side_page[0]) == FrameCodec().response(1, expected[0])


@pytest.mark.parametrize("change", (
    "generation", "repair", "head", "version", "role", "scope", "feature", "child", "unknown", "closed",
))
def test_legacy_join_key_mismatch_fits_full_prefix(monkeypatch, small_history_frame, change):
    store = _large_history_store([_entry(i, "wide " * 8_000) for i in range(24)])
    warm = _legacy_join(store)
    calls = []
    fit = history._backward_page_history

    def record(*args, **kwargs):
        calls.append(kwargs["retain_prefix"])
        return fit(*args, **kwargs)

    # test-contract: seam observe whether the join falls back to the full fitter
    monkeypatch.setattr(history, "_backward_page_history", record)
    options = {}
    match change:
        case "generation":
            store._log_offset += 1
        case "repair":
            store.repair_generation = "repaired"
        case "head":
            store.entries.append(_entry(25, "new branch head"))
        case "version":
            options["legacy_caller"] = _CALLER._replace(protocol_version="1.1")
        case "role":
            options["legacy_caller"] = _CALLER._replace(role="observer")
        case "scope":
            options["legacy_caller"] = _CALLER._replace(session_id="other")
        case "feature":
            options["content_read"] = True
        case "child":
            options["child_runs"] = True
        case "unknown":
            options["legacy_caller"] = None
        case "closed":
            store.closed = True
    result = _legacy_join(store, **options)
    assert calls == [True]
    assert result is not warm
    assert result == _legacy_join(store, **{**options, "legacy_caller": None})
    if change in {"child", "unknown"}:
        assert _legacy_join(store) is warm


def test_changed_generation_join_reads_only_appended_payloads(tmp_path, monkeypatch):
    # test-contract: seam qualify a real store without writing a 32 MiB transcript
    monkeypatch.setattr(history, "_MAX_CACHED_TRANSCRIPT_BYTES", 1)
    store = ConversationStore(tmp_path)
    try:
        for _ in range(100):
            store.append_message(with_message_origin(
                Message(MessageRole.USER, [TextContent("history")]), MessageOrigin.USER
            ))
        _legacy_join(store)
        for role in (MessageRole.USER, MessageRole.ASSISTANT):
            message = Message(role, [TextContent("new")])
            store.append_message(with_message_origin(message, MessageOrigin.USER))
        reads = 0
        entry = store.entry

        def count(ref):
            nonlocal reads
            reads += 1
            return entry(ref)

        # test-contract: complexity count payload reads through a real join
        monkeypatch.setattr(store, "entry", count)
        result = _legacy_join(store)
        assert len(result[0]["messages"]) == 102
        assert reads == 2, "changed-generation join must read only the two appended payloads"
    finally:
        store.close()


_HOSTED_DELIVERY = {"approval_origin": True, "include_delivery_id": True, "delivery_policy": True}


@pytest.mark.parametrize(("seed", "options"), [
    (17, {"approval_origin": True}),
    (89, {"approval_origin": True}),
    (625, {"approval_origin": True}),
    (17, _HOSTED_DELIVERY),
    (89, _HOSTED_DELIVERY),
    (625, {**_HOSTED_DELIVERY, "served_turn_end": False}),
])
def test_changed_generation_join_matches_full_projection(tmp_path, monkeypatch, small_history_frame, seed, options):
    # test-contract: seam force the same projection budget on the optimized read and oracle
    monkeypatch.setattr(history, "_MAX_CACHED_TRANSCRIPT_BYTES", 1)
    # test-contract: seam prevent a retained forward projection from substituting for a rebuild
    monkeypatch.setattr(history_projection, "_MAX_CACHED_TRANSCRIPT_BYTES", 1)
    rng = random.Random(seed)
    codec = FrameCodec()
    sends = iter(range(10**6))
    with ConversationStore(tmp_path) as store:
        def text(role, *, size):
            return store.append_message(with_message_origin(
                Message(role, [TextContent(rng.choice(['x', '日', '"']) * size)]),
                MessageOrigin.USER,
            ))

        def tool_call(call_id):
            return store.append_message(Message(MessageRole.ASSISTANT, [
                ToolUseContent(ToolCall(call_id, "read", {"path": "unit-test"})),
            ]))

        def tool_result(call_id):
            return store.append_message(Message(
                MessageRole.TOOL_RESULT, [], tool_result=ToolResult(call_id, "ok"),
                metadata={"zeta.approval_origin": "user"},
            ))

        # The rows one hosted turn writes: the accepted send and its message,
        # an optional wake start, the reply with provider metadata, an
        # optional inbox warning, and the turn end.
        def send(*, policy):
            number = next(sends)
            outcome = {"accepted": True, "session_id": store.session_id}
            bound = {}
            if policy:
                request = PolicyRequest.from_wire({"tools": rng.sample(["read", "write", "bash"], 2)})
                revision = PolicyRevision(f"{number:032x}", store.session_id, 1, 0, request.admit_send(), request.digest())
                outcome["delivery_tool_policy"] = revision.overlay.stored_outcome_summary()
                bound = {"policy_request_digest": revision.policy_request_digest, "delivery_tool_policy": revision}
            store.append_client_delivery(f"send-{number}", "send", "delivered", outcome, message=Message(
                MessageRole.USER, [TextContent("s" * rng.randint(1, 3000))],
                metadata={"zeta.origin": MessageOrigin.USER.value, "zeta.user_display_text": "hosted"},
            ), **bound)

        def reply():
            content = [TextContent(rng.choice(["x", "日"]) * rng.randint(1, 6000))]
            if rng.random() < 0.5:
                content.insert(0, ThinkingContent("plan", signature="sig"))
            store.append_message(Message(MessageRole.ASSISTANT, content, metadata={
                "model": "stub", "stop_reason": "end_turn", "output_tokens": 7,
                "provider_usage": {"input_tokens": 11, "output_tokens": 7},
            }))

        def turn_end():
            turn_id = f"{next(sends):032x}"
            rows = [("turn_end", {"turn_id": turn_id, "reason": rng.choice(["completed", "user_stop"])})]
            if rng.random() < 0.3:
                rows.insert(0, ("warning", {
                    "kind": "turn_inbox_delivery", "message": "inbox delivery completed by this turn",
                    "turn_id": turn_id, "message_ids": ["inbox-1"],
                }))
            store.append_many(rows)

        def wake_start():
            store.append_many([("warning", {
                "kind": "wake_start", "message": "turn started by a wake",
                "cause": [{"kind": "agent_completion", "notification_id": note.id}],
            })])

        def recovery():
            store.append_many([("warning", {
                "message": "recovered transcript prefix after corrupt persisted data",
                "kind": "transcript_recovery", "visible": True, "quarantine_id": "q",
                "source_digest": "0" * 64, "first_bad_row": 3, "retained_last_sequence": 2,
                "session_id": store.session_id,
            })])

        def hosted_turn():
            yield wake_start if rng.random() < 0.3 else lambda: send(policy=rng.random() < 0.4)
            if rng.random() < 0.15:
                yield recovery
            for _ in range(rng.randint(1, 2)):
                yield reply
            yield turn_end

        for _ in range(24):
            text(MessageRole.USER, size=rng.randint(1, 8000))
        note = store.append_task_notification(task_id="finished", command="true", exit_code=0)
        start = text(MessageRole.USER, size=10)
        store.append_compaction_marker("summary", start.seq, start.seq)
        store.append_message_fork(start.id)
        _legacy_join(store, **options)
        rebuilds = 0
        project = history.history_projection

        def count(*args, **kwargs):
            nonlocal rebuilds
            rebuilds += 1
            return project(*args, **kwargs)

        # test-contract: complexity distinguish reuse from an accidental fallback with identical bytes
        monkeypatch.setattr(history, "history_projection", count)

        def compare(*, fallback):
            nonlocal rebuilds
            rebuilds = 0
            result = _legacy_join(store, **options)
            assert rebuilds == int(fallback)
            oracle = _legacy_join(store, legacy_caller=None, **options)
            assert codec.response(1, result[0]) == codec.response(1, oracle[0])
            assert result[1:] == oracle[1:]
            events.update(row.get("event") for row in result[0]["messages"])
            delivery_ids.update(row.get("delivery_id") for row in result[0]["messages"])
            return result[0]["messages"]

        events, delivery_ids = set(), set()
        for i in range(8):
            for _ in range(rng.randint(1, 4)):
                text(rng.choice([MessageRole.USER, MessageRole.ASSISTANT]), size=rng.randint(1, 7900))
            compare(fallback=False)
            # The hosted client joins after its accepted send and after the
            # terminal row; join after every row to cover both.
            for _ in range(rng.randint(1, 3)):
                for append in hosted_turn():
                    append()
                    compare(fallback=False)
            # A queued steer resolves against its later delivery row.
            store.append_client_delivery(
                f"steer-{i}", "steer", "queued", {"accepted": True},
                accepted_message=with_message_origin(
                    Message(MessageRole.USER, [TextContent("steer")]), MessageOrigin.USER,
                ),
            )
            compare(fallback=True)
            call_id = f"call-{i}"
            tool_call(call_id)
            assert any(block["type"] == "tool_use" and "approval_origin" not in block["tool_call"]
                       for row in compare(fallback=True) for block in row.get("content", ()))
            tool_result(call_id)
            assert any(block.get("tool_call", {}).get("approval_origin") == "user"
                       for row in compare(fallback=True) for block in row.get("content", ()))
            # `_approval_origins` reads a tool result on any role.
            store.append_message(with_message_origin(Message(
                MessageRole.USER, [TextContent("result on a user row")],
                tool_result=ToolResult(call_id, "ok"), metadata={"zeta.approval_origin": "automatic"},
            ), MessageOrigin.USER))
            compare(fallback=True)
            store.append_task_notification(task_id=f"task-{i}", command="true", exit_code=0)
            compare(fallback=True)
            branchpoint = text(MessageRole.USER, size=1)
            text(MessageRole.ASSISTANT, size=900)
            compare(fallback=False)
            if i % 2:
                store.append_message_fork(branchpoint.id)
            else:
                store.append_compaction_marker("summary", branchpoint.seq, branchpoint.seq)
            compare(fallback=True)

        store.append_many([("notification_ack", {"notification_id": note.id})])
        compare(fallback=True)
        # The generated turns reached every hosted row shape these options render.
        assert "turn_start" in events
        assert ("served_turn_end" in events) is options.get("served_turn_end", True)
        assert ("delivery_tool_policy_changed" in events) is options.get("delivery_policy", False)
        assert (len(delivery_ids) > 1) is options.get("include_delivery_id", False)


def test_changed_generation_join_rejects_append_to_older_parent(tmp_path, monkeypatch):
    # test-contract: seam qualify a real store without writing a 32 MiB transcript
    monkeypatch.setattr(history, "_MAX_CACHED_TRANSCRIPT_BYTES", 1)
    # test-contract: seam make the oracle a full rebuild, as in the seeded parity test
    monkeypatch.setattr(history_projection, "_MAX_CACHED_TRANSCRIPT_BYTES", 1)
    codec = FrameCodec()
    with ConversationStore(tmp_path) as store:
        rows = [
            store.append_message(with_message_origin(
                Message(MessageRole.USER, [TextContent(f"history {index}")]), MessageOrigin.USER,
            ))
            for index in range(12)
        ]
        _legacy_join(store)
        # The new row is contiguous on disk but grows another branch, so the
        # cached tail no longer describes its ancestry.
        store.append_message(with_message_origin(
            Message(MessageRole.USER, [TextContent("sibling")]), MessageOrigin.USER,
        ), parent_id=rows[5].id)
        rebuilds = 0
        project = history.history_projection

        def count(*args, **kwargs):
            nonlocal rebuilds
            rebuilds += 1
            return project(*args, **kwargs)

        # test-contract: complexity prove the branch move takes the full projection
        monkeypatch.setattr(history, "history_projection", count)
        result = _legacy_join(store)
        assert rebuilds == 1, "an append under an older parent must use the full projection"
        oracle = _legacy_join(store, legacy_caller=None)
        assert codec.response(1, result[0]) == codec.response(1, oracle[0])
        assert result[1:] == oracle[1:]
        assert [row["content"][0]["text"] for row in result[0]["messages"]][-2:] == ["history 5", "sibling"]
