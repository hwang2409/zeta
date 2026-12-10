import json
from pathlib import Path

import pytest

from zeta.agent.tool_results import validated_tool_result
from zeta.context_accounting import message_token_count
from zeta.context_eviction import (
    _assistant_receipt as build_assistant_receipt,
)
from zeta.context_eviction import (
    _collapsed_assistant_receipt,
    _notification_receipt_from_fields,
    _semantic_result_receipt,
    _structured_result_receipt,
    evict_messages,
    eviction_view,
)
from zeta.context_eviction.range_receipts import (
    _RANGE_LIMIT,
    _is_receipt_kind,
    range_receipt_candidate,
)
from zeta.context_eviction.receipt_constructors import _tool_call_receipt
from zeta.core.store import ConversationStore
from zeta.protocol import host_context
from zeta.protocol.types import (
    ImageContent,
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
from zeta.providers.anthropic_payload import build_messages_payload
from zeta.providers.codex_payload import build_responses_payload
from zeta.providers.ollama import _messages as build_ollama_messages
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry


def _assistant_receipt(seq: int, kind: str = "assistant text") -> Message:
    return build_assistant_receipt(seq, kind)


def _notification_receipt(seq: int) -> Message:
    return _notification_receipt_from_fields(
        role=MessageRole.SYSTEM,
        seq=seq,
        payload={"notifications": [], "original_chars": 2, "sha256": "0" * 16},
        content_digest="0" * 64,
    )


def _tool_receipt_pair(seq: int, name: str, call_id: str) -> list[tuple[int, Message]]:
    call = _tool_call_receipt(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall(call_id, name, {"path": f"{call_id}.txt"}))],
        ),
        seq,
    )
    result = _semantic_result_receipt(
        role=MessageRole.TOOL_RESULT,
        tool_name=name,
        tool_call_id=call_id,
        seq=seq + 1,
        digest="exact receipt",
        content_digest="0" * 64,
    )
    return [(seq, call), (seq + 1, result)]


def _range_text(message: Message) -> str:
    assert message.role is MessageRole.ASSISTANT
    assert len(message.content) == 1
    block = message.content[0]
    assert isinstance(block, TextContent)
    return block.text


@pytest.mark.parametrize(
    ("message", "kind", "tool_name"),
    [
        (build_assistant_receipt(1, "assistant text"), "assistant", None),
        (build_assistant_receipt(1, "assistant reasoning"), "assistant", None),
        (_collapsed_assistant_receipt(1, 9, older_read=True), "assistant", None),
        (_collapsed_assistant_receipt(1, 9, older_read=False), "assistant", None),
        (_notification_receipt(1), "notification", None),
        (
            _tool_call_receipt(
                Message(
                    MessageRole.ASSISTANT,
                    [ToolUseContent(ToolCall("call-1", "read", {"path": "a.txt"}))],
                ),
                1,
            ),
            "tool_call",
            None,
        ),
        (
            _semantic_result_receipt(
                role=MessageRole.TOOL_RESULT,
                tool_name="read",
                tool_call_id="call-1",
                seq=1,
                digest="read file; safe",
                content_digest="0" * 64,
            ),
            "tool_result",
            "read",
        ),
        (
            _structured_result_receipt(
                role=MessageRole.TOOL_RESULT,
                receipt_kind="workflow",
                tool_name="inbox",
                tool_call_id="call-1",
                seq=1,
                payload={"action": "list", "messages": []},
                content_digest="0" * 64,
            ),
            "tool_result",
            "inbox",
        ),
        (
            _structured_result_receipt(
                role=MessageRole.TOOL_RESULT,
                receipt_kind="orchestration",
                tool_name="agent",
                tool_call_id="call-1",
                seq=1,
                payload={
                    "call": "call-1",
                    "original_chars": 10,
                    "sha256": "0" * 16,
                    "status": "success",
                    "tool": "agent",
                },
                content_digest="0" * 64,
            ),
            "tool_result",
            "agent",
        ),
    ],
)
def test_receipts_round_trip_through_constructors(
    message: Message, kind: str, tool_name: str | None
) -> None:
    assert _is_receipt_kind(message, 1, kind, tool_name=tool_name)


def test_range_receipt_coalesces_runs_of_old_receipts() -> None:
    records = [
        (10, _notification_receipt(10)),
        (11, _notification_receipt(11)),
        (12, _assistant_receipt(12, "assistant reasoning")),
        *_tool_receipt_pair(13, "read", "read-1"),
        (15, _notification_receipt(15)),
        (16, _notification_receipt(16)),
        (17, _notification_receipt(17)),
        *_tool_receipt_pair(18, "bash", "bash-1"),
    ]

    result = evict_messages(records, fixed_tokens=0, target_tokens=1)

    ranges = [
        message for message in result.messages if message.metadata.get("eviction_range")
    ]
    assert len(ranges) == 1
    receipt = _range_text(ranges[0])
    assert "[evicted range] seq 10-17:" in receipt
    assert "1 tool result (read 1)" in receipt
    assert "5 notifications" in receipt
    assert "1 assistant note" in receipt
    assert receipt.endswith("recall_history seq_start=10, seq_end=17 for exact content")
    assert "bash" not in receipt  # Protected bash-call tail remains outside the range.


def _legacy_tool_receipt_pair(
    seq: int, content: str, *, name: str = "read"
) -> list[tuple[int, Message]]:
    call_id = f"legacy-{seq}"
    return [
        (
            seq,
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall(call_id, name, {"path": "secret.txt"}))],
            ),
        ),
        (
            seq + 1,
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult(call_id, content),
                metadata={
                    "context_evicted": True,
                    "source_seq": seq + 1,
                    "eviction_content_digest": "0" * 64,
                },
            ),
        ),
    ]


def test_legacy_semantic_digest_with_appended_raw_text_breaks_range() -> None:
    records = [
        *_legacy_tool_receipt_pair(1, "[semantic read digest · seq 2] RAW SECRET"),
        (3, _assistant_receipt(3)),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda message: (
            1 if message.metadata.get("eviction_range") else 100
        ),
    )

    assert not any(
        message.metadata.get("eviction_range") for message in result.messages
    )
    assert result.messages[1].tool_result is not None
    assert result.messages[1].tool_result.content.endswith("RAW SECRET")


def test_legacy_workflow_receipt_with_appended_raw_text_breaks_range() -> None:
    records = [
        *_legacy_tool_receipt_pair(
            1,
            "[workflow result receipt] recall_history seq_start=2, seq_end=2 "
            "for exact result\nRAW SECRET",
            name="recall_history",
        ),
        (3, _assistant_receipt(3)),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda message: (
            1 if message.metadata.get("eviction_range") else 100
        ),
    )

    assert not any(
        message.metadata.get("eviction_range") for message in result.messages
    )
    assert result.messages[1].tool_result is not None
    assert result.messages[1].tool_result.content.endswith("RAW SECRET")


def test_legacy_orchestration_receipt_with_appended_raw_text_breaks_range() -> None:
    records = [
        *_legacy_tool_receipt_pair(
            1,
            "[orchestration result receipt] {}"
            "; recall_history seq_start=2, seq_end=2 for exact result\nRAW SECRET",
            name="agent",
        ),
        (3, _assistant_receipt(3)),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda message: (
            1 if message.metadata.get("eviction_range") else 100
        ),
    )

    assert not any(
        message.metadata.get("eviction_range") for message in result.messages
    )
    assert result.messages[1].tool_result is not None
    assert result.messages[1].tool_result.content.endswith("RAW SECRET")


def test_legacy_notification_receipt_with_appended_raw_text_breaks_range() -> None:
    malicious = Message(
        MessageRole.SYSTEM,
        [
            TextContent(
                "[notification receipt] recall_history seq_start=1, seq_end=1 "
                "for exact notification\nRAW SECRET"
            )
        ],
        metadata={
            "context_evicted": True,
            "source_seq": 1,
            "eviction_content_digest": "0" * 64,
        },
    )

    result = evict_messages(
        [(1, malicious), (2, _assistant_receipt(2))],
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda message: (
            1 if message.metadata.get("eviction_range") else 100
        ),
    )

    assert not any(
        message.metadata.get("eviction_range") for message in result.messages
    )
    block = result.messages[0].content[0]
    assert isinstance(block, TextContent)
    assert block.text.endswith("RAW SECRET")


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        (
            "assistant",
            Message(
                MessageRole.ASSISTANT,
                [TextContent("RAW SECRET")],
                metadata={
                    "context_evicted": True,
                    "eviction_receipt": "assistant",
                    "source_seq": 1,
                },
            ),
        ),
        (
            "notification",
            Message(
                MessageRole.SYSTEM,
                [TextContent("RAW SECRET")],
                metadata={
                    "context_evicted": True,
                    "eviction_receipt": "notification",
                    "source_seq": 1,
                },
            ),
        ),
        (
            "tool_result",
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult("raw-1", "RAW SECRET"),
                metadata={
                    "context_evicted": True,
                    "eviction_receipt": "tool_result",
                    "source_seq": 2,
                },
            ),
        ),
    ],
)
def test_spoofed_marker_with_raw_text_is_not_coalesced(
    kind: str, message: Message
) -> None:
    records = (
        [
            (
                1,
                Message(
                    MessageRole.ASSISTANT,
                    [ToolUseContent(ToolCall("raw-1", "read", {"path": "secret"}))],
                ),
            ),
            (2, message),
            (3, _assistant_receipt(3)),
        ]
        if kind == "tool_result"
        else [(1, message), (2, _assistant_receipt(2))]
    )

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda candidate: (
            1 if candidate.metadata.get("eviction_range") else 100
        ),
    )

    assert not any(
        candidate.metadata.get("eviction_range") for candidate in result.messages
    )
    assert "RAW SECRET" in json.dumps(
        [candidate.to_dict() for candidate in result.messages]
    )


def test_inbox_title_beyond_constructor_limit_is_not_coalesced() -> None:
    title = "x" * 81
    payload = {
        "action": "list",
        "messages": [
            {
                "claimed": False,
                "done": False,
                "id": "message-1",
                "kind": "question",
                "status": "new",
                "title": title,
            }
        ],
    }
    text = (
        "[workflow result receipt] "
        + json.dumps(payload, sort_keys=True, separators=(",", ":"))
        + "; recall_history seq_start=2, seq_end=2 for exact result"
    )
    records = [
        *_legacy_tool_receipt_pair(1, text, name="inbox"),
        (3, _assistant_receipt(3)),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda candidate: (
            1 if candidate.metadata.get("eviction_range") else 100
        ),
    )

    assert not any(
        candidate.metadata.get("eviction_range") for candidate in result.messages
    )
    assert title in result.messages[1].tool_result.content


def test_only_generated_receipts_coalesce() -> None:
    generated = _assistant_receipt(1)
    unmarked = Message(
        generated.role,
        list(generated.content),
        metadata={
            key: value
            for key, value in generated.metadata.items()
            if key != "eviction_receipt"
        },
    )
    altered = Message(
        generated.role,
        [TextContent("not the constructor output")],
        metadata=generated.metadata,
    )

    assert _is_receipt_kind(generated, 1, "assistant")
    assert not _is_receipt_kind(unmarked, 1, "assistant")
    assert not _is_receipt_kind(altered, 1, "assistant")

    result = evict_messages(
        [(1, generated), (2, _assistant_receipt(2))],
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda message: (
            1 if message.metadata.get("eviction_range") else 100
        ),
    )
    assert len(result.messages) == 1
    assert result.messages[0].metadata.get("eviction_range") is True


def test_legacy_view_receipts_are_regenerated_from_source_once() -> None:
    source = Message(MessageRole.ASSISTANT, [TextContent("original " * 200)])
    legacy = Message(
        MessageRole.ASSISTANT,
        [TextContent("an obsolete receipt that must not be trusted")],
        metadata={"context_evicted": True, "source_seq": 1},
    )
    counter = lambda message: (
        9
        if message.metadata.get("eviction_receipt")
        else 10
        if message.metadata.get("context_evicted")
        else 100
    )

    first = evict_messages(
        [(1, legacy)],
        fixed_tokens=0,
        target_tokens=1,
        token_counter=counter,
        source_messages={1: source},
    )
    second = evict_messages(
        [(1, first.messages[0])],
        fixed_tokens=0,
        target_tokens=1,
        token_counter=counter,
        source_messages={1: source},
    )

    assert first.messages[0].metadata["eviction_receipt"] == "assistant"
    assert first.messages[0].to_dict() == second.messages[0].to_dict()
    assert first.items_evicted == 1
    assert second.items_evicted == 0


def test_semantic_digest_excerpts_may_coalesce() -> None:
    records = [
        *_tool_receipt_pair(1, "read", "read-1"),
        *_tool_receipt_pair(3, "read", "read-2"),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda message: (
            1 if message.metadata.get("eviction_range") else 100
        ),
    )

    assert len(result.messages) == 1
    assert result.messages[0].metadata.get("eviction_range") is True


def test_reasoning_evicted_raw_text_or_images_never_coalesce() -> None:
    records = [
        (
            1,
            Message(
                MessageRole.ASSISTANT,
                [ThinkingContent("private reasoning"), TextContent("keep this answer")],
            ),
        ),
        (
            2,
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent("more reasoning"),
                    ImageContent("aW1hZ2U=", "image/png"),
                ],
            ),
        ),
    ]

    first = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=2,
        token_counter=lambda message: (
            100
            if any(isinstance(block, ThinkingContent) for block in message.content)
            else 1
        ),
    )
    replay = [
        (int(message.metadata["source_seq"]), message) for message in first.messages
    ]
    second = evict_messages(replay, fixed_tokens=0, target_tokens=1)

    assert not any(
        message.metadata.get("eviction_range") for message in second.messages
    )
    assert [message.to_dict() for message in second.messages] == [
        message.to_dict() for message in first.messages
    ]
    assert any(
        isinstance(block, TextContent) and block.text == "keep this answer"
        for block in second.messages[0].content
    )
    assert any(isinstance(block, ImageContent) for block in second.messages[1].content)


def test_range_receipt_never_coalesces_user_messages() -> None:
    user = with_message_origin(
        Message(MessageRole.USER, [TextContent("keep my exact words")]),
        MessageOrigin.USER,
    )
    records = [
        (1, _assistant_receipt(1)),
        (2, _assistant_receipt(2)),
        (3, user),
        (4, _assistant_receipt(4)),
        (5, _assistant_receipt(5)),
    ]

    result = evict_messages(records, fixed_tokens=0, target_tokens=1)

    assert (
        sum(bool(message.metadata.get("eviction_range")) for message in result.messages)
        == 2
    )
    kept_user = next(
        message for message in result.messages if message.role is MessageRole.USER
    )
    assert kept_user.to_dict() == user.to_dict()


def test_range_receipt_keeps_provider_payload_valid() -> None:
    records = [
        *_tool_receipt_pair(1, "read", "read-1"),
        *_tool_receipt_pair(3, "read", "read-2"),
        *_tool_receipt_pair(5, "search", "search-1"),
        *_tool_receipt_pair(7, "search", "protected-1"),
    ]

    messages = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        unconsumed_source_seqs={8},
    ).messages

    assert len(messages) == 3
    call_ids = {
        block.tool_call.id
        for message in messages
        for block in message.content
        if isinstance(block, ToolUseContent)
    }
    result_ids = {
        message.tool_result.tool_call_id
        for message in messages
        if message.tool_result is not None
    }
    assert call_ids == result_ids == {"protected-1"}
    assert build_messages_payload(
        messages, [], model="claude-test", max_tokens=2048, thinking_budget=1024
    )["messages"]
    assert build_responses_payload(messages, [], model="gpt-test")["input"]
    assert build_ollama_messages(messages)


@pytest.mark.asyncio
async def test_range_receipt_recall_returns_exact_originals(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    originals = [_assistant_receipt(seq) for seq in range(1, 5)]
    entries = [store.append_message(message) for message in originals]
    records = [
        (entry.seq, message) for entry, message in zip(entries, originals, strict=True)
    ]
    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        source_messages=dict(records),
    )
    assert (
        sum(bool(message.metadata.get("eviction_range")) for message in result.messages)
        == 1
    )
    store.append_compaction_marker(
        "evicted",
        entries[0].seq,
        entries[-1].seq,
        kind="evict",
        view=eviction_view(records, result),
    )
    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        call = ToolCall(
            "recall-range",
            "recall_history",
            {"seq_start": entries[0].seq, "seq_end": entries[-1].seq},
        )
        recalled = validated_tool_result(await registry.execute(call), call.id).content
    finally:
        await registry.close()
        store.close()

    for entry, original in zip(entries, originals, strict=True):
        encoded = json.dumps(original.to_dict(), sort_keys=True, separators=(",", ":"))
        assert f"seq {entry.seq}: {encoded}" in recalled


def test_coarse_fold_keeps_transitive_range_bounds() -> None:
    initial = [(seq, _assistant_receipt(seq)) for seq in range(1, 11)]
    first = evict_messages(initial, fixed_tokens=0, target_tokens=1)
    replay = list(zip(first.source_seqs, first.messages, strict=True))
    replay.extend((seq, _assistant_receipt(seq)) for seq in range(11, 21))

    result = evict_messages(
        replay,
        fixed_tokens=0,
        target_tokens=1,
        source_messages=dict(replay),
    )
    ranges = [
        message for message in result.messages if message.metadata.get("eviction_range")
    ]
    assert len(ranges) == 1
    assert ranges[0].metadata["source_seq"] == 1
    assert ranges[0].metadata["range_seq_end"] == 20
    assert "recall_history seq_start=1, seq_end=20" in _range_text(ranges[0])


def test_range_receipts_are_stable_as_history_grows() -> None:
    initial = [(seq, _assistant_receipt(seq)) for seq in range(1, 7)]
    first = evict_messages(initial, fixed_tokens=0, target_tokens=1)
    first_range = next(
        message.to_dict()
        for message in first.messages
        if message.metadata.get("eviction_range")
    )
    replay = [
        (int(message.metadata["source_seq"]), message) for message in first.messages
    ]
    replay.extend((seq, _assistant_receipt(seq)) for seq in range(7, 11))

    grown = evict_messages(replay, fixed_tokens=0, target_tokens=1)

    ranges = [
        message.to_dict()
        for message in grown.messages
        if message.metadata.get("eviction_range")
    ]
    assert ranges[0] == first_range
    assert len(ranges) == 2


def test_coarse_receipt_keeps_recent_user_request_excerpts() -> None:
    records = [
        (
            1,
            Message(
                MessageRole.USER,
                [TextContent("deploy the billing migration after the backup finishes")],
            ),
        ),
        (2, _assistant_receipt(2)),
        (
            3,
            Message(
                MessageRole.USER,
                [TextContent("also notify the finance lead before rollout")],
            ),
        ),
        (4, _assistant_receipt(4)),
        (5, Message(MessageRole.USER, [TextContent("yes, do that")])),
    ]
    result = range_receipt_candidate(
        records,
        allows=lambda seq: seq != 5,
        is_smaller=lambda _records, _messages: True,
        coarse=True,
    )
    text = _range_text(result.records[0][1])
    assert "2 user requests" in text
    assert "billing" in text
    assert "finance" in text
    assert "yes, do that" not in text
    assert len(text) <= _RANGE_LIMIT


def test_coarse_receipt_user_summary_is_transitive_across_passes() -> None:
    first = range_receipt_candidate(
        [
            (1, Message(MessageRole.USER, [TextContent("first request")])),
            (2, _assistant_receipt(2)),
            (3, Message(MessageRole.USER, [TextContent("second request")])),
            (4, _assistant_receipt(4)),
        ],
        allows=lambda _seq: True,
        is_smaller=lambda _records, _messages: True,
        coarse=True,
    )
    prior = first.records
    second = range_receipt_candidate(
        [
            *prior,
            (5, Message(MessageRole.USER, [TextContent("third request")])),
            (6, _assistant_receipt(6)),
        ],
        allows=lambda _seq: True,
        is_smaller=lambda _records, _messages: True,
        coarse=True,
    )

    receipt = second.records[-1][1]
    assert receipt.metadata["range_seq_end"] == 6
    assert (
        "3 user requests: first request; second request; third request"
        in _range_text(receipt)
    )


def test_coarse_fold_drops_host_context_with_its_user_message() -> None:
    context = host_context.validate({"label": "ticket", "data": {"secret_marker": "NM-174 body"}})
    asked = host_context.attach(Message(MessageRole.USER, [TextContent("first request")]), context)
    assert "NM-174 body" in json.dumps(build_responses_payload([asked], [], model="m")["input"])
    folded = range_receipt_candidate(
        [(1, asked), (2, _assistant_receipt(2)), (3, Message(MessageRole.USER, [TextContent("later")]))],
        allows=lambda seq: seq != 3,
        is_smaller=lambda _records, _messages: True,
        coarse=True,
    )

    receipt = folded.records[0][1]
    assert "first request" in _range_text(receipt)
    assert host_context.HOST_CONTEXT_METADATA not in receipt.metadata
    messages = [message for _seq, message in folded.records]
    payload = build_responses_payload(messages, [], model="m")
    assert "NM-174 body" not in json.dumps(payload)
    assert "client-supplied host context" not in json.dumps(payload)


def test_transitive_user_excerpts_stay_within_cap() -> None:
    first = range_receipt_candidate(
        [
            (1, Message(MessageRole.USER, [TextContent("first " + "x" * 120)])),
            (2, _assistant_receipt(2)),
            (3, Message(MessageRole.USER, [TextContent("second " + "x" * 120)])),
            (4, _assistant_receipt(4)),
            (5, Message(MessageRole.USER, [TextContent("third " + "x" * 120)])),
            (6, _assistant_receipt(6)),
        ],
        allows=lambda _seq: True,
        is_smaller=lambda _records, _messages: True,
        coarse=True,
    )
    second = range_receipt_candidate(
        [
            *first.records,
            (7, Message(MessageRole.USER, [TextContent("fourth " + "x" * 120)])),
            (8, _assistant_receipt(8)),
            (9, Message(MessageRole.USER, [TextContent("fifth " + "x" * 120)])),
            (10, _assistant_receipt(10)),
        ],
        allows=lambda _seq: True,
        is_smaller=lambda _records, _messages: True,
        coarse=True,
    )

    receipt = second.records[-1][1]
    text = _range_text(receipt)
    assert len(text) <= _RANGE_LIMIT
    assert receipt.metadata["user_count"] == 5
    assert "fifth" in text
    assert "first" not in text


def test_coarse_receipt_excerpts_stay_within_cap() -> None:
    records = []
    for seq in range(1, 20, 2):
        records.extend(
            [
                (
                    seq,
                    Message(
                        MessageRole.USER, [TextContent(f"request {seq} " + "x" * 120)]
                    ),
                ),
                (seq + 1, _assistant_receipt(seq + 1)),
            ]
        )
    result = range_receipt_candidate(
        records,
        allows=lambda _seq: True,
        is_smaller=lambda _records, _messages: True,
        coarse=True,
    )
    text = _range_text(result.records[0][1])
    assert len(text) <= _RANGE_LIMIT
    assert "request 19" in text
    assert "request 1 x" not in text


def test_coarse_fold_keeps_receipt_floor_bounded_across_passes() -> None:
    records: list[tuple[int, Message]] = []
    for group in range(12):
        seq = group * 4 + 1
        records.extend(
            (
                (seq, _assistant_receipt(seq)),
                (seq + 1, Message(MessageRole.USER, [TextContent("user")])),
                (
                    seq + 2,
                    Message(
                        MessageRole.ASSISTANT,
                        [TextContent("kept")],
                        metadata={"eviction_view_invalid": True},
                    ),
                ),
                (seq + 3, _assistant_receipt(seq + 3)),
            )
        )

    def counter(message: Message) -> int:
        if message.metadata.get("eviction_range"):
            return 5
        if message.role is MessageRole.USER:
            return 2
        if message.metadata.get("eviction_view_invalid"):
            return 1
        return 100

    source = dict(records)
    first = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=30,
        token_counter=counter,
        source_messages=source,
    )
    second_records = list(zip(first.source_seqs, first.messages, strict=True))
    second_records.extend((seq, _assistant_receipt(seq)) for seq in range(100, 112))
    second = evict_messages(
        second_records,
        fixed_tokens=0,
        target_tokens=30,
        token_counter=counter,
        source_messages={**source, **dict(second_records)},
    )

    assert first.reached_target is True
    assert second.reached_target is True
    assert first.tokens_after <= 30
    assert second.tokens_after <= 30
    assert second.tokens_after <= first.tokens_after + 24
    assert (
        sum(
            message.metadata.get("eviction_range", False) is True
            for message in second.messages
        )
        <= 2
    )


def test_coarse_fold_compacted_tool_call_receipts_without_summaries() -> None:
    def mixed_call(seq: int) -> Message:
        return Message(
            MessageRole.ASSISTANT,
            [
                ToolUseContent(
                    ToolCall(
                        f"call-{seq}",
                        "read",
                        {"eviction_receipt": {"source_seq": seq}},
                    )
                ),
                TextContent(f"[assistant reasoning evicted · seq {seq}]"),
            ],
            metadata={"context_evicted": True, "source_seq": seq},
        )

    records = [
        (1, mixed_call(1)),
        (
            2,
            _semantic_result_receipt(
                role=MessageRole.TOOL_RESULT,
                tool_name="read",
                tool_call_id="call-1",
                seq=2,
                digest="digest",
                content_digest="0" * 64,
            ),
        ),
        (3, mixed_call(3)),
        (
            4,
            _semantic_result_receipt(
                role=MessageRole.TOOL_RESULT,
                tool_name="read",
                tool_call_id="call-3",
                seq=4,
                digest="digest",
                content_digest="0" * 64,
            ),
        ),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=150,
        source_messages=dict(records),
    )

    assert result.reached_target is True
    assert len(result.messages) == 1
    receipt = result.messages[0]
    assert receipt.metadata.get("eviction_range") is True
    assert "recall_history seq_start=1, seq_end=4 for exact content" in _range_text(
        receipt
    )


def test_coarse_fallback_folds_compacted_tool_call_receipts() -> None:
    def mixed_call(seq: int) -> Message:
        return Message(
            MessageRole.ASSISTANT,
            [
                ToolUseContent(
                    ToolCall(
                        f"call-{seq}",
                        "read",
                        {"eviction_receipt": {"source_seq": seq}},
                    )
                ),
                TextContent(f"[assistant reasoning evicted · seq {seq}]"),
            ],
            metadata={"context_evicted": True, "source_seq": seq},
        )

    records = [
        (1, mixed_call(1)),
        (
            2,
            _semantic_result_receipt(
                role=MessageRole.TOOL_RESULT,
                tool_name="read",
                tool_call_id="call-1",
                seq=2,
                digest="digest",
                content_digest="0" * 64,
            ),
        ),
        (
            5,
            Message(
                MessageRole.ASSISTANT,
                [TextContent("separator")],
                metadata={"eviction_view_invalid": True},
            ),
        ),
        (10, mixed_call(10)),
        (
            11,
            _semantic_result_receipt(
                role=MessageRole.TOOL_RESULT,
                tool_name="read",
                tool_call_id="call-10",
                seq=11,
                digest="digest",
                content_digest="0" * 64,
            ),
        ),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=150,
        source_messages=dict(records),
    )

    assert result.reached_target is True
    assert len(result.messages) == 2
    assert any(
        message.metadata.get("eviction_view_invalid") is True
        for message in result.messages
    )
    assert all(
        not any(isinstance(block, ToolUseContent) for block in message.content)
        and message.tool_result is None
        for message in result.messages
    )
    receipt = next(
        message for message in result.messages if message.metadata.get("eviction_range")
    )
    assert "recall_history seq_start=1, seq_end=11 for exact content" in _range_text(
        receipt
    )


def test_coarse_fold_preserves_tool_pairs_and_order() -> None:
    records: list[tuple[int, Message]] = []
    for group in range(5):
        seq = group * 3 + 1
        records.extend(_tool_receipt_pair(seq, "read", f"read-{group}"))
        records.append((seq + 2, Message(MessageRole.USER, [TextContent("user")])))

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=10,
        token_counter=lambda message: (
            1 if message.metadata.get("eviction_range") else 10
        ),
        source_messages=dict(records),
    )
    calls = {
        block.tool_call.id
        for message in result.messages
        for block in message.content
        if isinstance(block, ToolUseContent)
    }
    results = {
        message.tool_result.tool_call_id
        for message in result.messages
        if message.tool_result is not None
    }
    assert calls == results
    assert list(result.source_seqs) == sorted(set(result.source_seqs))
    assert sum(message.role is MessageRole.USER for message in result.messages) == 0


def test_long_session_eviction_frees_target_with_range_receipts() -> None:
    records = [(seq, _assistant_receipt(seq)) for seq in range(1, 4_001)]
    before = sum(message_token_count(message) for _, message in records)

    result = evict_messages(records, fixed_tokens=0, target_tokens=500)

    assert before > 20_000
    assert result.reached_target is True
    assert result.tokens_after <= 500
    assert result.tokens_after == sum(
        message_token_count(message) for message in result.messages
    )
    assert (
        sum(bool(message.metadata.get("eviction_range")) for message in result.messages)
        == 1
    )


def test_all_eviction_candidates_use_supplied_counter() -> None:
    call = Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("read-1", "read", {"path": "tiny.txt"}))],
    )
    result = Message(
        MessageRole.TOOL_RESULT,
        tool_result=ToolResult("read-1", "tiny"),
    )
    records = [(1, call), (2, result)]

    def adversarial_counter(message: Message) -> int:
        return 100_001 if message.metadata.get("context_evicted") else 2

    evicted = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=adversarial_counter,
    )

    assert [message.to_dict() for message in evicted.messages] == [
        message.to_dict() for _, message in records
    ]
    assert evicted.tokens_before == evicted.tokens_after == 4
    assert evicted.items_evicted == 0

    user = Message(MessageRole.USER, [TextContent("break the receipt runs")])
    receipted_records = [
        (1, _assistant_receipt(1)),
        (2, _assistant_receipt(2)),
        (3, user),
        (4, _assistant_receipt(4)),
        (5, _assistant_receipt(5)),
    ]

    def range_adversarial_counter(message: Message) -> int:
        if message.metadata.get("eviction_range"):
            return 1 if message.metadata["source_seq"] == 1 else 100
        return 100 if message.metadata.get("source_seq", 99) <= 2 else 2

    range_evicted = evict_messages(
        receipted_records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=range_adversarial_counter,
    )

    assert len(range_evicted.messages) == 4
    assert range_evicted.messages[0].metadata.get("eviction_range") is True
    assert [message.to_dict() for message in range_evicted.messages[-2:]] == [
        message.to_dict() for _, message in receipted_records[-2:]
    ]
    assert range_evicted.tokens_before == 206
    assert range_evicted.tokens_after == 7
    assert range_evicted.items_evicted == 2


def test_unmarked_tool_call_with_receipted_results_is_a_range_boundary() -> None:
    records = [
        (
            1,
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("raw-read", "read", {"path": "raw.txt"}))],
            ),
        ),
        (
            2,
            _semantic_result_receipt(
                role=MessageRole.TOOL_RESULT,
                tool_name="read",
                tool_call_id="raw-read",
                seq=2,
                digest="exact receipt",
                content_digest="0" * 64,
            ),
        ),
        (3, _assistant_receipt(3)),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=lambda message: (
            1 if message.metadata.get("eviction_range") else 100
        ),
    )

    assert not any(
        message.metadata.get("eviction_range") for message in result.messages
    )


def test_persisted_raw_calls_are_evicted_then_coalesced_and_stable() -> None:
    raw_calls = [
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall("read-1", "read", {"path": "raw/" * 100}))],
        ),
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall("search-1", "search", {"query": "raw " * 100}))],
        ),
    ]
    records = [
        (1, raw_calls[0]),
        _tool_receipt_pair(1, "read", "read-1")[1],
        (3, raw_calls[1]),
        _tool_receipt_pair(3, "search", "search-1")[1],
    ]
    source_messages = {
        1: raw_calls[0],
        2: Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult("read-1", "raw output " * 20),
        ),
        3: raw_calls[1],
        4: Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult("search-1", "raw output " * 20),
        ),
    }

    first = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        source_messages=source_messages,
    )
    replay = list(zip(first.source_seqs, first.messages, strict=True))
    second = evict_messages(
        replay,
        fixed_tokens=0,
        target_tokens=1,
        source_messages=source_messages,
    )

    assert len(first.messages) == 1
    assert first.messages[0].metadata.get("eviction_range") is True
    assert first.messages[0].to_dict() == second.messages[0].to_dict()
    assert second.items_evicted == 0


def test_persisted_raw_call_eviction_respects_protection() -> None:
    raw_call = Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("read-1", "read", {"path": "raw.txt"}))],
    )
    persisted_result = _tool_receipt_pair(1, "read", "read-1")[1]
    source_messages = {
        1: raw_call,
        2: Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult("read-1", "raw output " * 20),
        ),
    }

    result = evict_messages(
        [(1, raw_call), persisted_result],
        fixed_tokens=0,
        target_tokens=1,
        unconsumed_source_seqs={2},
        source_messages=source_messages,
    )

    assert result.messages[0].to_dict() == raw_call.to_dict()
    assert not any(
        message.metadata.get("eviction_range") for message in result.messages
    )


@pytest.mark.parametrize("stale_result", [False, True])
def test_persisted_result_digest_names_the_source_call_path(stale_result: bool) -> None:
    call = Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("r1", "read", {"path": "src/deep/module.py"}))],
    )
    source = {
        1: call,
        2: Message(
            MessageRole.TOOL_RESULT, tool_result=ToolResult("r1", "line of code\n" * 60)
        ),
        3: Message(MessageRole.ASSISTANT, [TextContent("ok")]),
    }
    # An earlier pass evicted the call row, and left the result raw or as an
    # older-format receipt that the persisted pass must rebuild.
    result_row = (
        Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult("r1", "[old result receipt] " + "line of code\n" * 60),
            metadata={"context_evicted": True, "source_seq": 2},
        )
        if stale_result
        else source[2]
    )
    persisted = [(1, _tool_call_receipt(call, 1)), (2, result_row), (3, source[3])]

    result = evict_messages(
        persisted, fixed_tokens=0, target_tokens=200, source_messages=source
    )

    digest = result.messages[1].tool_result
    assert digest is not None and result.messages[1].metadata.get("context_evicted")
    assert "read src/deep/module.py;" in digest.content


def test_persisted_raw_rows_stay_when_context_is_below_target() -> None:
    records = [
        (
            1,
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("r1", "read", {"path": "a.py"}))],
            ),
        ),
        (
            2,
            Message(
                MessageRole.TOOL_RESULT,
                tool_result=ToolResult("r1", "line of code\n" * 120),
            ),
        ),
        (3, Message(MessageRole.ASSISTANT, [TextContent("My analysis: " * 50)])),
        (4, Message(MessageRole.ASSISTANT, [TextContent("ok")])),
    ]

    result = evict_messages(
        records, fixed_tokens=0, target_tokens=100_000, source_messages=dict(records)
    )

    assert [message.to_dict() for message in result.messages] == [
        message.to_dict() for _, message in records
    ]
    assert result.items_evicted == 0


def _persisted_hybrid(
    seq: int = 1, *, metadata: dict[str, object] | None = None, tool_result=None
) -> Message:
    return Message(
        MessageRole.ASSISTANT,
        [
            TextContent("keep this answer"),
            TextContent(f"[assistant reasoning evicted · seq {seq}]"),
        ],
        tool_result=tool_result,
        metadata=metadata
        if metadata is not None
        else {"context_evicted": True, "source_seq": seq},
    )


def test_unmarked_assistant_ending_in_marker_is_not_canonicalized() -> None:
    message = _persisted_hybrid(metadata={})
    result = evict_messages(
        [(1, message)], fixed_tokens=0, target_tokens=1, source_messages={1: message}
    )
    # Unmarked text is ordinary assistant text: it gets a plain text receipt.
    assert [block.to_dict() for block in result.messages[0].content] == [
        {"type": "text", "text": "[assistant text evicted · seq 1]"}
    ]


def test_hybrid_with_mismatched_source_seq_is_not_canonicalized() -> None:
    message = _persisted_hybrid(metadata={"context_evicted": True, "source_seq": 9})
    result = evict_messages(
        [(1, message)], fixed_tokens=0, target_tokens=1, source_messages={1: message}
    )
    assert result.messages[0].to_dict() == message.to_dict()


def test_hybrid_with_extra_metadata_is_not_canonicalized() -> None:
    message = _persisted_hybrid(
        metadata={"context_evicted": True, "source_seq": 1, "provider": "native"}
    )
    result = evict_messages(
        [(1, message)], fixed_tokens=0, target_tokens=1, source_messages={1: message}
    )
    assert result.messages[0].to_dict() == message.to_dict()


def test_hybrid_with_tool_result_is_not_canonicalized_and_result_is_kept() -> None:
    tool_result = ToolResult("call-1", "keep this result")
    message = _persisted_hybrid(tool_result=tool_result)
    result = evict_messages(
        [(1, message)], fixed_tokens=0, target_tokens=1, source_messages={1: message}
    )
    assert result.messages[0].to_dict() == message.to_dict()
    assert result.messages[0].tool_result is not None


def test_short_hybrid_is_not_replaced_when_receipt_is_not_smaller() -> None:
    message = _persisted_hybrid()
    result = evict_messages(
        [(1, message)], fixed_tokens=0, target_tokens=1, source_messages={1: message}
    )
    assert message_token_count(result.messages[0]) <= message_token_count(message)


def test_persisted_reasoning_eviction_with_raw_text_is_canonicalized() -> None:
    source = Message(
        MessageRole.ASSISTANT,
        [
            ThinkingContent("private reasoning"),
            TextContent("keep this answer"),
            ToolUseContent(ToolCall("read-1", "read", {"path": "raw/" * 100})),
        ],
    )
    persisted = Message(
        MessageRole.ASSISTANT,
        [
            TextContent("keep this answer"),
            ToolUseContent(ToolCall("read-1", "read", {"path": "raw/" * 100})),
            TextContent("[assistant reasoning evicted · seq 1]"),
        ],
        metadata={"context_evicted": True, "source_seq": 1},
    )

    result = evict_messages(
        [(1, persisted)],
        fixed_tokens=0,
        target_tokens=1,
        source_messages={1: source},
    )

    assert result.messages[0].metadata["eviction_receipt"] == "tool_call"
    assert result.messages[0].content[0].tool_call.arguments == {
        "eviction_receipt": {"source_seq": 1}
    }


def test_persisted_raw_call_eviction_respects_size_guard() -> None:
    raw_call = Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("read-1", "read", {"path": "raw.txt"}))],
    )
    persisted_result = _tool_receipt_pair(1, "read", "read-1")[1]
    source_messages = {
        1: raw_call,
        2: Message(
            MessageRole.TOOL_RESULT,
            tool_result=ToolResult("read-1", "raw output " * 20),
        ),
    }

    result = evict_messages(
        [(1, raw_call), persisted_result],
        fixed_tokens=0,
        target_tokens=1,
        source_messages=source_messages,
        token_counter=lambda message: (
            100 if message.metadata.get("eviction_receipt") == "tool_call" else 1
        ),
    )

    assert result.messages[0].to_dict() == raw_call.to_dict()
    assert not any(
        message.metadata.get("eviction_range") for message in result.messages
    )


def test_legacy_regeneration_respects_unconsumed_and_notification_protection() -> None:
    source_result = Message(
        MessageRole.TOOL_RESULT,
        tool_result=ToolResult("read-1", "source output " * 100),
    )
    persisted_result = Message(
        MessageRole.TOOL_RESULT,
        tool_result=ToolResult("read-1", "old receipt"),
        metadata={"context_evicted": True, "source_seq": 2},
    )
    source_notification = Message(
        MessageRole.SYSTEM,
        [TextContent("source notification " * 100)],
        metadata={"zeta_event": "agent_notifications", "notifications": []},
    )
    persisted_notification = Message(
        MessageRole.SYSTEM,
        [TextContent("old notification receipt")],
        metadata={"context_evicted": True, "source_seq": 3},
    )
    source_call = Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("read-1", "read", {"path": "secret " * 100}))],
    )
    persisted_call = Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("read-1", "read", {"path": "old receipt"}))],
        metadata={"context_evicted": True, "source_seq": 1},
    )
    source_bash = Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("bash-1", "bash", {"command": "secret " * 100}))],
    )
    persisted_bash = Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall("bash-1", "bash", {"command": "old receipt"}))],
        metadata={"context_evicted": True, "source_seq": 4},
    )
    records = [
        (1, persisted_call),
        (2, persisted_result),
        (3, persisted_notification),
        (4, persisted_bash),
    ]

    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        unconsumed_source_seqs={2},
        source_messages={
            1: source_call,
            2: source_result,
            3: source_notification,
            4: source_bash,
        },
    )

    assert [message.to_dict() for message in result.messages] == [
        message.to_dict() for _, message in records
    ]


def test_legacy_regeneration_keeps_larger_generated_receipt() -> None:
    source = Message(MessageRole.ASSISTANT, [TextContent("large source " * 100)])
    persisted = Message(
        MessageRole.ASSISTANT,
        [TextContent("tiny")],
        metadata={"context_evicted": True, "source_seq": 1},
    )

    result = evict_messages(
        [(1, persisted)],
        fixed_tokens=0,
        target_tokens=1,
        source_messages={1: source},
        token_counter=lambda message: (
            11
            if message.metadata.get("eviction_receipt")
            else 2
            if message.metadata.get("context_evicted")
            else 100
        ),
    )

    assert result.messages[0].to_dict() == persisted.to_dict()
    assert result.items_evicted == 0


def _counter(message: Message) -> int:
    return (
        1
        if message.metadata.get("eviction_range")
        or message.metadata.get("eviction_receipt")
        else 100
    )


def test_persisted_reasoning_text_is_canonicalized_then_coarsely_folded() -> None:
    sources = {
        seq: Message(
            MessageRole.ASSISTANT,
            [ThinkingContent("private"), TextContent(f"answer {seq}")],
        )
        for seq in (1, 2)
    }
    records = [
        (
            seq,
            Message(
                MessageRole.ASSISTANT,
                [
                    TextContent(f"answer {seq}"),
                    TextContent(f"[assistant reasoning evicted · seq {seq}]"),
                ],
                metadata={"context_evicted": True, "source_seq": seq},
            ),
        )
        for seq in (1, 2)
    ]
    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=_counter,
        source_messages=sources,
    )
    assert result.reached_target is True
    assert len(result.messages) == 1
    assert result.messages[0].metadata.get("eviction_range") is True


def test_persisted_reasoning_tool_call_is_canonicalized_then_coarsely_folded() -> None:
    records = []
    sources = {}
    for seq in (1, 3):
        call_id = f"read-{seq}"
        sources[seq] = Message(
            MessageRole.ASSISTANT,
            [
                ThinkingContent("private"),
                TextContent(f"answer {seq}"),
                ToolUseContent(ToolCall(call_id, "read", {"path": "raw.txt"})),
            ],
        )
        sources[seq + 1] = Message(
            MessageRole.TOOL_RESULT, tool_result=ToolResult(call_id, "raw output")
        )
        records.extend(
            [
                (
                    seq,
                    Message(
                        MessageRole.ASSISTANT,
                        [
                            TextContent(f"answer {seq}"),
                            ToolUseContent(
                                ToolCall(
                                    call_id,
                                    "read",
                                    {"eviction_receipt": {"source_seq": seq}},
                                )
                            ),
                            TextContent(f"[assistant reasoning evicted · seq {seq}]"),
                        ],
                        metadata={"context_evicted": True, "source_seq": seq},
                    ),
                ),
                (
                    seq + 1,
                    _semantic_result_receipt(
                        role=MessageRole.TOOL_RESULT,
                        tool_name="read",
                        tool_call_id=call_id,
                        seq=seq + 1,
                        digest="raw output",
                        content_digest=f"digest-{seq}",
                    ),
                ),
            ]
        )
    result = evict_messages(
        records,
        fixed_tokens=0,
        target_tokens=1,
        token_counter=_counter,
        source_messages=sources,
    )
    assert result.reached_target is True
    assert len(result.messages) == 1
    assert result.messages[0].metadata.get("eviction_range") is True


@pytest.mark.parametrize(
    "prefix",
    [
        TextContent("Detailed explanation " * 40),
        TextContent("Let me read it."),
        ThinkingContent("reasoning " * 40, "sig"),
    ],
    ids=["text", "short-text", "thinking"],
)
def test_consumed_calls_with_text_or_thinking_fold_across_evictions(
    prefix: TextContent | ThinkingContent,
) -> None:
    # MEM-001: Claude puts text or thinking and tool_use in one assistant message.
    records: list[tuple[int, Message]] = [
        (1, Message(MessageRole.USER, [TextContent("start")]))
    ]
    for exchange in range(20):
        seq = exchange * 2 + 2
        call = ToolCall(f"c{exchange}", "read", {"path": f"f{exchange}.py"})
        records.append(
            (seq, Message(MessageRole.ASSISTANT, [prefix, ToolUseContent(call)]))
        )
        records.append(
            (
                seq + 1,
                Message(
                    MessageRole.TOOL_RESULT,
                    tool_result=ToolResult(call.id, "line\n" * 200),
                ),
            )
        )
    records.append((42, Message(MessageRole.ASSISTANT, [TextContent("done")])))
    source = dict(records)

    results = []
    current = records
    for _ in range(3):
        result = evict_messages(
            current, fixed_tokens=0, target_tokens=100, source_messages=source
        )
        results.append(result)
        current = list(zip(result.source_seqs, result.messages, strict=True))

    assert [result.reached_target for result in results] == [True, True, True]
    assert all(len(result.messages) <= 2 for result in results)
    assert results[2].tokens_after == results[0].tokens_after
    assert all(
        message.tool_result is None
        and not any(isinstance(block, ToolUseContent) for block in message.content)
        for message in results[2].messages
    )


@pytest.mark.asyncio
async def test_short_assistant_replies_stay_bounded_across_evictions(
    tmp_path: Path,
) -> None:
    # ZETA-261: "done" is smaller than its own receipt, so only the coarse fold can retire it.
    store = ConversationStore(tmp_path / "sessions")
    registry = ToolRegistry(
        tmp_path, session_store=store, skill_catalog=SkillCatalog.empty()
    )
    try:
        source: dict[int, Message] = {}
        view: list[tuple[int, Message]] = []
        view_sizes: list[int] = []
        for turn in range(12):
            call = ToolCall(f"read-{turn}", "read", {"path": "a.txt"})
            for message in (
                with_message_origin(
                    Message(MessageRole.USER, [TextContent(f"request {turn}")]),
                    MessageOrigin.USER,
                ),
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                Message(
                    MessageRole.TOOL_RESULT,
                    tool_result=ToolResult(call.id, "line\n" * 400),
                ),
                Message(MessageRole.ASSISTANT, [TextContent("done")]),
            ):
                seq = store.append_message(message).seq
                source[seq] = message
                view.append((seq, message))
            result = evict_messages(
                view, fixed_tokens=0, target_tokens=1, source_messages=source
            )
            view = list(zip(result.source_seqs, result.messages, strict=True))
            view_sizes.append(len(view))

        assert len(set(view_sizes[2:])) == 1, view_sizes
        assert [seq for seq, _ in view] == sorted({seq for seq, _ in view})
        calls = {
            block.tool_call.id
            for _, message in view
            for block in message.content
            if isinstance(block, ToolUseContent)
        }
        assert calls == {
            message.tool_result.tool_call_id
            for _, message in view
            if message.tool_result is not None
        }
        first, last = min(source), max(source)
        store.append_compaction_marker(
            "evicted", first, last, kind="evict",
            view=[{"seq": seq, "message": m.to_dict()} for seq, m in view],
        )
        done_seq = first + 3
        assert any(
            message.metadata.get("eviction_range")
            and seq <= done_seq <= message.metadata["range_seq_end"]
            for seq, message in view
        )
        recall = ToolCall(
            "recall", "recall_history", {"seq_start": done_seq, "seq_end": done_seq}
        )
        recalled = validated_tool_result(await registry.execute(recall), recall.id)
        assert '"text":"done"' in recalled.content
    finally:
        await registry.close()
        store.close()
