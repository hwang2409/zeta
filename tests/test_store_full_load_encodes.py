"""A full validated load encodes each message once and keeps every digest.

The message's own encoding serves both its identity digest and its line in
the entry prefix digest; the spliced line must equal the plain encode.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zeta.core.checkpoints import ConversationEntry
from zeta.core.store import ConversationStore
from zeta.core.store._rows import MessageFacts, _message_identity_digest
from zeta.protocol.types import (
    Message,
    MessageRole,
    TextContent,
    ToolCall,
    ToolUseContent,
)

_SENTINEL = "zeta-461c-sentinel-text"


def _seed(tmp_path: Path) -> str:
    store = ConversationStore(tmp_path, session_id="full-load-encodes")
    try:
        store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"{_SENTINEL} é \u2603 [{{")])
        )
        call = ToolCall("call-1", "read", {"path": "x", "n": 1.5, "flag": True})
        store.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
        )
        store.append_many([("warning", {"kind": "note", "message": "w"})])
        return store.session_id
    finally:
        store.close()


def _reopen(tmp_path: Path, session_id: str) -> ConversationStore:
    return ConversationStore(
        tmp_path, session_id=session_id, _read_only=True, _must_exist=True
    )


def test_full_load_encodes_each_message_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _seed(tmp_path)
    original = json.JSONEncoder.encode
    encodes = 0

    def counted(self: json.JSONEncoder, value: object) -> str:
        nonlocal encodes
        text = original(self, value)
        encodes += text.count(_SENTINEL)
        return text

    # test-contract: seam exercises the canonical JSON encoder used by row digests
    monkeypatch.setattr(json.JSONEncoder, "encode", counted)
    store = _reopen(tmp_path, session_id)
    try:
        assert store._full_reload_count == 1
        assert encodes == 1, f"the sentinel message was encoded {encodes} times"
    finally:
        store.close()


def test_full_load_keeps_prefix_digest_facts_and_receipts(tmp_path: Path) -> None:
    session_id = _seed(tmp_path)
    store = _reopen(tmp_path, session_id)
    try:
        entries = [store.entry(ref) for ref in store._resident_rows.rows]
        digest = b""
        for entry in entries:
            digest = store._next_entry_prefix_digest(
                digest, store._encoded_entry_line(entry)
            )
        assert store._entry_prefix_digest == digest
        messages = [
            (ref, entry)
            for ref, entry in zip(store._resident_rows.rows, entries, strict=True)
            if entry.type == "message"
        ]
        assert len(messages) == 2
        assert "approval_requests" in messages[1][1].data
        for ref, entry in messages:
            assert isinstance(ref.facts, MessageFacts)
            assert ref.facts.identity_digest == _message_identity_digest(
                entry.data["message"]
            )
    finally:
        store.close()


@pytest.mark.parametrize(
    "data",
    [
        {"message": {"role": "user", "content": []}},
        {"approval_requests": [{"request_id": "r"}], "message": {"x": [1, 2.5, None]}},
        {"message": {"a": "\u00e9\"\\"}, "zz": {"b": True}, "m": 1, "n": "q"},
    ],
)
def test_spliced_message_line_equals_plain_encode(data: dict[str, object]) -> None:
    from zeta.agent.receipt import encode_json
    from zeta.core.store._log import _message_entry_line

    entry = ConversationEntry(7, "id-7", "id-6", "main", "message", data)
    assert _message_entry_line(
        entry, encode_json(data["message"])
    ) == ConversationStore._encoded_entry_line(entry)
