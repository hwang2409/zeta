"""A cold load without a fresh history index decodes each row once (ZETA-215).

The full-load validator folds the branch inline while rows extend one linear
chain; only a forked log reads its selected branch again. A writable open
rebuilds a stale index from the rows its full load decoded.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tests.support.notification_fixtures import seed_completion
from zeta.context_accounting import message_token_count
from zeta.core.checkpoints import ConversationEntry
from zeta.core.checkpoints.mutation import AppendConversationRows, ConversationRow
from zeta.core.slash import compaction_history
from zeta.core.store import ConversationStore
from zeta.core.store import _log as store_log
from zeta.core.store import _rows as store_rows
from zeta.core.store._delivery_fold import DeliveryFold
from zeta.protocol.types import (
    Message,
    MessageRole,
    TextContent,
    ToolCall,
    ToolUseContent,
)


def _message(text: str) -> Message:
    return Message(MessageRole.ASSISTANT, [TextContent(text)])


def _seed(tmp_path: Path, session_id: str) -> ConversationStore:
    store = ConversationStore(tmp_path, session_id=session_id)
    for index in range(6):
        store.append_message(_message(f"message {index}"))
    call = ToolCall("call-1", "read", {"path": "x"})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    notice = seed_completion(
        store,
        "child-a",
        child_session_path="/c/a",
        description="a",
        status="completed",
        text="done",
    )
    store.append_many([("notification_ack", {"notification_id": notice.id})])
    store.append_message(_message("after ack"))
    return store


def _reopen(tmp_path: Path, session_id: str) -> ConversationStore:
    return ConversationStore(
        tmp_path, session_id=session_id, _read_only=True, _must_exist=True
    )


def _loaded_state(store: ConversationStore) -> dict[str, object]:
    fold = store._delivery_fold
    return {
        "branch": [ref.id for ref in store.branch_refs()],
        "rows": [(ref.seq, ref.id, ref.parent_id) for ref in store._resident_rows.rows],
        "entry_ids": set(store._entry_ids),
        "prefix_digest": store._entry_prefix_digest,
        "receipts": list(store._sent_message_receipts),
        "task_notifications": set(store._task_notification_ids),
        "fold": {slot: getattr(fold, slot) for slot in DeliveryFold.__slots__},
    }


def _drop_index(store: ConversationStore) -> None:
    for path in store.session_dir.glob("history-index.sqlite3*"):
        path.unlink()


def _count_decodes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    counts = [0]
    original = store_log.load_session_json

    def counted(raw: bytes | str) -> object:
        counts[0] += 1
        return original(raw)

    # test-contract: seam counts every row decode of the real full load and branch re-read
    monkeypatch.setattr(store_log, "load_session_json", counted)
    monkeypatch.setattr(store_rows, "load_session_json", counted)
    return counts


def _cold_load(
    tmp_path: Path, session_id: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, object], dict[str, object], int, int]:
    with _reopen(tmp_path, session_id) as indexed:
        assert indexed._full_reload_count == 1
        expected = _loaded_state(indexed)
        _drop_index(indexed)
    rows = len(indexed.path.read_bytes().splitlines())
    counts = _count_decodes(monkeypatch)
    with _reopen(tmp_path, session_id) as cold:
        decodes = counts[0]
        monkeypatch.undo()
        return expected, _loaded_state(cold), decodes, rows


def test_linear_cold_load_decodes_each_row_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, "cold-linear").close()
    expected, cold, decodes, rows = _cold_load(tmp_path, "cold-linear", monkeypatch)
    assert decodes == rows, f"{rows} rows were decoded {decodes} times"
    assert cold == expected


def test_forked_cold_load_folds_the_selected_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _seed(tmp_path, "cold-fork")
    try:
        fork_point = store.branch_refs()[2].id
        store.commit(
            AppendConversationRows(
                (
                    ConversationRow(
                        "message",
                        {"message": _message("forked").to_dict()},
                        fork_point,
                    ),
                )
            ),
            store.conversation_generation,
        )
        store.append_message(_message("forked tip"))
    finally:
        store.close()
    expected, cold, _, _ = _cold_load(tmp_path, "cold-fork", monkeypatch)
    assert cold == expected
    first_three = [row[1] for row in expected["rows"][:3]]
    assert cold["branch"][:3] == first_three and len(cold["branch"]) == 5


def _index_tables(store: ConversationStore) -> dict[str, list[tuple[object, ...]]]:
    with closing(sqlite3.connect(store.session_dir / "history-index.sqlite3")) as connection:
        names = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        return {
            name: sorted(connection.execute(f"SELECT * FROM {name}"), key=repr)
            for name in names
        }


def test_stale_index_writable_open_decodes_each_row_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _seed(tmp_path, "stale-index")
    try:
        first, last = store.branch_refs()[1].seq, store.branch_refs()[4].seq
        store.append_compaction_marker("folded", first, last)
        # The head row is read again for the index facts; it carries no marker.
        store.append_message(_message("head"))
    finally:
        store.close()
    markers = [f"message {index}" for index in range(6)] + ["after ack"]
    decodes = dict.fromkeys(markers, 0)
    original = json.loads

    def counted(source: str | bytes, *args: object, **kwargs: object) -> object:
        text = source.decode() if isinstance(source, bytes) else source
        for marker in markers:
            decodes[marker] += marker in text
        return original(source, *args, **kwargs)

    _drop_index(store)
    # test-contract: seam counts every JSON decode of the real open, load, and index rebuild
    monkeypatch.setattr(json, "loads", counted)
    opened = ConversationStore(tmp_path, session_id="stale-index")
    try:
        monkeypatch.undo()
        assert decodes == dict.fromkeys(markers, 1), f"row decodes: {decodes}"
        rebuilt = _index_tables(opened)
        index = opened._history_index
        assert index is not None and index.available
        projection = index.status_projection
        with closing(
            sqlite3.connect(opened.session_dir / "history-index.sqlite3")
        ) as connection:
            active = tuple(
                ConversationEntry(seq, entry_id, parent_id, lane, entry_type, json.loads(data))
                for seq, entry_id, parent_id, lane, entry_type, data in connection.execute(
                    "SELECT seq,id,parent_id,lane,type,data FROM entries "
                    "WHERE tui_group IS NOT NULL ORDER BY seq"
                )
            )
        history = compaction_history(active, message_token_count)
        assert history and projection is not None and projection[2] == history
        # The same index rebuilt now from the file, as every later rebuild does.
        _drop_index(opened)
        opened._sync_history_index(())
        assert _index_tables(opened) == rebuilt
    finally:
        opened.close()
