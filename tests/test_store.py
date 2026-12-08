import asyncio
import fcntl
import hashlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.support.branch_reads import branch_entries, branch_messages, resident_entries
from tests.support.notification_fixtures import (
    notification_payloads,
    seed_child_question,
    seed_completion,
)
from tests.test_session_state_marker_writes import _resume
from zeta import storage_format
from zeta.core import agent_state, transcript_recovery
from zeta.core.approval import ApprovalPolicy, ApprovalRequest
from zeta.core.context import ContextAssembler
from zeta.core.session_files import session_directory
from zeta.core.store import (
    MAX_AGENT_NOTIFICATION_TEXT,
    ConversationEntry,
    ConversationIntegrityError,
    ConversationStore,
    TranscriptLoadError,
    _async_writes,
    _log,
    _rows,
)
from zeta.core.store._delivery_fold import DeliveryFold
from zeta.core.store._history_index import (
    HistoryIndex,
    HistoryIndexError,
    HistoryIndexUnavailableError,
    StaleHistorySnapshot,
)
from zeta.core.store._pending_prompts import PendingPromptsClosedError
from zeta.core.store._rows import ResidentRows
from zeta.core.store._step_delivery import (
    NotificationInput,
    PromptInput,
    TerminalTargetSealedError,
)
from zeta.core.store._validation import (
    NOTIFICATION_KINDS,
    NOTIFICATION_VALIDATORS,
    validate_notification_data,
)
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


def message(role: MessageRole, text: str) -> Message:
    message = Message(role, [TextContent(text)])
    if role is MessageRole.USER:
        return with_message_origin(message, MessageOrigin.USER)
    return message


def test_every_notification_kind_has_a_validator() -> None:
    payloads = notification_payloads()

    assert set(NOTIFICATION_VALIDATORS) == set(NOTIFICATION_KINDS) == set(payloads)
    for kind in NOTIFICATION_KINDS:
        validate_notification_data(payloads[kind])


def test_history_index_tracks_durable_rows_and_reopens(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="history-index")
    try:
        for value in range(3):
            store.append_message(message(MessageRole.USER, str(value)))
        index = store._history_index
        assert index is not None
        page = index.page({"offset": 0}, store._history_index_facts())
        assert page.groups[2][-1].seq == 3
        writer = store._new_persistent_durable_writer()
        try:
            assert writer._history_index is index
        finally:
            writer.close()
    finally:
        store.close()
    reopened = ConversationStore(tmp_path, session_id="history-index")
    try:
        page = reopened._history_index.page(
            {"offset": 0}, reopened._history_index_facts()
        )
        assert [
            entry.data["message"]["content"][0]["text"]
            for group in page.groups
            for entry in group
        ] == ["0", "1", "2"]
    finally:
        reopened.close()


@pytest.mark.parametrize("legacy_mode", [False, True], ids=["new", "reopen"])
def test_history_index_file_is_private(tmp_path: Path, legacy_mode: bool) -> None:
    previous_umask = os.umask(0o022)
    try:
        store = ConversationStore(tmp_path, session_id="history-index-mode")
        index_path = store.session_dir / "history-index.sqlite3"
        try:
            store.append_message(message(MessageRole.USER, "indexed message"))
            if not legacy_mode:
                assert stat.S_IMODE(index_path.stat().st_mode) == 0o600
        finally:
            store.close()
    finally:
        os.umask(previous_umask)

    if legacy_mode:
        index_path.chmod(0o644)
        reopened = ConversationStore(tmp_path, session_id="history-index-mode")
        try:
            assert stat.S_IMODE(index_path.stat().st_mode) == 0o600
        finally:
            reopened.close()


def test_large_fork_load_trims_payloads_in_linear_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row_count = 50_000
    store = ConversationStore(tmp_path, session_id="large-fork")
    path = store.path
    store.close()
    stored_message = message(MessageRole.ASSISTANT, "old").to_dict()
    parent_id = None
    with path.open("a", encoding="utf-8") as handle:
        for seq in range(1, row_count + 1):
            entry_id = f"entry-{seq}"
            if seq == row_count:
                parent_id = f"entry-{row_count - 100}"
            entry = ConversationEntry(
                seq=seq,
                id=entry_id,
                parent_id=parent_id,
                lane="main",
                type="message",
                data={"message": stored_message},
            )
            handle.write(json.dumps(entry.to_dict(), separators=(",", ":")) + "\n")
            parent_id = entry_id

    class CountedValuesOrderedDict(OrderedDict):
        values_calls = 0

        def __init__(self, *args, **kwargs) -> None:
            self.total = 0
            super().__init__(*args, **kwargs)

        def __setitem__(self, key, value) -> None:
            self.total -= self.get(key, 0)
            super().__setitem__(key, value)
            self.total += value

        def pop(self, key, default=None):
            if key not in self:
                return default
            value = super().pop(key)
            self.total -= value
            return value

        def popitem(self, last=True):
            key, value = super().popitem(last=last)
            self.total -= value
            return key, value

        def values(self):
            type(self).values_calls += 1
            return (self.total,)

    drops = 0
    original_drop = ResidentRows._drop_payload

    def counted_drop(rows: ResidentRows, seq: int) -> None:
        nonlocal drops
        drops += 1
        original_drop(rows, seq)

    monkeypatch.setattr(_rows, "OrderedDict", CountedValuesOrderedDict)
    # test-contract: seam count payload evictions during the real public constructor
    monkeypatch.setattr(ResidentRows, "_drop_payload", counted_drop)
    with ConversationStore(tmp_path, session_id="large-fork", _must_exist=True) as reopened:
        assert len(reopened.branch_refs()) == row_count - 99

    # test-contract: seam a full load performs at most one payload eviction per physical row
    assert drops <= row_count
    # test-contract: seam trimming never rescans the resident LRU while evicting rows
    assert CountedValuesOrderedDict.values_calls == 0


@pytest.mark.asyncio
async def test_payload_cache_does_not_change_replay_or_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "payload-cache-equivalence"
    with ConversationStore(tmp_path, session_id=session_id) as store:
        for seq in range(80):
            stored = message(MessageRole.ASSISTANT, f"{seq}:" + "x" * 4096).to_dict()
            stored["metadata"] = {"turn_failed": True}
            entry = store.append_message(Message.from_dict(stored))
            if seq == 59:
                store.commit_compaction_marker(
                    "bounded", 1, entry.seq, expected_parent_id=entry.id
                )

    async def open_and_read(cache_bytes: int):
        monkeypatch.setenv("ZETA_STORE_PAYLOAD_CACHE_BYTES", str(cache_bytes))
        with ConversationStore(
            tmp_path, session_id=session_id, _must_exist=True
        ) as reopened:
            replay = await asyncio.to_thread(
                lambda: tuple(
                    entry.to_dict()
                    for entry in (
                        reopened.entry(ref) for ref in reopened.resident_refs()
                    )
                )
            )
            context = tuple(
                item.to_dict() for item in await ContextAssembler(reopened).assemble()
            )
            resident_count = len(reopened._resident_rows.payloads)
            resident_bytes = reopened._resident_rows.resident_payload_bytes
        return replay, context, resident_count, resident_bytes

    uncached = await open_and_read(0)
    cached = await open_and_read(10 * 1024 * 1024)

    assert uncached[:2] == cached[:2]
    assert len(uncached[0]) == 81
    assert uncached[1]
    assert uncached[2] <= 65
    assert uncached[3] < 512 * 1024
    assert cached[2] > uncached[2]


def test_warm_message_transcript_opens_from_compact_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with ConversationStore(tmp_path, session_id="warm-index") as store:
        stored = store.append_many(
            [
                ("message", {"message": message(MessageRole.ASSISTANT, value).to_dict()})
                for value in ("first", "second")
            ]
        )
        store.commit_compaction_marker(
            "summary", 1, 2, expected_parent_id=stored[-1].id
        )

    physical_reads = 0
    point_reads = 0
    original = ConversationStore._iter_physical_rows
    original_pread = _log.os.pread

    def counted_rows(store, source, validated_prefix):
        nonlocal physical_reads
        physical_reads += 1
        return original(store, source, validated_prefix)

    def counted_pread(fd, length, offset):
        nonlocal point_reads
        point_reads += 1
        return original_pread(fd, length, offset)

    # test-contract: seam counts full scans and point reads from the authoritative transcript on warm startup
    monkeypatch.setattr(ConversationStore, "_iter_physical_rows", counted_rows)
    monkeypatch.setattr(_log.os, "pread", counted_pread)
    with ConversationStore(tmp_path, session_id="warm-index") as reopened:
        assert physical_reads == 0
        # test-contract: seam the warm-open path performs no point read from the transcript
        assert point_reads == 0
        assert [item.content[0].text for item in branch_messages(reopened)] == [
            "first",
            "second",
        ]

    index_path = store.session_dir / "history-index.sqlite3"
    with sqlite3.connect(index_path) as connection:
        connection.execute(
            "UPDATE entries SET data=? WHERE seq=1",
            (json.dumps({"message": message(MessageRole.ASSISTANT, "changed").to_dict()}),),
        )
    with ConversationStore(tmp_path, session_id="warm-index") as recovered:
        assert [item.content[0].text for item in branch_messages(recovered)] == [
            "first",
            "second",
        ]
    assert physical_reads == 1

    index_path.write_bytes(
        b"broken disposable index"
    )
    with ConversationStore(tmp_path, session_id="warm-index") as recovered:
        assert [item.content[0].text for item in branch_messages(recovered)] == [
            "first",
            "second",
        ]
    assert physical_reads == 2


@pytest.mark.parametrize(
    "mutation, expected_messages",
    [
        ("foreign_append", ["first", "second", "appended"]),
        ("crash_after_log_append", ["first", "second", "appended"]),
        ("torn_tail", ["first", "second"]),
        ("same_size_replacement", ["other", "second"]),
        ("old_schema", ["first", "second"]),
        ("corrupt_sidecar", ["first", "second"]),
    ],
)
def test_warm_index_invalidations_read_authoritative_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    expected_messages: list[str],
) -> None:
    with ConversationStore(tmp_path, session_id="warm-invalidations") as store:
        stored = store.append_many(
            [
                ("message", {"message": message(MessageRole.ASSISTANT, value).to_dict()})
                for value in ("first", "second")
            ]
        )
        store.commit_compaction_marker(
            "summary", 1, 2, expected_parent_id=stored[-1].id
        )
        marker_id = store.branch_refs()[-1].id
        log_path = store.path
        index_path = store.session_dir / "history-index.sqlite3"

    if mutation in {"foreign_append", "crash_after_log_append"}:
        appended = ConversationEntry(
            seq=4,
            id=("f" if mutation == "foreign_append" else "c") * 32,
            parent_id=marker_id,
            lane="main",
            type="message",
            data={"message": message(MessageRole.ASSISTANT, "appended").to_dict()},
        )
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(appended.to_dict(), separators=(",", ":")) + "\n")
    elif mutation == "torn_tail":
        with log_path.open("ab") as handle:
            handle.write(b'{"data":')
    elif mutation == "same_size_replacement":
        before = log_path.stat()
        replacement = log_path.with_suffix(".replacement")
        replacement.write_bytes(log_path.read_bytes().replace(b"first", b"other", 1))
        assert replacement.stat().st_size == before.st_size
        os.replace(replacement, log_path)
        os.utime(log_path, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif mutation == "old_schema":
        with sqlite3.connect(index_path) as connection:
            raw = connection.execute(
                "SELECT value FROM meta WHERE key='facts'"
            ).fetchone()[0]
            facts = json.loads(raw)
            facts["schema_version"] -= 1
            connection.execute(
                "UPDATE meta SET value=? WHERE key='facts'", (json.dumps(facts),)
            )
    else:
        index_path.write_bytes(b"broken disposable index")

    physical_reads = 0
    original = ConversationStore._iter_physical_rows

    def counted_rows(store, source, validated_prefix):
        nonlocal physical_reads
        physical_reads += 1
        return original(store, source, validated_prefix)

    # test-contract: seam each invalid sidecar route must return to transcript authority
    monkeypatch.setattr(ConversationStore, "_iter_physical_rows", counted_rows)
    with ConversationStore(tmp_path, session_id="warm-invalidations") as reopened:
        assert [item.content[0].text for item in branch_messages(reopened)] == expected_messages

    # test-contract: seam every invalid sidecar route reads the authoritative transcript
    assert physical_reads >= 1


@pytest.mark.asyncio
async def test_nonresident_rows_support_point_and_stream_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_STORE_PAYLOAD_CACHE_BYTES", "0")
    store = ConversationStore(tmp_path, session_id="nonresident-reads")
    try:
        entries = [
            (
                "message",
                {
                    "message": message(
                        MessageRole.ASSISTANT, f"payload-{seq}"
                    ).to_dict()
                },
            )
            for seq in range(1030)
        ]
        stored = store.append_many(entries)
        store.commit_compaction_marker(
            "bounded",
            1,
            1030,
            expected_parent_id=stored[-1].id,
        )
    finally:
        store.close()

    reopened = ConversationStore(tmp_path, session_id="nonresident-reads")
    try:
        refs = reopened.resident_refs()[:2]
        assert refs[0].seq not in reopened._resident_rows.payloads
        assert reopened.entry(refs[0]).data["message"]["content"][0]["text"] == "payload-0"
        streamed = await asyncio.wait_for(
            asyncio.to_thread(lambda: list(reopened.stream_rows(refs))), 10
        )
        assert [entry.seq for entry in streamed] == [1, 2]
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_loop_append_defers_sqlite_to_an_off_loop_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="history-index-loop")
    index = store._history_index
    assert index is not None

    called = False

    def reject_loop_sqlite(*args: object, **kwargs: object) -> None:
        nonlocal called
        called = True
        raise AssertionError("sqlite ran on the event-loop thread")

    # test-contract: seam the one sidecar write must never run on the loop thread
    monkeypatch.setattr(index, "_apply_unlocked", reject_loop_sqlite)
    index._available = True
    try:
        store.append_many([("warning", {"message": "committed"})])
        assert not called
        assert not index.available
        await asyncio.to_thread(store._sync_history_index, resident_entries(store))
        assert index.available
    finally:
        store.close()


@pytest.mark.asyncio
async def test_rebuild_during_async_commit_indexes_the_locked_log(tmp_path: Path) -> None:
    # CORE-005: a rebuild in the window after a durable write but before the
    # owner installs it must index the log it locked, not the owner's stale rows.
    from zeta.core.store._history_rebuild import rebuild_history_index

    store = ConversationStore(tmp_path, session_id="rebuild-in-commit")
    try:
        await store.append_message_async(message(MessageRole.ASSISTANT, "msg1"))

        async def rebuild_before_install() -> None:
            await asyncio.wait_for(asyncio.to_thread(rebuild_history_index, store), 10)

        # test-contract: seam runs the background rebuild between durable write and install
        store._before_committed_install = rebuild_before_install
        try:
            await store.append_message_async(message(MessageRole.ASSISTANT, "msg2"))
        finally:
            del store._before_committed_install
    finally:
        store.close()

    reopened = ConversationStore(tmp_path, session_id="rebuild-in-commit", _must_exist=True)
    try:
        assert [m.content[0].text for m in branch_messages(reopened)] == ["msg1", "msg2"]
        reopened.append_message(message(MessageRole.ASSISTANT, "msg3"))
        assert [entry.seq for entry in branch_entries(reopened)] == [1, 2, 3]
    finally:
        reopened.close()


def _index_tables(store: ConversationStore) -> dict[str, list[tuple[object, ...]]]:
    connection = sqlite3.connect(f"file:{store._history_index.path}?mode=ro", uri=True)
    try:
        names = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        return {
            # startup_projection is written only by a full rebuild and never read.
            name: sorted(
                connection.execute(
                    f"SELECT * FROM {name}"
                    + (" WHERE key!='startup_projection'" if name == "meta" else "")
                ).fetchall(),
                key=repr,
            )
            for name in names
        }
    finally:
        connection.close()


def _index_answers(store: ConversationStore) -> tuple[object, ...]:
    return (
        store.history_index_page({"offset": 0}),
        store.history_index_page({"backward": True}),
        store.tui_history_index_page({"offset": 0}),
        store.tui_history_search("needle"),
        store.tui_tool_call_dependency("call-1", 10_000),
    )


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("tui_history_index_page", ({"offset": 0, "end": 1},)),
        ("tui_history_search", ("needle",)),
        ("tui_user_dependency", (10_000,)),
        ("tui_tool_call_dependency", ("call-1", 10_000)),
    ],
    ids=["page", "search", "user-dependency", "tool-call-dependency"],
)
@pytest.mark.parametrize("failure", ["sqlite", "os", "decode"])
def test_tui_index_recovers_from_read_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, args: tuple, failure: str
) -> None:
    store = ConversationStore(tmp_path, session_id="tui-index-recovery")
    try:
        store.append_message(message(MessageRole.USER, "needle"))
        call = ToolCall("call-1", "read", {"path": "needle.txt"})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(
            Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult("call-1", "body"))
        )
        read = getattr(store, method)
        expected = read(*args)
        assert expected

        if failure == "os":
            connect = sqlite3.connect
            needs_writer = True

            def connect_after_write(database, **kwargs):
                nonlocal needs_writer
                if kwargs.get("uri") and needs_writer:
                    raise OSError("index read open failed")
                needs_writer = False
                return connect(database, **kwargs)

            monkeypatch.setattr(sqlite3, "connect", connect_after_write)
        else:
            connection = sqlite3.connect(tmp_path / store.session_id / "history-index.sqlite3")
            try:
                with connection:
                    connection.execute(
                        "DROP TABLE meta" if failure == "sqlite"
                        else "UPDATE meta SET value='{' WHERE key='facts'"
                    )
            finally:
                connection.close()

        try:
            assert read(*args) == expected
        except (sqlite3.Error, OSError, json.JSONDecodeError) as exc:
            pytest.fail(f"{method} leaked {type(exc).__name__}: {exc}")
    finally:
        store.close()


async def _assert_matches_full_rebuild(tmp_path: Path, session_id: str) -> None:
    def read(rebuild: bool) -> tuple[object, ...]:
        if rebuild:
            os.unlink(tmp_path / session_id / "history-index.sqlite3")
        store = ConversationStore(tmp_path, session_id=session_id, _must_exist=True)
        try:
            assert store._history_index.available
            return _index_tables(store), _index_answers(store)
        finally:
            store.close()

    kept = await asyncio.wait_for(asyncio.to_thread(read, False), 10)
    rebuilt = await asyncio.wait_for(asyncio.to_thread(read, True), 10)
    assert kept == rebuilt


@pytest.mark.asyncio
async def test_off_loop_append_catches_up_on_loop_rows_like_a_full_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "history-index-catch-up"
    store = await asyncio.wait_for(
        asyncio.to_thread(ConversationStore, tmp_path, session_id=session_id), 10
    )
    index = store._history_index
    assert index is not None and index.available
    rebuilt_rows: list[int] = []
    original_rebuild = type(index)._rebuild

    def counting_rebuild(self, facts, refs, rows):
        rebuilt_rows.append(len(refs))
        return original_rebuild(self, facts, refs, rows)

    # test-contract: complexity a linear catch-up must not rebuild from every row
    monkeypatch.setattr(type(index), "_rebuild", counting_rebuild)
    call = ToolCall("call-1", "read", {"path": "needle.txt"})
    try:
        store.append_message(message(MessageRole.USER, "needle first"))
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        assert not index.available
        await asyncio.wait_for(
            store.append_message_async(
                Message(
                    MessageRole.TOOL_RESULT,
                    [],
                    tool_result=ToolResult("call-1", "needle body"),
                )
            ),
            10,
        )
        assert index.available
        store.append_many([("warning", {"message": "needle warning"})])
        store.append_message(message(MessageRole.USER, "second"))
        await asyncio.wait_for(
            store.append_message_async(message(MessageRole.ASSISTANT, "reply")), 10
        )
        assert index.available
        assert rebuilt_rows == []
        await _assert_matches_full_rebuild(tmp_path, session_id)

        # A fork is non-linear: the next off-loop append may rebuild, and the
        # result must still match a full rebuild.
        fork_parent = resident_entries(store)[1].id
        store.append_message(
            message(MessageRole.USER, "needle fork"), parent_id=fork_parent
        )
        await asyncio.wait_for(
            store.append_message_async(message(MessageRole.ASSISTANT, "fork reply")),
            10,
        )
        assert index.available
        await _assert_matches_full_rebuild(tmp_path, session_id)
    finally:
        store.close()

    reopened = await asyncio.wait_for(
        asyncio.to_thread(ConversationStore, tmp_path, session_id=session_id), 10
    )
    try:
        reopened.append_message(message(MessageRole.USER, "after reopen"))
        await asyncio.wait_for(
            reopened.append_message_async(message(MessageRole.ASSISTANT, "needle")),
            10,
        )
        assert reopened._history_index.available
    finally:
        reopened.close()
    await _assert_matches_full_rebuild(tmp_path, session_id)


@pytest.mark.asyncio
async def test_close_catches_up_rows_an_on_loop_append_left_out_of_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "history-index-close-catch-up"
    store = await asyncio.wait_for(
        asyncio.to_thread(ConversationStore, tmp_path, session_id=session_id), 10
    )
    try:
        await asyncio.wait_for(
            store.append_message_async(message(MessageRole.USER, "indexed")), 10
        )
        # A tool result is appended synchronously on the loop, so the index skips it.
        store.append_message(message(MessageRole.ASSISTANT, "last row"))
        assert not store._history_index.available
    finally:
        await asyncio.wait_for(asyncio.to_thread(store.close), 10)

    observer = ConversationStore(
        tmp_path, session_id=session_id, _must_exist=True, _read_only=True
    )
    try:
        assert observer._history_index.warm_snapshot(
            os.stat(tmp_path / session_id / "conversation.jsonl")
        ) is not None, "close left the history index behind the transcript"
    finally:
        observer.close()

    rebuilt: list[int] = []
    original_rebuild = HistoryIndex._rebuild

    def counting_rebuild(self, facts, refs, rows):
        rebuilt.append(len(refs))
        return original_rebuild(self, facts, refs, rows)

    # test-contract: complexity a reopen after close must not rebuild the index
    monkeypatch.setattr(HistoryIndex, "_rebuild", counting_rebuild)
    reopened = await asyncio.wait_for(
        asyncio.to_thread(
            ConversationStore, tmp_path, session_id=session_id, _must_exist=True
        ),
        10,
    )
    try:
        assert rebuilt == []
        assert reopened._history_index.available
    finally:
        reopened.close()
    await _assert_matches_full_rebuild(tmp_path, session_id)


@pytest.mark.asyncio
async def test_close_never_indexes_rows_another_writer_appended_after_the_last_load(
    tmp_path: Path,
) -> None:
    session_id = "history-index-close-foreign"
    store = await asyncio.wait_for(
        asyncio.to_thread(ConversationStore, tmp_path, session_id=session_id), 10
    )
    try:
        await asyncio.wait_for(
            store.append_message_async(message(MessageRole.USER, "mine")), 10
        )
        other = await asyncio.wait_for(
            asyncio.to_thread(
                ConversationStore, tmp_path, session_id=session_id, _must_exist=True
            ),
            10,
        )
        try:
            # Both appends run on the loop, so neither writer updates the index.
            store.append_message(message(MessageRole.ASSISTANT, "mine on loop"))
            other.append_message(message(MessageRole.USER, "theirs"))
            # This store closes while its resident rows lack "theirs".
            await asyncio.wait_for(asyncio.to_thread(store.close), 10)
        finally:
            # A writer that exits without its own catch-up, like a killed process.
            other.close()
    finally:
        await asyncio.wait_for(asyncio.to_thread(store.close), 10)

    observer = await asyncio.wait_for(
        asyncio.to_thread(
            ConversationStore,
            tmp_path,
            session_id=session_id,
            _must_exist=True,
            _read_only=True,
        ),
        10,
    )
    try:
        texts = [
            entry.data["message"]["content"][0]["text"]
            for entry in resident_entries(observer)
            if entry.type == "message"
        ]
        assert texts == ["mine", "mine on loop", "theirs"]
    finally:
        observer.close()
    await _assert_matches_full_rebuild(tmp_path, session_id)


@pytest.mark.asyncio
async def test_off_loop_catch_up_rebuilds_after_a_concurrent_writer(
    tmp_path: Path,
) -> None:
    session_id = "history-index-concurrent"
    store = await asyncio.wait_for(
        asyncio.to_thread(ConversationStore, tmp_path, session_id=session_id), 10
    )
    try:
        store.append_message(message(MessageRole.USER, "needle mine"))
        other = await asyncio.wait_for(
            asyncio.to_thread(
                ConversationStore, tmp_path, session_id=session_id, _must_exist=True
            ),
            10,
        )
        try:
            await asyncio.wait_for(
                asyncio.to_thread(
                    other.append_message, message(MessageRole.USER, "needle theirs")
                ),
                10,
            )
        finally:
            other.close()
        await asyncio.wait_for(
            store.append_message_async(message(MessageRole.ASSISTANT, "reply")), 10
        )
        texts = [
            entry.data["message"]["content"][0]["text"]
            for group in store.history_index_page({"offset": 0}).groups
            for entry in group
        ]
        assert texts == ["needle mine", "needle theirs", "reply"]
    finally:
        store.close()
    await _assert_matches_full_rebuild(tmp_path, session_id)


def test_history_index_failure_never_turns_a_committed_append_into_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="history-index-failure")
    index = store._history_index
    assert index is not None

    def fail_after_transcript(*args: object, **kwargs: object) -> None:
        raise RuntimeError("forced derived index failure")

    # test-contract: seam force the derived sidecar write to fail after the row is durable
    monkeypatch.setattr(index, "_apply_unlocked", fail_after_transcript)
    try:
        committed = store.append_many([("warning", {"message": "committed"})])
        assert len(committed) == 1
    finally:
        store.close()

    reopened = ConversationStore(tmp_path, session_id="history-index-failure")
    try:
        assert [entry.data.get("message") for entry in resident_entries(reopened)].count("committed") == 1
    finally:
        reopened.close()


def test_corrupt_history_index_never_blocks_a_valid_transcript_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="history-index-corrupt")
    store.append_many([("warning", {"message": "authority"})])
    index_path = store.session_dir / "history-index.sqlite3"
    store.close()
    index_path.write_bytes(b"not sqlite")

    reopened = ConversationStore(tmp_path, session_id="history-index-corrupt")
    try:
        assert resident_entries(reopened)[-1].data["message"] == "authority"
        assert reopened._history_index.available
    finally:
        reopened.close()

    index_path.write_bytes(b"not sqlite")
    # test-contract: seam forces a derived rebuild failure through real store open
    monkeypatch.setattr(
        "zeta.core.store._history_index.HistoryIndex._rebuild",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("forced rebuild failure")),
    )
    unavailable = ConversationStore(tmp_path, session_id="history-index-corrupt")
    try:
        assert resident_entries(unavailable)[-1].data["message"] == "authority"
        with pytest.raises(HistoryIndexUnavailableError):
            unavailable._history_index.page(
                {"offset": 0}, unavailable._history_index_facts()
            )
    finally:
        unavailable.close()


def test_history_index_rejects_a_repaired_transcript_snapshot(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    store = ConversationStore(root, session_id="history-repair")
    store.append_many([("warning", {"message": "retained"})])
    facts = store._history_index_facts()
    store.close()
    transcript = root / "history-repair" / "conversation.jsonl"
    transcript.write_bytes(transcript.read_bytes() + b'{"seq":"invalid"}\\n')
    with pytest.raises(TranscriptLoadError) as raised:
        refused = ConversationStore(root, session_id="history-repair", _read_only=True)
        refused.close()
    source_facts = raised.value._source_facts
    with session_directory(root, "history-repair") as (_, directory_fd):
        transcript_recovery.repair_transcript(
            directory_fd,
            transcript_recovery.RepairTarget("history-repair"),
            source_facts,
            strict_reopen=lambda: None,
            memory_review_required=False,
            tail_evidence=True,
        )
    repaired = ConversationStore(root, session_id="history-repair")
    try:
        assert repaired._history_index is not None
        with pytest.raises(RuntimeError) as raised:
            repaired._history_index.page({"after": 0}, facts)
        assert raised.value.__class__.__name__ == "StaleHistorySnapshot"
    finally:
        repaired.close()


def test_history_index_close_waits_for_an_inflight_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="history-index-close")
    try:
        index = store._history_index
        assert index is not None
        entered = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        facts = store._history_index_facts()

        class Result:
            def __init__(self, rows: list[object]) -> None:
                self.rows = rows

            def fetchone(self) -> object:
                return self.rows[0] if self.rows else None

            def fetchall(self) -> list[object]:
                return self.rows

        class BlockedConnection:
            def execute(self, sql: str, *args: object) -> Result:
                if "FROM entries" in sql:
                    return Result([])
                entered.set()
                assert release.wait(timeout=10)
                return Result([(json.dumps(facts),)])

            def close(self) -> None:
                return None

        # test-contract: seam pauses the real leaf operation to prove close ordering.
        monkeypatch.setattr(index, "_connection", lambda write: BlockedConnection())
        page = threading.Thread(
            target=lambda: index.page({"after": 0}, facts), daemon=True
        )
        page.start()
        assert entered.wait(timeout=10)
        closer = threading.Thread(target=lambda: (index.close(), closed.set()), daemon=True)
        closer.start()
        assert not closed.is_set()
        release.set()
        page.join(timeout=10)
        closer.join(timeout=10)
        assert closed.is_set()
    finally:
        store.close()


def test_persistent_detached_writer_retains_home_lease(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store._prepare_durable_writer_snapshot()
    writer = store._new_persistent_durable_writer()
    try:
        assert writer._storage_lease._entry is store._storage_lease._entry
    finally:
        writer.close()
        store.close()


def test_ordinary_append_reuses_entry_id_index(tmp_path: Path) -> None:
    with ConversationStore(tmp_path, session_id="no-entry-scan") as store:
        first = store.append_message(message(MessageRole.ASSISTANT, "first"))

        class CountingEntries(list[ConversationEntry]):
            iterations = 0

            def __iter__(self):
                self.iterations += 1
                return super().__iter__()

        entries = CountingEntries(resident_entries(store))
        store._resident_rows = type(store._resident_rows).prepared(entries)
        entries.iterations = 0
        store.commit_compaction_marker(
            "summary", 1, 1, expected_parent_id=first.id
        )

        assert entries.iterations == 0
        assert store._entry_ids == {ref.id for ref in store.resident_refs()}


def test_entry_id_index_matches_entries_after_mixed_appends(tmp_path: Path) -> None:
    session_id = "mixed-entry-id-index"
    with ConversationStore(tmp_path, session_id=session_id) as store:
        first = store.append_message(message(MessageRole.ASSISTANT, "first"))
        store.append_many(
            [("warning", {"message": "second"}), ("warning", {"message": "third"})]
        )
        expected_ids = {entry.id for entry in resident_entries(store)}
        assert store._entry_ids == expected_ids

        with patch("zeta.core.store._store.uuid.uuid4") as generated:
            generated.return_value.hex = first.id
            with pytest.raises(
                ConversationIntegrityError,
                match=f"duplicate conversation id: {first.id}",
            ):
                store.commit_compaction_marker(
                    "duplicate",
                    1,
                    1,
                    expected_parent_id=store.active_branch_head_id(),
                )
        assert store._entry_ids == expected_ids

        with pytest.raises(
            ConversationIntegrityError, match="missing prior parent missing-parent"
        ):
            store.append_message_with_approval_requests(
                message(MessageRole.ASSISTANT, "missing"), parent_id="missing-parent"
            )
        assert store._entry_ids == expected_ids

        # test-contract: seam cancels the direct append at its durable-write boundary
        with patch.object(
            store, "_write_line", side_effect=asyncio.CancelledError()
        ):
            with pytest.raises(asyncio.CancelledError):
                store.commit_compaction_marker(
                    "cancelled",
                    1,
                    1,
                    expected_parent_id=store.active_branch_head_id(),
                )
        assert store._entry_ids == expected_ids

    with ConversationStore(tmp_path, session_id=session_id) as reopened:
        assert reopened._entry_ids == {entry.id for entry in resident_entries(reopened)}
        assert reopened._entry_ids == expected_ids


def test_store_rejects_unknown_notification_kind_on_write(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)

    with pytest.raises(ValueError, match="unknown notification kind"):
        store._append_row(
            "notification",
            {"kind": "future_kind", "text": "future notification"},
        )


def test_store_reads_persisted_unknown_notification_kind_without_crash(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_task_notification(
        task_id="task-1",
        command="command finished",
        exit_code=0,
        output_tail="done",
    )
    persisted = store.path.read_text(encoding="utf-8").replace(
        '"kind":"task_exited"',
        '"kind":"future_kind"',
    )
    store.path.write_text(persisted, encoding="utf-8")

    reopened = ConversationStore(tmp_path, session_id=store.session_id)

    assert (
        reopened.agent_notifications(pending_only=False)[0].data["kind"]
        == "future_kind"
    )


def test_task_notification_rejects_non_string_output_tail(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)

    with pytest.raises(ConversationIntegrityError) as raised:
        store._append_row(
            "notification",
            {
                "origin": "notification",
                "kind": "task_exited",
                "task_id": "task-1",
                "headline": "command finished",
                "exit_code": 0,
                "output_tail": 7,
            },
        )

    assert str(raised.value.__cause__) == "invalid task notification"


def test_non_indexed_store_avoids_receipt_prewrite_fstat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    real_fstat = os.fstat
    write_fstats = 0

    def count_fstat(fd: int) -> os.stat_result:
        nonlocal write_fstats
        frame = sys._getframe(1)
        if frame.f_code.co_name == "_write_bytes":
            write_fstats += 1
        return real_fstat(fd)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(os, "fstat", count_fstat)
    store.append_message(message(MessageRole.USER, "one"))

    assert write_fstats == 1


def test_non_indexed_store_does_not_retain_append_receipts(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)

    for index in range(1_000):
        store.append_message(message(MessageRole.USER, f"message {index}"))

    assert store.take_persisted_appends() == ()
    assert store._persisted_appends == []


INVALID_KILLED_TASK_FIELDS = [
    {"killed_task_ids": "not-a-list"},
    {"killed_task_ids": [""]},
    {"killed_task_ids": ["x" * 65]},
    {"killed_task_ids": [f"task-{index}" for index in range(65)]},
    {"killed_task_count": -1},
    {"killed_task_ids": ["a", "b"], "killed_task_count": 1},
    {"killed_task_ids_truncated": "yes"},
]


def _notification_kwargs(**fields: object) -> dict[str, object]:
    values: dict[str, object] = {
        "killed_task_ids": ["a"],
        "killed_task_count": 1,
        "killed_task_ids_truncated": False,
    }
    values.update(fields)
    return values


from tests.support.approval_seed import seed_approval_request
from tests.support.owned import await_or_fail


@pytest.mark.parametrize("fields", INVALID_KILLED_TASK_FIELDS)
def test_append_rejects_invalid_killed_task_fields(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    store = ConversationStore(tmp_path)
    with pytest.raises(ValueError, match="killed task fields"):
        seed_completion(store,
            "parent:1",
            child_session_path="/child",
            description="child",
            status="completed",
            text="done",
            **_notification_kwargs(**fields),
        )


@pytest.mark.parametrize(
    "invalid_data",
    [
        {
            "kind": "agent_completion",
            "child_instance_id": "",
            "child_session_path": "/child",
            "description": "child",
            "status": "completed",
            "text": "done",
        },
        {
            "kind": "agent_completion",
            "child_instance_id": "parent:1",
            "child_session_path": "/child",
            "description": "child",
            "status": "unknown",
            "text": "done",
        },
        {
            "kind": "agent_completion",
            "child_instance_id": "parent:1",
            "child_session_path": "/child",
            "description": "child",
            "status": "completed",
            "text": "x" * (MAX_AGENT_NOTIFICATION_TEXT + 1),
        },
        {
            "kind": "agent_completion",
            "child_instance_id": "parent:1",
            "child_session_path": "/child",
            "description": "child",
            "status": "completed",
            "text": "done",
            "stats": {"turns_used": -1},
        },
    ],
)
def test_notification_append_uses_loader_payload_validation(
    tmp_path: Path, invalid_data: dict[str, object]
) -> None:
    store = ConversationStore(tmp_path)
    entry = ConversationEntry(
        seq=1,
        id="candidate",
        parent_id=None,
        lane="main",
        type="notification",
        data=invalid_data,
    )
    with pytest.raises(ConversationIntegrityError):
        store._validate_entry_payload(entry)
    before = store.path.read_bytes() if store.path.exists() else b""

    with pytest.raises(ConversationIntegrityError):
        store._append_row("notification", invalid_data)

    assert (store.path.read_bytes() if store.path.exists() else b"") == before


@pytest.mark.parametrize(
    "harness", ["other", "x" * 10_000, 3], ids=["unknown", "oversize", "non-string"]
)
def test_agent_notification_rejects_invalid_supplied_harness(
    tmp_path: Path, harness: object
) -> None:
    with ConversationStore(tmp_path) as store:
        with pytest.raises(ValueError, match="invalid recorded child harness"):
            store.append_agent_notification_if_absent({
                **notification_payloads()["agent_completion"], "harness": harness,
            })


def test_load_accepts_legacy_notifications_without_origin(tmp_path: Path) -> None:
    """Rows written before notifications recorded ``origin`` still load."""

    store = ConversationStore(tmp_path)
    seed_completion(store,
        "parent:1",
        child_session_path="/child",
        description="child",
        status="completed",
        text="done",
    )
    store.append_task_notification(task_id="task-1", command="sleep 1", exit_code=0)
    store.close()
    rows = [json.loads(line) for line in store.path.read_text().splitlines()]
    stripped = 0
    for row in rows:
        if row.get("type") == "notification" and "origin" in row["data"]:
            del row["data"]["origin"]
            stripped += 1
    assert stripped == 2
    store.path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    reopened = ConversationStore(tmp_path, session_id=store.session_id)

    assert reopened.agent_notifications()
    kinds = {
        entry.data.get("kind")
        for entry in resident_entries(reopened)
        if entry.type == "notification"
    }
    assert "task_exited" in kinds


@pytest.mark.parametrize(
    "field_value",
    [
        ("killed_task_ids", "not-a-list"),
        ("killed_task_ids", [""]),
        ("killed_task_ids", ["x" * 65]),
        ("killed_task_ids", [f"task-{index}" for index in range(65)]),
        ("killed_task_count", -1),
        ("killed_task_count", 0),
        ("killed_task_ids_truncated", "yes"),
    ],
)
def test_load_rejects_corrupt_killed_task_fields(
    tmp_path: Path, field_value: tuple[str, object]
) -> None:
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "parent:1",
        child_session_path="/child",
        description="child",
        status="completed",
        text="done",
        **_notification_kwargs(),
    )
    rows = [json.loads(line) for line in store.path.read_text().splitlines()]
    rows[-1]["data"][field_value[0]] = field_value[1]
    store.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(
        ConversationIntegrityError,
        match="invalid payload for conversation entry",
    ) as raised:
        ConversationStore(tmp_path, session_id=store.session_id)
    assert raised.value.__cause__ is not None
    assert str(raised.value.__cause__) == "invalid agent notification"


@pytest.mark.parametrize("value", ["yes", 1, False, {"x": 1}, None])
def test_load_rejects_malformed_display_only(tmp_path: Path, value: object) -> None:
    store = ConversationStore(tmp_path)
    seed_completion(store,
        "parent:1",
        child_session_path="/child",
        description="child",
        status="completed",
        text="done",
        display_only=True,
    )
    rows = [json.loads(line) for line in store.path.read_text().splitlines()]
    rows[-1]["data"]["display_only"] = value
    store.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(
        ConversationIntegrityError,
        match="invalid payload for conversation entry",
    ) as raised:
        ConversationStore(tmp_path, session_id=store.session_id)
    assert str(raised.value.__cause__) == "invalid agent notification"


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_append_rejects_non_boolean_display_only(tmp_path: Path, value: object) -> None:
    store = ConversationStore(tmp_path)
    with pytest.raises(ValueError, match="invalid agent notification"):
        seed_completion(store,
            "parent:1",
            child_session_path="/child",
            description="child",
            status="completed",
            text="done",
            display_only=value,
        )


def _start_agent_lifecycle(store: ConversationStore) -> None:
    store.start_agent_lifecycle(
        model="offline", handle="parent:1",
        started_at="2026-09-30T00:00:00+00:00",
        depth=1,
        agent_type="agent",
        description="child",
    )


def test_live_lifecycle_updates_do_not_write_and_finish_persists_final_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    writes: list[str] = []
    write_session_file = agent_state.write_session_file

    def record_write(directory_fd: int, name: str, value: bytes) -> None:
        writes.append(name)
        write_session_file(directory_fd, name, value)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(agent_state, "write_session_file", record_write)

    store.update_agent_lifecycle(current_step="turn 2: running")
    store.update_agent_lifecycle(turns_used=2)
    store.update_agent_lifecycle(tool_calls=3)

    assert writes == []
    durable_running = json.loads(store.agent_lifecycle_path.read_text(encoding="utf-8"))
    assert durable_running["current_step"] == "starting"
    assert durable_running["turns_used"] == 0
    assert durable_running["tool_calls"] == 0

    store.finish_agent_lifecycle("completed", final_result="done")

    assert writes == ["agent_lifecycle.json"]
    durable_finished = json.loads(
        store.agent_lifecycle_path.read_text(encoding="utf-8")
    )
    assert durable_finished["state"] == "completed"
    assert durable_finished["turns_used"] == 2
    assert durable_finished["tool_calls"] == 3


def test_child_turn_progress_does_not_write_parent_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall("agent-1", "agent", {"prompt": "work"})
    store.register_agent_child(
        call,
        child_session_path=str(tmp_path / "agents" / "1"),
        description="work",
    )

    def fail_write(*args: object, **kwargs: object) -> None:
        raise AssertionError("progress must not write session_state.json")

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(store, "_write_session_state", fail_write)

    store.update_agent_child_turns(call.id, 4)

    assert store.agent_children()[call.id]["turns_used"] == 4


def test_child_transitions_preserve_sibling_live_turns(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    first = ToolCall("agent-1", "agent", {"prompt": "first"})
    second = ToolCall("agent-2", "agent", {"prompt": "second"})
    store.register_agent_child(
        first,
        child_session_path=str(tmp_path / "agents" / "1"),
        description="first",
    )
    store.update_agent_child_turns(first.id, 3)

    store.register_agent_child(
        second,
        child_session_path=str(tmp_path / "agents" / "2"),
        description="second",
    )

    assert store.agent_children()[first.id]["turns_used"] == 3
    durable = json.loads(store.state_path.read_text(encoding="utf-8"))
    assert durable["agent_children"][first.id]["turns_used"] == 3

    store.update_agent_child_turns(first.id, 4)
    store.finish_agent_child(second.id)

    assert store.agent_children()[first.id]["turns_used"] == 4
    durable = json.loads(store.state_path.read_text(encoding="utf-8"))
    assert durable["agent_children"][first.id]["turns_used"] == 4


def test_reopened_running_lifecycle_uses_last_durable_transition(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.update_agent_lifecycle(
        current_step="turn 4: running", turns_used=4, tool_calls=2
    )

    reopened = ConversationStore(tmp_path, session_id=store.session_id)

    lifecycle = reopened.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["state"] == "running"
    assert lifecycle["current_step"] == "starting"
    assert lifecycle["turns_used"] == 0
    assert lifecycle["tool_calls"] == 0


def test_cancel_transition_persists_live_counters(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.mark_agent_parent("call-1", agent_type="general")
    _start_agent_lifecycle(store)
    store.update_agent_lifecycle(turns_used=2, tool_calls=3)

    store.mark_agent_canceled("call-1")

    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    lifecycle = reopened.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["state"] == "canceled"
    assert lifecycle["turns_used"] == 2
    assert lifecycle["tool_calls"] == 3
    assert reopened.agent_canceled() is not None


@pytest.mark.parametrize("state", ["failed", "canceled"])
def test_terminal_lifecycle_transitions_persist_live_counters(
    tmp_path: Path, state: str
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.update_agent_lifecycle(turns_used=2, tool_calls=3)

    store.finish_agent_lifecycle(state, final_result=state)

    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    lifecycle = reopened.agent_lifecycle()
    assert lifecycle is not None
    assert lifecycle["state"] == state
    assert lifecycle["turns_used"] == 2
    assert lifecycle["tool_calls"] == 3


def test_lifecycle_accepts_legacy_record_without_killed_task_fields(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.finish_agent_lifecycle("completed", final_result="done")

    lifecycle = ConversationStore(
        tmp_path, session_id=store.session_id
    ).agent_lifecycle()

    assert lifecycle is not None
    assert lifecycle["final_result"] == "done"
    assert not any(field in lifecycle for field in _notification_kwargs())


@pytest.mark.parametrize("marker", [True, False])
def test_lifecycle_load_preserves_boolean_receipt_marker(
    tmp_path: Path, marker: bool
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.finish_agent_lifecycle("completed", final_result="done")
    lifecycle = json.loads(store.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["final_result_is_receipt"] = marker
    store.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loaded = ConversationStore(tmp_path, session_id=store.session_id).agent_lifecycle()

    assert loaded is not None
    assert loaded["final_result_is_receipt"] is marker


def test_lifecycle_load_accepts_omitted_receipt_marker(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.finish_agent_lifecycle("completed", final_result="done")

    loaded = ConversationStore(tmp_path, session_id=store.session_id).agent_lifecycle()

    assert loaded is not None
    assert "final_result_is_receipt" not in loaded


@pytest.mark.parametrize("marker", [1, "true", {}, None])
def test_lifecycle_load_drops_invalid_receipt_marker(
    tmp_path: Path, marker: object
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.finish_agent_lifecycle("completed", final_result="done")
    lifecycle = json.loads(store.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["final_result_is_receipt"] = marker
    store.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    with pytest.warns(RuntimeWarning, match="invalid receipt marker"):
        reopened = ConversationStore(tmp_path, session_id=store.session_id)

    loaded = reopened.agent_lifecycle()
    assert loaded is not None
    assert "final_result_is_receipt" not in loaded
    assert loaded["final_result"] == "done"


def test_lifecycle_write_rejects_non_boolean_receipt_marker(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.finish_agent_lifecycle("completed", final_result="done")

    with pytest.raises(ValueError, match="receipt marker"):
        store.update_agent_lifecycle_result("updated", canonical_receipt=1)


@pytest.mark.parametrize("fields", INVALID_KILLED_TASK_FIELDS)
def test_finish_lifecycle_rejects_invalid_killed_task_fields(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)

    with pytest.raises(ValueError, match="killed task fields"):
        store.finish_agent_lifecycle("completed", final_result="done", **fields)


@pytest.mark.parametrize("fields", INVALID_KILLED_TASK_FIELDS)
def test_update_lifecycle_result_rejects_invalid_killed_task_fields(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.finish_agent_lifecycle("completed", final_result="done")

    with pytest.raises(ValueError, match="killed task fields"):
        store.update_agent_lifecycle_result("updated", **fields)


@pytest.mark.parametrize("fields", INVALID_KILLED_TASK_FIELDS)
def test_lifecycle_load_drops_invalid_killed_task_fields(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    store = ConversationStore(tmp_path)
    _start_agent_lifecycle(store)
    store.finish_agent_lifecycle(
        "completed", final_result="done", **_notification_kwargs()
    )
    lifecycle = json.loads(store.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle.update(fields)
    store.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    with pytest.warns(RuntimeWarning, match="dropping it"):
        reopened = ConversationStore(tmp_path, session_id=store.session_id)

    loaded = reopened.agent_lifecycle()
    assert loaded is not None
    assert loaded["final_result"] == "done"
    assert not any(field in loaded for field in _notification_kwargs())


def test_append_replay_round_trip_and_parent_links(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="session-1", cwd="/work")
    first = store.append_message(
        with_message_origin(message(MessageRole.USER, "hello"), MessageOrigin.USER)
    )
    second = store.append_message(message(MessageRole.ASSISTANT, "hi"))

    reopened = ConversationStore(tmp_path, session_id="session-1")

    assert [entry.id for entry in branch_entries(reopened)] == [first.id, second.id]
    assert reopened.active_branch_head_sequence() == second.seq
    assert second.parent_id == first.id
    assert [item.content[0].text for item in branch_messages(reopened)] == ["hello", "hi"]
    assert reopened.session_id == "session-1"
    assert reopened.cwd == "/work"


def test_tui_notification_presentation_is_durable_but_not_consumption(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="presented")
    notification = seed_completion(store,
        child_instance_id="child-1",
        child_session_path="/tmp/child-1",
        description="background macro",
        status="canceled",
        text="canceled on session shutdown",
    )

    assert not store.is_agent_notification_presented_to_tui(notification.id)
    store.mark_agent_notification_presented_to_tui(notification.id)
    assert store.is_agent_notification_presented_to_tui(notification.id)
    assert [entry.id for entry in store.agent_notifications()] == [notification.id]

    reopened = ConversationStore(tmp_path, session_id="presented")
    assert reopened.is_agent_notification_presented_to_tui(notification.id)
    assert [entry.id for entry in reopened.agent_notifications()] == [notification.id]
    reopened.acknowledge_agent_notification(notification.id)
    assert reopened.agent_notifications() == []


def test_installed_hook_emits_after_durable_resident_single_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-single")
    write_returned = False
    observed: list[tuple[ConversationEntry, ...] | str] = []
    original_write_bytes = store._write_bytes

    def tracked_write_bytes(data: bytes) -> None:
        nonlocal write_returned
        original_write_bytes(data)
        write_returned = True

    def installed(delta: tuple[ConversationEntry, ...] | str) -> None:
        assert write_returned
        assert delta != "reset"
        assert delta[-1].id in store._entry_ids
        assert resident_entries(store)[-1].id == delta[-1].id
        durable = json.loads(store.path.read_bytes().splitlines()[-1])
        assert (durable["seq"], durable["id"]) == (delta[-1].seq, delta[-1].id)
        observed.append(delta)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(store, "_write_bytes", tracked_write_bytes)
    store.on_entries_installed = installed

    entry = store.append_message(message(MessageRole.ASSISTANT, "installed"))

    assert [[(row.seq, row.id) for row in delta] for delta in observed] == [
        [(entry.seq, entry.id)]
    ]


def test_installed_hook_failure_does_not_fail_committed_append(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-failure")

    def fail(_delta: tuple[ConversationEntry, ...] | str) -> None:
        raise RuntimeError("observer failed")

    store.on_entries_installed = fail

    entry = store.append_message(message(MessageRole.ASSISTANT, "committed"))
    reopened = ConversationStore(tmp_path, session_id=store.session_id)

    assert resident_entries(store)[-1].id == entry.id
    assert resident_entries(reopened)[-1] == entry
    observed: list[tuple[ConversationEntry, ...] | str] = []
    store.on_entries_installed = observed.append
    later = store.append_message(message(MessageRole.ASSISTANT, "later"))

    assert observed == [(later,)]
    assert [record.getMessage() for record in caplog.records].count(
        "installed-row callback failed"
    ) == 1


def test_installed_hook_receives_owned_delta(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="installed-owned")

    def mutate(delta: tuple[ConversationEntry, ...] | str) -> None:
        assert delta != "reset"
        delta[0].data["message"]["content"][0]["text"] = "corrupted"

    store.on_entries_installed = mutate

    entry = store.append_message(message(MessageRole.ASSISTANT, "original"))
    reopened = ConversationStore(tmp_path, session_id=store.session_id)

    assert entry.data["message"]["content"][0]["text"] == "original"
    assert resident_entries(store)[-1].data["message"]["content"][0]["text"] == "original"
    assert resident_entries(reopened)[-1].data["message"]["content"][0]["text"] == "original"


def test_installed_hook_runs_after_flock_and_can_reenter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-reentrant")
    gate = threading.Lock()
    real_flock = __import__("fcntl").flock

    def gated_flock(fd: int, operation: int) -> None:
        if operation & __import__("fcntl").LOCK_UN:
            real_flock(fd, operation)
            gate.release()
            return
        assert gate.acquire(blocking=False), "callback re-entered before flock release"
        real_flock(fd, operation)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr("zeta.core.store._store.fcntl.flock", gated_flock)
    observed: list[str] = []

    def reenter(_delta: tuple[ConversationEntry, ...] | str) -> None:
        store.on_entries_installed = None
        observed.append(
            store.append_message(message(MessageRole.ASSISTANT, "inner")).id
        )

    store.on_entries_installed = reenter

    outer = store.append_message(message(MessageRole.ASSISTANT, "outer"))

    assert outer.id != observed[0]
    monkeypatch.undo()
    store.close()
    assert [row.data["message"]["content"][0]["text"] for row in resident_entries(store)] == [
        "outer",
        "inner",
    ]


def test_flock_install_paths_allow_reentrant_callback_append(tmp_path: Path) -> None:
    def run_reentrant(store: ConversationStore, action: Callable[[], object]) -> None:
        observed: list[tuple[ConversationEntry, ...] | str] = []

        def installed(delta: tuple[ConversationEntry, ...] | str) -> None:
            observed.append(delta)
            store.on_entries_installed = None
            store.append_message(message(MessageRole.ASSISTANT, "inner"))

        store.on_entries_installed = installed
        action()
        assert len(observed) == 1
        assert branch_messages(store)[-1].content[0].text == "inner"

    appended = ConversationStore(tmp_path, session_id="installed-path-append")
    run_reentrant(
        appended,
        lambda: appended.append_message(message(MessageRole.ASSISTANT, "outer")),
    )

    reloaded = ConversationStore(tmp_path, session_id="installed-path-reload")
    foreign = ConversationStore(tmp_path, session_id=reloaded.session_id)
    foreign.append_message(message(MessageRole.ASSISTANT, "foreign"))
    run_reentrant(reloaded, reloaded.refresh)

    forked = ConversationStore(tmp_path, session_id="installed-path-fork")
    checkpoint = forked.append_checkpoint("base")
    forked.append_message(message(MessageRole.ASSISTANT, "discarded"))
    run_reentrant(forked, lambda: forked.append_fork(str(checkpoint.seq)))

    switched = ConversationStore(tmp_path, session_id="installed-path-switch")
    checkpoint = switched.append_checkpoint("base")
    switched.append_message(message(MessageRole.ASSISTANT, "discarded"))
    foreign = ConversationStore(tmp_path, session_id=switched.session_id)
    foreign.append_fork(str(checkpoint.seq))
    run_reentrant(switched, switched.refresh)

    repaired = ConversationStore(tmp_path, session_id="installed-path-repair")
    repaired.append_message(message(MessageRole.ASSISTANT, "kept"))
    with repaired.path.open("ab") as handle:
        handle.write(b'{"seq":3,"id":"torn"')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        run_reentrant(
            repaired,
            lambda: repaired.append_message(message(MessageRole.ASSISTANT, "after")),
        )


def test_installed_hook_reentrant_append_emits_in_log_order(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="installed-reentrant-order")
    observed: list[str] = []

    def reenter(delta: tuple[ConversationEntry, ...] | str) -> None:
        assert delta != "reset"
        text = delta[0].data["message"]["content"][0]["text"]
        if text == "outer":
            store.append_message(message(MessageRole.ASSISTANT, "inner"))
        observed.append(text)

    store.on_entries_installed = reenter

    store.append_message(message(MessageRole.ASSISTANT, "outer"))

    durable = [row.data["message"]["content"][0]["text"] for row in resident_entries(store)]
    assert observed == durable == ["outer", "inner"]


def test_installed_hook_serializes_two_threads_in_durable_order(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-two-threads")
    first_entered = threading.Event()
    release_first = threading.Event()
    second_returned = threading.Event()
    observed: list[int] = []
    active_callbacks = 0
    callbacks_lock = threading.Lock()

    def installed(delta: tuple[ConversationEntry, ...] | str) -> None:
        nonlocal active_callbacks
        assert delta != "reset"
        with callbacks_lock:
            active_callbacks += 1
            assert active_callbacks == 1
            observed.append(delta[0].seq)
        if delta[0].seq == 1:
            first_entered.set()
            assert release_first.wait(timeout=5)
        with callbacks_lock:
            active_callbacks -= 1

    def append(text: str, returned: threading.Event | None = None) -> None:
        store.append_message(message(MessageRole.ASSISTANT, text))
        if returned is not None:
            returned.set()

    store.on_entries_installed = installed
    owner = threading.Thread(target=append, args=("one",))
    owner.start()
    assert first_entered.wait(timeout=5)

    worker = threading.Thread(target=append, args=("two", second_returned))
    worker.start()
    assert second_returned.wait(timeout=5)
    assert observed == [1]

    release_first.set()
    owner.join(timeout=5)
    worker.join(timeout=5)

    assert not owner.is_alive()
    assert not worker.is_alive()
    assert observed == [1, 2]


@pytest.mark.asyncio
async def test_async_appends_encode_only_new_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-append-cost")
    store.append_many([("warning", {"message": str(index)}) for index in range(400)])
    await store.warm_step_delivery_writer()
    original_encode = store._encoded_entry_line
    encoded_rows = 0

    def tracked_encode(entry: ConversationEntry) -> bytes:
        nonlocal encoded_rows
        encoded_rows += 1
        return original_encode(entry)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(
        ConversationStore, "_encoded_entry_line", staticmethod(tracked_encode)
    )
    for index in range(25):
        await store.commit_delivery_input(
            PromptInput(f"prompt-{index}", MessageOrigin.AGENT_SEND, None)
        )

    assert encoded_rows == 25


def _late_completion(index: int) -> NotificationInput:
    data = {**notification_payloads()["agent_completion"], "child_instance_id": f"root:{index}"}
    return NotificationInput("agent_completion", data)


async def _replace_durable_writer(store: ConversationStore) -> None:
    writer = store._durable_writer
    assert writer is not None
    # Any failed write closes and drops the durable writer; the next commit opens a new one.
    with pytest.raises(ValueError):
        await store.commit_delivery_input(NotificationInput("agent_completion", {}))
    assert store._durable_writer is None


@pytest.mark.asyncio
async def test_terminal_seal_survives_durable_writer_replacement(tmp_path: Path) -> None:
    drained = ConversationStore(tmp_path, session_id="drained")
    ended = ConversationStore(tmp_path, session_id="ended")
    drained.bind_owner_thread()
    ended.bind_owner_thread()
    try:
        await drained.drain_step_delivery_terminal()
        await _replace_durable_writer(drained)
        for index in range(3):
            with pytest.raises(TerminalTargetSealedError):
                await drained.commit_delivery_input(_late_completion(index))
        assert "notification" not in {entry.type for entry in resident_entries(drained)}

        await ended.commit_delivery_input(_late_completion(9))
        ended.pending_prompt_queue.end_run()
        await _replace_durable_writer(ended)
        with pytest.raises(PendingPromptsClosedError):
            await ended.commit_delivery_input(
                PromptInput("late", MessageOrigin.USER, None)
            )
        assert "pending_prompt" not in {entry.type for entry in resident_entries(ended)}
    finally:
        drained.close()
        ended.close()


def test_installed_hook_emits_batch_in_log_order(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="installed-batch")
    observed: list[tuple[ConversationEntry, ...] | str] = []
    store.on_entries_installed = observed.append

    entries = store.append_many(
        [("warning", {"message": "one"}), ("warning", {"message": "two"})]
    )

    assert observed == [tuple(resident_entries(store))]
    assert [(row.seq, row.id) for row in observed[0]] == [
        (row.seq, row.id) for row in entries
    ]
    assert type(store._entry_prefix_digest) is bytes
    assert len(store._entry_prefix_digest) == 32


@pytest.mark.asyncio
async def test_installed_hook_async_failure_keeps_receipt_bookkeeping(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-async-failure")
    receipts_accepted = False
    original_accept = store._accept_persisted_appends

    def accept(receipts: object) -> None:
        nonlocal receipts_accepted
        original_accept(receipts)
        receipts_accepted = True

    def fail(_delta: tuple[ConversationEntry, ...] | str) -> None:
        assert receipts_accepted
        raise RuntimeError("observer failed")

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(store, "_accept_persisted_appends", accept)
    store.on_entries_installed = fail

    entry = await store.append_message_async(
        message(MessageRole.ASSISTANT, "committed")
    )
    reopened = ConversationStore(tmp_path, session_id=store.session_id)

    assert receipts_accepted
    assert resident_entries(store)[-1].id == entry.id
    assert resident_entries(reopened)[-1] == entry
    assert [record.getMessage() for record in caplog.records].count(
        "installed-row callback failed"
    ) == 1


@pytest.mark.asyncio
async def test_installed_hook_async_writer_publishes_on_owner_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-async")
    owner_thread = threading.get_ident()
    copy_threads: list[int] = []
    observed: list[tuple[int, tuple[ConversationEntry, ...] | str]] = []
    original_copy = store._owned_installed_delta

    def tracked_copy(
        delta: tuple[ConversationEntry, ...] | str,
    ) -> tuple[ConversationEntry, ...] | str:
        copy_threads.append(threading.get_ident())
        return original_copy(delta)

    def installed(delta: tuple[ConversationEntry, ...] | str) -> None:
        observed.append((threading.get_ident(), delta))
        # test-contract: seam validates the installed-delta callback payload
        assert delta != "reset"
        delta[0].data["message"]["content"][0]["text"] = "corrupted"

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(
        type(store), "_owned_installed_delta", staticmethod(tracked_copy)
    )
    store.on_entries_installed = installed

    entry = await store.append_message_async(message(MessageRole.ASSISTANT, "worker"))

    assert copy_threads
    assert owner_thread not in copy_threads
    assert observed[0][0] == owner_thread
    assert observed[0][1][0].id == entry.id
    assert resident_entries(store)[-1].data["message"]["content"][0]["text"] == "worker"


def test_installed_hook_incremental_reload_emits_foreign_suffix_once(
    tmp_path: Path,
) -> None:
    resident = ConversationStore(tmp_path, session_id="installed-incremental")
    foreign = ConversationStore(tmp_path, session_id=resident.session_id)
    observed: list[tuple[ConversationEntry, ...] | str] = []
    resident.on_entries_installed = observed.append

    first = foreign.append_message(message(MessageRole.ASSISTANT, "one"))
    second = foreign.append_message(message(MessageRole.ASSISTANT, "two"))
    resident.refresh()
    resident.refresh()

    assert [[row.id for row in delta] for delta in observed] == [[first.id, second.id]]


def test_installed_hook_full_prefix_reload_emits_only_suffix(tmp_path: Path) -> None:
    resident = ConversationStore(tmp_path, session_id="installed-full-prefix")
    resident.append_message(message(MessageRole.ASSISTANT, "old"))
    foreign = ConversationStore(tmp_path, session_id=resident.session_id)
    appended = foreign.append_message(message(MessageRole.ASSISTANT, "new"))
    replacement = resident.path.with_suffix(".replacement")
    replacement.write_bytes(resident.path.read_bytes())
    replacement.replace(resident.path)
    observed: list[tuple[ConversationEntry, ...] | str] = []
    resident.on_entries_installed = observed.append

    resident.refresh()

    assert [[row.id for row in delta] for delta in observed] == [[appended.id]]


def test_installed_hook_unchanged_full_reload_emits_nothing(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="installed-unchanged")
    store.append_message(message(MessageRole.ASSISTANT, "same"))
    replacement = store.path.with_suffix(".replacement")
    replacement.write_bytes(store.path.read_bytes())
    replacement.replace(store.path)
    observed: list[tuple[ConversationEntry, ...] | str] = []
    store.on_entries_installed = observed.append

    store.refresh()

    assert observed == []


def test_installed_hook_changed_content_with_same_identity_emits_reset(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-content-reset")
    original = store.append_message(message(MessageRole.ASSISTANT, "before"))
    lines = store.path.read_bytes().splitlines(keepends=True)
    replacement_row = json.loads(lines[1])
    replacement_row["data"]["message"]["content"][0]["text"] = "after"
    assert replacement_row["seq"] == original.seq
    assert replacement_row["id"] == original.id
    replacement = store.path.with_suffix(".replacement")
    replacement.write_bytes(
        lines[0] + json.dumps(replacement_row, separators=(",", ":")).encode() + b"\n"
    )
    replacement.replace(store.path)
    observed: list[tuple[ConversationEntry, ...] | str] = []
    store.on_entries_installed = observed.append

    store.refresh()

    assert observed == ["reset"]
    assert resident_entries(store)[0].data["message"]["content"][0]["text"] == "after"


def test_installed_hook_non_prefix_reload_emits_reset(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="installed-reset")
    original = store.append_message(message(MessageRole.ASSISTANT, "old"))
    final = store.append_message(message(MessageRole.ASSISTANT, "same tip"))
    rows = store.path.read_text(encoding="utf-8").splitlines()
    replacement_first = json.loads(rows[1])
    replacement_final = json.loads(rows[2])
    replacement_first["id"] = "replacement-id"
    replacement_final["parent_id"] = "replacement-id"
    assert replacement_first["id"] != original.id
    assert replacement_final["id"] == final.id
    replacement = store.path.with_suffix(".replacement")
    replacement.write_text(
        "\n".join(
            [
                rows[0],
                json.dumps(replacement_first, separators=(",", ":")),
                json.dumps(replacement_final, separators=(",", ":")),
                "",
            ]
        ),
        encoding="utf-8",
    )
    replacement.replace(store.path)
    observed: list[tuple[ConversationEntry, ...] | str] = []
    store.on_entries_installed = observed.append

    store.refresh()

    assert observed == ["reset"]
    assert resident_entries(store)[0].id == "replacement-id"
    assert resident_entries(store)[-1].id == final.id


def test_installed_hook_fork_keeps_log_order_with_backward_parent(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="installed-fork")
    checkpoint = store.append_checkpoint("base")
    store.append_message(message(MessageRole.ASSISTANT, "discarded"))
    observed: list[tuple[ConversationEntry, ...] | str] = []
    store.on_entries_installed = observed.append

    fork = store.append_fork(str(checkpoint.seq))

    assert observed == [(resident_entries(store)[-1],)]
    assert fork.seq > checkpoint.seq
    assert fork.parent_id == checkpoint.id


def test_installed_hook_does_not_access_resident_branch(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="installed-constant-time")
    entry = store.append_message(message(MessageRole.ASSISTANT, "row"))
    observed: list[tuple[ConversationEntry, ...] | str] = []
    store.on_entries_installed = observed.append

    class BranchAccessGuard(list[ConversationEntry]):
        blocked = False

        def _check(self) -> None:
            if self.blocked:
                raise AssertionError("installed hook accessed resident entries")

        def __iter__(self):
            self._check()
            return super().__iter__()

        def __len__(self):
            self._check()
            return super().__len__()

        def __getitem__(self, key: object):
            self._check()
            return super().__getitem__(key)

    guarded_entries = BranchAccessGuard(resident_entries(store))
    store._resident_rows = type(store._resident_rows).prepared(guarded_entries)
    guarded_entries.blocked = True
    store._publish_entries_installed((entry,))

    assert observed == [(entry,)]


def test_close_clears_installed_hook(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="installed-close")
    store.on_entries_installed = lambda _delta: None

    store.close()

    assert store.on_entries_installed is None


@pytest.mark.asyncio
async def test_async_append_runs_off_loop_and_is_durable_on_return(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="async-writer")
    event_loop_thread = threading.get_ident()
    append_threads: list[int] = []
    real_fsync = os.fsync

    def observed_fsync(fd: int) -> None:
        append_threads.append(threading.get_ident())
        real_fsync(fd)

    with patch("zeta.core.store._log.os.fsync", side_effect=observed_fsync):
        entry = await store.append_message_async(
            with_message_origin(
                message(MessageRole.USER, "durable"), MessageOrigin.USER
            )
        )

    assert append_threads and append_threads[0] != event_loop_thread
    reopened = ConversationStore(tmp_path, session_id="async-writer")
    assert resident_entries(reopened)[-1].id == entry.id


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign_change", ["branch", "replacement"])
async def test_async_append_never_loads_transcript_on_event_loop_after_foreign_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    foreign_change: str,
) -> None:
    store = ConversationStore(tmp_path, session_id="off-loop-publish")
    checkpoint = store.append_checkpoint("base")
    store.append_message(message(MessageRole.ASSISTANT, "discarded"))
    owner_thread = threading.get_ident()
    load_threads: list[int] = []
    original_load_full = ConversationStore._load_full

    def observed_load_full(candidate: ConversationStore, *args: object, **kwargs: object) -> None:
        load_threads.append(threading.get_ident())
        original_load_full(candidate, *args, **kwargs)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(ConversationStore, "_load_full", observed_load_full)
    if foreign_change == "branch":
        foreign = ConversationStore(tmp_path, session_id=store.session_id)
        foreign.append_fork(str(checkpoint.seq))
        foreign.close()
    else:
        replacement = store.path.with_suffix(".replacement")
        replacement.write_bytes(store.path.read_bytes().splitlines(keepends=True)[0])
        replacement.replace(store.path)

    load_threads.clear()
    await store.append_message_async(message(MessageRole.ASSISTANT, "kept"))

    assert load_threads
    assert owner_thread not in load_threads
    fresh = ConversationStore(tmp_path, session_id=store.session_id)
    assert resident_entries(store) == resident_entries(fresh)


@pytest.mark.asyncio
async def test_async_publish_loads_large_branch_off_loop_with_bounded_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="large-off-loop-publish")
    notification_data = {
        "kind": "agent_completion",
        "child_instance_id": "root:1",
        "child_session_path": "/child",
        "description": "child",
        "status": "completed",
        "text": "done",
    }
    rows = [("warning", {"message": f"row {index}"}) for index in range(49_996)]
    rows.extend(
        [
            (
                "message",
                {"message": message(MessageRole.ASSISTANT, "history").to_dict()},
            ),
            ("notification", notification_data),
            ("pending_prompt", {"text": "follow up", "origin": "user"}),
            (
                "checkpoint",
                {
                    "label": "large-base",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "todo_dismissed": False,
                },
            ),
        ]
    )
    store.append_many(rows)
    foreign = ConversationStore(tmp_path, session_id=store.session_id)
    foreign.append_message(message(MessageRole.ASSISTANT, "discarded"))
    foreign.append_fork("large-base")
    foreign.close()

    owner_thread = threading.get_ident()
    load_threads: list[int] = []
    active_rows_by_thread: dict[int, int] = {}
    row_fact_threads: list[int] = []
    observe_row_facts = True
    install_threads: list[int] = []
    loop_entry_accesses = 0
    observe_loop_access = True

    class ObservedEntries(list[ConversationEntry]):
        def _record_loop_access(self, rows: int) -> None:
            nonlocal loop_entry_accesses
            if observe_loop_access and threading.get_ident() == owner_thread:
                loop_entry_accesses += rows

        def __iter__(self):  # type: ignore[no-untyped-def]
            self._record_loop_access(len(self))
            return super().__iter__()

        def __reversed__(self):  # type: ignore[no-untyped-def]
            self._record_loop_access(len(self))
            return super().__reversed__()

        def __getitem__(self, key):  # type: ignore[no-untyped-def]
            self._record_loop_access(len(self) if isinstance(key, slice) else 1)
            return super().__getitem__(key)

        def copy(self):  # type: ignore[no-untyped-def]
            self._record_loop_access(len(self))
            return super().copy()

    original_load_full = ConversationStore._load_full

    def observed_load_full(candidate: ConversationStore, *args: object, **kwargs: object) -> None:
        load_threads.append(threading.get_ident())
        original_load_full(candidate, *args, **kwargs)

    # test-contract: seam observe transcript loading across the async store boundary
    monkeypatch.setattr(ConversationStore, "_load_full", observed_load_full)
    import zeta.core.store._rows as rows_module

    original_row_facts = rows_module.row_facts

    def observed_row_facts(entry: ConversationEntry) -> object | None:
        if observe_row_facts:
            row_fact_threads.append(threading.get_ident())
        return original_row_facts(entry)

    monkeypatch.setattr(rows_module, "row_facts", observed_row_facts)

    original_record_active_entry = DeliveryFold.apply

    def observed_record_active_entry(
        candidate: DeliveryFold,
        entry: ConversationEntry,
        approvals: object | None = None,
    ) -> None:
        thread = threading.get_ident()
        active_rows_by_thread[thread] = active_rows_by_thread.get(thread, 0) + 1
        original_record_active_entry(candidate, entry, approvals)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(DeliveryFold, "apply", observed_record_active_entry)
    original_detach = ConversationStore._detach_log_state

    def observed_detach(candidate: ConversationStore):
        state = original_detach(candidate)
        if threading.get_ident() != owner_thread:
            state = replace(state, entries=ObservedEntries(state.entries))
        return state

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(ConversationStore, "_detach_log_state", observed_detach)
    original_install = ConversationStore._install_committed_delta

    def observed_install(candidate: ConversationStore, delta: object):
        install_threads.append(threading.get_ident())
        return original_install(candidate, delta)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(ConversationStore, "_install_committed_delta", observed_install)
    # Guard the outgoing resident branch too: the loop detaches it during install.
    observe_loop_access = False
    observe_row_facts = False
    store._resident_rows = type(store._resident_rows).prepared(
        ObservedEntries(resident_entries(store))
    )
    observe_loop_access = True
    observe_row_facts = True

    await store.append_message_async(message(MessageRole.ASSISTANT, "kept"))
    observe_loop_access = False

    assert load_threads
    assert all(thread != owner_thread for thread in load_threads)
    assert active_rows_by_thread.get(owner_thread, 0) == 1
    assert sum(active_rows_by_thread.values()) >= len(rows)
    assert install_threads == [owner_thread, owner_thread]
    assert loop_entry_accesses == 0
    assert row_fact_threads.count(owner_thread) <= 2
    fresh = ConversationStore(tmp_path, session_id=store.session_id)
    assert resident_entries(store) == resident_entries(fresh)
    assert branch_messages(store) == branch_messages(fresh)
    assert store.agent_notifications() == fresh.agent_notifications()
    assert store.delivery_fold.active_prompts == fresh.delivery_fold.active_prompts


@pytest.mark.asyncio
async def test_async_publish_matches_fresh_load_when_owner_writes_after_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="publish-generation")
    snapshot_ready = threading.Event()
    release_snapshot = threading.Event()
    owner_thread = threading.get_ident()
    original_mutation = ConversationStore._run_committed_mutation
    blocked = False

    def block_first_worker_snapshot(candidate: ConversationStore, *args: object):
        nonlocal blocked
        outcome = original_mutation(candidate, *args)
        if not blocked and threading.get_ident() != owner_thread:
            blocked = True
            snapshot_ready.set()
            assert release_snapshot.wait(timeout=5)
        return outcome

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(
        ConversationStore, "_run_committed_mutation", block_first_worker_snapshot
    )
    write = asyncio.create_task(
        store.append_message_async(message(MessageRole.ASSISTANT, "worker"))
    )
    assert await asyncio.to_thread(snapshot_ready.wait, 2)
    store.append_message(message(MessageRole.ASSISTANT, "owner"))
    release_snapshot.set()
    await await_or_fail(write, what="test await")

    fresh = ConversationStore(tmp_path, session_id=store.session_id)
    assert store._detach_log_state() == fresh._detach_log_state()
    assert [item.content[0].text for item in branch_messages(store)] == ["worker", "owner"]


@pytest.mark.asyncio
async def test_async_publish_matches_fresh_load_when_owner_writes_before_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="owner-before-commit")
    worker_ready = threading.Event()
    release_worker = threading.Event()
    original_write = ConversationStore._run_committed_mutation

    def blocked_write(candidate: ConversationStore, *args: object):
        worker_ready.set()
        assert release_worker.wait(timeout=5)
        return original_write(candidate, *args)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(ConversationStore, "_run_committed_mutation", blocked_write)
    write = asyncio.create_task(
        store.append_message_async(message(MessageRole.ASSISTANT, "worker"))
    )
    assert await asyncio.to_thread(worker_ready.wait, 2)
    store.append_message(message(MessageRole.ASSISTANT, "owner"))
    release_worker.set()
    await await_or_fail(write, what="test await")

    fresh = ConversationStore(tmp_path, session_id=store.session_id)
    assert store._detach_log_state() == fresh._detach_log_state()
    assert [item.content[0].text for item in branch_messages(store)] == ["owner", "worker"]


@pytest.mark.asyncio
async def test_async_publish_matches_fresh_load_after_each_owner_worker_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="many-owner-worker-races")
    worker_ready = threading.Event()
    release_worker = threading.Event()
    original_write = ConversationStore._run_committed_mutation
    block_before_commit = True

    def blocked_write(candidate: ConversationStore, *args: object):
        if block_before_commit:
            worker_ready.set()
            assert release_worker.wait(timeout=5)
            return original_write(candidate, *args)
        outcome = original_write(candidate, *args)
        worker_ready.set()
        assert release_worker.wait(timeout=5)
        return outcome

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(ConversationStore, "_run_committed_mutation", blocked_write)
    for index in range(20):
        block_before_commit = index % 2 == 0
        worker_ready.clear()
        release_worker.clear()
        write = asyncio.create_task(
            store.append_message_async(
                message(MessageRole.ASSISTANT, f"worker {index}")
            )
        )
        assert await asyncio.to_thread(worker_ready.wait, 2)
        store.append_message(message(MessageRole.ASSISTANT, f"owner {index}"))
        release_worker.set()
        await await_or_fail(write, what="test await")

        fresh = ConversationStore(tmp_path, session_id=store.session_id)
        assert store._detach_log_state() == fresh._detach_log_state()


@pytest.mark.asyncio
async def test_typed_mutation_snapshots_resident_fields_without_deep_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="bounded-resident-snapshot")
    try:
        original_deepcopy = _async_writes.copy.deepcopy
        resident_deepcopies = 0

        def counted_deepcopy(value: object, *args: object, **kwargs: object) -> object:
            nonlocal resident_deepcopies
            caller = sys._getframe(1)
            is_snapshot = (
                caller.f_globals.get("__name__") == _async_writes.__name__
                and caller.f_code.co_name != "_install_delta_entries"
            )
            if is_snapshot:
                resident_deepcopies += 1
            return original_deepcopy(value, *args, **kwargs)

        # test-contract: seam measures snapshot work through a real typed mutation
        monkeypatch.setattr(_async_writes.copy, "deepcopy", counted_deepcopy)
        await store.append_message_async(message(MessageRole.ASSISTANT, "worker"))
        # Child markers are replaced, never mutated, so no snapshot field needs a deep copy.
        assert resident_deepcopies == 0
    finally:
        store.close()


@pytest.mark.asyncio
async def test_durable_publish_preserves_nested_owner_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="nested-owner-change")
    try:
        call = ToolCall("agent-1", "agent", {"prompt": "work"})
        store.register_agent_child(
            call,
            child_session_path=str(tmp_path / "agents" / "1"),
            description="work",
        )
        commit_ready = threading.Event()
        release_commit = threading.Event()
        original_write = ConversationStore._run_committed_mutation

        def blocked_write(candidate: ConversationStore, *args: object):
            outcome = original_write(candidate, *args)
            commit_ready.set()
            assert release_commit.wait(timeout=5)
            return outcome

        # test-contract: seam exercises a nested owner edit during durable publication
        monkeypatch.setattr(ConversationStore, "_run_committed_mutation", blocked_write)
        worker_call = ToolCall("agent-2", "agent", {"prompt": "worker"})
        write = asyncio.create_task(
            store._commit_storage_command(
                _async_writes._RegisterAgentChildCommand(
                    tool_call=worker_call,
                    child_session_path=str(tmp_path / "agents" / "2"),
                    description="worker",
                    agent_type=None,
                    background=False,
                    child_instance_id=None,
                    accepts_follow_ups=False,
                    explicit_finish=False,
                    turns_used=0,
                )
            )
        )
        assert await asyncio.to_thread(commit_ready.wait, 2)

        store.update_agent_child_turns(call.id, 7)
        release_commit.set()
        await await_or_fail(write, what="nested owner change publication")

        assert store.agent_children()[call.id]["turns_used"] == 7
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_change", ["bash_cwd", "todos", "agent", "lifecycle"])
async def test_durable_publish_preserves_newer_owner_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_change: str,
) -> None:
    store = ConversationStore(tmp_path, session_id=f"durable-{owner_change}")
    fresh: ConversationStore | None = None
    try:
        commit_ready = threading.Event()
        release_commit = threading.Event()
        original_write = ConversationStore._run_committed_mutation

        def blocked_write(candidate: ConversationStore, *args: object):
            outcome = original_write(candidate, *args)
            commit_ready.set()
            assert release_commit.wait(timeout=5)
            return outcome

        # test-contract: seam exercises the store mutation boundary
        monkeypatch.setattr(ConversationStore, "_run_committed_mutation", blocked_write)
        write = asyncio.create_task(
            store.append_message_async(message(MessageRole.ASSISTANT, "worker"))
        )
        assert await asyncio.to_thread(commit_ready.wait, 2)

        if owner_change == "bash_cwd":
            store.set_bash_cwd("/new")
        elif owner_change == "todos":
            store.set_todo_items([{"content": "new", "status": "pending"}])
        elif owner_change == "agent":
            store.mark_agent_parent("owner-parent", agent_type="worker")
        else:
            store.start_agent_lifecycle(
                model="offline", handle="root:1",
                started_at="2026-01-01T00:00:00+00:00",
                depth=1,
                agent_type="worker",
                description="owner lifecycle",
            )

        release_commit.set()
        await await_or_fail(write, what="test await")

        fresh = ConversationStore(tmp_path, session_id=store.session_id)
        assert store._detach_log_state() == fresh._detach_log_state()
        assert store.bash_cwd == fresh.bash_cwd
        assert store.todo_items() == fresh.todo_items()
        assert store.todo_dismissed == fresh.todo_dismissed
        assert store._agent_counter == fresh._agent_counter
        assert store.agent_children() == fresh.agent_children()
        assert store.agent_canceled() == fresh.agent_canceled()
        assert store._agent_parent == fresh._agent_parent
        assert store.agent_lifecycle() == fresh.agent_lifecycle()
    finally:
        if fresh is not None:
            fresh.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_change", ["bash_cwd", "todos", "agent", "lifecycle"])
async def test_off_loop_refresh_preserves_newer_owner_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_change: str,
) -> None:
    store = ConversationStore(tmp_path, session_id=f"refresh-{owner_change}")
    fresh: ConversationStore | None = None
    try:
        snapshot_ready = threading.Event()
        release_snapshot = threading.Event()
        original_mutation = ConversationStore._run_committed_mutation

        def blocked_load(candidate: ConversationStore, *args: object):
            outcome = original_mutation(candidate, *args)
            snapshot_ready.set()
            assert release_snapshot.wait(timeout=5)
            return outcome

        # test-contract: seam exercises the store mutation boundary
        monkeypatch.setattr(ConversationStore, "_run_committed_mutation", blocked_load)
        refresh = asyncio.create_task(store._refresh_off_loop())
        assert await asyncio.to_thread(snapshot_ready.wait, 2)

        if owner_change == "bash_cwd":
            store.set_bash_cwd("/new")
        elif owner_change == "todos":
            store.set_todo_items([{"content": "new", "status": "pending"}])
        elif owner_change == "agent":
            store.mark_agent_parent("owner-parent", agent_type="worker")
        else:
            store.start_agent_lifecycle(
                model="offline", handle="root:1",
                started_at="2026-01-01T00:00:00+00:00",
                depth=1,
                agent_type="worker",
                description="owner lifecycle",
            )

        release_snapshot.set()
        await await_or_fail(refresh, what="test await")

        fresh = ConversationStore(tmp_path, session_id=store.session_id)
        assert store._detach_log_state() == fresh._detach_log_state()
        assert store.bash_cwd == fresh.bash_cwd
        assert store.todo_items() == fresh.todo_items()
        assert store.todo_dismissed == fresh.todo_dismissed
        assert store._agent_counter == fresh._agent_counter
        assert store.agent_children() == fresh.agent_children()
        assert store.agent_canceled() == fresh.agent_canceled()
        assert store._agent_parent == fresh._agent_parent
        assert store.agent_lifecycle() == fresh.agent_lifecycle()
    finally:
        if fresh is not None:
            fresh.close()
        store.close()


@pytest.mark.asyncio
async def test_off_loop_refresh_is_bounded_under_owner_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="bounded-refresh")
    try:
        original_mutation = ConversationStore._run_committed_mutation
        loop = asyncio.get_running_loop()
        loads = 0

        def load_during_owner_write(candidate: ConversationStore, *args: object):
            nonlocal loads
            loads += 1
            if loads > 3:
                raise AssertionError("publication retried without a bound")
            outcome = original_mutation(candidate, *args)
            changed = threading.Event()
            loop.call_soon_threadsafe(
                lambda: (store.set_bash_cwd(f"/owner-{loads}"), changed.set())
            )
            assert changed.wait(timeout=2)
            return outcome

        # test-contract: seam exercises the store mutation boundary
        monkeypatch.setattr(
            ConversationStore, "_run_committed_mutation", load_during_owner_write
        )
        await asyncio.wait_for(store._refresh_off_loop(), timeout=2)

        assert loads == 1
        assert store.bash_cwd == "/owner-1"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_async_publication_cannot_be_starved_by_owner_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="bounded-durable-publication")
    snapshot_ready = threading.Event()
    release_snapshot = threading.Event()
    original_write = ConversationStore._run_committed_mutation

    loop = asyncio.get_running_loop()
    refreshes = 0

    def blocked_write(candidate: ConversationStore, *args: object):
        nonlocal refreshes
        outcome = original_write(candidate, *args)
        snapshot_ready.set()
        assert release_snapshot.wait(timeout=5)
        refreshes += 1
        if refreshes > 3:
            raise AssertionError("durable publication retried without a bound")
        changed = threading.Event()
        loop.call_soon_threadsafe(
            lambda: (
                store.append_message(
                    message(MessageRole.ASSISTANT, f"stream {refreshes}")
                ),
                changed.set(),
            )
        )
        assert changed.wait(timeout=2)
        return outcome

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(ConversationStore, "_run_committed_mutation", blocked_write)
    write = asyncio.create_task(
        store.append_message_async(message(MessageRole.ASSISTANT, "worker"))
    )
    assert await asyncio.to_thread(snapshot_ready.wait, 2)
    for index in range(20):
        store.append_message(message(MessageRole.ASSISTANT, f"owner {index}"))
    release_snapshot.set()
    await asyncio.wait_for(write, timeout=2)

    fresh = ConversationStore(tmp_path, session_id=store.session_id)
    assert refreshes == 1
    assert resident_entries(store) == resident_entries(fresh)
    assert [item.content[0].text for item in branch_messages(store)] == [
        "worker",
        *(f"owner {index}" for index in range(20)),
        "stream 1",
    ]


@pytest.mark.asyncio
async def test_off_loop_refresh_cancellation_finalizes_submitted_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path, session_id="cancel-refresh")
    started = threading.Event()
    release = threading.Event()
    cancellation_seen = asyncio.Event()
    original_before = ConversationStore._before_committed_mutation

    def blocked_load(candidate: ConversationStore) -> None:
        started.set()
        assert release.wait(timeout=10)
        original_before(candidate)

    def observe_cancellation(_policy: object) -> None:
        cancellation_seen.set()

    # test-contract: seam blocks the worker before write ownership
    monkeypatch.setattr(ConversationStore, "_before_committed_mutation", blocked_load)
    # test-contract: seam observes the selected cancellation policy
    monkeypatch.setattr(store, "_submitted_mutation_cancelled", observe_cancellation)
    refresh = asyncio.create_task(store._refresh_off_loop())
    assert await asyncio.to_thread(started.wait, 10)
    refresh.cancel()
    await await_or_fail(cancellation_seen.wait(), what="refresh cancellation policy")
    try:
        assert not refresh.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(refresh, what="finalized refresh cancellation")
    finally:
        release.set()
        await await_or_fail(
            asyncio.gather(refresh, return_exceptions=True), what="refresh cleanup"
        )
        store.close()


@pytest.mark.asyncio
async def test_async_writes_reuse_one_detached_store_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="persistent-writer")
    open_count = 0
    original_init = ConversationStore.__init__

    def count_open(
        instance: ConversationStore, *args: object, **kwargs: object
    ) -> None:
        nonlocal open_count
        if kwargs.get("_must_exist"):
            open_count += 1
        original_init(instance, *args, **kwargs)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(ConversationStore, "__init__", count_open)

    await await_or_fail(
        asyncio.gather(
            store.append_pending_prompt_async("follow up"),
            store.append_message_async(message(MessageRole.ASSISTANT, "done")),
        ),
        what="test await",
    )

    assert open_count == 1


@pytest.mark.asyncio
async def test_async_write_failure_discards_writer_before_next_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="failed-writer")
    open_count = 0
    original_open = store._new_persistent_durable_writer

    def count_open() -> ConversationStore:
        nonlocal open_count
        open_count += 1
        return original_open()

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(store, "_new_persistent_durable_writer", count_open)
    real_fsync = os.fsync
    failed = True

    def fail_once(fd: int) -> None:
        nonlocal failed
        if failed:
            failed = False
            raise OSError("injected fsync failure")
        real_fsync(fd)

    with patch("zeta.core.store._log.os.fsync", side_effect=fail_once):
        with pytest.raises(OSError, match="injected fsync failure"):
            await store.append_pending_prompt_async("failed")
        await store.append_pending_prompt_async("succeeds")

    assert open_count == 2
    assert [entry.data["text"] for entry in resident_entries(store)] == ["failed", "succeeds"]


_REAL_FSYNC = os.fsync


def _fsync_then_fail(fd: int) -> None:
    _REAL_FSYNC(fd)
    raise OSError("injected fault")


def _tear_then_fail(fd: int) -> None:
    os.ftruncate(fd, os.fstat(fd).st_size - 10)
    raise OSError("injected fault")


def _fail_after_write(*_args: object, **_kwargs: object) -> None:
    raise OSError("injected fault")


def _fail_check(*_args: object, **_kwargs: object) -> None:
    raise OSError("injected check error")


@contextmanager
def _both(
    first: AbstractContextManager[object], second: AbstractContextManager[object]
) -> Iterator[None]:
    with first, second:
        yield


@pytest.mark.parametrize(
    ("fault", "landed"),
    [
        pytest.param(
            lambda: patch("zeta.core.store._log.os.fsync", side_effect=_fsync_then_fail),
            True,
            id="fsync-fails-after-full-write",
        ),
        pytest.param(
            lambda: patch("zeta.core.store._log.os.fsync", side_effect=_tear_then_fail),
            False,
            id="torn-partial-write",
        ),
        pytest.param(
            # test-contract: seam any error between the write and the resident install
            lambda: patch.object(
                ConversationStore, "_apply_history_index_entries", _fail_after_write
            ),
            True,
            id="error-after-the-write-returned",
        ),
        pytest.param(
            lambda: _both(
                # test-contract: seam any error between the write and the resident install
                patch.object(
                    ConversationStore, "_apply_history_index_entries", _fail_after_write
                ),
                # test-contract: seam the recovery's own log check fails under the same disk fault
                patch.object(
                    ConversationStore, "_log_metadata_matches", _fail_check
                ),
            ),
            True,
            id="recovery-check-fails-after-a-written-row",
        ),
    ],
)
def test_failed_append_never_reuses_a_seq_on_disk(
    tmp_path: Path, fault: Callable[[], AbstractContextManager[object]], landed: bool
) -> None:
    store = ConversationStore(tmp_path, cwd=tmp_path)
    store.bind_owner_thread()
    try:
        store.append_message(message(MessageRole.USER, "one"))
        with fault(), pytest.raises(OSError, match="injected fault"):
            store.append_message(message(MessageRole.USER, "two"))
        store.append_message(message(MessageRole.USER, "three"))
    finally:
        store.close()

    # test-contract: durability the duplicate seq is the on-disk corruption reopen rejects
    rows = [json.loads(line) for line in store.path.read_text().splitlines()[1:]]
    assert [row["seq"] for row in rows] == list(range(1, len(rows) + 1)), (
        "an append after a failed write reused a seq on disk"
    )
    expected = ["one", "two", "three"] if landed else ["one", "three"]
    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    try:
        assert [item.content[0].text for item in branch_messages(reopened)] == expected
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_mixed_async_writes_keep_fifo_order(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="persistent-fifo")

    await await_or_fail(
        asyncio.gather(
            store.append_message_async(
                with_message_origin(
                    message(MessageRole.USER, "first"), MessageOrigin.USER
                )
            ),
            store.append_pending_prompt_async("second"),
            store.append_message_async(
                with_message_origin(
                    message(MessageRole.USER, "third"), MessageOrigin.USER
                )
            ),
        ),
        what="test await",
    )

    assert [entry.seq for entry in resident_entries(store)] == [1, 2, 3]


@pytest.mark.asyncio
async def test_async_write_cancelled_before_worker_start_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="cancel-before-writer")
    started = asyncio.Event()

    def block_start(*args: object, **kwargs: object) -> asyncio.Future[object]:
        started.set()
        raise AssertionError("worker started")

    # test-contract: seam proves cancellation prevents worker submission
    monkeypatch.setattr(store, "_run_committed_mutation", block_start)
    task = asyncio.create_task(store.append_pending_prompt_async("nope"))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="test await")
    assert not started.is_set()
    assert resident_entries(store) == []


@pytest.mark.asyncio
async def test_async_write_cancelled_after_worker_start_is_durable(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="cancel-after-writer")
    fsync_started = threading.Event()
    release_fsync = threading.Event()

    def blocked_fsync(_fd: int) -> None:
        fsync_started.set()
        assert release_fsync.wait(timeout=5)

    with patch("zeta.core.store._log.os.fsync", side_effect=blocked_fsync):
        task = asyncio.create_task(store.append_pending_prompt_async("durable"))
        assert await asyncio.to_thread(fsync_started.wait, 2)
        task.cancel()
        release_fsync.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(task, what="test await")

    assert resident_entries(store)


@pytest.mark.asyncio
async def test_close_drains_and_releases_persistent_writer(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="close-writer")
    await store.append_pending_prompt_async("durable")

    store.close()

    assert store._closed


@pytest.mark.asyncio
async def test_async_publish_matches_fresh_load_after_interleaved_appends(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="interleaved-publish")
    foreign = ConversationStore(tmp_path, session_id=store.session_id)

    for index in range(20):
        foreign.append_message(message(MessageRole.ASSISTANT, f"foreign {index}"))
        await store.append_message_async(message(MessageRole.ASSISTANT, f"own {index}"))

    await store.append_pending_prompt_async("follow up")
    await store.append_message_async(message(MessageRole.ASSISTANT, "done"))

    fresh = ConversationStore(tmp_path, session_id=store.session_id)
    assert resident_entries(store) == resident_entries(fresh)
    assert branch_messages(store) == branch_messages(fresh)
    assert store.agent_notifications() == fresh.agent_notifications()
    assert store.delivery_fold.active_prompts == fresh.delivery_fold.active_prompts


@pytest.mark.asyncio
async def test_async_batch_is_never_partially_visible_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="atomic-delivery")
    notification = seed_completion(store,
        child_instance_id="child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    install_blocked = threading.Event()
    release_install = threading.Event()
    visible_during_install: set[str] = set()

    def block_before_install() -> None:
        install_blocked.set()
        assert release_install.wait(timeout=5)

    def observe_while_blocked() -> None:
        # test-contract: seam coordinates the private install-order hook
        assert install_blocked.wait(timeout=2)
        visible_during_install.update(entry.type for entry in resident_entries(store))
        release_install.set()

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(
        store, "_before_incremental_state_install", block_before_install
    )
    observer = threading.Thread(target=observe_while_blocked)
    observer.start()
    await store.record_agent_notification_delivery_async(
        notification.id, presented=True, acknowledged=True
    )
    observer.join(timeout=2)
    assert not observer.is_alive(), "observer thread did not finish"

    markers = {"notification_tui_presented", "notification_ack"}
    assert not (visible_during_install & markers) or markers <= visible_during_install
    assert markers <= {entry.type for entry in resident_entries(store)}


@pytest.mark.asyncio
async def test_async_append_does_not_mutate_resident_store_off_loop(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="loop-owned-state")
    event_loop_thread = threading.get_ident()
    mutation_threads: list[int] = []

    original_append = store._resident_rows.append
    original_extend = store._resident_rows.extend

    def observed_append(entry, **kwargs):
        mutation_threads.append(threading.get_ident())
        return original_append(entry, **kwargs)

    def observed_extend(entries, **kwargs):
        mutation_threads.append(threading.get_ident())
        return original_extend(entries, **kwargs)

    store._resident_rows.append = observed_append
    store._resident_rows.extend = observed_extend
    store._before_incremental_state_install = lambda: mutation_threads.append(
        threading.get_ident()
    )
    await store.append_message_async(
        with_message_origin(message(MessageRole.USER, "loop-owned"), MessageOrigin.USER)
    )

    assert mutation_threads
    assert set(mutation_threads) == {event_loop_thread}


def test_notification_delivery_batch_matches_separate_row_order(
    tmp_path: Path,
) -> None:
    separate = ConversationStore(tmp_path, session_id="separate-delivery")
    separate_notification = seed_completion(separate,
        child_instance_id="child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    separate.mark_agent_notification_presented_to_tui(separate_notification.id)
    separate.acknowledge_agent_notification(separate_notification.id)

    batched = ConversationStore(tmp_path, session_id="batched-delivery")
    batched_notification = seed_completion(batched,
        child_instance_id="child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="done",
    )
    with patch("zeta.core.store._log.os.fsync") as fsync:
        batched.record_agent_notification_delivery(
            batched_notification.id, presented=True, acknowledged=True
        )
    fsync.assert_called_once()

    assert (
        [entry.type for entry in resident_entries(separate)]
        == [entry.type for entry in resident_entries(batched)]
        == ["notification", "notification_tui_presented", "notification_ack"]
    )
    assert resident_entries(separate)[0].data == resident_entries(batched)[0].data
    assert [
        {**entry.data, "notification_id": "notification"}
        for entry in resident_entries(separate)[1:]
    ] == [
        {**entry.data, "notification_id": "notification"}
        for entry in resident_entries(batched)[1:]
    ]


def test_legacy_notification_defaults_to_unpresented_in_tui(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    notification = seed_completion(store,
        child_instance_id="legacy-child",
        child_session_path="/tmp/legacy-child",
        description="legacy notification",
        status="completed",
        text="done",
    )

    assert not store.is_agent_notification_presented_to_tui(notification.id)


def test_bash_cwd_serializes_in_separate_state_file(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, cwd=tmp_path, bash_cwd="/tmp")

    store.set_bash_cwd("/var/tmp")
    reopened = ConversationStore(tmp_path, session_id=store.session_id)

    assert reopened.bash_cwd == "/var/tmp"
    state = json.loads(reopened.state_path.read_text(encoding="utf-8"))
    assert state == {"bash_cwd": "/var/tmp"}


@pytest.mark.asyncio
async def test_async_bash_cwd_keeps_todos_the_resident_wrote_after_the_writer_opened(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, cwd=tmp_path)
    store.bind_owner_thread()
    fresh: ConversationStore | None = None
    try:
        await store.set_bash_cwd_async("/tmp")  # opens the durable writer
        store.set_todo_items([{"content": "newer", "status": "pending"}])
        await store.set_bash_cwd_async("/var/tmp")

        fresh = ConversationStore(tmp_path, session_id=store.session_id)
        assert fresh.todo_items() == [{"content": "newer", "status": "pending"}]
        assert fresh.bash_cwd == store.bash_cwd == "/var/tmp"
    finally:
        if fresh is not None:
            fresh.close()
        store.close()


@pytest.mark.asyncio
async def test_async_bash_cwd_installs_when_the_writer_log_is_ahead(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, cwd=tmp_path)
    store.bind_owner_thread()
    fresh: ConversationStore | None = None
    try:
        await store.set_bash_cwd_async("/tmp")  # opens the durable writer
        writer = store._durable_writer
        assert writer is not None
        # the writer's log moves ahead of the resident (the prelude path)
        writer.append_message(message(MessageRole.USER, "ahead"))
        await store.set_bash_cwd_async("/var/tmp")

        assert store.bash_cwd == "/var/tmp"
        fresh = ConversationStore(tmp_path, session_id=store.session_id)
        assert fresh.bash_cwd == "/var/tmp"
    finally:
        if fresh is not None:
            fresh.close()
        store.close()


_TODO = [{"content": "kept", "status": "pending"}]
_LIVE = {
    "turns_used": 2,
    "tool_calls": 3,
    "account_status": {"account": "codex:me", "held": True, "usable_alternatives": 0, "cached_used_percent": None},
    "idle_since": "2026-12-07T00:01:00Z",
}


def _child(store: ConversationStore, key: str, **kwargs: object) -> None:
    store.register_agent_child(
        ToolCall(key, "agent", {"prompt": key}), child_session_path=f"agents/{key}", description=key, **kwargs
    )


def _external(store: ConversationStore) -> None:
    resume = {"harness": "agy", "process": None, "cwd": str(store.cwd), "description": "ext", "depth": 1,
              "session_id": None, "prompt_seq": 0, "prompt_state": None, "effective_max_turns": None}
    _child(store, "run-ext", background=True, child_instance_id="run-ext", resume=resume)


def _branch_head(store: ConversationStore) -> str:
    first = store.append_message(message(MessageRole.USER, "first"))
    head = store.append_message(message(MessageRole.USER, "second"))
    store.append_message_fork(first.id)
    return head.id


def _no_setup(store: ConversationStore) -> None:
    return None


def _on_writer(store: ConversationStore) -> ConversationStore:
    writer = store._durable_writer
    assert writer is not None
    return writer


def _dismissed_checkpoint(store: ConversationStore) -> None:
    store.dismiss_todo()
    store.append_checkpoint("cp")  # records todo_dismissed=True; the "other" write clears it


def _append_behind_the_writer(store: ConversationStore, _: object) -> object:
    _on_writer(store).append_message(message(MessageRole.USER, "ahead"))  # the materialization prelude path
    return store.append_message_async(message(MessageRole.USER, "behind"))


def _checkpoint_records_dismissal(store: ConversationStore, _: object) -> None:
    assert store.append_checkpoint("cp").data["todo_dismissed"] is True


# Every session_state writer. Each row: setup on the resident (its result goes to the write),
# the write under test on the store instance production runs it on, the other store
# instance that first changes a field the write does not own,
# and the lifecycle progress the resident must end with.
_TODO_ON_RESIDENT = ("resident", lambda s: s.set_todo_items(_TODO), {"todo_items": _TODO}, _LIVE)
_CWD_ON_WRITER = ("writer", lambda s: s.set_bash_cwd("/var/tmp"), {"bash_cwd": "/var/tmp"}, _LIVE)
_TODO_ON_WRITER = ("writer", lambda s: s.set_todo_items(_TODO), {"todo_items": _TODO}, _LIVE)
_DISMISS_ON_WRITER = ("writer", lambda s: s.dismiss_todo(), {"todo_dismissed": True}, _LIVE)
_FILE_PROGRESS = {"turns_used": 9, "tool_calls": 9}


def _lifecycle_file(**fields: object) -> Callable[[ConversationStore], None]:
    def write(store: ConversationStore) -> None:
        with store._append_lock():
            store._load_session_state()
            assert store._agent_lifecycle is not None
            store._agent_lifecycle.update(_FILE_PROGRESS, **fields)
            store._write_agent_lifecycle()

    return write


# A lifecycle file behind the live marker; the marker must not reopen a finished
# lifecycle or overlay another child's lifecycle.
_LIFECYCLE_ON_RESIDENT = ("resident", _lifecycle_file(), {}, _LIVE)
_FINISHED_ON_RESIDENT = (
    "resident", _lifecycle_file(state="completed", finished_at="2026-12-07T00:02:00Z"), {}, _FILE_PROGRESS,
)
_OTHER_HANDLE_ON_RESIDENT = ("resident", _lifecycle_file(handle="other"), {}, _FILE_PROGRESS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "own", "other"),
    [
        (_no_setup, lambda store, _: store.set_bash_cwd("/var/tmp"), _TODO_ON_WRITER),
        (_no_setup, lambda store, _: store.set_todo_items(_TODO), _CWD_ON_WRITER),
        (_no_setup, lambda store, _: store.dismiss_todo(), _CWD_ON_WRITER),
        (_no_setup, lambda store, _: store.allocate_agent_index(), _TODO_ON_WRITER),
        (_no_setup, lambda store, _: _child(store, "call-1"), _TODO_ON_WRITER),
        (
            _external,
            lambda store, _: store.checkpoint_external_child("run-ext", {"session_id": "s-1"}),
            _TODO_ON_WRITER,
        ),
        (
            lambda store: _child(store, "run-1", background=True, child_instance_id="run-1", resume=_resume(str(store.cwd))),
            lambda store, _: store.select_child_accounts("run-1", {"codex": "codex:me"}),
            _TODO_ON_WRITER,
        ),
        (
            lambda store: _child(store, "run-1", background=True, child_instance_id="run-1", resume=_resume(str(store.cwd))),
            lambda store, _: store.switch_child_model(
                "run-1", expected=("codex", "gpt-5.6-sol"), provider="codex", model="gpt-6.2-sol",
                pins={"codex": "codex:me"},
            ),
            _TODO_ON_WRITER,
        ),
        (
            lambda store: _child(store, "run-1", background=True, child_instance_id="run-1", resume=_resume(str(store.cwd))),
            lambda store, _: store.persist_agent_child_turns("run-1", 5),
            _TODO_ON_WRITER,
        ),
        (lambda store: _child(store, "call-1"), lambda store, _: store.finish_agent_child("call-1"), _TODO_ON_WRITER),
        (_no_setup, lambda store, _: store.mark_agent_parent("call-parent"), _TODO_ON_WRITER),
        (
            lambda store: store.mark_agent_parent("call-parent", agent_type="worker"),
            lambda store, _: store.finish_agent_parent(),
            _TODO_ON_WRITER,
        ),
        (_no_setup, lambda store, _: store.mark_agent_canceled("call-parent"), _TODO_ON_WRITER),
        (
            lambda store: store.append_checkpoint("cp"),
            lambda store, _: _on_writer(store).append_fork("cp"),
            _TODO_ON_RESIDENT,
        ),
        (_branch_head, lambda store, head: _on_writer(store).switch_to_branch(head), _TODO_ON_RESIDENT),
        (_dismissed_checkpoint, lambda store, _: store.append_fork_async("cp"), _TODO_ON_RESIDENT),
        (_no_setup, _checkpoint_records_dismissal, _DISMISS_ON_WRITER),
        (_no_setup, _append_behind_the_writer, _TODO_ON_RESIDENT),
        (_no_setup, lambda store, _: store.finish_agent_lifecycle("completed", final_result="done"), _TODO_ON_WRITER),
        (_no_setup, lambda store, _: store._refresh_off_loop(), _LIFECYCLE_ON_RESIDENT),
        (_no_setup, lambda store, _: store._refresh_off_loop(), _FINISHED_ON_RESIDENT),
        (_no_setup, lambda store, _: store._refresh_off_loop(), _OTHER_HANDLE_ON_RESIDENT),
    ],
    ids=[
        "set_bash_cwd", "set_todo_items", "dismiss_todo", "allocate_agent_index", "register_agent_child",
        "checkpoint_external_child", "select_child_accounts", "switch_child_model", "persist_agent_child_turns",
        "finish_agent_child", "mark_agent_parent", "finish_agent_parent", "mark_agent_canceled",
        "append_fork", "switch_to_branch", "append_fork_async", "append_checkpoint", "writer_prelude",
        "finish_agent_lifecycle", "refresh", "refresh_finished_file", "refresh_other_handle",
    ],
)
async def test_session_state_writer_loses_no_other_field_and_no_live_lifecycle(
    tmp_path: Path,
    setup: Callable[[ConversationStore], object],
    own: Callable[[ConversationStore, object], object],
    other: tuple[str, Callable[[ConversationStore], None], dict[str, object], dict[str, object]],
) -> None:
    store = ConversationStore(tmp_path, cwd=tmp_path)
    store.bind_owner_thread()
    try:
        store.start_agent_lifecycle(
            handle="child", started_at="2026-12-07T00:00:00Z", depth=1, agent_type="general",
            description="child", model="gpt-5.6-sol",
        )
        store.update_agent_lifecycle(**_LIVE)  # a live marker ahead of agent_lifecycle.json
        await store.set_bash_cwd_async("/tmp")  # opens the durable writer
        arg = setup(store)
        other_instance, other_write, expected, progress = other
        other_write(store if other_instance == "resident" else _on_writer(store))
        written = own(store, arg)
        if asyncio.iscoroutine(written):
            await await_or_fail(written, what="writer-route state write")

        state = json.loads(store.state_path.read_text(encoding="utf-8"))
        assert {key: state.get(key) for key in expected} == expected
        assert (store.todo_items(), store.todo_dismissed) == (
            state.get("todo_items", []), state.get("todo_dismissed", False)
        )
        lifecycle = store.agent_lifecycle()
        assert lifecycle is not None
        assert {key: lifecycle.get(key) for key in progress} == progress
    finally:
        store.close()


def test_bash_cwd_state_write_failure_preserves_conversation(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    before = store.path.read_bytes()

    with patch(
        "zeta.core.store._store.os.replace",
        side_effect=OSError("injected replace failure"),
    ):
        with pytest.raises(OSError, match="injected replace failure"):
            store.set_bash_cwd("/tmp")

    assert store.path.read_bytes() == before
    assert store.bash_cwd == str(Path.cwd())


@pytest.mark.parametrize(
    ("damage", "kind", "reason_code"),
    [
        ("parse", "invalid_row", "invalid_json"),
        ("payload", "invalid_row", "invalid_payload"),
        ("links", "broken_links", "missing_parent"),
        ("approval", "broken_links", "unlinked_approval_resolution"),
    ],
)
def test_corrupt_transcript_diagnosis_localizes_first_bad_row(
    tmp_path: Path, damage: str, kind: str, reason_code: str
) -> None:
    store = ConversationStore(tmp_path, session_id=f"diagnose-{damage}")
    store.append_message(message(MessageRole.USER, "first"))
    store.append_message(message(MessageRole.ASSISTANT, "second"))
    path = store.path
    lines = path.read_bytes().splitlines(keepends=True)
    expected_offset = len(lines[0]) + len(lines[1])
    row = json.loads(lines[2])
    if damage == "parse":
        lines[2] = b'{"private":"must-not-leak"\n'
    elif damage == "payload":
        row["data"] = {"private": "must-not-leak"}
        lines[2] = json.dumps(row).encode() + b"\n"
    elif damage == "links":
        row["parent_id"] = "must-not-leak"
        lines[2] = json.dumps(row).encode() + b"\n"
    else:
        row["type"] = "approval_resolution"
        row["data"] = {"request_id": "must-not-leak", "decision": "deny"}
        lines[2] = json.dumps(row).encode() + b"\n"
    damaged = b"".join(lines)
    path.write_bytes(damaged)

    with pytest.raises(ConversationIntegrityError) as raised:
        ConversationStore(tmp_path, session_id=store.session_id, _read_only=True)

    error = raised.value
    expected_label = {
        "parse": "terminated invalid conversation row",
        "payload": "invalid payload for conversation entry",
        "links": "missing prior parent",
        "approval": "approval resolution is not linked",
    }[damage]
    assert (
        str(error)
        == f"transcript {expected_label} at row 3 (session diagnose-{damage})"
    )
    assert (error.kind, error.row_number, error.byte_offset) == (
        kind,
        3,
        expected_offset,
    )
    assert error.valid_prefix_end == expected_offset
    assert error.reason_code == reason_code
    stat = path.stat()
    assert (error.source_device, error.source_inode, error.source_size) == (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
    )
    assert error.prefix_digest == hashlib.sha256(damaged[:expected_offset]).hexdigest()
    assert "must-not-leak" not in str(error)
    assert str(path) not in str(error)
    assert path.read_bytes() == damaged


def test_abandoned_branch_semantic_failure_is_ignored(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="abandoned-semantic-failure")
    root = store.append_message(message(MessageRole.USER, "root"))
    store.append_message(message(MessageRole.ASSISTANT, "abandoned"))
    active = store.append_message(
        message(MessageRole.ASSISTANT, "active"), parent_id=root.id
    )
    rows = store.path.read_bytes().splitlines(keepends=True)
    abandoned = json.loads(rows[2])
    abandoned["type"] = "approval_resolution"
    abandoned["data"] = {"request_id": "abandoned", "decision": "deny"}
    rows[2] = json.dumps(abandoned).encode() + b"\n"
    store.path.write_bytes(b"".join(rows))
    store.close()

    reopened = ConversationStore(
        tmp_path, session_id="abandoned-semantic-failure", _read_only=True
    )

    assert [entry.id for entry in branch_entries(reopened)] == [root.id, active.id]
    reopened.close()


def test_full_load_validates_the_final_branch_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="branch-rich")
    call = ToolCall("rich-root", "bash", {"command": "true"})
    root = store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    for index in range(118):
        store.append_message(
            message(MessageRole.ASSISTANT, f"branch-{index}"), parent_id=root.id
        )
    store.close()
    primed = ConversationStore(tmp_path, session_id="branch-rich")
    primed.close()
    validations = 0
    reused_messages = 0
    original = ConversationStore._apply_to_working_fold

    def count_validation(
        self: ConversationStore,
        entry: ConversationEntry,
        approvals: object | None = None,
        parsed_message: Message | None = None,
    ) -> None:
        nonlocal reused_messages, validations
        validations += 1
        if parsed_message is None:
            original(self, entry, approvals)
        else:
            reused_messages += 1
            original(self, entry, approvals, parsed_message)

    # test-contract: seam count active-branch validation through a real store reopen
    monkeypatch.setattr(ConversationStore, "_apply_to_working_fold", count_validation)

    reopened = ConversationStore(tmp_path, session_id="branch-rich")
    try:
        assert len(resident_entries(reopened)) == 119
        assert len(branch_entries(reopened)) == 2
        assert validations == 2
        assert reused_messages == 2, "warm load did not reuse validated messages"
    finally:
        reopened.close()


@pytest.mark.parametrize("damage", ["future_schema", "future_entry"])
def test_transcript_compatibility_classification_precedes_corruption(
    tmp_path: Path, damage: str
) -> None:
    store = ConversationStore(tmp_path, session_id=f"diagnose-{damage}")
    store.append_message(message(MessageRole.USER, "first"))
    lines = store.path.read_bytes().splitlines(keepends=True)
    row_index = 0 if damage == "future_schema" else 1
    row = json.loads(lines[row_index])
    if damage == "future_schema":
        row["data"]["schema"] = "zeta.conversation.v999"
    else:
        row["type"] = "future_entry"
        row["data"] = {"message": "not validated for a future type"}
    lines[row_index] = json.dumps(row).encode() + b"\n"
    lines.append(b'{"later":"corruption"\n')
    store.path.write_bytes(b"".join(lines))

    with pytest.raises(ConversationIntegrityError) as raised:
        ConversationStore(tmp_path, session_id=store.session_id, _read_only=True)

    assert str(raised.value) == (
        f"transcript unsupported format at row {row_index + 1} "
        f"(session diagnose-{damage})"
    )
    assert raised.value.kind == "unsupported_format"
    assert raised.value.row_number == row_index + 1
    assert raised.value.repairable is False


def test_torn_tail_is_dropped_with_warning_entry(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    retained = store.path.read_bytes()
    with store.path.open("ab") as handle:
        handle.write(b'{"seq": 3, "id": "torn"')
    damaged = store.path.read_bytes()

    with pytest.warns(RuntimeWarning, match="torn"):
        reopened = ConversationStore(tmp_path, session_id=store.session_id)

    assert [item.content[0].text for item in branch_messages(reopened)] == ["kept"]
    assert resident_entries(reopened)[-1].type == "warning"
    assert resident_entries(reopened)[-1].data["kind"] == "transcript_recovery"
    quarantine_id = resident_entries(reopened)[-1].data["quarantine_id"]
    assert (
        reopened.path.with_name(
            f"conversation.quarantine.{quarantine_id}.jsonl"
        ).read_bytes()
        == damaged[len(retained) :]
    )
    warning_id = resident_entries(reopened)[-1].id
    warning_seq = resident_entries(reopened)[-1].seq
    assert reopened.path.read_bytes().endswith(b"\n")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reopened_again = ConversationStore(tmp_path, session_id=reopened.session_id)

    assert caught == []
    assert resident_entries(reopened_again)[-1].id == warning_id
    assert resident_entries(reopened_again)[-1].seq == warning_seq
    assert resident_entries(reopened_again)[-1].parent_id == resident_entries(reopened)[-1].parent_id
    assert reopened_again.path.read_bytes() == reopened.path.read_bytes()


@pytest.mark.parametrize("epoch", range(2, 4))
def test_lower_epoch_torn_tail_keeps_legacy_repair_without_recovery_files(
    tmp_path: Path, epoch: int
) -> None:
    sessions = tmp_path / "sessions"
    store = ConversationStore(sessions, session_id=f"lower-epoch-{epoch}")
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    store.close()
    path = sessions / store.session_id / "conversation.jsonl"
    with path.open("ab") as handle:
        handle.write(b'{"seq": 3, "id": "torn"')
    damaged = path.read_bytes()
    (store._storage_lease.home / "storage-format.json").write_text(
        json.dumps({"writer_epoch": epoch}) + "\n"
    )

    script = """
import json
from pathlib import Path
from zeta.core.store import ConversationStore
store = ConversationStore(Path(__import__('sys').argv[1]), session_id=__import__('sys').argv[2])
print(json.dumps({
    'data': store.entry(store.resident_refs()[-1]).data,
    'recovery': list(store.session_dir.glob('conversation.recovery.*')),
    'quarantine': list(store.session_dir.glob('conversation.quarantine.*')),
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(sessions), store.session_id],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert path.read_bytes() != damaged
    assert result["data"] == {"message": "dropped torn final conversation line"}
    assert result["recovery"] == []
    assert result["quarantine"] == []
    assert epoch < storage_format.WRITER_EPOCH


def test_fixed_epoch_repair_survives_a_newer_writer_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """a writer release must not disable repair for an epoch-5 home."""
    import zeta.core.store._log as log_module

    monkeypatch.setattr(log_module, "WRITER_EPOCH", 6, raising=False)
    sessions = tmp_path / "sessions"
    store = ConversationStore(sessions, session_id="fixed-epoch-repair")
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    store.close()
    path = sessions / store.session_id / "conversation.jsonl"
    with path.open("ab") as handle:
        handle.write(b'{"seq": 3, "id": "torn"')
    (store._storage_lease.home / "storage-format.json").write_text(
        json.dumps({"writer_epoch": 5}) + "\n"
    )

    reopened = ConversationStore(sessions, session_id=store.session_id)

    assert list(store.session_dir.glob("conversation.quarantine.*"))
    assert resident_entries(reopened)[-1].data["kind"] == "transcript_recovery"
    reopened.close()


def test_terminated_invalid_tail_is_not_repaired(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    with store.path.open("ab") as handle:
        handle.write(b'{"invalid": }\n')

    with pytest.raises(
        ConversationIntegrityError, match="terminated invalid conversation row at row 2"
    ):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_duplicate_anchored_tool_call_uses_first_match_on_load(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="duplicate-anchored-tool-call")
    first = ToolCall("same", "tool", {"value": "first"})
    second = ToolCall("same", "tool", {"value": "second"})
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(first), ToolUseContent(second)],
        )
    )
    store.close()

    rows = store.path.read_text().splitlines()
    row = json.loads(rows[-1])
    row["data"]["approval_requests"] = [
        {"request_id": "request-1", "tool_call": second.to_dict()}
    ]
    rows[-1] = json.dumps(row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError, match="invalid payload"):
        ConversationStore(tmp_path, session_id=store.session_id)


@pytest.mark.parametrize(
    ("field", "value"),
    [("seq", "1"), ("id", ""), ("parent_id", 0), ("lane", "side")],
)
def test_invalid_entry_fields_are_rejected(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "bad"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    row = json.loads(rows[-1])
    row[field] = value
    rows[-1] = json.dumps(row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError):
        ConversationStore(tmp_path, session_id=store.session_id)


@pytest.mark.parametrize("tail", [b"\xff\n", b"\xff"])
def test_non_utf8_tail_uses_termination_rule(tmp_path: Path, tail: bytes) -> None:
    store = ConversationStore(tmp_path)
    with store.path.open("ab") as handle:
        handle.write(tail)

    if tail.endswith(b"\n"):
        with pytest.raises(ConversationIntegrityError, match="terminated"):
            ConversationStore(tmp_path, session_id=store.session_id)
    else:
        with pytest.warns(RuntimeWarning, match="torn"):
            reopened = ConversationStore(tmp_path, session_id=store.session_id)
        assert resident_entries(reopened)[-1].type == "warning"


def test_huge_integer_row_is_rejected_with_typed_error(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    with store.path.open("ab") as handle:
        handle.write(b'{"seq":' + b"9" * 5000 + b"}\n")

    with pytest.raises(ConversationIntegrityError):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_append_and_replay_use_data_snapshots(tmp_path: Path) -> None:
    arguments = {"nested": {"value": 1}}
    call = ToolCall("call-1", "tool", arguments)
    store = ConversationStore(
        tmp_path,
        session_id="snapshot",
    )
    entry = store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))

    arguments["nested"]["value"] = 2
    entry.data["message"]["content"][0]["tool_call"]["arguments"]["nested"]["value"] = 4
    replay = branch_entries(store)
    replay[0].data["message"]["content"][0]["tool_call"]["arguments"]["nested"][
        "value"
    ] = 3

    fresh = branch_entries(store)
    assert (
        fresh[0].data["message"]["content"][0]["tool_call"]["arguments"]["nested"][
            "value"
        ]
        == 1
    )


def test_missing_nested_message_field_is_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "hello"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    row = json.loads(rows[-1])
    del row["data"]["message"]["content"][0]["text"]
    rows[-1] = json.dumps(row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_bad_nested_role_is_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "hello"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    row = json.loads(rows[-1])
    row["data"]["message"]["role"] = "not-a-role"
    rows[-1] = json.dumps(row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_numeric_nested_text_is_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "hello"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    row = json.loads(rows[-1])
    row["data"]["message"]["content"][0]["text"] = 42
    rows[-1] = json.dumps(row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_string_compaction_sequence_is_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_compaction_marker("summary", 1, 2)
    rows = store.path.read_text().splitlines()
    row = json.loads(rows[-1])
    row["data"]["source_seq_start"] = "1"
    rows[-1] = json.dumps(row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_compaction_marker_persists(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    marker = store.append_compaction_marker("summary", 1, 4)
    reopened = ConversationStore(tmp_path, session_id=store.session_id)

    assert branch_entries(reopened)[-1].id == marker.id
    assert branch_entries(reopened)[-1].data == {
        "summary": "summary",
        "source_seq_start": 1,
        "source_seq_end": 4,
        "replaces": [],
    }


def test_append_fsyncs_before_return(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    with patch("zeta.core.store._store.os.fsync") as fsync:
        store.append_message(
            with_message_origin(message(MessageRole.USER, "hello"), MessageOrigin.USER)
        )

    fsync.assert_called_once()


def test_asyncio_run_shutdown_drains_blocked_append(tmp_path: Path) -> None:
    script = """
import asyncio
import os
import sys
import threading
from pathlib import Path
from unittest.mock import patch

from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageOrigin, MessageRole, TextContent, with_message_origin

root = Path(sys.argv[1])
store = ConversationStore(root, session_id="shutdown-drain")
fsync_started = threading.Event()
release_fsync = threading.Event()
real_fsync = os.fsync


def blocked_fsync(fd: int) -> None:
    fsync_started.set()
    if not release_fsync.wait(timeout=5):
        raise RuntimeError("timed out waiting to release fsync")
    real_fsync(fd)


async def main() -> None:
    with patch("zeta.core.store._log.os.fsync", side_effect=blocked_fsync):
        asyncio.create_task(
            store.append_message_async(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent("durable")]),
                    MessageOrigin.USER,
                )
            )
        )
        while not fsync_started.is_set():
            await asyncio.sleep(0.001)
        threading.Timer(0.05, release_fsync.set).start()


asyncio.run(main())
"""

    # The timeout is a hang guard, not a speed limit: it also covers interpreter
    # start and imports on a slow runner. The durable row below is the check.
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
        timeout=60,
    )

    reopened = ConversationStore(tmp_path, session_id="shutdown-drain")
    assert [item.content[0].text for item in branch_messages(reopened)] == ["durable"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_count", [2, 5])
async def test_async_append_defers_repeated_cancellation_until_fsync(
    tmp_path: Path, cancel_count: int
) -> None:
    store = ConversationStore(tmp_path)
    fsync_started = threading.Event()
    release_fsync = threading.Event()

    def blocked_fsync(_fd: int) -> None:
        fsync_started.set()
        assert release_fsync.wait(timeout=5)

    with patch("zeta.core.store._log.os.fsync", side_effect=blocked_fsync):
        append = asyncio.create_task(
            store.append_message_async(
                with_message_origin(
                    message(MessageRole.USER, "durable"), MessageOrigin.USER
                )
            )
        )
        assert await asyncio.to_thread(fsync_started.wait, 2)
        for _ in range(cancel_count):
            append.cancel()
            await asyncio.sleep(0)
        assert not append.done()
        release_fsync.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(append, what="test await")

    assert [item.content[0].text for item in branch_messages(store)] == ["durable"]


@pytest.mark.asyncio
async def test_close_waits_for_in_flight_async_append(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    fsync_started = threading.Event()
    release_fsync = threading.Event()
    close_finished = threading.Event()

    def blocked_fsync(_fd: int) -> None:
        fsync_started.set()
        assert release_fsync.wait(timeout=5)

    def close_store() -> None:
        store.close()
        close_finished.set()

    with patch("zeta.core.store._log.os.fsync", side_effect=blocked_fsync):
        append = asyncio.create_task(
            store.append_message_async(
                with_message_origin(
                    message(MessageRole.USER, "durable"), MessageOrigin.USER
                )
            )
        )
        assert await asyncio.to_thread(fsync_started.wait, 2)
        close_thread = threading.Thread(target=close_store)
        close_thread.start()
        try:
            assert not close_finished.wait(timeout=0.1)
            release_fsync.set()
            await await_or_fail(append, what="test await")
        finally:
            release_fsync.set()
            close_thread.join(timeout=2)
            assert not close_thread.is_alive(), "close thread did not finish"

    assert close_finished.is_set()


@pytest.mark.asyncio
async def test_close_on_event_loop_drains_worker_without_deadlock(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="loop-close")
    fsync_started = threading.Event()
    release_fsync = threading.Event()

    def blocked_fsync(_fd: int) -> None:
        fsync_started.set()
        assert release_fsync.wait(timeout=5)

    with patch("zeta.core.store._log.os.fsync", side_effect=blocked_fsync):
        append = asyncio.create_task(
            store.append_message_async(
                with_message_origin(
                    message(MessageRole.USER, "durable"), MessageOrigin.USER
                )
            )
        )
        assert await asyncio.to_thread(fsync_started.wait, 2)
        release = threading.Timer(0.1, release_fsync.set)
        release.start()
        try:
            store.close()
            await await_or_fail(append, what="test await")
        finally:
            release_fsync.set()
            release.join(timeout=2)
            assert not release.is_alive(), "release timer did not finish"

    reopened = ConversationStore(tmp_path, session_id=store.session_id)
    assert [item.content[0].text for item in branch_messages(reopened)] == ["durable"]


def test_sessions_are_isolated(tmp_path: Path) -> None:
    first = ConversationStore(tmp_path)
    second = ConversationStore(tmp_path)
    first.append_message(
        with_message_origin(message(MessageRole.USER, "one"), MessageOrigin.USER)
    )
    second.append_message(
        with_message_origin(message(MessageRole.USER, "two"), MessageOrigin.USER)
    )

    assert first.path != second.path
    assert [item.content[0].text for item in branch_messages(first)] == ["one"]
    assert [item.content[0].text for item in branch_messages(second)] == ["two"]


def test_concurrent_constructors_write_one_header(tmp_path: Path) -> None:
    def construct(_: int) -> ConversationStore:
        return ConversationStore(tmp_path, session_id="race")

    with ThreadPoolExecutor(max_workers=8) as executor:
        stores = list(executor.map(construct, range(8)))

    rows = stores[0].path.read_text().splitlines()
    assert [json.loads(row)["type"] for row in rows] == ["header"]


def test_concurrent_constructors_repair_once(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="repair-race")
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    with store.path.open("ab") as handle:
        handle.write(b'{"seq": 3, "id": "torn"')

    def construct(_: int) -> ConversationStore:
        return ConversationStore(tmp_path, session_id="repair-race")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with ThreadPoolExecutor(max_workers=8) as executor:
            stores = list(executor.map(construct, range(8)))

    rows = [json.loads(row) for row in stores[0].path.read_text().splitlines()]
    assert [row["type"] for row in rows] == ["header", "message", "warning"]
    assert all(len(resident_entries(store)) == 2 for store in stores)


def test_invalid_parent_is_rejected_on_append(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)

    with pytest.raises(ConversationIntegrityError, match="missing prior parent"):
        store.append_message(
            with_message_origin(message(MessageRole.USER, "bad"), MessageOrigin.USER),
            parent_id="missing",
        )


def test_empty_session_id_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConversationIntegrityError, match="safe path"):
        ConversationStore(tmp_path, session_id="")


def test_invalid_sequence_and_parent_are_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    rows[-1] = (
        rows[-1]
        .replace('"seq":1', '"seq":3')
        .replace('"parent_id":null', '"parent_id":"missing"')
    )
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_self_parent_is_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "self"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    row = json.loads(rows[-1])
    row["parent_id"] = row["id"]
    rows[-1] = json.dumps(row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError, match="prior parent"):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_forward_parent_is_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "first"), MessageOrigin.USER)
    )
    store.append_message(
        with_message_origin(message(MessageRole.USER, "second"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    first_row = json.loads(rows[-2])
    second_row = json.loads(rows[-1])
    first_row["parent_id"] = second_row["id"]
    rows[-2] = json.dumps(first_row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError, match="prior parent"):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_replay_detects_a_parent_cycle(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    first = store.append_message(
        with_message_origin(message(MessageRole.USER, "first"), MessageOrigin.USER)
    )
    second = store.append_message(
        with_message_origin(message(MessageRole.USER, "second"), MessageOrigin.USER)
    )
    first = replace(first, parent_id=second.id)
    second = replace(second, parent_id=first.id)
    store.close()

    with pytest.raises(ConversationIntegrityError, match="cycle"):
        ResidentRows.prepared([first, second])


def test_duplicate_ids_are_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    first = store.append_message(
        with_message_origin(message(MessageRole.USER, "one"), MessageOrigin.USER)
    )
    store.append_message(
        with_message_origin(message(MessageRole.USER, "two"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    second_row = json.loads(rows[-1])
    second_row["id"] = first.id
    rows[-1] = json.dumps(second_row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError, match="duplicate"):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_appends_do_not_reread_the_full_log(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="incremental")
    for index in range(200):
        store.append_message(
            with_message_origin(
                message(MessageRole.USER, f"seed-{index}"), MessageOrigin.USER
            )
        )

    full_reloads = store._full_reload_count
    for index in range(20):
        store.append_message(
            with_message_origin(
                message(MessageRole.USER, f"new-{index}"), MessageOrigin.USER
            )
        )

    assert store._full_reload_count == full_reloads


def test_live_store_tail_syncs_external_append_without_full_read(
    tmp_path: Path,
) -> None:
    first = ConversationStore(tmp_path, session_id="shared-tail")
    second = ConversationStore(tmp_path, session_id="shared-tail")
    second.append_message(
        with_message_origin(message(MessageRole.USER, "external"), MessageOrigin.USER)
    )

    full_reloads = first._full_reload_count
    first.append_message(message(MessageRole.ASSISTANT, "local"))

    assert first._full_reload_count == full_reloads
    assert [item.content[0].text for item in branch_messages(first)] == [
        "external",
        "local",
    ]


@pytest.mark.parametrize(
    ("entry_type", "data"),
    [
        ("message", {"message": {"role": "bogus", "content": []}}),
        ("fork", {}),
        ("approval_request", {"request_id": "request-1"}),
        (
            "approval_resolution",
            {"request_id": "", "decision": "allow"},
        ),
        (
            "notification",
            {
                "kind": "agent_completion",
                "child_instance_id": "",
                "child_session_path": "/child",
                "description": "child",
                "status": "completed",
                "text": "done",
            },
        ),
        ("notification_tui_presented", {"notification_id": 7}),
        ("notification_ack", {"notification_id": 7}),
        ("pending_prompt", {"text": ""}),
        ("pending_prompt_ack", {"prompt_id": 7}),
        (
            "compaction",
            {"summary": "", "source_seq_start": 1, "source_seq_end": 1},
        ),
    ],
)
def test_incremental_tail_payload_validation_matches_full_load(
    tmp_path: Path, entry_type: str, data: dict[str, object]
) -> None:
    store = ConversationStore(tmp_path, session_id=f"payload-{entry_type}")
    row = {
        "seq": 1,
        "id": f"raw-{entry_type}",
        "parent_id": None,
        "lane": "main",
        "type": entry_type,
        "data": data,
    }
    with store.path.open("ab") as handle:
        handle.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")

    def accepted(load: object) -> bool:
        try:
            if callable(load):
                load()
            return True
        except ConversationIntegrityError:
            return False

    incremental_accepted = accepted(store.refresh)
    full_accepted = accepted(
        lambda: ConversationStore(tmp_path, session_id=store.session_id)
    )

    assert incremental_accepted == full_accepted
    assert not incremental_accepted


def test_approval_validation_rejects_duplicate_without_the_sidecar(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall("duplicate", "bash", {"cmd": "pwd"})
    first = store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )

    # Approval-row validation reads the authoritative branch, never the derived
    # sidecar: with the index unavailable, the duplicate is still rejected.
    if store._history_index is not None:
        store._history_index._mark_unavailable()
    with pytest.raises(
        ConversationIntegrityError, match="duplicate approval request: duplicate"
    ):
        store.append_many([("message", first.data)])
    store.close()


@pytest.mark.asyncio
async def test_approval_policy_ignores_legacy_resident_maps(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    resident = ConversationStore(root, session_id="snapshot-race")
    foreign = ConversationStore(root, session_id="snapshot-race")
    call = ToolCall("call-1", "read", {"path": "/tmp/input"})
    seed_approval_request(foreign, call.id, call)

    resident._install_log_state(foreign._snapshot_log_state())
    policy = ApprovalPolicy(default="ask", store=resident)
    assert await asyncio.wait_for(policy.pending_requests(), 10) == [
        ApprovalRequest(call.id, call)
    ]
    foreign.close()
    resident.close()


@pytest.mark.parametrize(
    "scenario",
    [
        "index_stale_logical",
        "own_append_physical",
        "index_unavailable",
        "closed_store",
        "resolve_visible_to_now",
        "concurrent_own_append",
        "no_rebuild_after_on_loop_resolve",
    ],
)
@pytest.mark.asyncio
async def test_approval_read_seam_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    # One table for the store approval read seam. The never-raise and
    # concurrent-append rows are the B1/M5 regression (they fail on 9cb37568 at
    # the assertion below); resolve_visible_to_now guards the B2 head-leaf memo.
    # Policy/serve approve cannot deterministically reach the stale, own-append,
    # or index-unavailable cases (they need the store internals), so this table
    # lives at the store seam; publication-step rows belong to the serve lane.
    store = ConversationStore(tmp_path, session_id="seam")
    call = ToolCall("req-seam", "bash", {"cmd": "ls"})
    seed_approval_request(store, call.id, call)
    index = store._history_index
    assert index is not None

    def raise_stale(*_args: object, **_kwargs: object) -> object:
        raise StaleHistorySnapshot

    if scenario == "resolve_visible_to_now":
        assert store.approval_state_now(call.id) == (call, None)
        assert store.approval_resolution_now(call.id) is None
        assert [rid for rid, _ in store.pending_approval_page_now().items] == [call.id]
        store.resolve_approval(call.id, "allow")
        assert store.approval_state_now(call.id) == (call, "allow")
        assert store.approval_resolution_now(call.id)["decision"] == "allow"
        assert store.pending_approval_page_now().items == ()
        store.close()
        return

    if scenario == "no_rebuild_after_on_loop_resolve":
        # B1 regression: an on-loop resolve marks the sidecar unavailable; the
        # following async approval read must answer from the resident memo, not
        # rebuild the whole sidecar on the hot path. On 3166a096 the read calls
        # the sidecar rebuild, so this count is non-zero and the assert fails.
        import zeta.core.store._history_rebuild as history_rebuild_module

        original_rebuild = history_rebuild_module.rebuild_history_index
        rebuilds: list[int] = []

        def counting_rebuild(target: object) -> object:
            rebuilds.append(1)
            return original_rebuild(target)

        store.resolve_approval(call.id, "allow")
        # test-contract: seam an on-loop append marks the index unavailable
        assert not index.available
        # test-contract: seam counts rebuilds of the sidecar on the hot read path
        monkeypatch.setattr(
            history_rebuild_module, "rebuild_history_index", counting_rebuild
        )
        state = await asyncio.wait_for(store.approval_state(call.id), 10)
        resolution = await asyncio.wait_for(store.approval_resolution(call.id), 10)
        assert state == (call, "allow")
        assert resolution is not None and resolution["decision"] == "allow"
        # test-contract: seam the hot-path read answers from resident memo, not a rebuild
        assert rebuilds == [], (
            "an approval read must not rebuild the sidecar after an on-loop append"
        )
        store.close()
        return

    if scenario == "concurrent_own_append":
        async def appender() -> None:
            for index_i in range(60):
                await store.append_message_async(
                    message(MessageRole.ASSISTANT, f"row {index_i}")
                )

        async def reader() -> list[object]:
            return [await store.approval_state(call.id) for _ in range(60)]

        _written, states = await asyncio.wait_for(
            asyncio.gather(appender(), reader()), 30
        )
        assert all(state == (call, None) for state in states), (
            "every read must return the pending request, never raise or miss it"
        )
        store.close()
        return

    if scenario == "index_stale_logical":
        monkeypatch.setattr(index, "approval_state", raise_stale)
    elif scenario == "own_append_physical":
        real_facts = store._history_index_facts
        seen = {"n": 0}

        def moving_facts() -> dict[str, object]:
            facts = dict(real_facts())
            seen["n"] += 1
            # The post-query recheck sees a moved byte boundary, as an in-flight
            # own append would; the seam must not rebuild or raise for that.
            if seen["n"] % 2 == 0:
                facts["byte_boundary"] = int(facts["byte_boundary"]) + 1
            return facts

        # test-contract: seam forces the in-flight own-append physical-facts move
        monkeypatch.setattr(store, "_history_index_facts", moving_facts)
        monkeypatch.setattr(index, "approval_state", raise_stale)
    elif scenario == "index_unavailable":
        index._mark_unavailable()
        # test-contract: seam forces the index-unavailable rebuild-failure path
        monkeypatch.setattr(
            "zeta.core.store._history_rebuild.rebuild_history_index",
            lambda _store: (_ for _ in ()).throw(
                HistoryIndexUnavailableError("down")
            ),
        )
    else:  # closed_store
        store.close()

    try:
        state = await asyncio.wait_for(store.approval_state(call.id), 10)
    except (HistoryIndexError, OSError, storage_format.StorageFormatError):
        state = "seam raised"
    assert state == (call, None), f"seam must answer from the branch, got {state!r}"
    if scenario != "closed_store":
        store.close()


def _delivery_fold_reads(store: ConversationStore) -> dict[str, object]:
    """Snapshot every public delivery read as plain, comparable values.

    The reads come from the resident DeliveryFold. A cold reopen rebuilds the
    same fold from a full load, so this snapshot is the oracle each install
    route must match.
    """

    fold = store.delivery_fold
    last_message = fold.last_message
    delivery_message = fold.delivery_message
    terminal = fold.last_terminal_transition
    return {
        "pending_notifications": [e.id for e in store.agent_notifications()],
        "all_notifications": [
            e.id for e in store.agent_notifications(pending_only=False)
        ],
        "presented": {
            e.id: store.is_agent_notification_presented_to_tui(e.id)
            for e in store.agent_notifications(pending_only=False)
        },
        "pending_prompts": [e.id for e in store.pending_prompts()],
        "receipts": store.active_agent_receipts(),
        "completions_by_child": {
            child: e.id
            for child, e in store.agent_completion_notifications_by_child().items()
        },
        "last_turn_end": (lt.id if (lt := store.last_turn_end()) is not None else None),
        "has_outstanding_tool_calls": store.has_outstanding_tool_calls(),
        "has_task_exit": store.has_task_exit_notification("task-7"),
        "agent_tool_result": (
            r.to_dict()
            if (r := store.tool_result("agent-call-1")) is not None
            else None
        ),
        "last_message": last_message.to_dict() if last_message is not None else None,
        "delivery_message": (
            delivery_message.to_dict() if delivery_message is not None else None
        ),
        "terminal_transition": terminal.data if terminal is not None else None,
    }


def _apply_delivery_script(store: ConversationStore) -> None:
    """Drive one scripted notification/prompt/receipt/task sequence.

    It exercises every DeliveryFold field: completions (including the
    setdefault keep-first for one child), a child question, a presentation and
    acknowledgement, pending prompts with their prompt messages (one acked, one
    retained then canceled), an agent tool call and its result receipt, a
    task-exit id, a step-delivery message, a turn_end, and a terminal
    transition. It runs on a worker thread because the pending-prompt lock
    refuses an event-loop thread.
    """

    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER
        )
    )
    completion_a = seed_completion(store,
        "child-a",
        child_session_path="/c/a",
        description="a",
        status="completed",
        text="done a",
    )
    seed_completion(store,
        "child-b",
        child_session_path="/c/b",
        description="b1",
        status="completed",
        text="done b1",
    )
    seed_completion(store,
        "child-b",
        child_session_path="/c/b",
        description="b2",
        status="completed",
        text="done b2",
    )
    seed_child_question(store,
        child_instance_id="child-q", question_id="q1", question="why?"
    )
    store.mark_agent_notification_presented_to_tui(completion_a.id)
    store.acknowledge_agent_notification(completion_a.id)
    prompt_one = store.append_pending_prompt("follow up one")
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("answered one")],
            metadata={"zeta.pending_prompt_id": prompt_one.id},
        )
    )
    store.acknowledge_pending_prompt(prompt_one.id)
    prompt_two = store.append_pending_prompt("follow up two")
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("answered two")],
            metadata={"zeta.pending_prompt_id": prompt_two.id},
        )
    )
    agent_call = ToolCall("agent-call-1", "agent", {"prompt": "work"})
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(agent_call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(
                "agent-call-1",
                "child done",
                structured_content={
                    "child_instance_id": "recv-h",
                    "child_session_path": "/c/recv",
                },
            ),
        )
    )
    store.append_task_notification(task_id="task-7", command="sleep 1", exit_code=0)
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("delivered")],
            metadata={"zeta.step_delivery": {"notification_ids": [completion_a.id]}},
        )
    )
    store.append_many([("turn_end", {"turn_id": "a" * 32, "reason": "completed"})])
    assert store.pending_prompt_queue.cancel_explicit_child()


_DELIVERY_ROUTES = (
    "live_append",
    "batch_commit",
    "async_commands",
    "tail_refresh",
    "fork_rebuild",
    "off_loop_refresh",
    "install_race",
    "open_tool_call",
)


@pytest.mark.parametrize("route", _DELIVERY_ROUTES)
@pytest.mark.asyncio
async def test_delivery_fold_install_routes_match_cold_reopen(
    tmp_path: Path, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # test-contract: every DeliveryFold install route must agree with a cold
    # full load of the identical bytes. The bug class is "one install route
    # builds the fold differently" (p08b-1 had five divergent routes). Each row
    # drives the scripted ops through one install path, then compares the live
    # resident reads to a reopen of the same session. Dropping the fold swap in
    # one install function makes that route's row fail (mutation check).
    root = tmp_path / "sessions"
    session_id = f"fold-{route}"
    reader: ConversationStore | None = None
    writer: ConversationStore | None = None
    cold: ConversationStore | None = None
    target: ConversationStore | None = None
    race_notification_id: str | None = None
    try:
        if route == "live_append":
            target = ConversationStore(root, session_id=session_id)
            await asyncio.to_thread(_apply_delivery_script, target)
        elif route == "batch_commit":
            target = ConversationStore(root, session_id=session_id)
            await asyncio.to_thread(_apply_delivery_script, target)
            # Public append_many installs through the checkpoint-mutation path
            # (_install_appended_entries), the same batch install that
            # append_many and checkpoint rewrites share.
            target.append_many(
                [
                    (
                        "message",
                        {
                            "message": Message(
                                MessageRole.ASSISTANT, [TextContent("batched")]
                            ).to_dict()
                        },
                    ),
                    (
                        "message",
                        {
                            "message": Message(
                                MessageRole.ASSISTANT,
                                [TextContent("batched-delivery")],
                                metadata={
                                    "zeta.step_delivery": {
                                        "notification_ids": ["task-7-missing"]
                                    }
                                },
                            ).to_dict()
                        },
                    ),
                ]
            )
        elif route == "async_commands":
            target = ConversationStore(root, session_id=session_id)
            notification = seed_completion(target,
                "child-a",
                child_session_path="/c/a",
                description="a",
                status="completed",
                text="done a",
            )
            # Async commands install through the worker patch route
            # (_install_delta_entries -> _install_validated_linear_entries, then
            # the resident-patch install in _install_committed_delta). This row
            # proves the route's public reads match a cold reopen end to end; it
            # does not pin the _install_validated_linear_entries fold swap on its
            # own, because the resident patch installs the same fold value too
            # (see the report). The install_race row pins the patch install.
            await target.record_agent_notification_delivery_async(
                notification.id, presented=True, acknowledged=False
            )
            prompt = await target.append_pending_prompt_async("async follow up")
            await target.append_message_async(
                Message(
                    MessageRole.ASSISTANT,
                    [TextContent("answered")],
                    metadata={"zeta.pending_prompt_id": prompt.id},
                )
            )
            await target.append_turn_end_async("b" * 32, "completed")
        elif route == "tail_refresh":
            reader = ConversationStore(root, session_id=session_id)
            writer = ConversationStore(root, session_id=session_id)
            await asyncio.to_thread(_apply_delivery_script, writer)
            # The reader loads the writer's tail through _accept_incremental_entries.
            await asyncio.to_thread(reader.refresh)
            target = reader
        elif route == "fork_rebuild":
            target = ConversationStore(root, session_id=session_id)
            await asyncio.to_thread(_apply_delivery_script, target)
            checkpoint = target.append_checkpoint("cp")
            target.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("trailing")])
            )
            # Forking off an earlier checkpoint is a non-linear append, which
            # rebuilds the active-branch fold (_rebuild_incremental_validation_state).
            target.append_fork(str(checkpoint.seq))
        elif route == "off_loop_refresh":  # the B1 replace_entries route
            reader = ConversationStore(root, session_id=session_id)
            writer = ConversationStore(root, session_id=session_id)
            await asyncio.to_thread(_apply_delivery_script, writer)
            # _refresh_off_loop installs the external fold by replace_entries;
            # the immutable fold is installed by reference, not a lost patch.
            await asyncio.wait_for(reader._refresh_off_loop(), 10)
            target = reader
        elif route == "open_tool_call":
            # A trailing tool call with no result leaves one outstanding tool
            # call, so has_outstanding_tool_calls() reads True from the fold's
            # open_tool_calls set. A cold reopen rebuilds the fold from the full
            # branch, so this row proves open_tool_calls survives the rebuild
            # route and equals the live append route.
            target = ConversationStore(root, session_id=session_id)
            await asyncio.to_thread(_apply_delivery_script, target)
            await asyncio.to_thread(
                target.append_message,
                Message(
                    MessageRole.ASSISTANT,
                    [ToolUseContent(ToolCall("open-call-9", "bash", {"command": "x"}))],
                ),
            )
            assert target.has_outstanding_tool_calls() is True
            # Keep the pending call before a fold-neutral append so this row
            # detects dropping an already-open call during installation.
            seed_completion(target,
                "fold-neutral",
                child_session_path="/fold-neutral",
                description="fold-neutral",
                status="completed",
                text="done",
            )
        else:  # install_race — the B1 regression the identity-eq fold dropped
            # The owner swaps its fold to an equal-valued object (a fold-neutral
            # checkpoint) while an async command is in flight, and an external
            # instance appends a notification in that same window. The command's
            # writer reloads, sees the external row, and sends a replace delta
            # whose resident patch carries the writer's fold with `expected` ==
            # the owner's baseline fold object. With identity equality the
            # owner's swapped-but-equal object reads as "changed by the owner",
            # so the patch is dropped and the external notification is lost from
            # the resident fold while its row is in _entries. Value equality
            # behind the identity fast path keeps the writer's fold. It fails on
            # b793222d at the `assert cold_reads == live` below (the external
            # notification missing from agent_notifications()).
            target = ConversationStore(root, session_id=session_id)
            writer = ConversationStore(root, session_id=session_id)
            target.append_message(
                Message(MessageRole.ASSISTANT, [TextContent("boundary")])
            )
            # Warm the durable writer so the next command reuses it and reaches
            # _reload_durable_writer_if_changed (the first command creates it).
            await target.append_message_async(
                Message(MessageRole.ASSISTANT, [TextContent("warm")])
            )
            reload_reached = threading.Event()
            release_reload = threading.Event()
            original_reload = ConversationStore._reload_durable_writer_if_changed

            def gated_reload(durable: ConversationStore) -> None:
                reload_reached.set()
                assert release_reload.wait(10)
                original_reload(durable)

            # test-contract: seam gates the writer reload so the owner can swap its fold and an external instance can append inside the window
            monkeypatch.setattr(
                ConversationStore,
                "_reload_durable_writer_if_changed",
                staticmethod(gated_reload),
            )
            in_flight = asyncio.create_task(
                target.append_message_async(
                    Message(MessageRole.ASSISTANT, [TextContent("in flight")])
                )
            )
            assert await asyncio.to_thread(reload_reached.wait, 10)
            # Owner swaps its fold to an equal-valued object before the reload.
            target.append_checkpoint("cp")
            external_notification = seed_completion(writer,
                "child-ext",
                child_session_path="/c/ext",
                description="ext",
                status="completed",
                text="external done",
            )
            race_notification_id = external_notification.id
            release_reload.set()
            await await_or_fail(in_flight, what="install_race in-flight command")

        live = await asyncio.to_thread(_delivery_fold_reads, target)
        cold = ConversationStore(root, session_id=session_id)
        cold_reads = await asyncio.to_thread(_delivery_fold_reads, cold)
        assert cold_reads == live, route
        if race_notification_id is not None:
            # On the fixed head the owner fold kept the external notification,
            # so acking it (its row is already durable) succeeds. On the buggy
            # head the assert above already failed because the fold lost it.
            await target.record_agent_notification_delivery_async(
                race_notification_id, acknowledged=True
            )
    finally:
        seen: set[int] = set()
        for handle in (target, reader, writer, cold):
            if handle is not None and id(handle) not in seen:
                seen.add(id(handle))
                handle.close()


def test_resident_store_mutation_off_owner_thread_raises(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.bind_owner_thread()

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            store.append_message,
            Message(MessageRole.ASSISTANT, [TextContent("off owner")]),
        )
        with pytest.raises(
            RuntimeError, match="resident conversation store accessed off owner thread"
        ):
            future.result()


@pytest.mark.asyncio
async def test_approval_resolution_never_mutates_resident_store_off_owner(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    call = ToolCall("call-1", "read", {"path": "/tmp/input"})
    seed_approval_request(store, call.id, call)
    store.bind_owner_thread()

    assert await store.approval_resolution(call.id) is None
    store.close()


def test_pending_approvals_delivers_foreign_append_after_flock(tmp_path: Path) -> None:
    session_id = "pending-approval-reentry"
    with ConversationStore(tmp_path, session_id=session_id):
        pass
    resident = ConversationStore(tmp_path, session_id=session_id, _read_only=True)
    with ConversationStore(tmp_path, session_id=session_id) as foreign:
        call = ToolCall("call-1", "echo", {"value": "approved"})
        foreign.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
        )
    observed: list[object] = []
    lock_free_in_callback: list[bool] = []

    def installed(delta) -> None:
        observed.append("reset" if delta == "reset" else [row.id for row in delta])
        resident.on_entries_installed = None
        # Probe the session flock without waiting: a callback that still ran
        # under it would make the nested writer below block forever.
        with open(resident.lock_path, "r+") as probe:
            try:
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock_free_in_callback.append(False)
                return
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
        lock_free_in_callback.append(True)
        with ConversationStore(tmp_path, session_id=session_id) as writer:
            writer.append_message(Message(MessageRole.ASSISTANT, [TextContent("inner")]))

    resident.on_entries_installed = installed
    try:
        pending = asyncio.run(resident.pending_approval_page())
        resident.refresh()
        last = resident.entry(resident.branch_refs()[-1]).data["message"]
    finally:
        resident.close()

    assert lock_free_in_callback == [True]
    assert [item[0] for item in pending.items] == ["call-1"]
    assert len(observed) == 1
    assert len(observed[0]) == 1
    assert Message.from_dict(last).content[0].text == "inner"


def test_live_store_tail_syncs_subprocess_append(tmp_path: Path) -> None:
    with ConversationStore(tmp_path, session_id="shared-subprocess"):
        pass
    store = ConversationStore(tmp_path, session_id="shared-subprocess", _read_only=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; "
                "from zeta.core.store import ConversationStore; "
                "from zeta.protocol.types import Message, MessageOrigin, MessageRole, TextContent, with_message_origin; "
                "s=ConversationStore(Path(__import__('sys').argv[1]), "
                "session_id='shared-subprocess'); "
                "s.append_message(with_message_origin(Message(MessageRole.USER, "
                "[TextContent('external')]), MessageOrigin.USER))"
            ),
            str(tmp_path),
        ],
        check=True,
    )

    store.refresh()

    assert [item.content[0].text for item in branch_messages(store)] == ["external"]


def test_live_store_separates_external_complete_unterminated_row(
    tmp_path: Path,
) -> None:
    first = ConversationStore(tmp_path, session_id="live-unterminated")
    second = ConversationStore(tmp_path, session_id="live-unterminated")
    second.append_message(
        with_message_origin(message(MessageRole.USER, "external"), MessageOrigin.USER)
    )
    second.close()
    with first.path.open("r+b") as handle:
        handle.seek(-1, 2)
        handle.truncate()

    first.append_message(message(MessageRole.ASSISTANT, "after"))

    reopened = ConversationStore(tmp_path, session_id="live-unterminated")
    assert [item.content[0].text for item in branch_messages(reopened)] == [
        "external",
        "after",
    ]


def test_live_store_repairs_external_torn_tail_before_append(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="live-torn")
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    with store.path.open("ab") as handle:
        handle.write(b'{"seq":3,"id":"torn"')

    with pytest.warns(RuntimeWarning, match="dropped torn final"):
        store.append_message(message(MessageRole.ASSISTANT, "after"))

    assert [entry.type for entry in resident_entries(store)] == ["message", "warning", "message"]
    reopened = ConversationStore(tmp_path, session_id="live-torn")
    assert [entry.type for entry in resident_entries(reopened)] == [
        "message",
        "warning",
        "message",
    ]


def test_live_store_full_reloads_after_file_replacement(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="replaced")
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    replacement = store.path.with_suffix(".replacement")
    replacement.write_bytes(store.path.read_bytes())
    store.append_message(
        with_message_origin(message(MessageRole.USER, "discarded"), MessageOrigin.USER)
    )
    replacement.replace(store.path)

    reloads = store._full_reload_count
    store.append_message(message(MessageRole.ASSISTANT, "after"))

    assert store._full_reload_count == reloads + 1
    assert [item.content[0].text for item in branch_messages(store)] == ["kept", "after"]


def test_live_store_reloads_same_size_rewrite_with_restored_mtime(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="same-size-rewrite")
    store.append_message(
        with_message_origin(message(MessageRole.USER, "old"), MessageOrigin.USER)
    )
    before = store.path.stat()
    original = store.path.read_bytes()
    rewritten = original.replace(b'"text":"old"', b'"text":"new"')
    assert len(rewritten) == len(original)
    store.path.write_bytes(rewritten)
    os.utime(store.path, ns=(before.st_atime_ns, before.st_mtime_ns))

    store.refresh()

    assert [item.content[0].text for item in branch_messages(store)] == ["new"]


def test_live_store_full_reloads_growing_in_place_rewrite(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="growing-rewrite")
    store.append_message(
        with_message_origin(message(MessageRole.USER, "kept"), MessageOrigin.USER)
    )
    original = store.path.read_bytes()
    store.path.write_bytes(original.replace(b"\n", b"\r\n"))
    fresh = ConversationStore(tmp_path, session_id=store.session_id)

    store.refresh()

    assert resident_entries(store) == resident_entries(fresh)
    assert [item.content[0].text for item in branch_messages(store)] == ["kept"]


def test_live_store_bounded_fingerprint_does_not_detect_old_prefix_rewrite(
    tmp_path: Path,
) -> None:
    resident = ConversationStore(tmp_path, session_id="old-prefix-rewrite")
    resident.append_message(
        with_message_origin(message(MessageRole.USER, "old"), MessageOrigin.USER)
    )
    resident.append_message(
        with_message_origin(message(MessageRole.USER, "x" * 70_000), MessageOrigin.USER)
    )
    original = resident.path.read_bytes()
    rewritten = original.replace(b'"text":"old"', b'"text":"new"')
    assert len(rewritten) == len(original)
    resident.path.write_bytes(rewritten)

    external = ConversationStore(tmp_path, session_id=resident.session_id)
    external.append_message(message(MessageRole.ASSISTANT, "appended"))
    resident.refresh()
    reopened = ConversationStore(tmp_path, session_id=resident.session_id)

    assert [item.content[0].text for item in branch_messages(resident)][::2] == [
        "old",
        "appended",
    ]
    assert [item.content[0].text for item in branch_messages(reopened)][::2] == [
        "new",
        "appended",
    ]


def test_live_store_full_reloads_after_truncation(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="truncated")
    header = store.path.read_bytes()
    store.append_message(
        with_message_origin(message(MessageRole.USER, "discarded"), MessageOrigin.USER)
    )
    store.path.write_bytes(header)

    reloads = store._full_reload_count
    store.append_message(
        with_message_origin(message(MessageRole.USER, "after"), MessageOrigin.USER)
    )

    assert store._full_reload_count == reloads + 1
    assert [item.content[0].text for item in branch_messages(store)] == ["after"]


def test_live_stores_reload_under_session_lock(tmp_path: Path) -> None:
    first = ConversationStore(tmp_path, session_id="shared")
    second = ConversationStore(tmp_path, session_id="shared")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(first.append_message, message(MessageRole.USER, "one")),
            executor.submit(second.append_message, message(MessageRole.USER, "two")),
        ]
        [future.result() for future in futures]

    reopened = ConversationStore(tmp_path, session_id="shared")
    assert [entry.seq for entry in resident_entries(reopened)] == [1, 2]
    assert len({entry.id for entry in resident_entries(reopened)}) == 2


def test_duplicate_generated_id_is_rejected_on_append(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="shared")
    first = store.append_message(
        with_message_origin(message(MessageRole.USER, "one"), MessageOrigin.USER)
    )

    with patch(
        "zeta.core.checkpoints.mutation.os.urandom",
        return_value=bytes.fromhex(first.id),
    ):
        with pytest.raises(ConversationIntegrityError, match="duplicate"):
            store.append_message(
                with_message_origin(
                    message(MessageRole.USER, "two"), MessageOrigin.USER
                )
            )


def test_session_id_path_and_header_mismatches_are_rejected(tmp_path: Path) -> None:
    for session_id in ("../escape", "/", "//"):
        with pytest.raises(ConversationIntegrityError, match="safe path"):
            ConversationStore(tmp_path, session_id=session_id)

    store = ConversationStore(tmp_path, session_id="expected")
    rows = store.path.read_text().splitlines()
    header = json.loads(rows[0])
    header["data"]["session_id"] = "other"
    rows[0] = json.dumps(header, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError, match="mismatch"):
        ConversationStore(tmp_path, session_id="expected")


def test_later_root_is_rejected_on_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.append_message(
        with_message_origin(message(MessageRole.USER, "first"), MessageOrigin.USER)
    )
    store.append_message(
        with_message_origin(message(MessageRole.USER, "second"), MessageOrigin.USER)
    )
    rows = store.path.read_text().splitlines()
    row = json.loads(rows[-1])
    row["parent_id"] = None
    rows[-1] = json.dumps(row, separators=(",", ":"), sort_keys=True)
    store.path.write_text("\n".join(rows) + "\n")

    with pytest.raises(ConversationIntegrityError, match="orphaned root"):
        ConversationStore(tmp_path, session_id=store.session_id)


def test_append_message_with_approvals_copies_only_new_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    for index in range(50):
        store.append_message(message(MessageRole.USER, f"message {index}"))
    copied: list[str] = []
    snapshot = ConversationStore._snapshot_entry

    def counting_snapshot(entry: ConversationEntry) -> ConversationEntry:
        copied.append(entry.type)
        return snapshot(entry)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(
        ConversationStore, "_snapshot_entry", staticmethod(counting_snapshot)
    )

    appended = store.append_message_with_approval_requests(
        message(MessageRole.ASSISTANT, "done")
    )

    assert appended.data["message"]["content"][0]["text"] == "done"
    assert copied == ["message"]


def test_all_agent_notifications_copy_only_notification_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # agent_status reads every notification once per child on the event loop;
    # copying the whole branch there froze a long session for ~34 s.
    store = ConversationStore(tmp_path)
    for index in range(50):
        store.append_message(message(MessageRole.USER, f"message {index}"))
    seed_completion(store,
        "root:1",
        child_session_path="/sessions/root/agents/1",
        description="worker",
        status="completed",
        text="done",
    )
    copied: list[str] = []
    snapshot = ConversationStore._snapshot_entry

    def counting_snapshot(entry: ConversationEntry) -> ConversationEntry:
        copied.append(entry.type)
        return snapshot(entry)

    # test-contract: seam exercises the store mutation boundary
    monkeypatch.setattr(
        ConversationStore, "_snapshot_entry", staticmethod(counting_snapshot)
    )

    notifications = store.agent_notifications(pending_only=False)

    assert [entry.data["child_instance_id"] for entry in notifications] == ["root:1"]
    assert copied == ["notification"]


@pytest.mark.parametrize(
    ("entry_type", "data"),
    [
        (
            "client_delivery",
            {
                "delivery_id": "new-steer",
                "method": "steer",
                "status": "queued",
                "outcome": {"accepted": True},
                "accepted_message": message(
                    MessageRole.USER, "keep this steer"
                ).to_dict(),
            },
        ),
        *(
            ("turn_end", {"turn_id": f"{index:032x}", "reason": reason})
            for index, reason in enumerate(
                ("completed", "user_stop", "error", "disconnect")
            )
        ),
    ],
)
def test_store_accepts_and_reopens_new_history_shapes(
    tmp_path: Path, entry_type: str, data: dict[str, object]
) -> None:
    sessions = tmp_path / "sessions"
    store = ConversationStore(sessions, session_id="history-fidelity")
    try:
        store._append_row(entry_type, data)
    except ValueError:
        accepted = False
    else:
        store.close()
        reopened = ConversationStore(
            sessions, session_id="history-fidelity", _must_exist=True
        )
        try:
            accepted = any(
                row.type == entry_type and row.data == data
                for row in branch_entries(reopened)
            )
            if entry_type == "client_delivery":
                reopened.append_client_delivery(
                    "legacy-steer", "steer", "queued", {"accepted": True}
                )
                legacy = branch_entries(reopened)[-1]
                assert "accepted_message" not in legacy.data
            else:
                for invalid in (
                    {},
                    {"turn_id": "0" * 32, "reason": "unknown"},
                    {"turn_id": "0" * 31, "reason": "completed"},
                    {"turn_id": "A" * 32, "reason": "completed"},
                    {"turn_id": "g" * 32, "reason": "completed"},
                    {"turn_id": "0" * 32, "reason": "completed", "extra": True},
                ):
                    with pytest.raises(ValueError, match="invalid payload"):
                        reopened._append_row("turn_end", invalid)
        finally:
            reopened.close()
    assert accepted, f"candidate accepted {entry_type} shape"


@pytest.mark.asyncio
async def test_async_store_dispatches_a_typed_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    observed: list[object] = []
    original = store._run_committed_mutation

    def capture(command: object, *args: object, **kwargs: object) -> object:
        observed.append(command)
        return original(command, *args, **kwargs)

    # test-contract: seam records the typed worker command
    monkeypatch.setattr(store, "_run_committed_mutation", capture)
    try:
        await store.append_message_async(message(MessageRole.ASSISTANT, "typed"))

        assert observed
        assert not isinstance(observed[0], str)
    finally:
        await asyncio.to_thread(store.close)


def test_observer_snapshot_reports_stable_torn_tail(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="observer-stable")
    store.append_message(message(MessageRole.ASSISTANT, "complete"))
    with store.path.open("ab") as handle:
        handle.write(b'{"type":"message"')
    store.close()

    with pytest.raises(ConversationIntegrityError):
        ConversationStore(
            tmp_path,
            session_id="observer-stable",
            _read_only=True,
            _observer_snapshot=True,
        )


def test_observer_snapshot_keeps_prefix_during_active_append(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="observer-active")
    store.append_message(message(MessageRole.ASSISTANT, "complete"))
    lock_fd = os.open(store.lock_path, os.O_RDWR)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        with store.path.open("ab") as handle:
            handle.write(b'{"type":"message"')
        observed = ConversationStore(
            tmp_path,
            session_id="observer-active",
            _read_only=True,
            _observer_snapshot=True,
        )
        try:
            assert [item.content[0].text for item in branch_messages(observed)] == ["complete"]
        finally:
            observed.close()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        store.close()
