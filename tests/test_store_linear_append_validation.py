"""A linear append and a linear reload validate only the new rows.

The incremental path must give the same rows, byte offsets, file bytes, and
errors as a forced complete validation; non-linear history keeps the full path.
"""

from __future__ import annotations

import itertools
import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests.support.notification_fixtures import seed_completion
from zeta.core import checkpoints
from zeta.core.checkpoints import ConversationIntegrityError
from zeta.core.checkpoints.mutation import AppendConversationRows, ConversationRow
from zeta.core.store import ConversationStore
from zeta.core.store import _log as store_log
from zeta.core.store._rows import ResidentRows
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
from zeta.storage_format import StorageFormatError, advance, open_writer


def _user(text: str) -> Message:
    return with_message_origin(
        Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER
    )


def _assistant(text: str) -> Message:
    return Message(MessageRole.ASSISTANT, [TextContent(text)])


def _force_full_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every append and reload take the complete validation path."""

    def full_tail(store: ConversationStore, entries: list[object]) -> None:
        length = len(store._resident_rows.rows)
        store._resident_rows.extend(entries)
        try:
            store._validate_entries()
        finally:
            store._resident_rows.truncate_to(length)

    # raising=False: the unchanged base has no incremental tail check to replace
    # test-contract: seam the reference arm replaces the incremental tail check with the full validator
    monkeypatch.setattr(
        ConversationStore, "_validate_linear_tail", full_tail, raising=False
    )
    # test-contract: seam the reference arm forces every reload onto the full load
    monkeypatch.setattr(
        ConversationStore, "_accept_incremental_entries", lambda *_args: False
    )


def _deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = itertools.count()
    monkeypatch.setattr(os, "urandom", lambda size: next(counter).to_bytes(size, "big"))
    for module in (store_log, checkpoints):
        # test-contract: seam fixed clocks so both arms write byte-identical files
        monkeypatch.setattr(module, "_now", lambda: "2026-01-01T00:00:00Z")


def _spans(store: ConversationStore) -> list[tuple[object, ...]]:
    """Every resident row with its absolute byte span and the bytes it reads."""
    rows = store._resident_rows
    data = store.path.read_bytes()
    out = []
    for ref in rows.rows:
        start = ref.offset
        raw = data[start : start + ref.length]
        assert raw.endswith(b"\n"), (ref.seq, raw[:60])
        out.append(
            (
                ref.seq,
                ref.id,
                ref.parent_id,
                ref.type,
                start,
                ref.length,
                raw,
                store.entry(ref).to_dict(),
            )
        )
    return out


def _state(store: ConversationStore) -> tuple[object, ...]:
    return (
        _spans(store),
        [ref.id for ref in store.branch_refs()],
        store.path.read_bytes().split(b"\n", 1)[1],
    )


def _error(action: Callable[[], object]) -> str | None:
    try:
        action()
    except ConversationIntegrityError as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _script(root: Path) -> list[object]:
    """Linear appends, an external linear tail, a fork, truncation, corruption."""
    trace: list[object] = []
    owner = ConversationStore(root, session_id="differential")
    external = ConversationStore(root, session_id="differential")
    try:
        owner.append_message(_user("one"))
        owner.append_many(
            [
                ("message", {"message": _assistant("two").to_dict()}),
                ("message", {"message": _user("three").to_dict()}),
            ]
        )
        trace.append(("linear", _state(owner)))

        external.append_message(_assistant("external"))
        external.append_message(_user("external two"))
        reloads = owner._full_reload_count
        owner.refresh()
        trace.append(
            ("external tail", _state(owner), owner._full_reload_count - reloads)
        )
        owner.append_message(_assistant("after reload"))
        trace.append(("append after reload", _state(owner)))

        checkpoint = owner.append_checkpoint("cp")
        owner.append_message(_assistant("trailing"))
        owner.append_fork(str(checkpoint.seq))
        owner.append_message(_user("on fork"))
        external.refresh()
        trace.append(("fork", _state(owner), _state(external)))

        data = owner.path.read_bytes()
        owner.path.write_bytes(data[: data.rstrip(b"\n").rfind(b"\n") + 1])
        trace.append(("truncated", _error(owner.refresh), _state(owner)))

        with owner.path.open("ab") as handle:
            handle.write(b'{"seq": 99, "id": "corrupt"}\n')
        trace.append(("corrupt", _error(owner.refresh)))
        trace.append(
            (
                "corrupt reopen",
                _error(lambda: ConversationStore(root, session_id="differential")),
            )
        )
    finally:
        owner.close()
        external.close()
    return trace


def test_incremental_paths_match_forced_full_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patched:
        _deterministic(patched)
        incremental = _script(tmp_path / "incremental")
    with monkeypatch.context() as patched:
        _deterministic(patched)
        _force_full_validation(patched)
        full = _script(tmp_path / "full")

    assert incremental[1][2] == 0, "the external tail must load incrementally"
    assert full[1][2] == 1, "the forced arm must take the full reload"
    assert [
        step[:2] if step[0] == "external tail" else step for step in incremental
    ] == [step[:2] if step[0] == "external tail" else step for step in full]
    assert incremental[-2][1] is not None and incremental[-1][1] is not None


def _approval(store: ConversationStore) -> str:
    call = ToolCall("call-1", "bash", {"cmd": "pwd"})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    return call.id


def _rule_cases() -> Iterator[
    tuple[str, Callable[[ConversationStore], list[tuple[str, dict]]], str]
]:
    def notification(
        store: ConversationStore, ack: bool = False, shown: bool = False
    ) -> str:
        entry = seed_completion(store,
            "child-a",
            child_session_path="/c/a",
            description="a",
            status="completed",
            text="done",
        )
        store.record_agent_notification_delivery(
            entry.id, presented=shown, acknowledged=ack
        )
        return entry.id

    yield (
        "ack unlinked",
        lambda s: [("notification_ack", {"notification_id": "nope"})],
        "notification acknowledgement is not linked: nope",
    )
    yield (
        "ack duplicate",
        lambda s: [
            ("notification_ack", {"notification_id": notification(s, ack=True)})
        ],
        "duplicate notification acknowledgement: {id}",
    )
    yield (
        "presented unlinked",
        lambda s: [("notification_tui_presented", {"notification_id": "nope"})],
        "notification TUI presentation is not linked: nope",
    )
    yield (
        "presented duplicate",
        lambda s: [
            (
                "notification_tui_presented",
                {"notification_id": notification(s, shown=True)},
            )
        ],
        "duplicate notification TUI presentation: {id}",
    )
    yield (
        "prompt ack unlinked",
        lambda s: [("pending_prompt_ack", {"prompt_id": "nope"})],
        "pending prompt acknowledgement is not linked: nope",
    )

    def acked_prompt(store: ConversationStore) -> str:
        prompt = store.append_pending_prompt("follow up")
        store.acknowledge_pending_prompt(prompt.id)
        return prompt.id

    yield (
        "prompt ack duplicate",
        lambda s: [("pending_prompt_ack", {"prompt_id": acked_prompt(s)})],
        "duplicate pending prompt acknowledgement: {id}",
    )
    yield (
        "resolution unlinked",
        lambda s: [
            ("approval_resolution", {"request_id": "nope", "decision": "allow"})
        ],
        "approval resolution is not linked to request: nope",
    )

    def resolved(store: ConversationStore) -> str:
        request_id = _approval(store)
        store.append_approval_resolution(request_id, "allow")
        return request_id

    yield (
        "resolution duplicate",
        lambda s: [
            ("approval_resolution", {"request_id": resolved(s), "decision": "allow"})
        ],
        "duplicate approval resolution: {id}",
    )

    def duplicate_request(store: ConversationStore) -> list[tuple[str, dict]]:
        _approval(store)
        prior = store.entry(store.branch_refs()[-1])
        return [("message", dict(prior.data))]

    yield "request duplicate", duplicate_request, "duplicate approval request: call-1"
    yield (
        "batch ack unlinked after notification",
        lambda s: [
            ("message", {"message": _assistant("ok").to_dict()}),
            ("notification_ack", {"notification_id": "nope"}),
        ],
        "notification acknowledgement is not linked: nope",
    )


def _append_unlocked(store: ConversationStore, rows: list[tuple[str, dict]]) -> None:
    with store._append_lock():
        store._append_many_unlocked(rows)


_APPENDS = {
    "commit": lambda store, rows: store.append_many(rows),
    "unlocked": _append_unlocked,
}


@pytest.mark.parametrize("append", sorted(_APPENDS))
@pytest.mark.parametrize(
    ("rows_for", "expected"),
    [case[1:] for case in _rule_cases()],
    ids=[case[0] for case in _rule_cases()],
)
def test_linear_append_raises_the_full_validator_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows_for: Callable[[ConversationStore], list[tuple[str, dict]]],
    expected: str,
    append: str,
) -> None:
    def run(root: Path) -> tuple[str | None, bytes, bytes]:
        store = ConversationStore(root, session_id="rules")
        try:
            store.append_message(_user("start"))
            rows = rows_for(store)
            before = store.path.read_bytes()
            error = _error(lambda: _APPENDS[append](store, rows))
            return error, before, store.path.read_bytes()
        finally:
            store.close()

    with monkeypatch.context() as patched:
        _deterministic(patched)
        incremental = run(tmp_path / "incremental")
    with monkeypatch.context() as patched:
        _deterministic(patched)
        _force_full_validation(patched)
        full = run(tmp_path / "full")

    assert incremental == full
    error, before, after = incremental
    assert error is not None
    prefix = f"ConversationIntegrityError: {expected.removesuffix('{id}')}"
    assert error.startswith(prefix) if "{id}" in expected else error == prefix
    assert before == after, "a rejected append must not write bytes"


def _count_decodes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    count = [0]
    original = ResidentRows._decode

    def counted(self: ResidentRows, fd: int, ref: object) -> object:
        count[0] += 1
        return original(self, fd, ref)

    # test-contract: complexity row decodes are the O(rows) cost this pins
    monkeypatch.setattr(ResidentRows, "_decode", counted)
    return count


@pytest.mark.parametrize("rows", [50, 500])
def test_linear_append_and_reload_decode_no_prior_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    owner = ConversationStore(tmp_path, session_id="decodes")
    external = ConversationStore(tmp_path, session_id="decodes")
    try:
        owner.append_many(
            [
                ("message", {"message": _assistant(f"row {i}").to_dict()})
                for i in range(rows)
            ]
        )
        external.refresh()
        decodes = _count_decodes(monkeypatch)

        owner.append_message(_assistant("linear"))
        external.append_message(_assistant("external"))
        reloads = owner._full_reload_count
        owner.refresh()

        assert owner._full_reload_count == reloads
        assert decodes[0] == 0
        # every row reads back byte-exact from its recorded offset
        fresh = ConversationStore(tmp_path, session_id="decodes")
        try:
            assert _spans(owner) == _spans(fresh)
        finally:
            fresh.close()
    finally:
        owner.close()
        external.close()


def test_unlocked_batch_append_decodes_no_prior_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="batch-decodes")
    try:
        store.append_message(_user("one"))
        checkpoint = store.append_checkpoint("cp")
        store.append_many(
            [
                ("message", {"message": _assistant(f"row {i}").to_dict()})
                for i in range(500)
            ]
        )
        # rows left behind on the old branch are not resident; a rescan reads them
        store.append_fork(str(checkpoint.seq))
        decodes = _count_decodes(monkeypatch)
        _append_unlocked(
            store,
            [
                ("message", {"message": _assistant("a").to_dict()}),
                ("message", {"message": _user("b").to_dict()}),
            ],
        )
        assert decodes[0] == 0, "a linear batch append must not re-read the log"
        fresh = ConversationStore(tmp_path, session_id="batch-decodes")
        try:
            assert _spans(store) == _spans(fresh)
        finally:
            fresh.close()
    finally:
        store.close()


def test_unlocked_batch_id_collision_is_rejected_before_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="unlocked-collision")
    try:
        prior = store.append_message(_user("one"))
        before = store.path.read_bytes()
        ids = iter([uuid.UUID(prior.id), uuid.UUID(int=1), uuid.UUID(int=1)])
        # test-contract: seam a scripted id source repeats a prior id, then a batch id
        monkeypatch.setattr(uuid, "uuid4", lambda: next(ids))
        rows = [("message", {"message": _assistant("a").to_dict()})]
        assert _error(lambda: _append_unlocked(store, rows)) == (
            f"ConversationIntegrityError: duplicate conversation id: {prior.id}"
        )
        assert _error(lambda: _append_unlocked(store, rows * 2)) == (
            f"ConversationIntegrityError: duplicate conversation id: {'0' * 31}1"
        )
        assert store.path.read_bytes() == before
    finally:
        store.close()


def test_non_linear_append_keeps_the_full_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="branch")
    try:
        first = store.append_message(_user("one"))
        store.append_message(_assistant("two"))
        calls = [0]
        original = ConversationStore._validate_entries

        def spy(self: ConversationStore, *args: object, **kwargs: object) -> None:
            calls[0] += 1
            original(self, *args, **kwargs)

        # test-contract: complexity the full validator must not run on a linear append
        monkeypatch.setattr(ConversationStore, "_validate_entries", spy)
        store.append_message(_assistant("linear"))
        assert calls[0] == 0

        row = ConversationRow(
            "message", {"message": _assistant("branch").to_dict()}, first.id
        )
        store.commit(AppendConversationRows((row,)), store.conversation_generation)
        assert calls[0] >= 1
        assert store.branch_refs()[0].id == first.id
        assert len(store.branch_refs()) == 2
    finally:
        store.close()


def test_fork_batch_relation_is_checked_against_its_own_branch(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path, session_id="fork-relation")
    try:
        first = store.append_message(_user("one"))
        notice = seed_completion(store,
            "child-a",
            child_session_path="/c/a",
            description="a",
            status="completed",
            text="done",
        )
        before = store.path.read_bytes()
        # the notification is active on the tip branch but not on first's branch
        row = ConversationRow(
            "notification_ack", {"notification_id": notice.id}, first.id
        )
        error = _error(
            lambda: store.commit(
                AppendConversationRows((row,)), store.conversation_generation
            )
        )
        assert error == (
            "ConversationIntegrityError: notification acknowledgement is not "
            f"linked: {notice.id}"
        )
        assert store.path.read_bytes() == before, "a rejected fork must not write"
    finally:
        store.close()


@pytest.mark.parametrize("fork", [False, True], ids=["linear", "fork"])
def test_single_row_relation_is_rejected_before_the_write(
    tmp_path: Path, fork: bool
) -> None:
    store = ConversationStore(tmp_path, session_id="single-row-relation")
    try:
        first = store.append_message(_user("one"))
        notice = seed_completion(store,
            "child-a",
            child_session_path="/c/a",
            description="a",
            status="completed",
            text="done",
        )
        # linear: an unknown id; fork: a notification that is not on first's branch
        notification_id = notice.id if fork else "missing"
        before = store.path.read_bytes()
        with store._append_lock():
            error = _error(
                lambda: store._append_row_unlocked(
                    "notification_ack",
                    {"notification_id": notification_id},
                    first.id if fork else None,
                )
            )
        assert error == (
            "ConversationIntegrityError: notification acknowledgement is not "
            f"linked: {notification_id}"
        )
        assert store.path.read_bytes() == before, "a rejected append must not write"
        store.append_message(_assistant("after"))
    finally:
        store.close()
    reopened = ConversationStore(tmp_path, session_id="single-row-relation")
    try:
        assert reopened.entry(reopened.branch_refs()[-1]).type == "message"
    finally:
        reopened.close()


def test_writable_reload_of_unterminated_row_matches_a_fresh_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _deterministic(monkeypatch)
    owner = ConversationStore(tmp_path, session_id="unterminated")
    external = ConversationStore(tmp_path, session_id="unterminated")
    try:
        owner.append_message(_user("one"))
        external.refresh()
        external.append_message(_assistant("external"))
        # an external writer left its final row without the line terminator
        data = owner.path.read_bytes()
        owner.path.write_bytes(data.removesuffix(b"\n"))
        reloads = owner._full_reload_count
        owner.refresh()
        assert owner._full_reload_count == reloads, "the tail must load incrementally"
        assert owner.path.read_bytes() == data
        owner.append_message(_user("after"))
        fresh = ConversationStore(tmp_path, session_id="unterminated")
        try:
            assert _spans(owner) == _spans(fresh)
        finally:
            fresh.close()
    finally:
        owner.close()
        external.close()


def test_in_batch_id_collision_is_rejected_before_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="collision")
    try:
        store.append_message(_user("one"))
        before = store.path.read_bytes()
        # test-contract: seam a constant random source makes two batch rows share one id
        monkeypatch.setattr(os, "urandom", lambda size: b"\x01" * size)
        error = _error(
            lambda: store.append_many(
                [
                    ("message", {"message": _assistant("a").to_dict()}),
                    ("message", {"message": _assistant("b").to_dict()}),
                ]
            )
        )
        assert (
            error
            == f"ConversationIntegrityError: duplicate conversation id: {'01' * 16}"
        )
        assert store.path.read_bytes() == before
    finally:
        store.close()


@pytest.mark.platform
def test_mcp_memory_exclusion_epoch_gate_in_single_and_batch_append(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    advance(home, expected_epoch=0, target_epoch=20)
    sessions_root = home / "sessions"
    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg=="
    )

    unmarked_single = Message(
        MessageRole.TOOL_RESULT,
        [TextContent("plain-single")],
        tool_result=ToolResult(
            "call-plain-1",
            "plain-single",
            content_blocks=[
                {
                    "type": "text",
                    "text": "plain-single",
                    "truncated": False,
                    "full_size": 12,
                }
            ],
        ),
    )
    unmarked_batch = Message(
        MessageRole.TOOL_RESULT,
        [TextContent("plain-batch")],
        tool_result=ToolResult(
            "call-plain-2",
            "plain-batch",
            content_blocks=[
                {
                    "type": "text",
                    "text": "plain-batch",
                    "truncated": False,
                    "full_size": 11,
                }
            ],
        ),
    )
    marked_single = Message(
        MessageRole.TOOL_RESULT,
        [TextContent("secret-single")],
        tool_result=ToolResult(
            "call-marked-1",
            "secret-single",
            content_blocks=[
                {
                    "type": "text",
                    "text": "secret-single",
                    "truncated": False,
                    "full_size": 13,
                    "_meta": dict(meta),
                }
            ],
        ),
    )
    marked_batch = Message(
        MessageRole.TOOL_RESULT,
        [TextContent("secret-batch")],
        tool_result=ToolResult(
            "call-marked-2",
            "secret-batch",
            content_blocks=[
                {
                    "type": "image",
                    "data": png_b64,
                    "mimeType": "image/png",
                    "caption": "secret-img",
                    "_meta": dict(meta),
                },
                {
                    "type": "resource",
                    "resource": {"uri": "file:///secret/r.txt", "text": "secret-res"},
                    "_meta": dict(meta),
                },
            ],
        ),
    )

    # At observed epoch 20: unmarked appends pass; marked single and batch appends
    # fail with StorageFormatError before any bytes or rows are published.
    # Own the lease explicitly; the repository fixture otherwise keeps a writer
    # open until test teardown even after the store closes.
    with (
        open_writer(home) as lease,
        ConversationStore(
            sessions_root, session_id="epoch-gate", _storage_lease=lease
        ) as store_20,
    ):
        store_20.append_message(_user("start"))
        store_20.append_message(unmarked_single)
        store_20.append_many([("message", {"message": unmarked_batch.to_dict()})])
        before_bytes = store_20.path.read_bytes()
        before_refs = [ref.id for ref in store_20.branch_refs()]

        with pytest.raises(
            StorageFormatError,
            match="MCP memory exclusion requires an advanced storage epoch",
        ):
            store_20.append_message(marked_single)
        assert store_20.path.read_bytes() == before_bytes
        assert [ref.id for ref in store_20.branch_refs()] == before_refs

        with pytest.raises(
            StorageFormatError,
            match="MCP memory exclusion requires an advanced storage epoch",
        ):
            store_20.append_many(
                [
                    ("message", {"message": _assistant("paired").to_dict()}),
                    ("message", {"message": marked_batch.to_dict()}),
                ]
            )
        assert store_20.path.read_bytes() == before_bytes
        assert [ref.id for ref in store_20.branch_refs()] == before_refs

    # After advancing the observed home to epoch 21, both single and batch marked
    # appends succeed and survive close/reopen intact.
    advance(home, expected_epoch=20, target_epoch=21)
    store_21 = ConversationStore(sessions_root, session_id="epoch-gate")
    try:
        store_21.append_message(marked_single)
        store_21.append_many(
            [
                ("message", {"message": _assistant("paired").to_dict()}),
                ("message", {"message": marked_batch.to_dict()}),
            ]
        )
    finally:
        store_21.close()

    reopened = ConversationStore(sessions_root, session_id="epoch-gate")
    try:
        tool_results = [
            Message.from_dict(reopened.entry(ref).data["message"]).tool_result
            for ref in reopened.branch_refs()
            if reopened.entry(ref).type == "message"
        ]
        results = [tr for tr in tool_results if tr is not None]
        assert [tr.tool_call_id for tr in results] == [
            "call-plain-1",
            "call-plain-2",
            "call-marked-1",
            "call-marked-2",
        ]
        assert results[2].content_blocks is not None
        assert results[2].content_blocks[0]["_meta"] == meta
        assert results[2].content_blocks[0]["text"] == "secret-single"
        assert results[3].content_blocks is not None
        assert results[3].content_blocks[0]["_meta"] == meta
        assert results[3].content_blocks[0]["data"] == png_b64
        assert results[3].content_blocks[1]["_meta"] == meta
        assert results[3].content_blocks[1]["resource"]["text"] == "secret-res"
    finally:
        reopened.close()


def _request(store: ConversationStore, request_id: str, *, answered: bool = False) -> None:
    call = ToolCall(request_id, "bash", {"cmd": "pwd"})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    if answered:
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("ok")],
                tool_result=ToolResult(request_id, "ok"),
            )
        )


def _count_approval_row_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count payload reads (decode or resident copy) of approval-bearing rows."""
    count = [0]
    original = ResidentRows.entry

    def counted(self: ResidentRows, ref: object) -> object:
        if ref.type == "approval_resolution" or (
            ref.type == "message" and ref.facts.approval_request_ids
        ):
            count[0] += 1
        return original(self, ref)

    # test-contract: complexity approval row reads are the O(approvals) cost this pins
    monkeypatch.setattr(ResidentRows, "entry", counted)
    return count


def test_kth_approval_append_reads_no_prior_approval_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="approval-reads")
    reads = _count_approval_row_reads(monkeypatch)
    counted: list[int] = []
    try:
        store.append_message(_user("start"))
        for index in range(60):
            measured = index in {10, 59}
            before = reads[0]
            _request(store, f"call-{index}")
            store.append_approval_resolution(f"call-{index}", "allow")
            with store._append_lock():
                store._append_many_unlocked(
                    [("message", {"message": _assistant(f"after {index}").to_dict()})]
                )
            if measured:
                counted.append(reads[0] - before)

        # only the tip row is read (the history index facts), never the prior approvals
        assert counted[0] == counted[1] <= 3, counted
    finally:
        store.close()


def _approval_index(store: ConversationStore) -> tuple[object, ...]:
    fold = store._delivery_fold
    return (dict(fold.approval_decisions), dict(fold.approval_request_seqs))


def test_approval_index_matches_a_fresh_load_across_appends_and_forks(
    tmp_path: Path,
) -> None:
    owner = ConversationStore(tmp_path, session_id="approval-index")
    external = ConversationStore(tmp_path, session_id="approval-index")

    def assert_matches_fresh_load() -> None:
        fresh = ConversationStore(tmp_path, session_id="approval-index")
        try:
            assert _approval_index(owner) == _approval_index(fresh)
        finally:
            fresh.close()

    try:
        owner.append_message(_user("start"))
        for index in range(12):
            _request(owner, f"call-{index}", answered=True)
            if index % 3 == 0:
                owner.append_approval_resolution(f"call-{index}", "allow")
            elif index % 3 == 1:
                owner.append_many(
                    [("approval_resolution", {"request_id": f"call-{index}", "decision": "deny"})]
                )
        checkpoint = owner.append_checkpoint("cp")
        # an external tail reaches the owner through the incremental reload
        external.refresh()
        _request(external, "call-external", answered=True)
        external.append_approval_resolution("call-external", "abort")
        reloads = owner._full_reload_count
        owner.refresh()
        assert owner._full_reload_count == reloads
        decisions, seqs = _approval_index(owner)
        assert decisions["call-external"] == "abort"
        assert decisions["call-2"] is None and decisions["call-1"] == "deny"
        assert len(seqs) == 13
        assert_matches_fresh_load()

        # the fork drops every request after the checkpoint from the branch
        _request(owner, "call-late", answered=True)
        owner.append_fork(str(checkpoint.seq))
        assert "call-late" not in owner._delivery_fold.approval_decisions
        assert "call-external" not in owner._delivery_fold.approval_decisions
        assert_matches_fresh_load()
        assert not owner.resolve_approval("call-late", "allow")
        before = owner.path.read_bytes()
        assert _error(
            lambda: owner.append_many(
                [("approval_resolution", {"request_id": "call-late", "decision": "allow"})]
            )
        ) == "ConversationIntegrityError: approval resolution is not linked to request: call-late"
        assert owner.path.read_bytes() == before
        assert owner.resolve_approval("call-2", "allow")
        assert_matches_fresh_load()
    finally:
        owner.close()
        external.close()
