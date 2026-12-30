from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_attention import _session
from zeta import storage_format
from zeta.attention_decisions import open_decisions
from zeta.attention_records import AttentionRecord, AttentionStore
from zeta.skills import SkillCatalog
from zeta.storage_format import (
    FEATURE_EPOCHS,
    StorageFeature,
    StorageFormatError,
    advance,
    require_closed_variant,
)
from zeta.tools.registry import ToolRegistry


def _record(store: AttentionStore, *, kind: str = "decision", **kwargs):
    values = dict(
        session_id=kwargs.pop("session_id", "a" * 32),
        project_id=None,
        entry_id=None,
        entry_seq=None,
        title=kwargs.pop("title", "topic"),
        why="context",
        **kwargs,
    )
    try:
        record = store.request(**values, kind=kind)
    except TypeError:
        record = store.request(**values)
        if kind != "decision":
            path = store.directory / f"{record.id}.json"
            value = json.loads(path.read_text())
            value["kind"] = kind
            path.write_text(json.dumps(value))
            record = store.get(record.id)
    return record


def test_old_attention_bytes_read_as_decision_and_remain_unchanged(
    tmp_path: Path,
) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=5)
    record = _record(store, session_id=opened.store.session_id)
    path = store.directory / f"{record.id}.json"
    value = json.loads(path.read_text())
    assert "kind" not in value
    assert store.get(record.id).kind == "decision"
    assert (
        path.read_bytes()
        == (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    )
    opened.store.close()


def test_attention_kinds_sort_decisions_first(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=5)
    answer = _record(store, kind="answer", session_id=opened.store.session_id)
    decision = _record(store, session_id=opened.store.session_id)
    items = open_decisions(tmp_path, opened.store.session_id)
    assert [item.record.kind for item in items] == ["decision", "answer"]
    assert decision.id != answer.id
    opened.store.close()


def test_attention_kind_epoch_is_independent_of_writer_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = _session(tmp_path)
    monkeypatch.setattr(storage_format, "WRITER_EPOCH", 6)
    try:
        store = AttentionStore(opened.store.session_dir, writer_epoch=5)
        try:
            record = _record(store, kind="answer", session_id=opened.store.session_id)
            refusal = None
        except ValueError as exc:
            record, refusal = None, str(exc)
        assert refusal is None and record is not None and record.kind == "answer"
    finally:
        opened.store.close()


def test_information_item_dismisses_without_reply(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=5)
    record = _record(store, kind="answer", session_id=opened.store.session_id)
    from zeta.attention_replies import AttentionReplies

    replies = AttentionReplies(tmp_path, opened.store.session_id)
    first = replies.dismiss(record.id)
    second = replies.dismiss(record.id)
    assert first.items[0].status == "applied"
    assert second.already_resolved
    dismissed = store.get(record.id)
    assert dismissed.status == "resolved" and dismissed.decision is None
    opened.store.close()


def test_decision_cannot_be_dismissed(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=5)
    record = _record(store, session_id=opened.store.session_id)
    from zeta.attention_replies import AttentionReplies

    with pytest.raises(ValueError, match="require a reply"):
        AttentionReplies(tmp_path, opened.store.session_id).dismiss(record.id)
    opened.store.close()


def test_request_attention_kind_rules_use_registered_handler(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    registry = ToolRegistry(
        tmp_path, session_store=opened.store, skill_catalog=SkillCatalog.empty()
    )
    handler = registry.definitions_by_name["request_attention"].handler
    result = asyncio.run(
        handler({"ask": "answer", "why": "context", "kind": "answer"})
    )
    assert result["structuredContent"]["kind"] == "answer"
    with pytest.raises(ValueError, match="cannot have options"):
        asyncio.run(
            handler(
                {"ask": "bad", "why": "context", "kind": "deferred", "options": ["x"]}
            )
        )
    asyncio.run(registry.close())
    opened.store.close()


def test_non_decision_creation_waits_for_shared_cutover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(storage_format, "WRITER_EPOCH", 6)
    advance(tmp_path, expected_epoch=0)
    session = _session(tmp_path)
    try:
        store = AttentionStore(session.store.session_dir, writer_epoch=4)
    except TypeError:
        store = AttentionStore(session.store.session_dir, writer_epoch=5)
    decision = _record(store, session_id=session.store.session_id)
    assert store.get(decision.id).kind == "decision"
    with pytest.raises(
        ValueError,
        match=rf"zeta storage-format advance --expected-epoch 4 --target-epoch {FEATURE_EPOCHS[StorageFeature.ATTENTION_KINDS]}",
    ):
        _record(store, kind="answer", session_id=session.store.session_id)
    session.store.close()


def test_attention_kind_closed_variant_is_fail_closed(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=5)
    record = _record(store, session_id=opened.store.session_id)
    path = store.directory / f"{record.id}.json"
    value = json.loads(path.read_text())
    value["kind"] = "future"
    path.write_text(json.dumps(value))
    with pytest.raises((ValueError, StorageFormatError)):
        store.get(record.id)
    with pytest.raises(StorageFormatError):
        require_closed_variant("attention.kind", "future")
    opened.store.close()


def test_information_items_reject_choice_affordances(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=5)
    with pytest.raises(ValueError, match="cannot have options"):
        _record(
            store, kind="decided", session_id=opened.store.session_id, options=["x"]
        )
    with pytest.raises(ValueError, match="cannot have options"):
        _record(
            store,
            kind="deferred",
            session_id=opened.store.session_id,
            recommendation="x",
        )
    opened.store.close()


def _request(store: AttentionStore, session_id: str, **fields):
    values = {"session_id": session_id, "project_id": None, "entry_id": None,
              "entry_seq": None, "title": "Ship it?", "why": "context", **fields}
    return store.request(**values)


@pytest.mark.parametrize(("fields", "message"), [
    ({"title": "first line\nsecond line"}, "ask must be one nonempty line"),
    ({"title": "x" * 161}, "ask must be one nonempty line"),
    ({"title": "   "}, "ask must be one nonempty line"),
    ({"why": "y" * 601}, "why must be nonempty and at most 600"),
    ({"options": ["ship", "wait"], "default": "later"}, "default must equal one of the options"),
    ({"default": "ship"}, "default must equal one of the options"),
    ({"kind": "deferred", "default": "ship"}, "non-decision attention kinds cannot have"),
])
def test_new_requests_are_bounded(tmp_path: Path, fields: dict, message: str) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=storage_format.WRITER_EPOCH)
    try:
        with pytest.raises(ValueError, match=message):
            _request(store, opened.store.session_id, **fields)
        assert not store.list(), "a refused request must not write a record"
        long_options = ["a" * 2_000, "b" * 2_000]
        record = _request(store, opened.store.session_id, title=" " + "x" * 160 + " ", why="y" * 600,
                          options=[f" {long_options[0]} ", long_options[1]], default=long_options[1])
        assert (record.title, record.options, record.default) == ("x" * 160, tuple(long_options), 1)
        assert store.get(record.id) == record
    finally:
        opened.store.close()


def test_records_from_older_writers_keep_unbounded_fields(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=5)
    record = _record(store, session_id=opened.store.session_id)
    path = store.directory / f"{record.id}.json"
    value = json.loads(path.read_text())
    value.update(title="old topic\nwith two lines", why="w" * 5_000, options=["a"], recommendation="free text")
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    try:
        loaded = store.get(record.id)
        assert (loaded.title, len(loaded.why), loaded.recommendation, loaded.default) == (
            "old topic\nwith two lines", 5_000, "free text", None,
        )
        row = loaded.state_row(card=True)
        assert (row["title"], row["options"], row["default"], row["recommendation"], len(row["why"])) == (
            "old topic\nwith two lines", ["a"], None, "free text", 5_000,
        ), "old advice stays advice; nothing infers a default from it"
        assert path.read_bytes() == raw, "reading never rewrites an older record"
    finally:
        opened.store.close()


def test_default_needs_its_epoch_and_old_homes_still_take_plain_asks(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    epoch = FEATURE_EPOCHS[StorageFeature.ATTENTION_DEFAULT]
    old = AttentionStore(opened.store.session_dir, writer_epoch=epoch - 1)
    new = AttentionStore(opened.store.session_dir, writer_epoch=epoch)
    try:
        with pytest.raises(ValueError, match=rf"--expected-epoch {epoch - 1} --target-epoch {epoch}"):
            _request(old, opened.store.session_id, options=["ship", "wait"], default="wait")
        assert not old.list()
        plain = _request(old, opened.store.session_id, options=["ship", "wait"], recommendation="wait")
        assert (plain.default, plain.recommendation) == (None, "wait")
        chosen = _request(new, opened.store.session_id, title="Ship now?", options=["ship", "wait"], default="wait")
        stored = json.loads((new.directory / f"{chosen.id}.json").read_text())
        assert (stored["default"], stored["recommendation"]) == (1, None)
        assert AttentionRecord.from_dict(stored) == chosen == new.get(chosen.id)
        with pytest.raises(ValueError, match="needs a newer storage epoch"):
            old.replace(replace(chosen, fork_session_id="f" * 32))
        assert new.get(chosen.id) == chosen, "an old-epoch writer cannot drop the default"
        for bad in (-1, 2, True, "1"):
            with pytest.raises((ValueError, TypeError)):
                AttentionRecord.from_dict({**stored, "default": bad})
    finally:
        opened.store.close()


def test_epoch_reader_below_default_refuses_the_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    epoch = FEATURE_EPOCHS[StorageFeature.ATTENTION_DEFAULT]
    advance(home, expected_epoch=0, target_epoch=epoch)
    with pytest.raises(StorageFormatError, match="newer than writer capability"):
        storage_format.verify(home, capability=epoch - 1)


def test_stored_bytes_must_fit_the_reader_limit(tmp_path: Path) -> None:
    from zeta.attention_records import _MAX_RECORD_BYTES, encode_record

    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=storage_format.WRITER_EPOCH)
    wide = "\U0001f600" * 2_000  # 12 encoded bytes per character
    try:
        fits = _request(store, opened.store.session_id, title="e\u0301 \U0001f600 fits?",
                        options=[wide] * 10, default=wide)
        assert len(encode_record(fits)) <= _MAX_RECORD_BYTES
        assert store.get(fits.id) == fits, "a non-BMP record round-trips through the reader"
        with pytest.raises(ValueError, match=f"limit {_MAX_RECORD_BYTES}"):
            _request(store, opened.store.session_id, title="too big?", options=[wide] * 11)
        assert [item.id for item in store.list()] == [fits.id], "an oversized record is not written"
    finally:
        opened.store.close()


def test_identical_open_request_returns_the_same_item(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    store = AttentionStore(opened.store.session_dir, writer_epoch=storage_format.WRITER_EPOCH)
    try:
        first = _request(store, opened.store.session_id, options=["ship", "wait"], default="wait")
        again = _request(store, opened.store.session_id, options=["ship", "wait"], default="wait")
        other = _request(store, opened.store.session_id, options=["ship", "wait"], default="ship")
        assert again == first and other.id != first.id
        assert len(store.list()) == 2
    finally:
        opened.store.close()


@pytest.mark.asyncio
async def test_cancelled_request_commits_once_and_its_retry_files_nothing_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from tests.support.owned import await_or_fail, hang_guard

    opened = await asyncio.to_thread(_session, tmp_path)
    registry = ToolRegistry(tmp_path, session_store=opened.store, skill_catalog=SkillCatalog.empty())
    handler = registry.definitions_by_name["request_attention"].handler
    entered, release = threading.Event(), threading.Event()
    write_at = AttentionStore._write_at

    def gated_write(attention_fd, record):
        entered.set()
        release.wait(hang_guard())
        write_at(attention_fd, record)

    # test-contract: seam hold the durable write open to cancel the call mid-commit
    monkeypatch.setattr(AttentionStore, "_write_at", staticmethod(gated_write))
    arguments = {"ask": "Ship now?", "why": "context", "options": ["ship", "wait"], "default": "wait"}
    store = AttentionStore(opened.store.session_dir, writer_epoch=storage_format.WRITER_EPOCH)
    try:
        call = asyncio.ensure_future(handler(dict(arguments)))
        assert await await_or_fail(asyncio.to_thread(entered.wait, hang_guard()), what="write entered")
        assert not store.list(), "the write must not finish on the event loop"
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(call, what="cancelled call")
        release.set()
        retry = await await_or_fail(handler(dict(arguments)), what="retried call")
        records = store.list()
        assert len(records) == 1 and retry["structuredContent"]["attention_id"] == records[0].id
    finally:
        release.set()
        await registry.close()
        await asyncio.to_thread(opened.store.close)


LEGACY_WHY = "The implementation needs one durable database. " * 22  # about 1050 chars, the old p50


@pytest.mark.parametrize(("payload", "stored"), [
    (
        {"title": "Choose database", "why": "The implementation needs one durable database.",
         "options": ["SQLite", "Postgres"], "recommendation": "SQLite"},
        ("Choose database", "The implementation needs one durable database.", "SQLite"),
    ),
    (
        {"title": "decision:\n  pick a\tdatabase", "why": LEGACY_WHY,
         "options": ["SQLite", "Postgres"], "recommendation": "SQLite, because it needs no server."},
        ("decision: pick a database", LEGACY_WHY.strip(), "SQLite, because it needs no server."),
    ),
    (
        {"title": "deferred: restart the home", "why": LEGACY_WHY, "kind": "deferred"},
        ("deferred: restart the home", LEGACY_WHY.strip(), None),
    ),
])
def test_legacy_request_attention_calls_still_write_through_the_registry(
    tmp_path: Path, payload: dict, stored: tuple
) -> None:
    from zeta.protocol.types import ToolCall

    opened = _session(tmp_path)
    registry = ToolRegistry(tmp_path, session_store=opened.store, skill_catalog=SkillCatalog.empty())
    try:
        result = asyncio.run(registry.execute(ToolCall("legacy-call", "request_attention", payload)))
        assert not result.get("isError"), result
        (record,) = AttentionStore(opened.store.session_dir, writer_epoch=5).list()
        assert (record.title, record.why, record.recommendation) == stored
        assert record.default is None, "old advice never becomes a default"
        assert record.options == tuple(payload.get("options", ()))
    finally:
        asyncio.run(registry.close())
        opened.store.close()


@pytest.mark.parametrize(("payload", "message"), [
    ({"ask": "a", "title": "b", "why": "w"}, "either ask or title"),
    ({"ask": "a", "why": "w", "default": "x"}, "default must equal one of the options"),
    ({"why": "w"}, "ask is required"),
    ({"ask": "a\nb", "why": "w"}, "ask must be one nonempty line"),
    ({"ask": "a", "why": "w" * 601}, "why must be nonempty and at most 600"),
    ({"ask": "a", "why": "w", "options": ["x"], "default": "y"}, "default must equal one of the options"),
])
def test_request_attention_refuses_bad_calls_through_the_registry(
    tmp_path: Path, payload: dict, message: str
) -> None:
    from zeta.protocol.types import ToolCall

    opened = _session(tmp_path)
    registry = ToolRegistry(tmp_path, session_store=opened.store, skill_catalog=SkillCatalog.empty())
    try:
        result = asyncio.run(registry.execute(ToolCall("bad-call", "request_attention", payload)))
        assert result.get("isError") and message in json.dumps(result), result
        assert not AttentionStore(opened.store.session_dir, writer_epoch=5).list()
        option = "o" * 2_000
        accepted = asyncio.run(registry.execute(ToolCall("long-default", "request_attention", {
            "ask": "Pick?", "why": "w", "options": ["short", option], "default": option,
        })))
        assert not accepted.get("isError"), accepted
        assert AttentionStore(opened.store.session_dir, writer_epoch=5).list()[0].default == 1
    finally:
        asyncio.run(registry.close())
        opened.store.close()
