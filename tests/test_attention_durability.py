"""One durable attention item per tool call, and items that a valid reply can always close."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import threading
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.test_attention import _session
from tests.test_attention_replies import _fixture
from zeta.attention_records import AttentionStore
from zeta.attention_replies import AttentionReplies
from zeta.protocol.types import ToolCall
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH
from zeta.tools.registry import ToolRegistry

ARGUMENTS = {"ask": "Ship now?", "why": "context", "options": ["ship", "wait"], "default": "wait"}
WIDE = "\U0001f600" * 2_000  # 12 stored bytes per character


def _store(opened) -> AttentionStore:
    return AttentionStore(opened.store.session_dir, writer_epoch=WRITER_EPOCH)


def _answer(opened, attention_id: str) -> None:
    AttentionReplies(opened.store.session_dir.parent.parent, opened.store.session_id).resolve_local(
        attention_id, "ship"
    )


@pytest.mark.asyncio
async def test_cancelled_call_commits_once_and_its_replay_returns_the_answered_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = await asyncio.to_thread(_session, tmp_path)
    registry = ToolRegistry(tmp_path, session_store=opened.store, skill_catalog=SkillCatalog.empty())
    store = _store(opened)
    entered, release, written = threading.Event(), threading.Event(), threading.Event()
    write_at = AttentionStore._write_at

    def gated_write(attention_fd, record):
        entered.set()
        release.wait(hang_guard())
        write_at(attention_fd, record)
        written.set()

    # test-contract: seam hold the durable write open to cancel the call mid-commit
    monkeypatch.setattr(AttentionStore, "_write_at", staticmethod(gated_write))
    try:
        call = asyncio.ensure_future(registry.execute(ToolCall("call-1", "request_attention", dict(ARGUMENTS))))
        assert await await_or_fail(asyncio.to_thread(entered.wait, hang_guard()), what="write entered")
        assert not store.list(), "the write must not finish on the event loop"
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(call, what="cancelled call")
        release.set()
        assert await await_or_fail(asyncio.to_thread(written.wait, hang_guard()), what="detached commit")
        (committed,) = store.list()
        await asyncio.to_thread(_answer, opened, committed.id)

        replay = await await_or_fail(
            registry.execute(ToolCall("call-1", "request_attention", dict(ARGUMENTS))), what="replay",
        )
        assert replay["structuredContent"]["attention_id"] == committed.id
        assert [(item.id, item.status) for item in store.list()] == [(committed.id, "resolved")], (
            "a replay of an answered call must not file the decision again"
        )
        fresh = await await_or_fail(
            registry.execute(ToolCall("call-2", "request_attention", dict(ARGUMENTS))), what="new call",
        )
        assert fresh["structuredContent"]["attention_id"] != committed.id, "identical text on a new call is a new item"
        assert len(store.list()) == 2
    finally:
        release.set()
        await registry.close()
        await asyncio.to_thread(opened.store.close)


def test_replay_after_a_failed_post_rename_sync_is_durable_before_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = _session(tmp_path)
    registry = ToolRegistry(tmp_path, session_store=opened.store, skill_catalog=SkillCatalog.empty())
    session_inode = os.stat(opened.store.session_dir).st_ino
    synced: list[tuple[str, int]] = []
    failed: list[int] = []
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        info = os.fstat(fd)
        kind = "dir" if stat.S_ISDIR(info.st_mode) else "file"
        if kind == "dir" and not failed and any(
            len(name) == 37 and name.endswith(".json") for name in os.listdir(fd)
        ):
            failed.append(info.st_ino)
            raise OSError(errno.EIO, "injected directory sync failure after rename")
        real_fsync(fd)
        synced.append((kind, info.st_ino))

    # test-contract: durability fail the directory sync that follows the record's rename
    monkeypatch.setattr(os, "fsync", fsync)
    try:
        first = asyncio.run(registry.execute(ToolCall("call-1", "request_attention", dict(ARGUMENTS))))
        assert first.get("isError") and failed, first
        assert ("dir", session_inode) in synced, "creating the attention directory syncs its parent"
        (visible,) = _store(opened).list()
        synced.clear()
        replay = asyncio.run(registry.execute(ToolCall("call-1", "request_attention", dict(ARGUMENTS))))
        assert not replay.get("isError"), replay
        assert replay["structuredContent"]["attention_id"] == visible.id
        record_inode = os.stat(opened.store.session_dir / "attention" / f"{visible.id}.json").st_ino
        assert ("file", record_inode) in synced and ("dir", failed[0]) in synced, (
            "a replay must sync the visible record and its directory before reporting success"
        )
    finally:
        asyncio.run(registry.close())
        opened.store.close()


def test_new_items_keep_room_for_the_largest_reply(tmp_path: Path) -> None:
    opened = _session(tmp_path)
    store = _store(opened)
    values = {"session_id": opened.store.session_id, "project_id": None, "entry_id": None, "entry_seq": None,
              "title": "e\u0301 \U0001f600 wide?", "why": "\U0001f600" * 600}
    try:
        with pytest.raises(ValueError, match="leave room for a 32000-byte reply"):
            store.request(**values, options=[WIDE] * 3)
        assert not store.list(), "a refused item is not written"
        near = store.request(**values, options=[WIDE, WIDE[:-1]], default=WIDE)
        assert store.get(near.id) == near
        worst = "\x01" * 32_000  # six stored bytes per reply byte
        AttentionReplies(tmp_path, opened.store.session_id).resolve_local(near.id, worst)
        closed = store.get(near.id)
        assert (closed.status, closed.decision) == ("resolved", worst)
    finally:
        opened.store.close()


BIG = "x" * 24_000  # valid alone; cannot close a retained wide item


def _retained_wide(fixture) -> str:
    """Rewrite one item as an older build could leave it: readable, open, no room for BIG."""
    item = fixture.records[0]
    path = fixture.attention_dir / f"{item.id}.json"
    value = json.loads(path.read_text())
    value["options"] = [WIDE] * 10
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    return item.id


def _status(fixture, item_id: str) -> tuple[str, str | None]:
    record = AttentionStore(fixture.attention_dir.parent, writer_epoch=WRITER_EPOCH).get(item_id)
    return record.status, record.decision


def _sent(fixture) -> list[str]:
    return sorted(message["in_reply_to"] for message in fixture.inbox_messages())


def _direct(fixture, wide, other, sender):
    with pytest.raises(RuntimeError, match="does not fit"):
        fixture.replies.reply(wide, BIG, sender)


def _stage(fixture, wide, other, sender):
    with pytest.raises(RuntimeError, match="does not fit"):
        fixture.replies.stage(wide, BIG, from_session=sender)
    assert fixture.replies.staged() == ()


def _local(fixture, wide, other, sender):
    with pytest.raises(RuntimeError, match="does not fit"):
        fixture.replies.resolve_local(wide, "\x01" * 32_000)


def _batch(fixture, wide, other, sender):
    outcome = fixture.replies.stage_and_flush([(wide, BIG), (other, "go")], sender)
    assert {item.attention_id: item.status for item in outcome.items} == {wide: "too-large", other: "applied"}
    assert "send a shorter reply" in next(item.detail for item in outcome.items if item.attention_id == wide)


def _prestaged_then_replaced(fixture, wide, other, sender):
    staged = fixture.attention_dir / "staged"
    staged.mkdir(mode=0o700)
    (staged / wide).write_text(BIG)  # staged by an older build that did not check
    fixture.replies.stage(other, "go", from_session=sender)
    outcome = fixture.replies.flush(sender)
    assert {item.attention_id: item.status for item in outcome.items} == {wide: "too-large", other: "applied"}
    assert fixture.replies.staged() == ((wide, BIG),), "the unsendable draft stays for the operator"
    assert _status(fixture, other) == ("resolved", "go")
    fixture.replies.stage(wide, "short", from_session=sender)  # replaces the draft
    fixture.replies.flush(sender)
    assert _status(fixture, wide) == ("resolved", "short")
    return [wide, other]  # the replacement, not BIG


def _sealed_journal_then_shorter_answer(fixture, wide, other, sender):
    journal = fixture.attention_dir / f"sending-{1:020d}-{'0' * 32}"
    journal.mkdir(mode=0o700)  # sealed by an older build before it failed to close the item
    for name, text in ((wide, BIG), (other, "go"), (".sender", sender)):
        (journal / name).write_text(text)
    third = fixture.records[2].id
    fixture.replies.reply(third, "ok", sender)  # an unrelated operation runs recovery first
    assert _sent(fixture) == sorted([other, third]), "only replies that can close are sent"
    assert not list(fixture.attention_dir.glob("sending-*"))
    (parked,) = fixture.attention_dir.glob("unsendable-*")
    fixture.replies.reply(wide, "short", sender)
    fixture.replies.recover()  # restart: the parked journal is never revalidated or resent
    assert (parked / wide).read_text() == BIG, "the unsent reply is kept for repair"
    assert _status(fixture, wide) == ("resolved", "short")
    return [wide, other, third]


@pytest.mark.parametrize("path", [
    _direct, _stage, _local, _batch, _prestaged_then_replaced, _sealed_journal_then_shorter_answer,
], ids=lambda path: path.__name__.strip("_"))
def test_a_reply_that_cannot_close_its_item_is_never_admitted_and_blocks_nothing(tmp_path: Path, path) -> None:
    fixture = _fixture(tmp_path)
    wide, other = _retained_wide(fixture), fixture.records[1].id
    sender = fixture.answerer_session_id
    assert _status(fixture, wide) == ("open", None)
    expected = path(fixture, wide, other, sender)
    if expected is None:
        assert wide not in _sent(fixture), "nothing is sent for an item that cannot close"
        assert _status(fixture, wide)[0] == "open"
        fixture.replies.reply(fixture.records[2].id, "next", sender)  # the next unrelated operation works
        assert fixture.records[2].id in _sent(fixture)
    else:
        assert _sent(fixture) == sorted(expected)
