"""Background history-index rebuild: resident reads, handoff, close, coalescing."""

import asyncio
import fcntl
import os
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.support.notification_fixtures import seed_completion
from zeta.core import history_status
from zeta.core.store import ConversationStore, _row_history
from zeta.core.store._history_index import HistoryIndex
from zeta.core.store._history_rebuild import join_history_index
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

_SIDECAR = "history-index.sqlite3"
_STAGING = "history-index.sqlite3.rebuild"
_TUI_REQUESTS = (
    {"backward": True, "before": None},
    {"backward": True, "before": 3},
    {"offset": 0},
    {"offset": 2},
    {"offset": 400},
)


def _user(text: str) -> Message:
    return with_message_origin(Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER)


def _fill(store: ConversationStore) -> None:
    for turn in range(70):
        call = ToolCall(f"call-{turn}", "read", {"path": f"f{turn}"})
        store.append_message(_user(f"needle {turn}"))
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(
            Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult(call.id, "body"))
        )
    # A fork leaves inactive rows that neither the index nor resident pages show.
    fork_parent = store.branch_refs()[5].id
    store.append_message(_user("fork"), parent_id=fork_parent)
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("fork reply")]))


def _reads(store: ConversationStore) -> tuple[object, ...]:
    refs = store.branch_refs()
    result_seqs = [ref.seq for ref in refs if ref.type == "message"][2::3]
    return (
        tuple(store.tui_history_index_page(request) for request in _TUI_REQUESTS),
        tuple(store.tui_user_dependency(seq) for seq in result_seqs),
        tuple(store.tui_tool_call_dependency("call-1", seq) for seq in result_seqs),
        store.tui_tool_call_dependency("call-missing", 10_000),
    )


class _GatedRebuild:
    """Hold every sidecar rebuild until released; count and locate them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.threads: list[str] = []
        original = HistoryIndex._rebuild

        def gated(index: HistoryIndex, *args: object) -> None:
            self.threads.append(threading.current_thread().name)
            self.started.set()
            assert self.release.wait(10), "rebuild gate was never released"
            original(index, *args)

        # test-contract: seam gate the one sidecar writer to observe rebuild ownership
        monkeypatch.setattr(HistoryIndex, "_rebuild", gated)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ConversationStore]:
    store = ConversationStore(tmp_path, session_id="s")
    try:
        _fill(store)
        assert store._history_index.available
        yield store
    finally:
        store.close()


def _lose_sidecar(store: ConversationStore, *, corrupt: bool = False) -> None:
    path = store.session_dir / _SIDECAR
    if corrupt:
        path.write_bytes(b"not a sqlite database" * 64)
    else:
        os.unlink(path)
    store._history_index._mark_unavailable()


def _settle(store: ConversationStore) -> None:
    rebuild = store._history_rebuild
    if rebuild is not None:
        rebuild.join(10)
        assert not rebuild.is_alive(), "history rebuild did not finish"


@pytest.mark.parametrize("corrupt", [False, True], ids=["missing", "corrupt"])
def test_resident_reads_match_the_built_index_and_hand_off_at_install(
    store: ConversationStore, monkeypatch: pytest.MonkeyPatch, corrupt: bool
) -> None:
    built = _reads(store)
    gate = _GatedRebuild(monkeypatch)
    _lose_sidecar(store, corrupt=corrupt)

    resident = _reads(store)

    # test-contract: seam a lost sidecar is rebuilt off the reader's thread
    assert gate.started.wait(10)
    assert gate.threads == [f"zeta-history-rebuild-{store.session_id}"]
    assert not store._history_index.available
    assert resident == built

    index_pages: list[object] = []
    original_page = store._history_index.tui_page

    def counted_page(request: object, facts: object) -> object:
        index_pages.append(request)
        return original_page(request, facts)

    monkeypatch.setattr(store._history_index, "tui_page", counted_page)
    gate.release.set()
    _settle(store)
    assert store._history_index.available
    assert not (store.session_dir / _STAGING).exists()
    assert _reads(store) == built
    # test-contract: seam reads after the install come from the new sidecar
    assert len(index_pages) == len(_TUI_REQUESTS)

    store.append_message(_user("after install"))
    assert store.tui_history_index_page({"backward": True, "before": None}).groups[-1][0].data[
        "message"
    ]["content"][0]["text"] == "after install"
    assert gate.threads == [f"zeta-history-rebuild-{store.session_id}"]


def test_duplicate_rebuild_requests_coalesce(
    store: ConversationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = _GatedRebuild(monkeypatch)
    _lose_sidecar(store)
    errors: list[BaseException] = []

    def read() -> None:
        try:
            _reads(store)
        except BaseException as exc:  # noqa: BLE001 -- reported by the assert below
            errors.append(exc)

    readers = [threading.Thread(target=read) for _ in range(4)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(10)
    assert not errors
    assert gate.started.wait(10)
    gate.release.set()
    _settle(store)
    # test-contract: seam many reads during one rebuild start exactly one
    assert len(gate.threads) == 1
    assert store._history_index.available


def test_search_and_serve_reads_join_the_one_rebuild(
    store: ConversationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = _GatedRebuild(monkeypatch)
    _lose_sidecar(store)
    store.tui_history_index_page({"offset": 0})
    assert gate.started.wait(10)
    results: dict[str, object] = {}
    readers = [
        threading.Thread(target=lambda: results.update(search=store.tui_history_search("needle"))),
        threading.Thread(target=lambda: results.update(page=store.history_index_page({"offset": 0}))),
    ]
    for reader in readers:
        reader.start()
    readers[0].join(0.2)
    assert not results
    gate.release.set()
    for reader in readers:
        reader.join(10)
    assert len(gate.threads) == 1
    assert results["search"]
    assert results["page"] is not None and results["page"].total > 0


def test_cancelled_search_stops_waiting_for_the_rebuild(
    store: ConversationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = _GatedRebuild(monkeypatch)
    _lose_sidecar(store)
    cancel = threading.Event()
    cancel.set()
    try:
        assert store.tui_history_search("needle", cancel=cancel) == ()
        assert gate.started.wait(10)
    finally:
        gate.release.set()
        _settle(store)


def test_close_cancels_the_rebuild_and_settles_pending_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path, session_id="s")
    closed = False
    rebuild = None
    try:
        _fill(store)
        gate = _GatedRebuild(monkeypatch)
        _lose_sidecar(store)
        store.tui_history_index_page({"offset": 0})
        assert gate.started.wait(10)
        rebuild = store._history_rebuild
        results: dict[str, object] = {}
        readers = [
            threading.Thread(target=lambda: results.update(search=store.tui_history_search("needle"))),
            threading.Thread(target=lambda: results.update(page=store.history_index_page({"offset": 0}))),
        ]
        for reader in readers:
            reader.start()
        cancelled = threading.Event()
        cancel_rebuilds = HistoryIndex.cancel_rebuilds

        def cancel_and_signal(index: HistoryIndex) -> None:
            cancel_rebuilds(index)
            cancelled.set()

        monkeypatch.setattr(HistoryIndex, "cancel_rebuilds", cancel_and_signal)
        closer = threading.Thread(target=store.close)
        closer.start()
        assert cancelled.wait(10), "close did not cancel the rebuild within 10 s"
        assert closer.is_alive(), "close returned before the gated rebuild settled"
        gate.release.set()
        closer.join(10)
        assert not closer.is_alive(), "close did not settle the rebuild"
        closed = True
        for reader in readers:
            reader.join(10)
            assert not reader.is_alive(), "a pending read outlived close"
    finally:
        if rebuild is not None:
            gate.release.set()
        if not closed:
            store.close()
    # test-contract: seam close cancels the rebuild before it installs a sidecar
    assert rebuild is not None and not rebuild.is_alive()
    assert results == {"search": (), "page": None}
    assert not (tmp_path / "s" / _STAGING).exists()



def test_slow_derived_history_update_does_not_hold_the_append_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ZETA-270: a slow sidecar/status update must not block other appenders."""
    store = ConversationStore(tmp_path, session_id="s")
    entered, release = threading.Event(), threading.Event()
    update = history_status.update

    def gated(connection: sqlite3.Connection, current: object, entries: object) -> object:
        entries = tuple(entries)  # type: ignore[arg-type]
        if "slow index" in repr(entries):
            entered.set()
            assert release.wait(10), "derived update gate was never released"
        return update(connection, current, entries)

    # test-contract: seam gate the derived status update of one commit
    monkeypatch.setattr(history_status, "update", gated)
    outcome: dict[str, object] = {}

    def owner() -> None:
        try:
            store.bind_owner_thread()
            store.append_message(_user("first"))
            store.append_message(_user("slow index"))
            outcome["seq"] = store.branch_refs()[-1].seq
            outcome["digest"] = store._entry_prefix_digest.hex()
            outcome["available"] = store._history_index.available
            outcome["projection"] = store._history_index.status_projection
        except BaseException as exc:  # noqa: BLE001 - reported below
            outcome["error"] = exc
        finally:
            store.close()

    thread = threading.Thread(target=owner)
    thread.start()
    try:
        assert entered.wait(10), "the derived history update never started"
        # The row is durable before the derived update starts, so the lock must
        # already be free: a non-blocking take, no waiting.
        with open(store.lock_path, "r+") as probe:
            try:
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pytest.fail("append lock stayed held while the derived history update ran")
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive(), "owner thread did not finish"
    assert "error" not in outcome, outcome.get("error")
    assert outcome["available"] is True
    with sqlite3.connect(tmp_path / "s" / _SIDECAR) as connection:
        assert connection.execute("SELECT MAX(seq) FROM entries").fetchone()[0] == outcome["seq"]
        stored = history_status.stored_facts(connection)
        assert stored is not None and stored["prefix_digest"] == outcome["digest"]
        assert history_status.load(connection) == outcome["projection"]


def _gated_update_after_unlock(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> tuple[threading.Event, threading.Event]:
    """Hold the deferred update of the commit that carries ``text`` before it runs."""
    entered, release = threading.Event(), threading.Event()
    original = HistoryIndex.update_after_unlock

    def gated(index: HistoryIndex, *args: object, **kwargs: object) -> object:
        if text in repr(args):
            entered.set()
            assert release.wait(10), "update gate was never released"
        return original(index, *args, **kwargs)

    # test-contract: seam gate one commit's deferred derived update
    monkeypatch.setattr(HistoryIndex, "update_after_unlock", gated)
    return entered, release


def test_stale_deferred_update_never_rewinds_the_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit that lands between an update's commit and its run wins."""
    first = ConversationStore(tmp_path, session_id="s")
    first.append_message(_user("one"))
    entered, release = _gated_update_after_unlock(monkeypatch, "slow index")
    failure: list[BaseException] = []

    def slow() -> None:
        try:
            first.append_message(_user("slow index"))
        except BaseException as exc:  # noqa: BLE001 - reported below
            failure.append(exc)

    thread = threading.Thread(target=slow)
    thread.start()
    second = None
    try:
        assert entered.wait(10), "the deferred update never started"
        second = ConversationStore(tmp_path, session_id="s", _must_exist=True)
        second.append_message(_user("later"))
        assert second._history_index.available
        digest = second._entry_prefix_digest.hex()
    finally:
        release.set()
        thread.join(10)
        if second is not None:
            second.close()
        first.close()
    assert not thread.is_alive() and not failure, failure
    with sqlite3.connect(tmp_path / "s" / _SIDECAR) as connection:
        assert connection.execute("SELECT MAX(seq) FROM entries").fetchone()[0] == 3
        stored = history_status.stored_facts(connection)
        assert stored is not None and stored["prefix_digest"] == digest, (
            "a stale deferred update rewound the sidecar"
        )


def test_mark_during_deferred_update_keeps_the_index_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loop append's lock-free mark during an update is never overwritten."""
    store = ConversationStore(tmp_path, session_id="s")
    store.append_message(_user("one"))
    entered, release = threading.Event(), threading.Event()
    update = history_status.update

    def gated(connection: sqlite3.Connection, current: object, entries: object) -> object:
        entries = tuple(entries)  # type: ignore[arg-type]
        if "slow index" in repr(entries):
            entered.set()
            assert release.wait(10), "derived update gate was never released"
        return update(connection, current, entries)

    # test-contract: seam gate the derived status update of one commit
    monkeypatch.setattr(history_status, "update", gated)
    failure: list[BaseException] = []

    def slow() -> None:
        try:
            store.append_message(_user("slow index"))
        except BaseException as exc:  # noqa: BLE001 - reported below
            failure.append(exc)

    thread = threading.Thread(target=slow)
    thread.start()
    try:
        assert entered.wait(10), "the derived update never started"
        # What an on-loop append does: mark without the index lock.
        store._history_index._mark_unavailable()
    finally:
        release.set()
        thread.join(10)
    try:
        assert not thread.is_alive() and not failure, failure
        assert not store._history_index.available, "a raced update left stale facts available"
    finally:
        store.close()


def test_search_finds_rows_when_appends_race_the_reader_catch_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search during sustained on-loop appends still finds the row, not '()'."""
    store = ConversationStore(tmp_path, session_id="s")
    try:
        store.append_message(_user("needle"))
        store.append_message(_user("hay"))
        catch_up = HistoryIndex._catch_up_unlocked
        locked_catch_ups: list[bool] = []

        def racing(index: HistoryIndex, *args: object) -> bool:
            done = catch_up(index, *args)
            # An on-loop append marks the index whenever it can take .lock.
            with open(store.lock_path, "r+") as probe:
                try:
                    fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    locked_catch_ups.append(done)
                    return done
                fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            index._mark_unavailable()
            return done

        # test-contract: seam race an on-loop append against the reader catch-up
        monkeypatch.setattr(HistoryIndex, "_catch_up_unlocked", racing)
        store._history_index._mark_unavailable()
        hits = store.tui_history_search("needle")
        assert [hit[0] for hit in hits] == [store.branch_refs()[0].id], hits
        assert locked_catch_ups, "no catch-up ran while .lock was held"
    finally:
        store.close()


def test_search_result_stands_when_rows_append_during_the_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows appended on the loop while a search reads the sidecar do not void
    its result: the sidecar is a prefix of the log, so the hits stand."""
    store = ConversationStore(tmp_path, session_id="s")
    try:
        store.append_message(_user("needle"))
        store.append_message(_user("hay"))
        search = _row_history.search

        async def run() -> tuple[tuple[str, int], ...]:
            store.bind_owner_thread()
            loop = asyncio.get_running_loop()

            def appending_search(*args: object) -> object:
                appended = threading.Event()

                def append() -> None:
                    store.append_message(_user("hay"))
                    appended.set()

                loop.call_soon_threadsafe(append)
                assert appended.wait(10), "the on-loop append did not run"
                return search(*args)

            # test-contract: seam an on-loop append lands during every sidecar search
            monkeypatch.setattr(_row_history, "search", appending_search)
            return await asyncio.wait_for(
                loop.run_in_executor(None, store.tui_history_search, "needle"), 10
            )

        hits = asyncio.run(run())
        assert [hit[0] for hit in hits] == [store.branch_refs()[0].id], hits
    finally:
        store.close()


def test_commit_after_another_writer_catches_up_the_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit whose delta does not follow the sidecar catches up, not rebuilds."""
    first = ConversationStore(tmp_path, session_id="s")
    second = ConversationStore(tmp_path, session_id="s", _must_exist=True)
    try:
        first.append_message(_user("one"))
        # Another writer whose own update never ran (as if another process).
        # test-contract: seam leave the sidecar one row behind the log
        monkeypatch.setattr(second._history_index, "update_after_unlock", lambda *a, **k: None)
        second.append_message(_user("other"))
        assert first._history_index.available

        def no_rebuild(*args: object, **kwargs: object) -> None:
            raise AssertionError("fell back to a full rebuild")

        # test-contract: seam the suffix catch-up must suffice
        monkeypatch.setattr(HistoryIndex, "_sync_unlocked", no_rebuild)
        first.append_message(_user("three"))
        assert first._history_index.available
        digest = first._entry_prefix_digest.hex()
    finally:
        second.close()
        first.close()
    with sqlite3.connect(tmp_path / "s" / _SIDECAR) as connection:
        assert connection.execute("SELECT MAX(seq) FROM entries").fetchone()[0] == 3
        stored = history_status.stored_facts(connection)
        assert stored is not None and stored["prefix_digest"] == digest



def test_resume_ack_without_registrations_extends_history_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with ConversationStore(tmp_path, session_id="s") as store:
        store.append_message(_user("before resume"))
        card = seed_completion(
            store, "root:1", child_session_path=str(tmp_path / "child"),
            description="worker", status="completed", text="child done",
        )
        index_path = store.session_dir / _SIDECAR
    index_path.unlink()

    rebuilds = 0
    original = HistoryIndex._rebuild

    def count_rebuild(index: HistoryIndex, *args: object) -> None:
        nonlocal rebuilds
        rebuilds += 1
        original(index, *args)

    # test-contract: seam observe whole index passes, not elapsed time
    monkeypatch.setattr(HistoryIndex, "_rebuild", count_rebuild)
    with ConversationStore(tmp_path, session_id="s", _must_exist=True) as resumed:
        assert rebuilds == 1
        resumed.append_many([("notification_ack", {"notification_id": card.id})])
        last = resumed.append_message(_user("after resume"))
        assert rebuilds == 1, "ack and user append must extend the rebuilt index"
        assert resumed._history_index.available
        with sqlite3.connect(resumed.session_dir / _SIDECAR) as connection:
            stored = history_status.stored_facts(connection)
            assert stored is not None and stored["last_seq"] == last.seq
            assert stored["prefix_digest"] == resumed._entry_prefix_digest.hex()


def test_successful_ack_index_work_does_not_scan_history(tmp_path, monkeypatch):
    class CountedRefs(list):
        visits = 0

        def __iter__(self):
            for ref in super().__iter__():
                self.visits += 1
                yield ref

        def __getitem__(self, index):
            result = super().__getitem__(index)
            self.visits += len(result) if isinstance(index, slice) else 1
            return result

    sql = []
    connect = HistoryIndex._connection

    def trace_connection(index, **kwargs):
        db = connect(index, **kwargs)
        db.set_trace_callback(sql.append)
        return db

    def work(size):
        with ConversationStore(tmp_path, session_id=f"s-{size}") as store:
            store.append_many([("message", {"message": _user("prefix").to_dict()})] * size)
            card = seed_completion(
                store, "root:1", child_session_path=str(tmp_path / "child"),
                description="worker", status="completed", text="child done",
            )
            index_path = store.session_dir / _SIDECAR
        index_path.unlink()
        with ConversationStore(tmp_path, session_id=f"s-{size}", _must_exist=True) as store:
            refs = CountedRefs(store._resident_rows.rows)
            # test-contract: seam count actual physical refs touched and trace SQLite writes
            with monkeypatch.context() as patch:
                patch.setattr(store._resident_rows, "rows", refs)
                # test-contract: seam record SQL issued by the live ack
                patch.setattr(HistoryIndex, "_connection", trace_connection)
                sql.clear()
                (ack,) = store.append_many([("notification_ack", {"notification_id": card.id})])
            # test-contract: durability sidecar must be available immediately after ack
            assert store._history_index.available
            assert any(s.startswith("INSERT INTO entries(") and ack.id in s for s in sql)
            assert not any(s.startswith("CREATE TABLE") for s in sql), "ack must not rebuild or catch up"
            return refs.visits, len(sql), tuple(s for s in sql if "COUNT(*) FROM entries" in s)

    small, large = work(100), work(10_000)
    assert small[:2] == large[:2], "ack ref visits and SQL statement count must not grow with history"
    assert small[0] <= 10, "ack must touch only a bounded number of refs"
    assert not small[2] and not large[2], "ack must not run a full SQL row count"


async def test_wake_turn_after_warm_open_does_not_rebuild_history_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A root that resumes with only plain messages opens from the warm sidecar.
    with ConversationStore(tmp_path, session_id="s") as store:
        store.append_many([("message", {"message": _user(f"m{i}").to_dict()}) for i in range(40)])
    with ConversationStore(tmp_path, session_id="s", _must_exist=True) as store:
        assert join_history_index(store)

    rebuilds = 0
    original = HistoryIndex._rebuild

    def count_rebuild(index: HistoryIndex, *args: object) -> None:
        nonlocal rebuilds
        rebuilds += 1
        original(index, *args)

    # test-contract: seam observe whole index passes, not elapsed time
    monkeypatch.setattr(HistoryIndex, "_rebuild", count_rebuild)
    resumed = await asyncio.to_thread(ConversationStore, tmp_path, session_id="s", _must_exist=True)
    try:
        await resumed.append_message_async(_user("before the wake"))
        assert resumed._history_index.available
        opened = rebuilds
        # The wake turn: child notifications arrive, the turn acks them, then
        # the assistant reply lands.
        cards = [
            await asyncio.to_thread(
                seed_completion, resumed, f"root:{k}", child_session_path=str(tmp_path / f"c{k}"),
                description="worker", status="completed", text="child done",
            )
            for k in range(3)
        ]
        await asyncio.to_thread(
            resumed._acknowledge_staged_delivery, None, tuple(card.id for card in cards)
        )
        await resumed.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("reply")]))
        assert rebuilds == opened, "a wake turn must extend the history index, not rebuild it"
        assert resumed._history_index.available
    finally:
        await asyncio.to_thread(resumed.close)
