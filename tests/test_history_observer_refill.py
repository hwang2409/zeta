"""Index-only observer reads refill a missing or stale history index of a closed session."""

import fcntl
import json
import os
import sqlite3
import stat
import threading
from contextlib import closing
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.core.store import ConversationStore, _history_rebuild
from zeta.core.store._history_index import HistoryIndex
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

pytestmark = pytest.mark.platform

_SID = "closed"
_INDEX = "history-index.sqlite3"
_PAGES = ({"offset": 0}, {"backward": True, "before": None}, {"offset": 3})


def _user(text: str) -> Message:
    return with_message_origin(Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER)


def _append_turns(root: Path, first: int, count: int) -> None:
    store = ConversationStore(root, session_id=_SID, _must_exist=first > 0)
    try:
        for turn in range(first, first + count):
            call = ToolCall(f"call-{turn}", "read", {"path": f"f{turn}"})
            store.append_message(_user(f"needle {turn}"))
            store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
            store.append_message(
                Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult(call.id, "body"))
            )
    finally:
        store.close()


def _observer(root: Path) -> ConversationStore:
    return ConversationStore(
        root, session_id=_SID, _read_only=True, _observer_snapshot=True, _must_exist=True
    )


def _observer_pages(root: Path) -> tuple[object, ...]:
    observer = _observer(root)
    try:
        return tuple(observer.history_index_page(request) for request in _PAGES)
    finally:
        observer.close()


def _tables(path: Path) -> dict[str, list[tuple[object, ...]]]:
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as connection:
        names = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        return {
            name: sorted(connection.execute(f"SELECT * FROM {name}").fetchall(), key=repr)
            for name in names
        }


def _stored_facts(path: Path) -> str:
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as connection:
        return connection.execute("SELECT value FROM meta WHERE key='facts'").fetchone()[0]


def _leftovers(directory: Path) -> list[str]:
    return sorted(
        name for name in os.listdir(directory)
        if name.startswith(_INDEX) and name != _INDEX
    )


@pytest.fixture
def closed(tmp_path: Path) -> Path:
    _append_turns(tmp_path, 0, 12)
    return tmp_path


def test_missing_index_is_refilled_like_a_writer_rebuild(closed: Path) -> None:
    index = closed / _SID / _INDEX
    expected = _observer_pages(closed)
    assert all(page is not None for page in expected)
    os.unlink(index)

    assert _observer_pages(closed) == expected
    refilled = _tables(index)
    assert stat.S_IMODE(index.stat().st_mode) == 0o600
    assert _leftovers(closed / _SID) == []

    os.unlink(index)
    writer = ConversationStore(closed, session_id=_SID, _must_exist=True)
    try:
        assert writer._history_index.available
    finally:
        writer.close()
    assert _tables(index) == refilled


def test_live_owner_keeps_the_index_to_itself(closed: Path) -> None:
    owner = ConversationStore(closed, session_id=_SID, _must_exist=True)
    try:
        before = tuple(owner.history_index_page(request) for request in _PAGES)
        os.unlink(closed / _SID / _INDEX)
        owner._history_index._mark_unavailable()
        observer = _observer(closed)
        try:
            assert observer.history_index_page({"offset": 0}) is None
        finally:
            observer.close()
        assert not (closed / _SID / _INDEX).exists()
        assert _leftovers(closed / _SID) == []
        assert tuple(owner.history_index_page(request) for request in _PAGES) == before
    finally:
        owner.close()


def test_owner_open_waits_at_lock_and_adopts_the_installed_index(
    closed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.unlink(closed / _SID / _INDEX)
    parked = threading.Event()
    release = threading.Event()
    original_serves = HistoryIndex.serves

    def parked_serves(index: HistoryIndex, facts: object) -> bool:
        # Runs under .lock, after the second owner probe.
        parked.set()
        assert release.wait(hang_guard(10)), "install gate was never released"
        return original_serves(index, facts)

    rebuilds: list[str] = []
    original_rebuild = HistoryIndex._rebuild

    def counted_rebuild(index: HistoryIndex, *args: object) -> None:
        rebuilds.append(threading.current_thread().name)
        original_rebuild(index, *args)

    leased = threading.Event()
    original_lease = ConversationStore._open_execution_lease

    def signalled_lease(store: ConversationStore, *args: object) -> object:
        lease = original_lease(store, *args)
        leased.set()
        return lease

    # test-contract: seam park the refill inside its install window
    monkeypatch.setattr(HistoryIndex, "serves", parked_serves)
    # test-contract: seam count sidecar rebuilds by the owner open
    monkeypatch.setattr(HistoryIndex, "_rebuild", counted_rebuild)
    # test-contract: seam know when the owner holds its lease and heads for .lock
    monkeypatch.setattr(ConversationStore, "_open_execution_lease", signalled_lease)
    observer = _observer(closed)
    results: dict[str, object] = {}

    def refill() -> None:
        results["installed"] = _history_rebuild.refill_observer_index(observer)

    def open_owner() -> None:
        try:
            results["owner"] = ConversationStore(closed, session_id=_SID, _must_exist=True)
        except BaseException as exc:  # noqa: BLE001 -- reported by the assertion below
            results["owner"] = exc

    refiller = threading.Thread(target=refill)
    opener = threading.Thread(target=open_owner)
    try:
        refiller.start()
        assert parked.wait(hang_guard(10)), "refill never reached its install window"
        opener.start()
        assert leased.wait(hang_guard(10)), "owner never took its lease"
        # The owner holds its lease and now waits for .lock behind the install.
        assert opener.is_alive()
        release.set()
        refiller.join(hang_guard(10))
        opener.join(hang_guard(10))
        assert not refiller.is_alive() and not opener.is_alive()
        assert results["installed"] is True
        owner = results["owner"]
        assert isinstance(owner, ConversationStore), owner
        try:
            assert owner._history_index.available
            assert rebuilds == []
        finally:
            owner.close()
    finally:
        release.set()
        refiller.join(hang_guard(10))
        opener.join(hang_guard(10))
        observer.close()


def test_current_index_is_never_replaced(closed: Path) -> None:
    index = closed / _SID / _INDEX
    inode = index.stat().st_ino
    observer = _observer(closed)
    try:
        assert _history_rebuild.refill_observer_index(observer) is False
    finally:
        observer.close()
    assert index.stat().st_ino == inode
    assert _leftovers(closed / _SID) == []


def test_log_growth_during_the_build_discards_it(
    closed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.unlink(closed / _SID / _INDEX)
    original = HistoryIndex.build_detached

    def build_then_append(index: HistoryIndex, *args: object) -> str:
        name = original(index, *args)
        # A writer opens, appends, and closes while the build was outside .lock.
        _append_turns(closed, 100, 1)
        os.unlink(closed / _SID / _INDEX)
        return name

    # test-contract: seam race an append against the unlocked build
    monkeypatch.setattr(HistoryIndex, "build_detached", build_then_append)
    observer = _observer(closed)
    try:
        assert _history_rebuild.refill_observer_index(observer) is False
    finally:
        observer.close()
    assert not (closed / _SID / _INDEX).exists()
    assert _leftovers(closed / _SID) == []


def test_writer_append_after_the_observer_snapshot_keeps_the_current_index(
    closed: Path,
) -> None:
    index = closed / _SID / _INDEX
    observer = _observer(closed)
    try:
        # A short-lived writer appends one turn and closes after the snapshot.
        _append_turns(closed, 100, 1)
        inode = index.stat().st_ino
        current = _stored_facts(index)
        assert json.loads(current)["last_seq"] == 39
        page = observer.history_index_page({"backward": True, "before": None})
    finally:
        observer.close()
    assert index.stat().st_ino == inode
    assert _stored_facts(index) == current
    assert page is None
    assert _leftovers(closed / _SID) == []
    writer = ConversationStore(closed, session_id=_SID, _must_exist=True)
    try:
        seqs = [writer.entry(ref).seq for ref in writer._resident_rows.rows]
        assert len(seqs) == 39
        writer.append_message(_user("after"))
        seqs = [writer.entry(ref).seq for ref in writer._resident_rows.rows]
    finally:
        writer.close()
    assert len(set(seqs)) == len(seqs) == 40


def test_owner_lease_taken_during_the_build_blocks_the_install(
    closed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.unlink(closed / _SID / _INDEX)
    original = HistoryIndex.build_detached
    held: list[int] = []

    def build_then_lease(index: HistoryIndex, *args: object) -> str:
        name = original(index, *args)
        # An owner takes runtime.lease after the first probe, before .lock.
        fd = os.open(closed / _SID / "runtime.lease", os.O_RDWR | os.O_CREAT, 0o600)
        held.append(fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return name

    # test-contract: seam start an owner between the two owner probes
    monkeypatch.setattr(HistoryIndex, "build_detached", build_then_lease)
    observer = _observer(closed)
    try:
        assert _history_rebuild.refill_observer_index(observer) is False
    finally:
        observer.close()
        for fd in held:
            os.close(fd)
    assert held
    assert not (closed / _SID / _INDEX).exists()
    assert _leftovers(closed / _SID) == []


@pytest.mark.parametrize("stale", ["facts", "schema"])
def test_stale_index_of_a_closed_session_is_replaced(closed: Path, stale: str) -> None:
    index = closed / _SID / _INDEX
    if stale == "facts":
        old = index.read_bytes()
        _append_turns(closed, 100, 2)
        index.write_bytes(old)
    else:
        with closing(sqlite3.connect(index)) as connection, connection:
            facts = _stored_facts(index)
            connection.execute(
                "UPDATE meta SET value=? WHERE key='facts'",
                (facts.replace('"schema_version":16', '"schema_version":15'),),
            )
        assert '"schema_version":15' in _stored_facts(index)
    stale_facts = _stored_facts(index)

    pages = _observer_pages(closed)
    assert all(page is not None for page in pages)
    assert _stored_facts(index) != stale_facts
    assert '"schema_version":16' in _stored_facts(index)
    if stale == "facts":
        assert "needle 101" in repr(pages[1].groups)


def test_plain_observer_open_writes_nothing_and_staging_leftovers_are_ignored(
    closed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = closed / _SID
    os.unlink(directory / _INDEX)
    leftover = directory / f"{_INDEX}.observer-0123abcd"
    leftover.write_bytes(b"not a sqlite database")
    before = sorted(os.listdir(directory))
    for snapshot in (False, True):
        observer = ConversationStore(
            closed, session_id=_SID, _read_only=True, _observer_snapshot=snapshot, _must_exist=True
        )
        try:
            assert len(observer.branch_refs()) == 36
        finally:
            observer.close()
    assert sorted(os.listdir(directory)) == before

    modes: list[int] = []
    original = HistoryIndex.install_detached

    def checked_install(index: HistoryIndex, name: str) -> None:
        modes.append(stat.S_IMODE(os.stat(name, dir_fd=index._directory_fd).st_mode))
        original(index, name)

    # test-contract: seam observe the private staging file before install
    monkeypatch.setattr(HistoryIndex, "install_detached", checked_install)
    assert all(page is not None for page in _observer_pages(closed))
    assert modes == [0o600]
    assert leftover.read_bytes() == b"not a sqlite database"
    assert _leftovers(directory) == [leftover.name]
