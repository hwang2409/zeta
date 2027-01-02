"""Index-only observer reads refill a missing or stale history index of a closed session."""

import asyncio
import fcntl
import json
import os
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.attention_decisions import owner_state
from zeta.core import session_execution
from zeta.core.session_execution import (
    OwnerHint,
    SessionExecutionLease,
    SessionOwnedError,
)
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


_OPEN_PROBE = """
import sys
from zeta.core.session_execution import SessionOwnedError
from zeta.core.store import ConversationStore
print("ready", flush=True)
try:
    store = ConversationStore(sys.argv[1], session_id=sys.argv[2], _must_exist=True)
except SessionOwnedError as exc:
    print("owned", exc.owner_surface)
else:
    try:
        print("open", store._history_index.available, len(store.branch_refs()))
    finally:
        store.close()
"""


def _open_in_another_process(root: Path) -> str:
    result = subprocess.run(
        [sys.executable, "-c", _OPEN_PROBE, str(root), _SID],
        capture_output=True, text=True, timeout=hang_guard(60), check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().removeprefix("ready").strip()


def test_writable_open_from_another_process_waits_out_the_refill(
    closed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = closed / _SID / _INDEX
    os.unlink(index)
    parked = threading.Event()
    release = threading.Event()
    original_rebuild = HistoryIndex._rebuild

    def parked_rebuild(index: HistoryIndex, *args: object) -> None:
        # Runs inside the refill's writable open: lease and .lock held.
        parked.set()
        assert release.wait(hang_guard(30)), "rebuild gate was never released"
        original_rebuild(index, *args)

    # test-contract: seam park the refill inside the writer rebuild
    monkeypatch.setattr(HistoryIndex, "_rebuild", parked_rebuild)
    observer = _observer(closed)
    results: dict[str, object] = {}

    def refill() -> None:
        results["refilled"] = _history_rebuild.refill_observer_index(observer)

    refiller = threading.Thread(target=refill)
    try:
        refiller.start()
        assert parked.wait(hang_guard(10)), "refill never reached the writer rebuild"
        # Another process opens the closed session mid-refill: it waits the
        # refill out and opens, instead of reporting an active owner.
        probe = subprocess.Popen(
            [sys.executable, "-c", _OPEN_PROBE, str(closed), _SID],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            assert probe.stdout.readline().strip() == "ready"
            # test-contract: latency the refill outlasts the probe's first try
            time.sleep(0.5)
            release.set()
            out, err = probe.communicate(timeout=hang_guard(60))
        finally:
            if probe.poll() is None:
                probe.kill()
                probe.communicate()
        assert probe.returncode == 0, err
        assert out.strip() == "open True 36"
        refiller.join(hang_guard(30))
        assert not refiller.is_alive()
        assert results["refilled"] is True
    finally:
        release.set()
        refiller.join(hang_guard(30))
        observer.close()
    inode = index.stat().st_ino
    assert (closed / _SID / "runtime.lease").read_bytes() == b""
    assert _open_in_another_process(closed) == "open True 36"
    assert index.stat().st_ino == inode
    _append_turns(closed, 100, 1)
    writer = ConversationStore(closed, session_id=_SID, _must_exist=True)
    try:
        seqs = [writer.entry(ref).seq for ref in writer._resident_rows.rows]
    finally:
        writer.close()
    assert len(set(seqs)) == len(seqs) == 39


def test_current_index_is_never_replaced(closed: Path) -> None:
    index = closed / _SID / _INDEX
    inode = index.stat().st_ino
    current = _stored_facts(index)
    observer = _observer(closed)
    try:
        _history_rebuild.refill_observer_index(observer)
    finally:
        observer.close()
    assert index.stat().st_ino == inode
    assert _stored_facts(index) == current
    assert _leftovers(closed / _SID) == []


def test_log_growth_after_the_snapshot_sends_no_writer(closed: Path) -> None:
    os.unlink(closed / _SID / _INDEX)
    observer = _observer(closed)
    try:
        # A writer opens, appends, and closes after the observer's snapshot.
        _append_turns(closed, 100, 1)
        os.unlink(closed / _SID / _INDEX)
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


def test_external_owner_lease_refuses_the_refill(closed: Path) -> None:
    os.unlink(closed / _SID / _INDEX)
    observer = _observer(closed)
    # Another open file description holds runtime.lease, as another process would.
    fd = os.open(closed / _SID / "runtime.lease", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert _history_rebuild.refill_observer_index(observer) is False
    finally:
        os.close(fd)
        observer.close()
    assert not (closed / _SID / _INDEX).exists()
    assert _leftovers(closed / _SID) == []


@pytest.mark.parametrize("stale", ["facts", "schema"])
def test_stale_index_of_a_closed_session_is_replaced(closed: Path, stale: str) -> None:
    index = closed / _SID / _INDEX
    current = f'"schema_version":{HistoryIndex.SCHEMA_VERSION}'
    if stale == "facts":
        old = index.read_bytes()
        _append_turns(closed, 100, 2)
        index.write_bytes(old)
    else:
        with closing(sqlite3.connect(index)) as connection, connection:
            facts = _stored_facts(index)
            connection.execute(
                "UPDATE meta SET value=? WHERE key='facts'",
                (facts.replace(current, f'"schema_version":{HistoryIndex.SCHEMA_VERSION - 1}'),),
            )
        assert f'"schema_version":{HistoryIndex.SCHEMA_VERSION - 1}' in _stored_facts(index)
    stale_facts = _stored_facts(index)

    pages = _observer_pages(closed)
    assert all(page is not None for page in pages)
    assert _stored_facts(index) != stale_facts
    assert current in _stored_facts(index)
    if stale == "facts":
        assert "needle 101" in repr(pages[1].groups)


def test_plain_observer_open_writes_nothing(closed: Path) -> None:
    directory = closed / _SID
    os.unlink(directory / _INDEX)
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


def _hold_lease(directory: Path, record: dict[str, object] | None) -> int:
    """Hold runtime.lease from another open file description, as another process would."""
    fd = os.open(directory / "runtime.lease", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if record is not None:
        os.write(fd, json.dumps(record).encode())
    return fd


def _release_lease(fd: int) -> None:
    # As SessionExecutionLease.close: truncate the record, then unlock.
    os.ftruncate(fd, 0)
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)


def _record(*, refill: bool) -> dict[str, object]:
    record: dict[str, object] = {
        "execution_epoch": "e" * 32, "pid": os.getpid(), "process_start": None, "surface": "serve",
    }
    if refill:
        record["refill"] = True
    return record


def _acquire(directory: Path, owner: OwnerHint | None = None) -> SessionExecutionLease:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return SessionExecutionLease.acquire(
            fd, session_id=_SID, owner=owner or OwnerHint("tui")
        )
    finally:
        os.close(fd)


def test_off_loop_open_waits_for_a_refill_owner(
    closed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = closed / _SID
    holder = _hold_lease(directory, _record(refill=True))
    waits: list[str | None] = []
    original = session_execution._wait_for_refill

    def refill_ends_while_waiting(fd: int, epoch: str | None, deadline: float) -> None:
        waits.append(epoch)
        if len(waits) == 1:
            _release_lease(holder)
        original(fd, epoch, deadline)

    # test-contract: seam end the refill while the opener waits
    monkeypatch.setattr(session_execution, "_wait_for_refill", refill_ends_while_waiting)
    lease = _acquire(directory)
    lease.close()
    assert waits == ["e" * 32]


@pytest.mark.parametrize("case", ["on-loop", "normal-owner", "refill-opener"])
def test_other_refusals_stay_immediate(
    closed: Path, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = closed / _SID
    holder = _hold_lease(directory, _record(refill=case != "normal-owner"))

    def never_waits(*args: object) -> None:
        raise AssertionError("this refusal must not wait")

    # test-contract: seam any wait for the owner fails the test
    monkeypatch.setattr(session_execution, "_wait_for_refill", never_waits)
    try:
        with pytest.raises(SessionOwnedError) as refused:
            if case == "on-loop":
                async def on_loop() -> None:
                    _acquire(directory)

                asyncio.run(on_loop())
            elif case == "refill-opener":
                _acquire(directory, OwnerHint("serve", refill=True))
            else:
                _acquire(directory)
        assert refused.value.owner_surface == "serve"
    finally:
        _release_lease(holder)


def test_attention_owner_probe_sees_a_refill_as_not_live(tmp_path: Path) -> None:
    directory = tmp_path / "sessions" / _SID
    directory.mkdir(parents=True)
    for refill, expected in ((True, None), (False, "external")):
        holder = _hold_lease(directory, _record(refill=refill))
        try:
            assert owner_state(tmp_path, _SID) == expected
        finally:
            _release_lease(holder)
