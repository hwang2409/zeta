from __future__ import annotations

import asyncio
import io
import json
import multiprocessing
import os
import queue
import random
import selectors
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from contextlib import closing
from pathlib import Path

import pytest

import zeta.transcript_search.index as index_module
import zeta.transcript_search.refresh as refresh_module
import zeta.transcript_search.source as source_module
from tests.support.branch_reads import branch_entries
from tests.support.owned import await_or_fail
from tests.support.processes import SPAWN_DEADLINE_SECONDS, reap_process, wait_readable
from zeta.cli.main import build_parser
from zeta.cli.project import run as run_project
from zeta.core.session import SessionManager
from zeta.project_registry import ProjectRegistry
from zeta.transcript_search.index import (
    SANITIZER_VERSION,
    TranscriptIndex,
    TranscriptIndexUnavailable,
    TranscriptSource,
)
from zeta.transcript_search.refresh import (
    refresh_transcript_index,
    transcript_index_refresh_failure,
)

PROJECT_A = "p_" + "a" * 32
PROJECT_B = "p_" + "b" * 32
V4_REVISION = "9b8b7ea4c2e6873c22ad2f365c66e717873a4cce"


def _row(seq: int, role: str, text: str, *, state: str | None = None) -> dict:
    metadata = {"zeta.origin": "user", "origin": "human"} if role == "user" else {}
    if state is not None:
        metadata["response_state"] = state
    return {
        "seq": seq,
        "id": f"r-{seq}",
        "parent_id": f"r-{seq - 1}" if seq > 1 else None,
        "lane": "main",
        "type": "message",
        "data": {
            "message": {
                "role": role,
                "content": [{"type": "text", "text": text}],
                "metadata": metadata,
            }
        },
    }


def _source(root: Path, session_id: str, rows: list[dict]) -> TranscriptSource:
    session = root / session_id
    session.mkdir(parents=True)
    (session / "conversation.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return TranscriptSource(session_id, session)


def _result_ids(index: TranscriptIndex, query: str) -> list[str]:
    return [hit.unit_id for hit in index.search(query, limit=20)]


def _write_rows(source: TranscriptSource, rows: list[dict]) -> None:
    source.conversation_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _linked_source(
    registry: ProjectRegistry, project_id: str, root: Path, session_id: str, text: str
) -> TranscriptSource:
    source = _source(
        root / "sessions",
        session_id,
        [_row(1, "user", text), _row(2, "assistant", "answer", state="completed")],
    )
    (source.session_dir / "meta.json").write_text(
        json.dumps({"project_id": project_id}), encoding="utf-8"
    )
    registry.record_session(
        project_id, session_id=session_id, transcript_path=str(source.session_dir)
    )
    return source


def _age_sanitizer(index: TranscriptIndex) -> None:
    with closing(sqlite3.connect(index.path)) as connection:
        connection.execute(
            "UPDATE metadata SET value = ? WHERE key = 'sanitizer_version'",
            (str(SANITIZER_VERSION - 1),),
        )
        connection.commit()


def _construct_index_process(child_index: int, project_dir: str, start, results) -> None:
    results.put((child_index, "ready", None))
    try:
        assert start.wait(60), "timed out waiting 60s for the parent start signal"
        TranscriptIndex(Path(project_dir), PROJECT_A)
    except BaseException:  # noqa: BLE001 - child must report every failure
        results.put((child_index, "error", traceback.format_exc()))
    else:
        results.put((child_index, "ok", None))


def _append_index_process(
    child_index: int,
    project_dir: str,
    session_dir: str,
    session_id: str,
    start,
    results,
) -> None:
    results.put((child_index, "ready", None))
    try:
        assert start.wait(60), "timed out waiting 60s for the parent start signal"
        index = TranscriptIndex(Path(project_dir), PROJECT_A)
        index.append(TranscriptSource(session_id, Path(session_dir)))
    except BaseException:  # noqa: BLE001 - child must report every failure
        results.put((child_index, "error", traceback.format_exc()))
    else:
        results.put((child_index, "ok", None))


def _open_project_index_process(
    child_index: int,
    projects_root: str,
    project_id: str,
    start,
    results,
) -> None:
    results.put((child_index, "ready", None))
    try:
        assert start.wait(60), "timed out waiting 60s for the parent start signal"
        registry = ProjectRegistry(Path(projects_root))
        index_module.open_project_index(registry, project_id)
    except BaseException:  # noqa: BLE001 - child must report every failure
        results.put((child_index, "error", traceback.format_exc()))
    else:
        results.put((child_index, "ok", None))


def _await_phase(children, results, phase: str, deadline: float) -> dict[int, tuple[str, object]]:
    messages: dict[int, tuple[str, object]] = {}
    while len(messages) < len(children):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return messages
        try:
            child_index, message_phase, payload = results.get(
                timeout=min(0.1, remaining)
            )
        except queue.Empty:
            for child_index, child in enumerate(children):
                child.is_alive()
                if child_index not in messages and child.exitcode not in (None, 0):
                    raise AssertionError(
                        f"child {child_index} exited before {phase}: "
                        f"exitcode={child.exitcode}"
                    )
            continue
        assert message_phase == phase or (
            phase == "ok" and message_phase == "error"
        ), f"child {child_index} reported {message_phase!r}, expected {phase!r}"
        messages[child_index] = (message_phase, payload)
    return messages


def _diagnostic_process(child_index: int, start, results) -> None:
    results.put((child_index, "ready", None))
    start.wait(60)
    try:
        if child_index == 3:
            raise RuntimeError("child 3 mutation")
    except BaseException:  # noqa: BLE001 - child must report every failure
        results.put((child_index, "error", traceback.format_exc()))
    else:
        results.put((child_index, "ok", None))


def _exit_before_ready_process(child_index: int, start, results) -> None:
    if child_index == 2:
        os._exit(7)
    results.put((child_index, "ready", None))
    start.wait(60)
    results.put((child_index, "ok", None))


def _run_index_processes(target, arguments: list[tuple]) -> list[str | None]:
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    results = context.Queue()
    processes = [
        context.Process(target=target, args=(index, *items, start, results))
        for index, items in enumerate(arguments)
    ]
    messages: dict[int, tuple[str, object]] = {}

    def diagnostics() -> str:
        return "\n".join(
            f"child {number}: exitcode={process.exitcode}, "
            f"last_phase={messages.get(number, (None, None))[0]!r}, "
            f"traceback={messages.get(number, (None, None))[1]!r}"
            for number, process in enumerate(processes)
        )

    try:
        for process in processes:
            process.start()

        messages.update(
            _await_phase(
                processes,
                results,
                "ready",
                time.monotonic() + 60,
            )
        )
        assert len(messages) == len(processes), (
            "timed out waiting 60s for all children to report ready;\n"
            + diagnostics()
        )
        start.set()

        messages.update(
            _await_phase(
                processes,
                results,
                "ok",
                time.monotonic() + 60,
            )
        )
        assert len(messages) == len(processes), (
            "timed out waiting 60s for all children to finish;\n" + diagnostics()
        )
        for process in processes:
            process.join(60)
        assert all(message[0] == "ok" for message in messages.values()), diagnostics()
        assert all(process.exitcode == 0 for process in processes), diagnostics()
        return [None] * len(processes)
    finally:
        start.set()
        for process in processes:
            reap_process(process, timeout=60)


def test_process_diagnostics_keep_child_identity_and_traceback() -> None:
    with pytest.raises(AssertionError, match=r"child 3:.*child 3 mutation"):
        _run_index_processes(_diagnostic_process, [()] * 8)


def test_process_exit_before_ready_reports_exitcode() -> None:
    with pytest.raises(AssertionError, match=r"child 2 exited before ready: exitcode=7"):
        _run_index_processes(_exit_before_ready_process, [()] * 8)


def test_concurrent_processes_initialize_one_valid_database(tmp_path: Path) -> None:
    project_dir = tmp_path / "project"

    errors = _run_index_processes(
        _construct_index_process, [(str(project_dir),) for _ in range(8)]
    )

    assert errors == [None] * 8
    assert TranscriptIndex(project_dir, PROJECT_A).status().ready


def test_concurrent_processes_initialize_and_append_all_sessions(
    tmp_path: Path,
) -> None:
    sessions_dir = tmp_path / "sessions"
    sources = [
        _source(
            sessions_dir,
            f"session-{number}",
            [
                _row(1, "user", f"canary {number}"),
                _row(2, "assistant", "answer", state="completed"),
            ],
        )
        for number in range(8)
    ]

    errors = _run_index_processes(
        _append_index_process,
        [
            (str(tmp_path / "project"), str(source.session_dir), source.session_id)
            for source in sources
        ],
    )

    assert errors == [None] * 8
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    assert index.status().session_count == 8
    assert all(index.search(f"canary {number}") for number in range(8))


def test_rebuild_equals_incremental_append(tmp_path: Path) -> None:
    sources = [
        _source(
            tmp_path / "sessions",
            "one",
            [
                _row(1, "user", "alpha question"),
                _row(2, "assistant", "beta answer", state="completed"),
            ],
        ),
        _source(
            tmp_path / "sessions",
            "two",
            [
                _row(1, "user", "gamma question"),
                _row(2, "assistant", "delta answer", state="completed"),
            ],
        ),
    ]
    rebuilt = TranscriptIndex(tmp_path / "rebuilt", PROJECT_A)
    rebuilt.rebuild(sources)
    incremental = TranscriptIndex(tmp_path / "incremental", PROJECT_A)
    for source in sources:
        incremental.append(source)

    for query in ("alpha beta", "delta", "question"):
        assert _result_ids(rebuilt, query) == _result_ids(incremental, query)
    assert rebuilt.status().unit_count == incremental.status().unit_count == 2


def test_rebuild_skips_corrupt_session_and_names_it(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    good = _source(
        sessions,
        "good",
        [
            _row(1, "user", "healthy canary question"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    bad = _source(sessions, "bad", [_row(1, "user", "doomed")])
    # A newline-terminated invalid row after a valid one is the corruption that
    # blocked the whole project's rebuild on main with a raw "Expecting property
    # name".
    with bad.conversation_path.open("a", encoding="utf-8") as handle:
        handle.write("{not json}\n")
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)

    try:
        status = index.rebuild((bad, good))
    except index_module.TranscriptIndexError:
        status = None
    assert status is not None, "rebuild aborted instead of skipping the corrupt session"
    assert _result_ids(index, "canary"), "good session not searchable after rebuild"
    assert any("bad" in message for message in status.skipped)


def test_incremental_state_keeps_only_sanitized_search_evidence(tmp_path: Path) -> None:
    private_key = (
        "-----BEGIN PRIVATE KEY-----\n"
        "TOP_SECRET_KEY_MATERIAL\n"
        "-----END PRIVATE KEY-----"
    )
    user = _row(1, "user", private_key)
    assistant = _row(2, "assistant", "safe answer", state="completed")
    assistant["data"]["message"]["content"].insert(
        0, {"type": "thinking", "thinking": "PRIVATE_REASONING_MARKER"}
    )
    source = _source(tmp_path / "sessions", "one", [user, assistant])
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)

    index.append(source)

    with sqlite3.connect(index.path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        stored = "\n".join(
            row[0] for row in connection.execute("SELECT text FROM units")
        )
    indexed = "\n".join(hit.unit.text for hit in index.search("safe answer"))
    assert "source_rows" not in tables
    assert "TOP_SECRET_KEY_MATERIAL" not in stored
    assert "END PRIVATE KEY" not in stored
    assert "PRIVATE_REASONING_MARKER" not in stored
    assert "TOP_SECRET_KEY_MATERIAL" not in indexed
    assert "PRIVATE_REASONING_MARKER" not in indexed


def test_deletion_and_reassignment(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "moving canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    old = TranscriptIndex(tmp_path / "old", PROJECT_A)
    new = TranscriptIndex(tmp_path / "new", PROJECT_B)
    old.append(source)
    old.delete_session(source.session_id)
    new.append(source)
    assert old.search("moving canary") == ()
    assert new.search("moving canary")


def test_reindexed_tail_unit_leaves_no_ghost_hit_after_deletion(tmp_path: Path) -> None:
    report = {
        "seq": 2,
        "id": "r-2",
        "parent_id": "r-1",
        "lane": "main",
        "type": "notification",
        "data": {"kind": "agent_completion", "text": "ghostword report"},
    }
    rows = [_row(1, "user", "question"), report]
    first = _source(tmp_path / "sessions", "first", rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(first)
    # The open turn's tail re-renders the child report unit on the next append.
    _write_rows(first, [*rows, _row(3, "assistant", "answer", state="completed")])
    index.append(first)
    index.delete_session(first.session_id)
    index.append(
        _source(
            tmp_path / "sessions",
            "second",
            [
                _row(1, "user", "unrelated"),
                _row(2, "assistant", "other text", state="completed"),
                _row(3, "user", "more"),
                _row(4, "assistant", "words", state="completed"),
            ],
        )
    )
    assert index.search("ghostword") == ()


def test_index_under_project_path_with_uri_characters(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "uri path canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "a#b?c%41d" / "project", PROJECT_A)
    assert index.status().ready
    index.append(source)
    assert index.search("uri path canary")


def test_v4_and_current_processes_search_the_same_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "mixed version canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    base_checkout = tmp_path / "base"
    archive = subprocess.run(
        ["git", "archive", V4_REVISION, "src/zeta"],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(base_checkout, filter="data")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(base_checkout / "src")
    script = """
import sys
from pathlib import Path
from zeta.transcript_search.index import TranscriptIndex, TranscriptSource

project_dir, session_dir = map(Path, sys.argv[1:])
index = TranscriptIndex(project_dir, 'p_' + 'a' * 32)
index.append(TranscriptSource('one', session_dir))
assert index.search('mixed version canary')
print(index.path.name, flush=True)
sys.stdin.readline()
assert index.search('mixed version canary')
print('v4-found', flush=True)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path / "project"), str(source.session_dir)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        wait_readable(process.stdout, what="v4 process index build")
        assert process.stdout.readline().strip() == "transcript-index.sqlite3"

        current = TranscriptIndex(tmp_path / "project", PROJECT_A)
        current.append(source)
        assert current.search("mixed version canary")

        lock_held = threading.Event()
        release_append = threading.Event()
        append_errors: list[BaseException] = []
        original_commit = current._commit_prepared_locked

        def hold_commit(prepared):
            lock_held.set()
            assert release_append.wait(10), "test did not release current append"
            return original_commit(prepared)

        def append_with_held_lock() -> None:
            try:
                current.append(source)
            except BaseException as exc:  # noqa: BLE001 - assert thread failure
                append_errors.append(exc)

        # test-contract: seam hold append after it acquires the production lock
        monkeypatch.setattr(current, "_commit_prepared_locked", hold_commit)
        append_thread = threading.Thread(target=append_with_held_lock)
        append_thread.start()
        try:
            assert lock_held.wait(10), "current append did not acquire its lock"
            assert process.stdin is not None
            process.stdin.write("search\n")
            process.stdin.flush()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                assert selector.select(10), "v4 search blocked on the current append lock"
            result = process.stdout.readline().strip()
        finally:
            release_append.set()
            append_thread.join(timeout=10)
        assert not append_thread.is_alive(), "current append did not finish"
        assert not append_errors
        returncode = process.wait(timeout=10)
        assert process.stderr is not None
        error = process.stderr.read()
        assert result == "v4-found", error
        assert returncode == 0, error
        assert current.path.name == "transcript-index-v6.sqlite3"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()


def test_malformed_schema_metadata_constructs_for_rebuild(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "malformed metadata canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    with sqlite3.connect(index.path) as connection:
        connection.execute(
            "UPDATE metadata SET value = 'malformed' WHERE key = 'schema_version'"
        )
        connection.commit()

    recovered = TranscriptIndex(tmp_path / "project", PROJECT_A)
    status = recovered.status()
    assert not status.ready
    assert status.detail is not None and "rebuild" in status.detail
    recovered.rebuild((source,))
    assert recovered.search("malformed metadata canary")


def test_missing_cursor_table_constructs_for_rebuild(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "missing cursor canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    with sqlite3.connect(index.path) as connection:
        connection.execute("DROP TABLE session_cursors")
        connection.commit()

    recovered = TranscriptIndex(tmp_path / "project", PROJECT_A)
    status = recovered.status()
    assert not status.ready
    assert status.detail is not None and "rebuild" in status.detail
    recovered.rebuild((source,))
    assert recovered.search("missing cursor canary")


def test_cursor_lag_resumes_without_duplicates(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "crash recovery"),
            _row(2, "assistant", "idempotent", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    with sqlite3.connect(index.path) as connection:
        connection.execute(
            "UPDATE session_cursors SET last_seq = 0 WHERE session_id = ?",
            (source.session_id,),
        )
        connection.commit()
    index.append(source)
    status = index.status()
    assert status.unit_count == 1
    assert status.cursors[source.session_id] == 2


def test_relaxed_search_uses_distinctive_partial_terms(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "common common platypus"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    other = _source(
        tmp_path / "sessions",
        "two",
        [
            _row(1, "user", "common ordinary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.rebuild((source, other))
    hits = index.search("missing common platypus")
    assert hits
    assert "platypus" in hits[0].unit.text
    assert hits[0].match == "partial"


def test_punctuation_only_query_terms_do_not_block_all_term_match(
    tmp_path: Path,
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "run git commit -- amend now"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    assert [hit.match for hit in index.search("git -- amend")] == ["all"]


def test_missing_receipts_verify_bounded_prefix_then_read_only_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        _row(1, "user", "prefix canary"),
        _row(2, "assistant", "prefix answer", state="completed"),
    ]
    source = _source(tmp_path / "sessions", "one", rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    observed: list[object] = []
    original_read = index_module._read_transcript

    def observe(path: Path, cursor, receipts=None, *, session_id):
        result = original_read(path, cursor, receipts, session_id=session_id)
        observed.append(result)
        return result

    # test-contract: seam count bounded transcript reads through the index
    monkeypatch.setattr(index_module, "_read_transcript", observe)
    with source.conversation_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row(3, "user", "tail question")) + "\n")
        handle.write(
            json.dumps(_row(4, "assistant", "tail canary", state="completed"))
            + "\n"
        )
    index.append(source)

    read = observed[-1]
    assert read.full is False
    assert read.bytes_read < source.conversation_path.stat().st_size
    assert index.search("tail canary")


def test_prefix_mutation_without_receipts_forces_full_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "oldcanary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    original_read = index_module._read_transcript
    observed: list[object] = []

    def observe(path: Path, cursor, receipts=None, *, session_id):
        result = original_read(path, cursor, receipts, session_id=session_id)
        observed.append(result)
        return result

    # test-contract: seam observe fallback through the index reader
    monkeypatch.setattr(index_module, "_read_transcript", observe)
    _write_rows(
        source,
        [
            _row(1, "user", "newcanary"),
            _row(2, "assistant", "answer", state="completed"),
            _row(3, "user", "tail"),
        ],
    )
    index.append(source)
    assert observed[-1].full is True
    assert index.search("newcanary")
    assert not index.search("oldcanary")


def test_missing_receipts_incremental_results_equal_clean_rebuild(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "first"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    incremental = TranscriptIndex(tmp_path / "incremental", PROJECT_A)
    incremental.append(source)
    with source.conversation_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row(3, "user", "second")) + "\n")
        handle.write(json.dumps(_row(4, "assistant", "reply", state="completed")) + "\n")
    incremental.append(source)
    rebuilt = TranscriptIndex(tmp_path / "rebuilt", PROJECT_A)
    rebuilt.rebuild((source,))
    for query in ("first", "second", "reply"):
        assert _result_ids(incremental, query) == _result_ids(rebuilt, query)


def test_unverified_append_rereads_and_matches_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "first question"),
            _row(2, "assistant", "first answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "incremental", PROJECT_A)
    index.append(source)
    first_offset = index.path.stat().st_size
    original_read = index_module._read_transcript
    reads: list[object] = []

    def observe(path: Path, cursor, receipts=None, *, session_id):
        result = original_read(path, cursor, receipts, session_id=session_id)
        reads.append(result)
        return result

    # test-contract: seam count bounded transcript reads through the index
    monkeypatch.setattr(index_module, "_read_transcript", observe)
    with source.conversation_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row(3, "user", "second question")) + "\n")
        handle.write(
            json.dumps(_row(4, "assistant", "second answer", state="completed")) + "\n"
        )
    index.append(source)

    rebuilt = TranscriptIndex(tmp_path / "rebuilt", PROJECT_A)
    rebuilt.rebuild((source,))
    assert len(reads) == 2
    assert reads[0].full is False
    assert first_offset > 0
    for query in ("first answer", "second question", "second answer"):
        assert _result_ids(index, query) == _result_ids(rebuilt, query)


def _tool_step(seq: int, text: str) -> list[dict]:
    call = _row(seq, "assistant", text, state="completed")
    call["data"]["message"]["content"].append(
        {"type": "tool_use", "tool_call": {"id": f"c{seq}", "name": "bash", "arguments": {}}}
    )
    result = _row(seq + 1, "tool_result", "")
    result["data"]["message"]["content"] = []
    result["data"]["message"]["tool_result"] = {
        "tool_call_id": f"c{seq}",
        "content": "ok",
        "is_error": False,
    }
    return [call, result]


def test_long_open_tool_turn_keeps_cursor_small_and_rereads_only_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    filler = "padding " * 512
    rows: list[dict] = []
    for turn in range(40):
        rows += [
            _row(len(rows) + 1, "user", f"question {turn} {filler}"),
            _row(len(rows) + 2, "assistant", f"answer {turn}", state="completed"),
        ]
    prefix_rows = len(rows)
    rows.append(_row(len(rows) + 1, "user", "openturnq"))
    for _ in range(300):
        rows += _tool_step(len(rows) + 1, f"working {filler}")
    source = _source(tmp_path / "sessions", "one", rows)
    prefix_bytes = sum(len(json.dumps(row)) + 1 for row in rows[:prefix_rows])
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    reads: list[object] = []
    original_read = index_module._read_transcript

    def observe(path: Path, cursor, receipts=None, *, session_id):
        result = original_read(path, cursor, receipts, session_id=session_id)
        reads.append(result)
        return result

    # test-contract: seam count bounded transcript reads through the index
    monkeypatch.setattr(index_module, "_read_transcript", observe)
    for final in (False, True):
        with source.conversation_path.open("a", encoding="utf-8") as handle:
            extra = (
                [_row(len(rows) + 1, "assistant", "openturna", state="completed")]
                if final
                else _tool_step(len(rows) + 1, "one more step")
            )
            rows += extra
            handle.write("".join(json.dumps(row) + "\n" for row in extra))
        index.append(source)
        with sqlite3.connect(index.path) as connection:
            cursor_row = connection.execute(
                "SELECT * FROM session_cursors WHERE session_id = ?",
                (source.session_id,),
            ).fetchone()
        assert sum(len(str(value)) for value in cursor_row) < 512
        read = reads[-1]
        assert read.full is False
        assert read.bytes_read <= source.conversation_path.stat().st_size - prefix_bytes

    rebuilt = TranscriptIndex(tmp_path / "rebuilt", PROJECT_A)
    rebuilt.rebuild((source,))
    for query in ("openturnq", "openturna", "question 39"):
        assert _result_ids(index, query) == _result_ids(rebuilt, query), query
    assert _result_ids(index, "openturna")


def test_refresh_while_tools_run_still_indexes_the_final_answer(
    tmp_path: Path,
) -> None:
    tool_call = _row(2, "assistant", "let me check", state="completed")
    tool_call["data"]["message"]["content"].append(
        {"type": "tool_use", "tool_call": {"id": "c1", "name": "bash", "arguments": {}}}
    )
    tool_result = _row(3, "tool_result", "")
    tool_result["data"]["message"]["content"] = []
    tool_result["data"]["message"]["tool_result"] = {
        "tool_call_id": "c1",
        "content": "listing",
        "is_error": False,
    }
    rows = [_row(1, "user", "question"), tool_call]
    source = _source(tmp_path / "sessions", "one", rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    _write_rows(
        source,
        [*rows, tool_result, _row(4, "assistant", "zebrafinal answer", state="completed")],
    )
    index.append(source)
    rebuilt = TranscriptIndex(tmp_path / "rebuilt", PROJECT_A)
    rebuilt.rebuild((source,))
    assert _result_ids(index, "zebrafinal") == _result_ids(rebuilt, "zebrafinal")
    assert _result_ids(index, "zebrafinal")


def test_rewind_after_linear_row_in_one_batch_drops_the_dead_branch(
    tmp_path: Path,
) -> None:
    rows = [
        _row(1, "user", "alphaq"),
        _row(2, "assistant", "alphaa", state="completed"),
        _row(3, "user", "bravoq"),
        _row(4, "assistant", "bravoa", state="completed"),
    ]
    source = _source(tmp_path / "sessions", "one", rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    rewind = _row(6, "user", "charlieq")
    rewind["parent_id"] = "r-2"
    _write_rows(
        source,
        [*rows, _row(5, "user", "deltaq"), rewind, _row(7, "assistant", "charliea", state="completed")],
    )
    index.append(source)
    rebuilt = TranscriptIndex(tmp_path / "rebuilt", PROJECT_A)
    rebuilt.rebuild((source,))
    for query in ("bravoa", "charliea", "deltaq"):
        assert _result_ids(index, query) == _result_ids(rebuilt, query), query


def _session_rows(seed: int) -> list[dict]:
    """Seeded orchestrator-like rows: steers, child reports, nudge-started turns."""

    rng = random.Random(seed)
    rows: list[dict] = []

    def add(row: dict) -> None:
        row.update(seq=len(rows) + 1, id=f"r-{len(rows) + 1}", parent_id=f"r-{len(rows)}")
        rows.append(row)

    for turn in range(12):
        if turn and rng.random() < 0.6:
            for _ in range(rng.randrange(2)):
                add(
                    {
                        "lane": "main",
                        "type": "notification",
                        "data": {"kind": "agent_completion", "text": f"report{seed}x{turn}"},
                    }
                )
            nudge = _row(0, "system", f"[zeta] background update {turn}")
            nudge["data"]["message"]["metadata"] = {"zeta.origin": "harness_nudge"}
            add(nudge)
        else:
            add(_row(0, "user", f"question{seed}x{turn}"))
        for step in range(rng.randrange(4)):
            if rng.random() < 0.3:
                add(_row(0, "user", f"steer{seed}x{turn}x{step}"))
            for row in _tool_step(0, f"work{seed}x{turn}x{step}"):
                add(row)
        add(_row(0, "assistant", f"answer{seed}x{turn}", state="completed"))
    return rows


@pytest.mark.parametrize("seed", range(20))
def test_incremental_units_equal_a_fresh_index_with_nudge_started_turns(
    tmp_path: Path, seed: int
) -> None:
    rows = _session_rows(seed)
    rng = random.Random(seed)
    source = _source(tmp_path / "sessions", "one", rows[:1])
    index = TranscriptIndex(tmp_path / "incremental", PROJECT_A)
    end = 1
    while end < len(rows):
        index.append(source)
        end = min(len(rows), end + rng.randrange(1, 6))
        _write_rows(source, rows[:end])
    index.append(source)
    rebuilt = TranscriptIndex(tmp_path / "rebuilt", PROJECT_A)
    rebuilt.rebuild((source,))

    def units(target: TranscriptIndex) -> list[tuple]:
        with closing(sqlite3.connect(target.path)) as connection:
            return connection.execute(
                "SELECT unit_id, seq_start, seq_end, text FROM units ORDER BY unit_id"
            ).fetchall()

    assert units(index) == units(rebuilt)


def test_equal_length_same_inode_rewrite_forces_full_reread(tmp_path: Path) -> None:
    old_rows = [
        _row(1, "user", "oldcanary"),
        _row(2, "assistant", "answer", state="completed"),
    ]
    source = _source(tmp_path / "sessions", "one", old_rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    inode = source.conversation_path.stat().st_ino

    new_rows = [
        _row(1, "user", "newcanary"),
        _row(2, "assistant", "answer", state="completed"),
    ]
    _write_rows(source, new_rows)
    assert source.conversation_path.stat().st_ino == inode
    assert source.conversation_path.stat().st_size == len(
        "".join(json.dumps(row) + "\n" for row in old_rows).encode()
    )

    index.append(source)

    assert index.search("oldcanary") == ()
    assert index.search("newcanary")


def test_truncate_and_regrow_larger_forces_full_reread(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "oldcanary"),
            _row(2, "assistant", "old answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)

    replacement = [
        _row(1, "user", "newcanary " + "x" * 800),
        _row(2, "assistant", "new answer", state="completed"),
        _row(3, "user", "regrown tail"),
        _row(4, "assistant", "tail answer", state="completed"),
    ]
    _write_rows(source, replacement)
    index.append(source)

    assert index.search("oldcanary") == ()
    assert index.search("newcanary")
    assert index.search("regrown tail")


def test_rewrite_before_cursor_with_appended_tail_forces_full_reread(
    tmp_path: Path,
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "oldcanary"),
            _row(2, "assistant", "first answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)

    _write_rows(
        source,
        [
            _row(1, "user", "newcanary"),
            _row(2, "assistant", "first answer", state="completed"),
            _row(3, "user", "appended canary"),
            _row(4, "assistant", "second answer", state="completed"),
        ],
    )
    index.append(source)

    assert index.search("oldcanary") == ()
    assert index.search("newcanary")
    assert index.search("appended canary")


def test_database_size_is_bounded_against_indexed_text(tmp_path: Path) -> None:
    rows = []
    paragraph = " ".join(f"representative-token-{index % 80}" for index in range(240))
    for turn in range(800):
        rows.extend(
            (
                _row(2 * turn + 1, "user", f"question {turn} {paragraph}"),
                _row(
                    2 * turn + 2,
                    "assistant",
                    f"answer {turn} {paragraph}",
                    state="completed",
                ),
            )
        )
    source = _source(tmp_path / "sessions", "one", rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)

    index.rebuild((source,))
    with sqlite3.connect(index.path) as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        indexed_bytes = int(
            connection.execute(
                "SELECT coalesce(sum(length(cast(text AS blob))), 0) FROM units"
            ).fetchone()[0]
        )
    database_bytes = index.path.stat().st_size

    assert database_bytes <= indexed_bytes * 1.5, (
        f"database={database_bytes}, indexed_text={indexed_bytes}, "
        f"ratio={database_bytes / indexed_bytes:.3f}"
    )


def test_first_version_backfill_reports_building_and_keeps_concurrent_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects_root = tmp_path / "projects"
    registry = ProjectRegistry(projects_root)
    project = registry.create_project("demo", "demo", str(tmp_path))
    historical = _source(
        tmp_path / "sessions",
        "historical",
        [
            _row(1, "user", "historical build canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    (historical.session_dir / "meta.json").write_text(
        json.dumps({"project_id": project.project_id}), encoding="utf-8"
    )
    registry.record_session(
        project.project_id,
        session_id=historical.session_id,
        transcript_path=str(historical.session_dir),
    )
    entered = threading.Event()
    release = threading.Event()
    original = index_module.render_transcript
    calls = 0

    def controlled(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(10), "test did not release version backfill"
        return original(*args)

    monkeypatch.setattr(index_module, "render_transcript", controlled)
    errors: list[BaseException] = []

    def backfill() -> None:
        try:
            index_module.open_project_index(registry, project.project_id)
        except BaseException as exc:  # noqa: BLE001 - assert thread failure
            errors.append(exc)

    backfill_thread = threading.Thread(target=backfill)
    backfill_thread.start()
    append_thread: threading.Thread | None = None
    try:
        assert entered.wait(10), "version backfill did not start"
        building = index_module.open_project_index(registry, project.project_id)
        status = building.status()
        assert not status.ready
        assert status.detail == "index rebuilding"
        with pytest.raises(TranscriptIndexUnavailable, match="index rebuilding"):
            building.search("historical")

        active = _source(
            tmp_path / "sessions",
            "active",
            [
                _row(1, "user", "concurrent append canary"),
                _row(2, "assistant", "answer", state="completed"),
            ],
        )
        (active.session_dir / "meta.json").write_text(
            json.dumps({"project_id": project.project_id}), encoding="utf-8"
        )
        registry.record_session(
            project.project_id,
            session_id=active.session_id,
            transcript_path=str(active.session_dir),
        )

        def append() -> None:
            try:
                refresh_module._refresh_sources(
                    registry, project.project_id, (active,)
                )
            except BaseException as exc:  # noqa: BLE001 - assert thread failure
                errors.append(exc)

        append_thread = threading.Thread(target=append)
        append_thread.start()
    finally:
        release.set()
        backfill_thread.join(10)
        if append_thread is not None:
            append_thread.join(10)

    assert not backfill_thread.is_alive()
    assert append_thread is not None and not append_thread.is_alive()
    assert not errors
    complete = index_module.open_project_index(registry, project.project_id)
    assert complete.search("historical build canary")
    assert complete.search("concurrent append canary")


def test_concurrent_processes_backfill_the_version_once(tmp_path: Path) -> None:
    projects_root = tmp_path / "projects"
    registry = ProjectRegistry(projects_root)
    project = registry.create_project("demo", "demo", str(tmp_path))
    for number in range(4):
        source = _source(
            tmp_path / "sessions",
            f"session-{number}",
            [
                _row(1, "user", f"backfill canary {number}"),
                _row(2, "assistant", "answer", state="completed"),
            ],
        )
        (source.session_dir / "meta.json").write_text(
            json.dumps({"project_id": project.project_id}), encoding="utf-8"
        )
        registry.record_session(
            project.project_id,
            session_id=source.session_id,
            transcript_path=str(source.session_dir),
        )

    errors = _run_index_processes(
        _open_project_index_process,
        [(str(projects_root), project.project_id) for _ in range(8)],
    )

    assert errors == [None] * 8
    index = index_module.open_project_index(registry, project.project_id)
    status = index.status()
    assert status.ready
    assert status.session_count == 4
    # generation increments once per build; a value of 1 proves exactly one of the
    # eight racing processes built the version and the rest deferred.
    assert status.generation == 1
    assert all(index.search(f"backfill canary {number}") for number in range(4))


def test_unusable_rebuild_staging_is_discarded_and_rebuilt(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    source = _linked_source(registry, project.project_id, tmp_path, "one", "staging canary")
    index = index_module.open_project_index(registry, project.project_id)
    assert index.search("staging canary")
    # a crash or disk fault left a staging file sqlite cannot use.
    index.staging_path.write_bytes(b"not a database")
    assert index.status().detail == index_module.REBUILDING

    with pytest.raises(index_module.TranscriptIndexError, match="rebuild"):
        index_module.open_project_index(registry, project.project_id)
    healed = index_module.open_project_index(registry, project.project_id)

    assert not healed.rebuilding()
    assert healed.search("staging canary")
    assert source.session_id in healed.status().cursors


def _set_sanitizer(path: Path, version: int) -> None:
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "UPDATE metadata SET value = ? WHERE key = 'sanitizer_version'",
            (str(version),),
        )
        connection.commit()


def _unit_rows(path: Path, session_id: str) -> int:
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(
            "SELECT count(*) FROM units WHERE session_id = ?", (session_id,)
        ).fetchone()[0]


def test_retention_removal_during_first_rebuild_never_publishes_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    sources = {
        number: _linked_source(
            registry, project.project_id, tmp_path, f"s{number}", f"canary{number}"
        )
        for number in range(3)
    }
    monkeypatch.setattr(index_module, "REBUILD_SLICE_SESSIONS", 1)
    index = index_module.open_project_index(registry, project.project_id)
    # the first index of a project stages with no published file yet.
    assert index.rebuilding() and not index.path.exists()
    with closing(sqlite3.connect(index.staging_path)) as connection:
        (staged,) = connection.execute("SELECT session_id FROM rebuild_done").fetchone()
    removed = sources[int(staged[1:])]
    assert _unit_rows(index.staging_path, staged) == 1

    shutil.rmtree(removed.session_dir)
    index_module.remove_indexed_sessions(
        registry.root, (project.project_id,), (staged,), charge=lambda: None
    )
    registry.remove_session_links((project.project_id,), (staged,), charge=lambda: None)
    for _ in range(10):
        if not index_module.open_project_index(registry, project.project_id).rebuilding():
            break

    assert not index.rebuilding()
    assert _unit_rows(index.path, staged) == 0
    assert index.search(f"canary{staged[1:]}") == ()
    assert len(index.status().cursors) == 2


@pytest.mark.asyncio
async def test_older_zeta_leaves_a_newer_index_alone_while_appends_succeed(
    tmp_path: Path,
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")

    def newer_project():
        project = registry.create_project("demo", "demo", str(tmp_path))
        _linked_source(registry, project.project_id, tmp_path, "old", "old canary")
        index = index_module.open_project_index(registry, project.project_id)
        assert index.status().generation == 1
        # a newer zeta release rebuilt this index with stricter rules.
        _set_sanitizer(index.path, SANITIZER_VERSION + 1)
        fresh = _linked_source(
            registry, project.project_id, tmp_path, "fresh", "fresh canary"
        )
        return project, index, fresh

    project, index, fresh = await asyncio.to_thread(newer_project)
    await refresh_transcript_index(
        registry, project.project_id, fresh.session_id, fresh.session_dir
    )

    assert (
        transcript_index_refresh_failure(registry, project.project_id, fresh.session_id)
        is None
    )
    assert not index.rebuilding()
    status = index.status()
    assert status.generation == 1
    assert status.sanitizer_version == SANITIZER_VERSION + 1
    assert not status.ready
    # older rules never write into it; the mark waits for the newer zeta.
    assert _unit_rows(index.path, "fresh") == 0
    assert "fresh" in index._read_dirty()
    with pytest.raises(TranscriptIndexUnavailable, match="newer zeta"):
        index.search("old canary")
    assert status.detail == index_module.NEWER_INDEX


@pytest.mark.asyncio
async def test_older_zeta_leaves_a_newer_staging_alone_while_appends_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    monkeypatch.setattr(index_module, "REBUILD_SLICE_SESSIONS", 1)

    def newer_staging():
        project = registry.create_project("demo", "demo", str(tmp_path))
        for number in range(3):
            _linked_source(
                registry, project.project_id, tmp_path, f"s{number}", f"canary{number}"
            )
        index = index_module.open_project_index(registry, project.project_id)
        assert index.rebuilding()
        # a newer zeta release started this rebuild with stricter rules.
        _set_sanitizer(index.staging_path, SANITIZER_VERSION + 1)
        fresh = _linked_source(
            registry, project.project_id, tmp_path, "fresh", "fresh canary"
        )
        return project, index, fresh

    project, index, fresh = await asyncio.to_thread(newer_staging)
    await refresh_transcript_index(
        registry, project.project_id, fresh.session_id, fresh.session_dir
    )

    assert (
        transcript_index_refresh_failure(registry, project.project_id, fresh.session_id)
        is None
    )
    assert not index_module.advance_rebuild(registry, project.project_id)
    # older rules never write into it, and never discard the newer work.
    assert index.rebuilding() and not index.path.exists()
    with closing(sqlite3.connect(index.staging_path)) as connection:
        assert connection.execute("SELECT count(*) FROM rebuild_done").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM units").fetchone()[0] == 1
        assert connection.execute(
            "SELECT value FROM metadata WHERE key = 'sanitizer_version'"
        ).fetchone()[0] == str(SANITIZER_VERSION + 1)
    # the mark waits for the newer zeta.
    assert "fresh" in index._read_dirty()


def test_finished_staging_publishes_after_a_crash_before_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    _linked_source(registry, project.project_id, tmp_path, "one", "crash canary")
    index = TranscriptIndex._reference(registry.root / project.project_id, project.project_id)
    original_replace = os.replace

    def crash_before_publish(source, target):
        if Path(target) == index.path and Path(source) == index.staging_path:
            raise OSError("simulated crash before publish")
        return original_replace(source, target)

    monkeypatch.setattr(index_module.os, "replace", crash_before_publish)
    with pytest.raises(index_module.TranscriptIndexError, match="simulated crash"):
        index_module.open_project_index(registry, project.project_id)
    monkeypatch.setattr(index_module.os, "replace", original_replace)
    assert index.rebuilding()

    published = index_module.open_project_index(registry, project.project_id)

    assert not published.rebuilding()
    assert published.search("crash canary")


def test_rebuild_stops_when_the_registry_cannot_list_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.project_errors import ProjectRegistryError

    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    for number in range(3):
        _linked_source(
            registry, project.project_id, tmp_path, f"s{number}", f"canary{number}"
        )
    monkeypatch.setattr(index_module, "REBUILD_SLICE_SESSIONS", 1)
    index = index_module.open_project_index(registry, project.project_id)
    assert index.rebuilding()

    def unreadable(*args, **kwargs):
        raise ProjectRegistryError("registry unreadable")

    monkeypatch.setattr(registry, "list_session_links", unreadable)

    # the drain loop would retry every pause forever on a True answer.
    assert refresh_module._continue_rebuild(registry, project.project_id) is False
    assert index.rebuilding()


def test_open_removes_a_marker_left_by_a_pre_staging_zeta(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    _linked_source(registry, project.project_id, tmp_path, "one", "marker canary")
    index = index_module.open_project_index(registry, project.project_id)
    marker = index.path.with_name(f".{index.path.name}.building")
    marker.touch()

    index_module.open_project_index(registry, project.project_id)

    assert not marker.exists()
    assert index.search("marker canary")


@pytest.mark.asyncio
async def test_cancelled_refresh_batch_settles_its_waiters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    project = await asyncio.to_thread(
        registry.create_project, "demo", "demo", str(tmp_path)
    )
    source = await asyncio.to_thread(
        _linked_source, registry, project.project_id, tmp_path, "one", "cancel canary"
    )
    entered = threading.Event()
    release = threading.Event()

    def blocked(*args):
        entered.set()
        assert release.wait(10), "test did not release the refresh"
        return False

    # test-contract: seam hold the refresh worker so the batch is cancelled at its await
    monkeypatch.setattr(refresh_module, "_refresh_sources", blocked)
    caller = asyncio.create_task(
        refresh_transcript_index(
            registry, project.project_id, source.session_id, source.session_dir
        )
    )
    try:
        assert await await_or_fail(
            asyncio.to_thread(entered.wait, 10), what="refresh batch start"
        )
        state = refresh_module._REFRESH_STATES[asyncio.get_running_loop()][
            (registry.writer_root, project.project_id)
        ]
        state.task.cancel()
        await await_or_fail(caller, what="cancelled refresh waiter")
    finally:
        release.set()
        caller.cancel()


def test_duplicate_append_never_regresses_cursor(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "old question"),
            _row(2, "assistant", "old answer", state="completed"),
            _row(3, "user", "new canary"),
            _row(4, "assistant", "new answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    index.append(source)

    assert index.status().cursors["one"] == 4
    assert index.search("new canary")


def test_rebuild_concurrent_with_append_loses_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "old question"),
            _row(2, "assistant", "old answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    entered = threading.Event()
    release = threading.Event()
    original = index_module.render_transcript
    calls = 0

    def controlled(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(index_module, "render_transcript", controlled)
    rebuild = threading.Thread(target=index.rebuild, args=((source,),))
    rebuild.start()
    assert entered.wait(5)
    with source.conversation_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row(3, "user", "new canary")) + "\n")
        handle.write(
            json.dumps(_row(4, "assistant", "new answer", state="completed")) + "\n"
        )
    append = threading.Thread(target=index.append, args=(source,))
    append.start()
    release.set()
    rebuild.join(5)
    append.join(5)

    assert not rebuild.is_alive() and not append.is_alive()
    assert index.status().cursors["one"] == 4
    assert index.search("new canary")


@pytest.mark.parametrize("action", ["reassign", "delete"])
def test_inflight_refresh_cannot_repopulate_unbound_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "binding canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    metadata = source.session_dir / "meta.json"
    metadata.write_text(json.dumps({"project_id": PROJECT_A}), encoding="utf-8")
    bound = TranscriptSource("one", source.session_dir, PROJECT_A)
    index = TranscriptIndex(tmp_path / "projects" / PROJECT_A, PROJECT_A)
    entered = threading.Event()
    release = threading.Event()
    original = index_module.render_transcript

    def controlled(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(index_module, "render_transcript", controlled)
    refresh = threading.Thread(target=index.append, args=(bound,))
    refresh.start()
    assert entered.wait(5)
    if action == "reassign":
        metadata.write_text(json.dumps({"project_id": PROJECT_B}), encoding="utf-8")
    else:
        metadata.unlink()
    release.set()
    refresh.join(5)

    assert not refresh.is_alive()
    assert index.search("binding canary") == ()


def test_search_progresses_while_append_projects_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "old searchable canary"),
            _row(2, "assistant", "old answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    _write_rows(
        source,
        [
            _row(1, "user", "old searchable canary"),
            _row(2, "assistant", "old answer", state="completed"),
            _row(3, "user", "new question"),
            _row(4, "assistant", "new answer", state="completed"),
        ],
    )
    projection_entered = threading.Event()
    release_projection = threading.Event()
    search_done = threading.Event()
    original = index_module.render_transcript
    hits = ()

    def controlled(*args):
        projection_entered.set()
        assert release_projection.wait(10)
        return original(*args)

    def search() -> None:
        nonlocal hits
        search_index = TranscriptIndex(tmp_path / "project", PROJECT_A)
        hits = search_index.search("old searchable canary")
        search_done.set()

    monkeypatch.setattr(index_module, "render_transcript", controlled)
    append = threading.Thread(target=index.append, args=(source,))
    search_thread = threading.Thread(target=search)
    try:
        append.start()
        assert projection_entered.wait(10)
        search_thread.start()
        assert search_done.wait(10), "public search blocked on source projection"
        assert [hit.unit.session_id for hit in hits] == ["one"]
    finally:
        release_projection.set()
        append.join(10)
        search_thread.join(10)
    assert not append.is_alive() and not search_thread.is_alive()


def test_append_retries_three_cursor_cas_losses_without_regressing_winners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        _row(1, "user", "initial question"),
        _row(2, "assistant", "initial answer", state="completed"),
    ]
    source = _source(tmp_path / "sessions", "one", rows)
    stale = TranscriptIndex(tmp_path / "project", PROJECT_A)
    winner = TranscriptIndex(tmp_path / "project", PROJECT_A)
    entered = [threading.Event() for _ in range(3)]
    releases = [threading.Event() for _ in range(3)]
    original = index_module.render_transcript
    stale_thread_id: int | None = None
    attempts = 0
    error: BaseException | None = None
    winner_threads: list[threading.Thread] = []

    def controlled(*args):
        nonlocal attempts
        if threading.get_ident() == stale_thread_id:
            attempt = attempts
            attempts += 1
            entered[attempt].set()
            assert releases[attempt].wait(10)
        return original(*args)

    def append_stale() -> None:
        nonlocal stale_thread_id, error
        stale_thread_id = threading.get_ident()
        try:
            stale.append(source)
        except index_module.TranscriptIndexError as exc:
            error = exc

    monkeypatch.setattr(index_module, "render_transcript", controlled)
    thread = threading.Thread(target=append_stale)
    try:
        thread.start()
        for attempt in range(3):
            assert entered[attempt].wait(10)
            seq = len(rows) + 1
            rows.extend(
                [
                    _row(seq, "user", f"winner {attempt} question"),
                    _row(seq + 1, "assistant", "winner answer", state="completed"),
                ]
            )
            _write_rows(source, rows)
            winner_done = threading.Event()

            def append_winner(done: threading.Event = winner_done) -> None:
                winner.append(source)
                done.set()

            winner_thread = threading.Thread(target=append_winner)
            winner_threads.append(winner_thread)
            winner_thread.start()
            assert winner_done.wait(10), "competing public append blocked on projection"
            winner_thread.join(10)
            releases[attempt].set()
    finally:
        for release in releases:
            release.set()
        thread.join(10)
        for winner_thread in winner_threads:
            winner_thread.join(10)
    assert not thread.is_alive()
    assert attempts == 3
    assert isinstance(error, index_module.TranscriptIndexError)
    assert str(error) == "transcript changed during index refresh; retry required"
    assert stale.status().cursors["one"] == 8
    assert len(stale.search("winner question", limit=20)) == 3


def test_unbound_only_project_backfills_once_then_stays_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    # a linked session whose dir has no meta.json is indexable (no
    # attention_fork.json) but unbound, so the rebuild publishes zero cursors
    # and the index stays ready-but-empty.
    session_dir = home / "sessions" / "ghost"
    session_dir.mkdir(parents=True)
    (session_dir / "conversation.jsonl").write_text(
        json.dumps(_row(1, "user", "ghost canary")) + "\n", encoding="utf-8"
    )
    registry.record_session(
        project.project_id,
        session_id="ghost",
        transcript_path=str(session_dir),
    )

    first = index_module.open_project_index(registry, project.project_id)
    assert first.status().session_count == 0
    assert first.status().generation == 1

    second = index_module.open_project_index(registry, project.project_id)
    assert second.status().session_count == 0
    # on base 545bd02a the ready-but-empty re-trigger rebuilds on every open,
    # so generation would be 2 here; the generation-0 gate keeps it at 1.
    assert second.status().generation == 1


def test_legacy_generation_zero_empty_file_backfills_bound_source_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    project_dir = registry.root / project.project_id
    # a legacy #1123 build left an empty v5 file at generation 0.
    TranscriptIndex(project_dir, project.project_id)

    session_dir = home / "sessions" / "bound"
    session_dir.mkdir(parents=True)
    (session_dir / "conversation.jsonl").write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                _row(1, "user", "bound canary"),
                _row(2, "assistant", "answer", state="completed"),
            )
        ),
        encoding="utf-8",
    )
    (session_dir / "meta.json").write_text(
        json.dumps({"project_id": project.project_id}), encoding="utf-8"
    )
    registry.record_session(
        project.project_id,
        session_id="bound",
        transcript_path=str(session_dir),
    )

    first = index_module.open_project_index(registry, project.project_id)
    assert first.search("bound canary")
    assert first.status().generation == 1

    second = index_module.open_project_index(registry, project.project_id)
    assert second.status().generation == 1


@pytest.mark.asyncio
async def test_stale_sanitizer_index_rebuilds_itself_off_loop_while_appends_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")

    def stale_project():
        project = registry.create_project("demo", "demo", str(tmp_path))
        for number in range(3):
            _linked_source(
                registry, project.project_id, tmp_path, f"old-{number}", f"old canary {number}"
            )
        _age_sanitizer(index_module.open_project_index(registry, project.project_id))
        fresh = _linked_source(
            registry, project.project_id, tmp_path, "fresh", "fresh canary"
        )
        return project, fresh

    # registry writes take file locks, which refuse the event-loop thread.
    project, fresh = await asyncio.to_thread(stale_project)
    event_loop_thread = threading.get_ident()
    slice_threads: list[int] = []
    published = threading.Event()
    original_slice = TranscriptIndex.rebuild_slice

    def observed_slice(self, sources):
        slice_threads.append(threading.get_ident())
        remaining = original_slice(self, sources)
        if not remaining:
            published.set()
        return remaining

    # test-contract: seam observe each rebuild slice and its thread
    monkeypatch.setattr(TranscriptIndex, "rebuild_slice", observed_slice)
    monkeypatch.setattr(index_module, "REBUILD_SLICE_SESSIONS", 1)
    monkeypatch.setattr(refresh_module, "REBUILD_PAUSE_SECONDS", 0)

    await refresh_transcript_index(
        registry, project.project_id, fresh.session_id, fresh.session_dir
    )

    assert (
        transcript_index_refresh_failure(registry, project.project_id, fresh.session_id)
        is None
    )
    index = TranscriptIndex._reference(
        registry.root / project.project_id, project.project_id
    )
    with pytest.raises(TranscriptIndexUnavailable, match="index rebuilding"):
        index.search("fresh canary")
    assert await await_or_fail(
        asyncio.to_thread(published.wait, 10), what="background index rebuild"
    )
    assert len(slice_threads) >= 4
    assert event_loop_thread not in slice_threads
    for number in range(3):
        assert index.search(f"old canary {number}")
    assert index.search("fresh canary")
    assert index.status().sanitizer_version == SANITIZER_VERSION


@pytest.mark.asyncio
async def test_session_keeps_writing_and_indexing_when_index_goes_stale(
    tmp_path: Path,
) -> None:
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole, TextContent

    registry = ProjectRegistry(tmp_path / "projects")
    store = ConversationStore(tmp_path / "sessions", session_id="live")
    store.enable_persisted_append_tracking()
    try:

        def link_session():
            project = registry.create_project("demo", "demo", str(tmp_path))
            (store.session_dir / "meta.json").write_text(
                json.dumps({"project_id": project.project_id}), encoding="utf-8"
            )
            registry.record_session(
                project.project_id,
                session_id=store.session_id,
                transcript_path=str(store.session_dir),
            )
            return project

        # registry writes take file locks, which refuse the event-loop thread.
        project = await asyncio.to_thread(link_session)

        async def turn(question: str) -> None:
            await store.append_message_async(
                Message(MessageRole.USER, [TextContent(question)], metadata={"zeta.origin": "user"})
            )
            await store.append_message_async(
                Message(
                    MessageRole.ASSISTANT,
                    [TextContent("answer")],
                    metadata={"response_state": "completed"},
                )
            )
            await refresh_transcript_index(
                registry,
                project.project_id,
                store.session_id,
                store.session_dir,
                store.take_persisted_appends(),
            )

        await turn("before stale canary")
        index = TranscriptIndex._reference(
            registry.root / project.project_id, project.project_id
        )
        assert index.search("before stale canary")
        # the next release bumps the sanitizer while this session runs.
        _age_sanitizer(index)

        await turn("after stale canary")

        assert any(
            entry.data["message"]["content"][0]["text"] == "after stale canary"
            for entry in branch_entries(store)
            if entry.type == "message"
        )
        assert (
            transcript_index_refresh_failure(registry, project.project_id, store.session_id)
            is None
        )
        assert index.search("before stale canary")
        assert index.search("after stale canary")
    finally:
        store.close()


def test_version_mismatch_refuses_old_rows_and_rebuild_restores(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "version canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    with sqlite3.connect(index.path) as connection:
        connection.execute(
            "UPDATE metadata SET value = ? WHERE key = 'sanitizer_version'",
            (str(SANITIZER_VERSION - 1),),
        )
        connection.commit()

    assert not index.status().ready
    with pytest.raises(TranscriptIndexUnavailable, match="rebuild"):
        index.search("version canary")
    index.rebuild((source,))
    assert index.status().ready
    assert index.search("version canary")


def test_rebuild_recovers_schema_mismatch_and_corrupt_database(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "repair canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    project_dir = tmp_path / "project"
    index = TranscriptIndex(project_dir, PROJECT_A)
    with sqlite3.connect(index.path) as connection:
        connection.execute(
            "UPDATE metadata SET value = '0' WHERE key = 'schema_version'"
        )
        connection.commit()
    index.rebuild((source,))
    assert index.search("repair canary")

    index.path.write_bytes(b"not sqlite")
    repaired = TranscriptIndex(project_dir, PROJECT_A)
    assert not repaired.status().ready
    repaired.rebuild((source,))
    assert repaired.search("repair canary")


def test_rebuild_publishes_over_existing_wal_sidecars(tmp_path: Path) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "published canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    reader = sqlite3.connect(index.path)
    try:
        reader.execute("PRAGMA journal_mode=WAL")
        reader.execute("SELECT count(*) FROM metadata").fetchone()
        index.rebuild((source,))
        assert index.search("published canary")
    finally:
        reader.close()


@pytest.mark.parametrize("fault", ["sqlite-error", "process-exit"])
def test_rebuild_commit_failure_keeps_published_generation(tmp_path: Path, fault: str) -> None:
    answer = _row(2, "assistant", "answer", state="completed")
    old = _source(tmp_path, "old", [_row(1, "user", "original canary"), answer])
    new = _source(tmp_path, "new", [_row(1, "user", "replacement canary"), answer])
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    before = index.rebuild((old,))
    script = """
import os
import sqlite3
import sys
from pathlib import Path

from zeta.transcript_search.index import TranscriptIndex, TranscriptIndexError, TranscriptSource

project_dir, source_dir = map(Path, sys.argv[1:3])
fault = sys.argv[3]
index = TranscriptIndex(project_dir, sys.argv[4])
replace_units = TranscriptIndex._replace_units

def abort_commit(action, operation, *_):
    if action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
        if fault == "process-exit":
            os._exit(23)
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK

def stage_units(connection, *args):
    replace_units(connection, *args)
    connection.set_authorizer(abort_commit)

TranscriptIndex._replace_units = staticmethod(stage_units)
try:
    index.rebuild((TranscriptSource("new", source_dir),))
except TranscriptIndexError as error:
    assert fault == "sqlite-error" and "not authorized" in str(error), error
else:
    raise AssertionError("rebuild unexpectedly published")
"""
    result = subprocess.run(
        [
            sys.executable, "-c", script, str(index.project_dir), str(new.session_dir),
            fault, PROJECT_A,
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=SPAWN_DEADLINE_SECONDS,
    )
    assert result.returncode == (23 if fault == "process-exit" else 0), result.stderr
    assert index.status() == before
    assert index.search("original")
    assert not index.search("replacement")
    if fault == "sqlite-error":
        assert not list(index.project_dir.glob(".transcript-index.*.sqlite3*"))
    assert index.rebuild((new,)).generation == before.generation + 1
    assert index.search("replacement")


def test_index_uses_wal(tmp_path: Path) -> None:
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    with sqlite3.connect(index.path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_operator_cli_rebuild_status_and_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    opened = SessionManager(home).create(
        provider="codex",
        model="test",
        cwd=tmp_path,
        project_id=project.project_id,
        auto_project=False,
    )
    source = TranscriptSource(opened.metadata.session_id, opened.store.session_dir)
    opened.store.close()
    _write_rows(
        source,
        [
            _row(1, "user", "operator canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    for arguments in (
        ["project", "index", "demo", "rebuild"],
        ["project", "index", "demo", "status"],
        ["project", "index", "demo", "search", "operator", "canary"],
    ):
        assert run_project(build_parser().parse_args(arguments)) == 0
    output = capsys.readouterr().out
    assert "operator canary" in output
    assert '"generation": 1' in output


def test_operator_cli_search_finishes_a_pending_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    for number in range(3):
        _linked_source(
            registry, project.project_id, tmp_path, f"s{number}", f"cli canary {number}"
        )
    monkeypatch.setattr(index_module, "REBUILD_SLICE_SESSIONS", 1)

    # no session runs, so the CLI itself drives every slice.
    arguments = ["project", "index", "demo", "search", "cli", "canary", "2"]
    assert run_project(build_parser().parse_args(arguments)) == 0

    captured = capsys.readouterr()
    assert "cli canary 2" in captured.out
    assert "rebuilding transcript index" in captured.err


def test_first_v5_search_backfills_linked_sessions_from_v4_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "demo", str(tmp_path))
    source = _source(
        home / "sessions",
        "historical",
        [
            _row(1, "user", "historical backfill canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    (source.session_dir / "meta.json").write_text(
        json.dumps({"project_id": project.project_id}), encoding="utf-8"
    )
    registry.record_session(
        project.project_id,
        session_id=source.session_id,
        transcript_path=str(source.session_dir),
    )
    base_checkout = tmp_path / "base"
    archive = subprocess.run(
        ["git", "archive", V4_REVISION, "src/zeta"],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(base_checkout, filter="data")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(base_checkout / "src")
    built = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from zeta.transcript_search.index import TranscriptIndex, TranscriptSource
index = TranscriptIndex(Path(sys.argv[1]), sys.argv[2])
index.append(TranscriptSource('historical', Path(sys.argv[3])))
assert index.search('historical backfill canary')
print(index.path.name)
""",
            str(registry.root / project.project_id),
            project.project_id,
            str(source.session_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert built.stdout.strip() == "transcript-index.sqlite3"

    search_args = build_parser().parse_args(
        ["project", "index", "demo", "search", "historical", "backfill"]
    )
    assert run_project(search_args) == 0
    first_search = json.loads(capsys.readouterr().out)
    assert first_search, "first v5 search returned [] instead of linked v4 results"

    assert run_project(search_args) == 0
    second_search = json.loads(capsys.readouterr().out)
    assert second_search == first_search
    assert run_project(
        build_parser().parse_args(["project", "index", "demo", "status"])
    ) == 0
    assert json.loads(capsys.readouterr().out)["generation"] == 1

    assert run_project(
        build_parser().parse_args(["project", "index", "demo", "rebuild"])
    ) == 0
    capsys.readouterr()
    assert run_project(search_args) == 0
    rebuilt_search = json.loads(capsys.readouterr().out)
    assert rebuilt_search == first_search


@pytest.mark.asyncio
async def test_refreshes_coalesce_per_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "coalesce"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    (source.session_dir / "meta.json").write_text(
        json.dumps({"project_id": PROJECT_A}), encoding="utf-8"
    )
    batches: list[tuple[str, ...]] = []
    original = refresh_module._refresh_sources

    def observe(root: Path, project_id: str, sources) -> None:
        batches.append(tuple(item.session_id for item in sources))
        original(root, project_id, sources)

    # test-contract: seam inject the refresh worker boundary
    monkeypatch.setattr(refresh_module, "_refresh_sources", observe)
    await asyncio.wait_for(
        asyncio.gather(
            *(
                refresh_transcript_index(
                    registry,
                    PROJECT_A,
                    source.session_id,
                    source.session_dir,
                )
                for _ in range(10)
            )
        ),
        10,
    )

    assert batches == [(source.session_id,)]


def _project_sources(tmp_path: Path, *names: str) -> list[TranscriptSource]:
    sources = []
    for name in names:
        source = _source(
            tmp_path / "sessions",
            name,
            [_row(1, "user", f"{name} question"), _row(2, "assistant", "answer", state="completed")],
        )
        (source.session_dir / "meta.json").write_text(
            json.dumps({"project_id": PROJECT_A}), encoding="utf-8"
        )
        sources.append(source)
    return sources


@pytest.mark.asyncio
async def test_refresh_failure_stays_reported_after_another_session_refreshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    first, second = _project_sources(tmp_path, "one", "two")
    original = refresh_module._refresh_sources

    def fail_first(root: Path, project_id: str, sources) -> None:
        if [item.session_id for item in sources] == [first.session_id]:
            raise sqlite3.OperationalError("disk full")
        original(root, project_id, sources)

    # test-contract: seam inject the refresh worker boundary
    monkeypatch.setattr(refresh_module, "_refresh_sources", fail_first)
    with pytest.raises(index_module.TranscriptIndexError, match="disk full"):
        await refresh_transcript_index(registry, PROJECT_A, first.session_id, first.session_dir)
    await refresh_transcript_index(registry, PROJECT_A, second.session_id, second.session_dir)

    failure = transcript_index_refresh_failure(registry, PROJECT_A, first.session_id)
    assert failure is not None and failure.startswith("disk full"), (
        "a later refresh of another session hid the first session's failure"
    )
    assert transcript_index_refresh_failure(registry, PROJECT_A, second.session_id) is None


@pytest.mark.asyncio
async def test_refresh_queued_behind_a_failed_batch_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    first, second = _project_sources(tmp_path, "one", "two")
    original = refresh_module._refresh_sources
    started = threading.Event()
    release = threading.Event()
    batches: list[tuple[str, ...]] = []

    def fail_first_after_release(root: Path, project_id: str, sources) -> None:
        batch = tuple(item.session_id for item in sources)
        batches.append(batch)
        if batch == (first.session_id,):
            started.set()
            if not release.wait(10):
                raise AssertionError("first refresh batch was not released")
            raise sqlite3.OperationalError("disk full")
        original(root, project_id, sources)

    # test-contract: seam hold the first batch in its worker until the second is queued
    monkeypatch.setattr(refresh_module, "_refresh_sources", fail_first_after_release)
    first_refresh = asyncio.ensure_future(
        refresh_transcript_index(registry, PROJECT_A, first.session_id, first.session_dir)
    )
    assert await asyncio.wait_for(asyncio.to_thread(started.wait, 10), 11)
    second_refresh = asyncio.ensure_future(
        refresh_transcript_index(registry, PROJECT_A, second.session_id, second.session_dir)
    )
    await asyncio.sleep(0)  # let the second request join the pending queue
    release.set()
    await asyncio.wait_for(
        asyncio.gather(first_refresh, second_refresh, return_exceptions=True), 10
    )

    assert batches == [(first.session_id,), (second.session_id,)], (
        "a source queued behind a failed batch was never refreshed"
    )
    index = TranscriptIndex(tmp_path / "projects" / PROJECT_A, PROJECT_A)
    assert index.search("two question")
    assert transcript_index_refresh_failure(registry, PROJECT_A, second.session_id) is None


@pytest.mark.asyncio
async def test_refresh_sqlite_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*args, **kwargs) -> None:
        raise sqlite3.OperationalError("disk full")

    # test-contract: seam inject the refresh worker boundary
    monkeypatch.setattr(refresh_module, "_refresh_sources", fail)
    with pytest.raises(index_module.TranscriptIndexError, match="disk full"):
        await refresh_transcript_index(
            ProjectRegistry(tmp_path / "projects"), PROJECT_A, "one", tmp_path / "missing"
        )
    assert "could not refresh transcript index" in caplog.text


@pytest.mark.asyncio
async def test_unexpected_refresh_error_reaches_the_waiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args, **kwargs) -> None:
        raise RuntimeError("index bug")

    # test-contract: seam inject an error outside the handled refresh failures
    monkeypatch.setattr(refresh_module, "_refresh_sources", fail)
    refresh = refresh_transcript_index(
        ProjectRegistry(tmp_path / "projects"), PROJECT_A, "one", tmp_path / "missing"
    )
    with pytest.raises(RuntimeError, match="index bug"):
        await await_or_fail(refresh, what="refresh waiter after an unexpected error")


def test_failed_final_refresh_is_indexed_by_a_later_process_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects_root = tmp_path / "projects"
    registry = ProjectRegistry(projects_root)
    rows = [
        _row(1, "user", "first turn"),
        _row(2, "assistant", "answer", state="completed"),
    ]
    source = _source(tmp_path / "sessions", "one", rows)
    (source.session_dir / "meta.json").write_text(
        json.dumps({"project_id": PROJECT_A}), encoding="utf-8"
    )

    def refresh() -> None:
        asyncio.run(
            refresh_transcript_index(
                registry, PROJECT_A, source.session_id, source.session_dir
            )
        )

    refresh()
    _write_rows(
        source,
        rows
        + [
            _row(3, "user", "finalturncanary"),
            _row(4, "assistant", "answer", state="completed"),
        ],
    )

    def disk_full(self, prepared):
        raise sqlite3.OperationalError("disk full")

    with monkeypatch.context() as patched:
        # test-contract: seam inject a commit failure into the final refresh
        patched.setattr(TranscriptIndex, "_commit_prepared_locked", disk_full)
        with pytest.raises(index_module.TranscriptIndexError, match="disk full"):
            refresh()

    # The session closed and its event loop is gone; a later process searches.
    index = index_module.open_project_index(
        ProjectRegistry(projects_root), PROJECT_A
    )
    assert _result_ids(index, "finalturncanary"), "failed final turn was never indexed"
    assert not index.dirty_path.exists()


def test_dirty_marks_stay_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    monkeypatch.setattr(index_module, "MAX_DIRTY_SOURCES", 1)
    index.mark_dirty([TranscriptSource("one", tmp_path / "sessions" / "one")])
    with pytest.raises(index_module.TranscriptIndexError, match="more than 1"):
        index.mark_dirty([TranscriptSource("two", tmp_path / "sessions" / "two")])
    assert list(json.loads(index.dirty_path.read_bytes())) == ["one"]


def test_deleted_marked_session_does_not_fail_later_refreshes(
    tmp_path: Path,
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    sources = {}
    for session_id in ("gone", "live", "removed"):
        sources[session_id] = _source(
            tmp_path / "sessions",
            session_id,
            [_row(1, "user", session_id), _row(2, "assistant", "a", state="completed")],
        )
        (sources[session_id].session_dir / "meta.json").write_text(
            json.dumps({"project_id": PROJECT_A}), encoding="utf-8"
        )
    index = index_module.open_project_index(registry, PROJECT_A)
    index.mark_dirty([sources["gone"], sources["removed"]])
    shutil.rmtree(sources["gone"].session_dir)
    index.delete_session("removed")
    assert list(json.loads(index.dirty_path.read_bytes())) == ["gone"]

    live = sources["live"]
    asyncio.run(
        refresh_transcript_index(registry, PROJECT_A, "live", live.session_dir)
    )

    assert not index.dirty_path.exists(), "deleted session kept its dirty mark"
    assert _result_ids(index, "live")
    index.mark_dirty([live, TranscriptSource("unlinked", tmp_path / "sessions" / "x")])
    index.rebuild([live])
    # The rebuild did not read "unlinked", so its pending turn must stay marked.
    marks = json.loads(index.dirty_path.read_bytes()) if index.dirty_path.exists() else {}
    assert list(marks) == ["unlinked"], (
        "rebuild cleared marks of sessions it did not re-read"
    )


def test_mark_written_during_refresh_survives_the_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [_row(1, "user", "early"), _row(2, "assistant", "a", state="completed")]
    source = _source(tmp_path / "sessions", "one", rows)
    (source.session_dir / "meta.json").write_text(
        json.dumps({"project_id": PROJECT_A}), encoding="utf-8"
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.mark_dirty([source])
    original = TranscriptIndex.append
    calls = 0

    def append_then_newer_turn(self, item):
        nonlocal calls
        calls += 1
        status = original(self, item)
        if calls == 1:
            # A newer turn lands and is marked after this commit, before the clear.
            _write_rows(
                source,
                rows
                + [
                    _row(3, "user", "latecanary"),
                    _row(4, "assistant", "a", state="completed"),
                ],
            )
            index.mark_dirty([source])
        return status

    monkeypatch.setattr(TranscriptIndex, "append", append_then_newer_turn)
    index.index_dirty()

    assert list(json.loads(index.dirty_path.read_bytes())) == ["one"]
    assert index.search("latecanary")
    assert calls == 2
    assert not index.dirty_path.exists()


@pytest.mark.asyncio
async def test_transient_refresh_failure_retries_pending_session_on_next_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    first = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "first canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    second = _source(
        tmp_path / "sessions",
        "two",
        [
            _row(1, "user", "second canary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    for source in (first, second):
        (source.session_dir / "meta.json").write_text(
            json.dumps({"project_id": PROJECT_A}), encoding="utf-8"
        )
    original = TranscriptIndex._commit_prepared_locked
    calls = 0

    def fail_once(self, prepared):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.OperationalError("database is locked")
        return original(self, prepared)

    # test-contract: seam inject a commit failure below the durable dirty mark
    monkeypatch.setattr(TranscriptIndex, "_commit_prepared_locked", fail_once)
    with pytest.raises(index_module.TranscriptIndexError, match="database is locked"):
        await refresh_transcript_index(
            registry, PROJECT_A, first.session_id, first.session_dir
        )
    await refresh_transcript_index(
        registry, PROJECT_A, second.session_id, second.session_dir
    )

    index = TranscriptIndex(tmp_path / "projects" / PROJECT_A, PROJECT_A)
    assert index.status().session_count == 2
    assert index.search("first canary")
    assert index.search("second canary")


@pytest.mark.asyncio
async def test_failed_durable_append_refresh_stays_degraded_until_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole, TextContent

    projects_root = tmp_path / "projects"
    registry = ProjectRegistry(projects_root)
    store = ConversationStore(tmp_path / "sessions", session_id="one")
    store.enable_persisted_append_tracking()
    metadata = {"project_id": PROJECT_A}
    (store.session_dir / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")

    def message(role: MessageRole, text: str) -> Message:
        key = "zeta.origin" if role == MessageRole.USER else "response_state"
        value = "user" if role == MessageRole.USER else "completed"
        return Message(role, [TextContent(text)], metadata={key: value})

    store.append_message(message(MessageRole.USER, "first indexed question"))
    store.append_message(message(MessageRole.ASSISTANT, "first indexed answer"))
    await refresh_transcript_index(
        ProjectRegistry(projects_root),
        PROJECT_A,
        store.session_id,
        store.session_dir,
        store.take_persisted_appends(),
    )

    await store.append_message_async(message(MessageRole.USER, "durableretrycanary"))
    await store.append_message_async(
        message(MessageRole.ASSISTANT, "durable retry answer")
    )
    receipts = store.take_persisted_appends()
    original_refresh = refresh_module._refresh_sources
    refresh_calls = 0

    def fail_once(*args) -> None:
        nonlocal refresh_calls
        refresh_calls += 1
        if refresh_calls == 1:
            raise sqlite3.OperationalError("disk full")
        original_refresh(*args)

    # test-contract: seam inject the refresh worker boundary
    monkeypatch.setattr(refresh_module, "_refresh_sources", fail_once)
    with pytest.raises(index_module.TranscriptIndexError, match="disk full"):
        await refresh_transcript_index(
            registry,
            PROJECT_A,
            store.session_id,
            store.session_dir,
            receipts,
        )

    index = TranscriptIndex(projects_root / PROJECT_A, PROJECT_A)
    assert any(
        entry.data["message"]["content"][0]["text"] == "durableretrycanary"
        for entry in branch_entries(store)
        if entry.type == "message"
    )
    assert index.search("first indexed question")
    assert index.search("durableretrycanary") == ()
    failure = transcript_index_refresh_failure(
        registry, PROJECT_A, store.session_id
    )
    assert failure == (
        "disk full; pending changes will retry on the next transcript refresh or search"
    )

    await refresh_transcript_index(
        ProjectRegistry(projects_root),
        PROJECT_A,
        store.session_id,
        store.session_dir,
    )

    assert refresh_calls == 2
    assert len(index.search("durableretrycanary")) == 1
    assert (
        transcript_index_refresh_failure(registry, PROJECT_A, store.session_id)
        is None
    )


@pytest.mark.asyncio
async def test_coalesced_receipts_fall_back_to_bounded_full_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.store import PersistedAppend
    from zeta.core.store._log import MAX_PENDING_APPEND_RECEIPTS

    projects_root = tmp_path / "projects"
    registry = ProjectRegistry(projects_root)
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "boundedretrycanary"),
            _row(2, "assistant", "answer", state="completed"),
        ],
    )
    (source.session_dir / "meta.json").write_text(
        json.dumps({"project_id": PROJECT_A}), encoding="utf-8"
    )
    original_refresh = refresh_module._refresh_sources
    batches: list[tuple[TranscriptSource, ...]] = []

    def observe(*args) -> None:
        batches.append(tuple(args[2]))
        original_refresh(*args)

    # test-contract: seam inject the refresh worker boundary
    monkeypatch.setattr(refresh_module, "_refresh_sources", observe)
    receipts = [
        PersistedAppend(
            start_offset=offset,
            end_offset=offset + 1,
            digest=f"{offset:064x}",
            source_device=1,
            source_inode=1,
            before_mtime_ns=offset,
            before_ctime_ns=offset,
            after_mtime_ns=offset + 1,
            after_ctime_ns=offset + 1,
        )
        for offset in range(MAX_PENDING_APPEND_RECEIPTS + 1)
    ]
    await asyncio.wait_for(
        asyncio.gather(
            *(
                refresh_transcript_index(
                    registry,
                    PROJECT_A,
                    source.session_id,
                    source.session_dir,
                    (receipt,),
                )
                for receipt in receipts
            )
        ),
        10,
    )

    assert [[item.append_receipts for item in batch] for batch in batches] == [[None]]
    index = TranscriptIndex(projects_root / PROJECT_A, PROJECT_A)
    assert len(index.search("boundedretrycanary")) == 1


@pytest.mark.asyncio
async def test_append_runs_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    source = _source(
        tmp_path / "sessions",
        "one",
        [_row(1, "user", "ticker"), _row(2, "assistant", "answer", state="completed")],
    )
    (source.session_dir / "meta.json").write_text(
        json.dumps({"project_id": PROJECT_A}), encoding="utf-8"
    )
    event_loop_thread = threading.get_ident()
    refresh_threads: list[int] = []
    original_refresh = refresh_module._refresh_sources

    def observed_refresh(*args) -> None:
        refresh_threads.append(threading.get_ident())
        original_refresh(*args)

    # test-contract: seam inject the refresh worker boundary
    monkeypatch.setattr(refresh_module, "_refresh_sources", observed_refresh)
    await refresh_transcript_index(
        registry, PROJECT_A, source.session_id, source.session_dir
    )

    assert refresh_threads
    assert event_loop_thread not in refresh_threads


def test_mid_file_rewrite_after_digest_window_is_a_known_limit(tmp_path: Path) -> None:
    filler = "x" * (384 * 1024)
    original = [
        _row(1, "user", filler + " oldcanary " + filler),
        _row(2, "assistant", "first answer", state="completed"),
    ]
    source = _source(tmp_path / "sessions", "one", original)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)

    replacement = [
        _row(1, "user", filler + " newcanary " + filler),
        _row(2, "assistant", "first answer", state="completed"),
        _row(3, "user", "appended question"),
        _row(4, "assistant", "appended answer", state="completed"),
    ]
    _write_rows(source, replacement)
    index.append(source)

    # The bounded digest cannot detect edits outside its 64 KiB window.
    assert index.search("oldcanary")
    assert index.search("newcanary") == ()
    assert index.search("appended question")


@pytest.mark.asyncio
async def test_verified_appends_stay_incremental(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole, TextContent

    root = tmp_path / "sessions"
    store = ConversationStore(root, session_id="one")
    store.enable_persisted_append_tracking()
    store.append_message(
        Message(
            MessageRole.USER,
            [TextContent("first question")],
            metadata={"zeta.origin": "user"},
        )
    )
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("first answer")],
            metadata={"response_state": "completed"},
        )
    )
    initial_receipts = store.take_persisted_appends()
    source = TranscriptSource(
        "one", store.session_dir, append_receipts=initial_receipts
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)

    await store.append_message_async(
        Message(
            MessageRole.USER,
            [TextContent("second question")],
            metadata={"zeta.origin": "user"},
        )
    )
    await store.append_message_async(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("second answer")],
            metadata={"response_state": "completed"},
        )
    )
    receipts = store.take_persisted_appends()
    appended_bytes = sum(
        receipt.end_offset - receipt.start_offset for receipt in receipts
    )
    observed: list[object] = []
    original_read = index_module._read_transcript

    def observe(*args, **kwargs):
        result = original_read(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(index_module, "_read_transcript", observe)
    index.append(TranscriptSource("one", store.session_dir, append_receipts=receipts))

    assert len(observed) == 1
    assert observed[0].full is False
    assert observed[0].bytes_read == appended_bytes
    assert index.search("second question")


def test_append_receipt_overflow_forces_correct_full_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.store import ConversationStore
    from zeta.core.store._log import MAX_PENDING_APPEND_RECEIPTS
    from zeta.protocol.types import Message, MessageRole, TextContent

    root = tmp_path / "sessions"
    store = ConversationStore(root, session_id="one")
    store.enable_persisted_append_tracking()
    store.append_message(
        Message(
            MessageRole.USER,
            [TextContent("first question")],
            metadata={"zeta.origin": "user"},
        )
    )
    store.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("first answer")],
            metadata={"response_state": "completed"},
        )
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(
        TranscriptSource(
            "one", store.session_dir, append_receipts=store.take_persisted_appends()
        )
    )

    for turn in range(MAX_PENDING_APPEND_RECEIPTS // 2 + 1):
        store.append_message(
            Message(
                MessageRole.USER,
                [TextContent(f"overflow question {turn}")],
                metadata={"zeta.origin": "user"},
            )
        )
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [TextContent(f"overflow answer {turn}")],
                metadata={"response_state": "completed"},
            )
        )

    assert len(store._persisted_appends) <= MAX_PENDING_APPEND_RECEIPTS
    receipts = store.take_persisted_appends()
    assert receipts is None
    observed: list[object] = []
    original_read = index_module._read_transcript

    def observe(*args, **kwargs):
        result = original_read(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(index_module, "_read_transcript", observe)
    index.append(TranscriptSource("one", store.session_dir, append_receipts=receipts))

    assert len(observed) == 1
    assert observed[0].full is False
    assert observed[0].bytes_read < store.path.stat().st_size
    assert index.search(f"overflow question {MAX_PENDING_APPEND_RECEIPTS // 2}")


def test_unexplained_mtime_change_forces_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(
        tmp_path / "sessions",
        "one",
        [
            _row(1, "user", "first question"),
            _row(2, "assistant", "first answer", state="completed"),
        ],
    )
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)
    with source.conversation_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row(3, "user", "later question")) + "\n")
        handle.write(
            json.dumps(_row(4, "assistant", "later answer", state="completed")) + "\n"
        )

    observed: list[object] = []
    original_read = index_module._read_transcript

    def observe(*args, **kwargs):
        result = original_read(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(index_module, "_read_transcript", observe)
    index.append(source)

    assert len(observed) == 1
    assert observed[0].full is False
    assert observed[0].bytes_read < source.conversation_path.stat().st_size


def test_other_process_append_without_receipt_rereads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole, TextContent

    root = tmp_path / "sessions"
    writer = ConversationStore(root, session_id="one")
    writer.append_message(
        Message(
            MessageRole.USER,
            [TextContent("first question")],
            metadata={"zeta.origin": "user"},
        )
    )
    writer.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("first answer")],
            metadata={"response_state": "completed"},
        )
    )
    source = TranscriptSource("one", writer.session_dir)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    index.append(source)

    other_process = ConversationStore(root, session_id="one")
    other_process.append_message(
        Message(
            MessageRole.USER,
            [TextContent("external question")],
            metadata={"zeta.origin": "user"},
        )
    )
    other_process.append_message(
        Message(
            MessageRole.ASSISTANT,
            [TextContent("external answer")],
            metadata={"response_state": "completed"},
        )
    )

    observed: list[object] = []
    original_read = index_module._read_transcript

    def observe(*args, **kwargs):
        result = original_read(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(index_module, "_read_transcript", observe)
    index.append(source)

    assert len(observed) == 1
    assert observed[0].full is False
    assert observed[0].bytes_read < source.conversation_path.stat().st_size
    assert index.search("external question")


def _append_rows(source: TranscriptSource, rows: list[dict]) -> None:
    with source.conversation_path.open("a", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(row) + "\n" for row in rows))


def _index_units(index: TranscriptIndex, session_id: str = "one") -> list[tuple]:
    with closing(sqlite3.connect(index.path)) as connection:
        return connection.execute(
            "SELECT unit_id, seq_start, seq_end, text FROM units"
            " WHERE session_id = ? ORDER BY unit_id",
            (session_id,),
        ).fetchall()


def _index_cursor(index: TranscriptIndex, session_id: str = "one") -> tuple | None:
    with closing(sqlite3.connect(index.path)) as connection:
        return connection.execute(
            "SELECT * FROM session_cursors WHERE session_id = ?", (session_id,)
        ).fetchone()


def _writer_turn(rows: list[dict], text: str) -> list[dict]:
    seq = rows[-1]["seq"] + 1
    turn = [
        _row(seq, "user", f"{text} question"),
        *_tool_step(seq + 1, f"{text} work"),
        _row(seq + 3, "assistant", f"{text} answer", state="completed"),
    ]
    rows.extend(turn)
    return turn


def _grow_during_every_read(
    monkeypatch: pytest.MonkeyPatch, source: TranscriptSource, rows: list[dict]
) -> list[int]:
    """Append one completed turn while each prepared read renders, like a busy writer."""

    renders: list[int] = []
    original = index_module.render_transcript

    def growing(project_id, session_id, read_rows):
        renders.append(len(read_rows))
        _append_rows(source, _writer_turn(rows, f"writer{len(renders)}"))
        return original(project_id, session_id, read_rows)

    monkeypatch.setattr(index_module, "render_transcript", growing)
    return renders


def _assert_equals_clean_rebuild(tmp_path: Path, index: TranscriptIndex, source) -> None:
    rebuilt = TranscriptIndex(tmp_path / "rebuilt", PROJECT_A)
    rebuilt.rebuild((source,))
    assert _index_units(index) == _index_units(rebuilt)
    assert _index_cursor(index) == _index_cursor(rebuilt)
    for query in ("question", "answer", "writer1", "bash"):
        assert _result_ids(index, query) == _result_ids(rebuilt, query), query


@pytest.mark.parametrize("cold", [True, False], ids=["full-read", "incremental"])
def test_append_commits_a_read_that_a_busy_writer_outgrew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cold: bool
) -> None:
    rows = [_row(1, "user", "seed question"), _row(2, "assistant", "seed answer", state="completed")]
    for turn in range(40):
        _writer_turn(rows, f"history{turn}")
    source = _source(tmp_path / "sessions", "one", rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    if not cold:
        index.append(source)
        _append_rows(source, _writer_turn(rows, "pending"))
    renders = _grow_during_every_read(monkeypatch, source, rows)
    try:
        index.append(source)
    except index_module.TranscriptIndexError as exc:
        pytest.fail(f"append under a busy writer never committed: {exc}")
    assert len(renders) == 1, "a read the writer only appended to was discarded and re-read"
    committed = _index_cursor(index)
    assert committed is not None and committed[1] < source.conversation_path.stat().st_size

    monkeypatch.undo()
    index.append(source)
    _assert_equals_clean_rebuild(tmp_path, index, source)


def test_rebuild_commits_a_read_that_a_busy_writer_outgrew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [_row(1, "user", "seed question"), _row(2, "assistant", "seed answer", state="completed")]
    for turn in range(40):
        _writer_turn(rows, f"history{turn}")
    source = _source(tmp_path / "sessions", "one", rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    renders = _grow_during_every_read(monkeypatch, source, rows)
    try:
        index.rebuild((source,))
    except index_module.TranscriptIndexError as exc:
        pytest.fail(f"rebuild under a busy writer never committed: {exc}")
    assert len(renders) == 1, "a read the writer only appended to was discarded and re-read"

    monkeypatch.undo()
    index.append(source)
    _assert_equals_clean_rebuild(tmp_path, index, source)


def _rewrite_last_read_row(source: TranscriptSource, rows: list[dict], read: int) -> None:
    rows[read - 1]["data"]["message"]["content"][0]["text"] = "rewritten answer"
    _write_rows(source, rows)


def _rewrite_prefix(source: TranscriptSource, rows: list[dict], read: int) -> None:
    rows[0]["data"]["message"]["content"][0]["text"] = "rewritten seed"
    _write_rows(source, rows)


def _rewrite_last_read_row_in_place(source: TranscriptSource, rows: list[dict], read: int) -> None:
    old = json.dumps(rows[read - 1]) + "\n"
    text = rows[read - 1]["data"]["message"]["content"][0]["text"]
    rows[read - 1]["data"]["message"]["content"][0]["text"] = text.upper()
    new = json.dumps(rows[read - 1]) + "\n"
    assert len(new) == len(old)
    content = source.conversation_path.read_bytes()
    start = content.index(old.encode())
    assert start > source_module.PREFIX_DIGEST_BYTES, "the rewrite must lie past the prefix digest"
    with source.conversation_path.open("r+b") as handle:
        handle.seek(start)
        handle.write(new.encode())
    _append_rows(source, rows[read:])


def _replace_file(source: TranscriptSource, rows: list[dict], read: int) -> None:
    replacement = source.conversation_path.with_name("replacement.jsonl")
    replacement.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    os.replace(replacement, source.conversation_path)


@pytest.mark.parametrize(
    "change",
    [_rewrite_last_read_row, _rewrite_last_read_row_in_place, _rewrite_prefix, _replace_file],
    ids=lambda f: f.__name__,
)
def test_growth_that_is_not_a_pure_append_rereads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change
) -> None:
    rows = [_row(1, "user", "seed question"), _row(2, "assistant", "seed answer", state="completed")]
    for turn in range(10):
        _writer_turn(rows, f"history{turn} " + "padding " * 1000)
    source = _source(tmp_path / "sessions", "one", rows)
    assert source.conversation_path.stat().st_size > source_module.PREFIX_DIGEST_BYTES
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    renders: list[int] = []
    original = index_module.render_transcript

    def changing(project_id, session_id, read_rows):
        renders.append(len(read_rows))
        if len(renders) == 1:
            _writer_turn(rows, "grown")
            change(source, rows, len(read_rows))
        return original(project_id, session_id, read_rows)

    monkeypatch.setattr(index_module, "render_transcript", changing)
    index.append(source)
    assert len(renders) == 2
    monkeypatch.undo()
    _assert_equals_clean_rebuild(tmp_path, index, source)


def test_torn_read_end_keeps_the_unchanged_source_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [_row(1, "user", "seed question"), _row(2, "assistant", "seed answer", state="completed")]
    source = _source(tmp_path / "sessions", "one", rows)
    torn = _writer_turn(rows, "torn")
    line = "".join(json.dumps(row) + "\n" for row in torn)
    with source.conversation_path.open("a", encoding="utf-8") as handle:
        handle.write(line[:-7])
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    renders: list[int] = []
    original = index_module.render_transcript

    def finishing(project_id, session_id, read_rows):
        renders.append(len(read_rows))
        if len(renders) == 1:
            with source.conversation_path.open("a", encoding="utf-8") as handle:
                handle.write(line[-7:])
        return original(project_id, session_id, read_rows)

    monkeypatch.setattr(index_module, "render_transcript", finishing)
    index.append(source)
    assert len(renders) == 2
    monkeypatch.undo()
    _assert_equals_clean_rebuild(tmp_path, index, source)


@pytest.mark.parametrize("seed", range(12))
def test_seeded_busy_writer_appends_equal_a_clean_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Long tool turns, open turns, non-message rows, forks, skipped refreshes.

    After every commit the units equal a clean index of the bytes the cursor
    covers; at rest the units, cursor, and results equal a clean rebuild.
    """

    rng = random.Random(seed)
    rows = [_row(1, "user", "seed question"), _row(2, "assistant", "seed answer", state="completed")]
    source = _source(tmp_path / "sessions", "one", rows)
    index = TranscriptIndex(tmp_path / "project", PROJECT_A)
    original = index_module.render_transcript

    def next_rows() -> list[dict]:
        seq = rows[-1]["seq"] + 1
        kind = rng.random()
        if kind < 0.15 and len(rows) > 4:
            fork = _row(seq, "user", f"fork{seq} question")
            fork["parent_id"] = rng.choice(rows[:-2])["id"]
            new = [fork, _row(seq + 1, "assistant", f"fork{seq} answer", state="completed")]
        elif kind < 0.3:
            warning = {
                "seq": seq,
                "id": f"r-{seq}",
                "parent_id": f"r-{seq - 1}",
                "lane": "main",
                "type": "warning",
                "data": {"message": f"compaction{seq}"},
            }
            new = [warning]
        else:
            new = [_row(seq, "user", f"turn{seq} question")]
            for step in range(rng.choice((0, 1, 3, 20))):
                new.extend(_tool_step(seq + 1 + 2 * step, f"turn{seq} step{step}"))
            if rng.random() < 0.8:
                new.append(
                    _row(seq + len(new), "assistant", f"turn{seq} answer", state="completed")
                )
        rows.extend(new)
        return new

    def maybe_growing(project_id, session_id, read_rows):
        if rng.random() < 0.5:
            _append_rows(source, next_rows())
        return original(project_id, session_id, read_rows)

    monkeypatch.setattr(index_module, "render_transcript", maybe_growing)
    for step in range(25):
        for _ in range(rng.randrange(1, 4)):
            _append_rows(source, next_rows())
        if rng.random() < 0.2:
            continue  # the writer crashed before its refresh ran
        index.append(source)
        cursor = _index_cursor(index)
        assert cursor is not None
        prefix_root = tmp_path / f"prefix{step}"
        _source(prefix_root, "one", []).conversation_path.write_bytes(
            source.conversation_path.read_bytes()[: cursor[1]]
        )
        clean = TranscriptIndex(tmp_path / f"clean{step}", PROJECT_A)
        clean.rebuild((TranscriptSource("one", prefix_root / "one"),))
        assert _index_units(index) == _index_units(clean), step

    monkeypatch.undo()
    index.append(source)
    _assert_equals_clean_rebuild(tmp_path, index, source)
