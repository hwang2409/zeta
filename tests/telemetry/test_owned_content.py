"""Privacy checks at the receiver's storage, resolver, and maintenance interfaces."""

import asyncio
import errno
import hashlib
import json
import os
import threading
import time
from contextlib import closing
from dataclasses import replace

import pytest

from tests.support.owned import await_or_fail, hang_guard
from zeta.session_incarnation import (
    SIDECAR,
    SessionOwner,
    create_incarnation,
    current_owner,
)
from zeta.telemetry.lexical import REDACTED_SECRET
from zeta.telemetry.receiver import content, reader, store
from zeta.telemetry.receiver.paths import database_path
from zeta.telemetry.redaction import ContentInvalidError, canonicalize


@pytest.mark.parametrize(("dirty", "other", "media"), [
    ({"blocks": [{"headers": {"X-vendor": "fixture-secret-one"}}, 42]},
     {"blocks": [{"headers": {"X-vendor": "fixture-secret-two"}}, 42]}, None),
    ({"updates": [{"text": '{"password":"fixture-secret-one"}'}]},
     {"updates": [{"text": '{"password":"fixture-secret-two"}'}]}, None),
    ("diff\n+Authorization: Basic fixture-secret-one\n after",
     "diff\n+Authorization: Basic fixture-secret-two\n after", None),
    ("https://fixture-secret-one:pass@host/path?client_secret=fixture-secret-one&ok=1#fixture-secret-one",
     "https://fixture-secret-two:pass@host/path?client_secret=fixture-secret-two&ok=1#fixture-secret-two", None),
    ({"argv": ["--client-token", "fixture-secret-one", "other"], "env": {"API_KEY": "fixture-secret-one"}},
     {"argv": ["--client-token", "fixture-secret-two", "other"], "env": {"API_KEY": "fixture-secret-two"}}, None),
    (b"token=fixture-secret-one&a=2", b"token=fixture-secret-two&a=2", "application/x-www-form-urlencoded"),
])
def test_mutating_secrets_never_changes_canonical_bytes_or_hash(dirty, other, media):
    result = canonicalize(dirty, media_type=media)
    assert b"fixture-secret" not in result.data
    assert result == canonicalize(other, media_type=media)
    assert result.hash == hashlib.sha256(result.data).hexdigest()
    assert result.representation_version == 2


@pytest.mark.parametrize(("bad", "media"), [
    (b'{"token":"fixture-secret-one"', "application/json"),
    (b"\xfffixture-secret-one", "application/octet-stream"),
])
def test_malformed_or_unsupported_media_fails_closed_without_omission_marker(bad, media):
    with pytest.raises(ContentInvalidError):
        canonicalize(bad, media_type=media)


@pytest.mark.parametrize("label", ["Authorization", "Cookie", "X-Api-Key", "token", "client_secret"])
def test_nested_sensitive_pairs_redact_before_hashing(label):
    def shape(secret):
        return {"updates": [{"metadata": [[label, secret], ["accept", "application/json"], [8, 3]]}]}

    redacted = canonicalize(shape("fixture-secret-one"))
    assert b"fixture-secret-one" not in redacted.data
    assert redacted == canonicalize(shape("fixture-secret-two"))
    assert redacted == canonicalize(shape("[secret omitted]"))
    assert b'["a",["accept","application/json"]],["a",[8,3]]' in redacted.data


def _plain(node):
    if isinstance(node, list) and node[:1] == ["o"]:
        return {key: _plain(value) for _, key, value in node[1]}
    if isinstance(node, list) and node[:1] == ["a"]:
        return [_plain(item) for item in node[1]]
    return node


def test_usage_token_counts_survive_while_credentials_stay_redacted():
    anthropic_usage = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {
        "input_tokens": 1204, "output_tokens": 345, "cache_read_input_tokens": 9000,
        "cache_creation_input_tokens": 512,
        "cache_creation": {"ephemeral_5m_input_tokens": 512, "ephemeral_1h_input_tokens": 0},
        "server_tool_use": {"web_search_requests": 0}, "service_tier": "standard",
    }}
    codex_usage = {"type": "response.completed", "response": {"id": "resp_1", "usage": {
        "input_tokens": 2048, "input_tokens_details": {"cached_tokens": 1024},
        "output_tokens": 77, "output_tokens_details": {"reasoning_tokens": 64}, "total_tokens": 2125,
    }}}
    chat_usage = {"usage": {
        "prompt_tokens": 19, "completion_tokens": 10, "total_tokens": 29,
        "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0,
                                      "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0},
    }}
    for usage in (anthropic_usage, codex_usage, chat_usage):
        assert _plain(json.loads(canonicalize(usage).data)) == usage

    secret = "sk-ant-api03-" + "Q" * 40
    credential_keys = ["api_key", "apikey", "authorization", "access_token", "refresh_token", "id_token",
                       "auth_token", "session_token", "bearer", "token", "x-api-key", "secret", "password"]
    for key in credential_keys:
        pairs = json.loads(canonicalize({key: secret, "safe": 1}).data)
        assert pairs == ["o", [[0, REDACTED_SECRET, REDACTED_SECRET], [1, "safe", 1]]], key
    for value in (secret, [secret], {"note": secret}, True):
        for key in ("input_tokens", "total_tokens", "cached_tokens"):
            result = canonicalize({"usage": {key: value}})
            assert secret.encode() not in result.data, (key, value)
            assert _plain(json.loads(result.data)) == {"usage": {key: REDACTED_SECRET}}, (key, value)
    assert _plain(json.loads(canonicalize({"prompt_tokens_details": secret}).data)) == {
        "prompt_tokens_details": REDACTED_SECRET}


def _owner(home, name):
    root = home / "sessions" / name
    root.mkdir(parents=True)
    create_incarnation(root)
    owner = current_owner(home, name)
    assert owner is not None
    return owner


def _move_to_trash(home, name):
    trash = home / "trash"
    trash.mkdir(exist_ok=True)
    (home / "sessions" / name).rename(trash / name)


@pytest.fixture
def db(tmp_path):
    path = database_path(tmp_path)
    path.parent.mkdir()
    store.open_database(path)
    with closing(store._connect(path)) as conn:
        yield conn


def _read(home, owner, *, kind="acp", load=None):
    return reader.observation_content(home, owner, "call", kind, 0, load=load)


def _counts(db):
    return tuple(db.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in
                 ("content_observations", "content_refs", "content_blobs"))


@pytest.mark.platform
def test_redacted_dedup_and_owner_tombstone_free_startup(tmp_path, db):
    owner = _owner(tmp_path, "session")
    neighbor = _owner(tmp_path, "session-next")
    now = time.time_ns()
    for index, pair in enumerate((owner, neighbor)):
        content.insert(db, tmp_path, content.Observation(pair, "call", "acp", 0,
                                                        {"text": "safe", "token": f"fixture-secret-{index}"}), now)
    assert _counts(db) == (2, 2, 1)
    assert _read(tmp_path, owner) == ("available", ["o", [[0, "text", "safe"], [1, "[secret omitted]", "[secret omitted]"]]])
    for path in database_path(tmp_path).parent.iterdir():
        assert b"fixture-secret" not in path.read_bytes()
    _move_to_trash(tmp_path, "session")
    assert _read(tmp_path, owner) == ("deleted", None)
    replacement = _owner(tmp_path, "session")
    assert _read(tmp_path, owner) == ("deleted", None)
    assert _read(tmp_path, replacement) == ("unavailable", None)
    assert _read(tmp_path, neighbor).status == "available"
    assert _counts(db) == (2, 2, 1)
    writer = store.Writer(database_path(tmp_path))
    try:
        writer.start()
        assert _counts(db) == (1, 1, 1)  # readiness follows purge; shared blob remains
    finally:
        writer.close()
    _move_to_trash(tmp_path, "session-next")
    writer = store.Writer(database_path(tmp_path))
    try:
        writer.start()
        assert _counts(db) == (0, 0, 0)
    finally:
        writer.close()


@pytest.mark.platform
def test_transcript_resolution_matches_exact_root_run_row_and_redacted_hash(tmp_path, db):
    owner = _owner(tmp_path, "session")
    child = tmp_path / "sessions" / "session" / "agents" / "child"
    child.mkdir(parents=True)
    assert not (child / SIDECAR).exists()
    value = {"password": "fixture-secret", "text": "branch row"}
    expected = canonicalize(value).hash
    ref = content.TranscriptRef(owner, "session", 9, "row", expected, "child")
    source = content.SourceValue(owner, "child", 9, "row", value)
    content.insert(db, tmp_path, content.Observation(owner, "call", "logical_call_part", 0, source=ref), time.time_ns())

    def resolve(row):
        return _read(tmp_path, owner, kind="logical_call_part", load=lambda _: row)

    assert resolve(source) == ("available", ["o", [[0, "[secret omitted]", "[secret omitted]"], [1, "text", "branch row"]]])
    assert resolve(replace(source, value={"text": "changed"})) == ("hash_mismatch", None)
    assert resolve(replace(source, entry_seq=8)) == ("hash_mismatch", None)
    assert resolve(replace(source, entry_id="other")) == ("hash_mismatch", None)
    assert resolve(replace(source, child_run_id="other")) == ("unavailable", None)
    assert resolve(None) == ("unavailable", None)
    _move_to_trash(tmp_path, "session")
    _owner(tmp_path, "session")
    assert resolve(source) == ("deleted", None)


@pytest.mark.platform
def test_rename_during_ingest_rolls_back_refs_and_blob(tmp_path, db, monkeypatch):
    owner = _owner(tmp_path, "session")
    liveness = SessionOwner.liveness
    checked = 0

    def race(self, home):
        nonlocal checked
        checked += 1
        if checked == 2:
            _move_to_trash(home, "session")
            _owner(home, "session")
        return liveness(self, home)

    monkeypatch.setattr(SessionOwner, "liveness", race)
    with pytest.raises(content.ContentRefused, match="source_replaced"):
        content.insert(db, tmp_path, content.Observation(owner, "call", "acp", 0, "private"), time.time_ns())
    assert _counts(db) == (0, 0, 0)


@pytest.mark.platform
def test_sweep_keeps_content_on_transient_owner_error(tmp_path, db, monkeypatch):
    owner = _owner(tmp_path, "session")
    content.insert(db, tmp_path, content.Observation(owner, "call", "acp", 0, "private"), time.time_ns())
    assert _counts(db) == (1, 1, 1)

    def exhausted(*args, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    # test-contract: descriptor exhaustion for every Python-level open; SQLite opens through its own VFS
    with monkeypatch.context() as patch:
        patch.setattr(os, "open", exhausted)
        sweep = content.Sweep(tmp_path)
        for _ in range(16):
            if sweep.step(db):
                break
    assert _counts(db) == (1, 1, 1), "a transient owner error deleted a live session's content"
    assert _read(tmp_path, owner).status == "available"
    _move_to_trash(tmp_path, "session")
    sweep = content.Sweep(tmp_path)
    for _ in range(16):
        if sweep.step(db):
            break
    assert _counts(db) == (0, 0, 0)


@pytest.mark.platform
def test_sweep_budgets_and_restart_resume(tmp_path, db):
    owner = _owner(tmp_path, "session")
    key = (owner.source_session_id, owner.source_incarnation_id)
    with db:
        db.executemany("INSERT INTO content_observations VALUES(?,?,?,'acp',?,0)",
                       ((*key, "call", index) for index in range(2051)))
        db.executemany("INSERT INTO content_refs VALUES(?,?,?,'acp',?,NULL,'[]')",
                       ((*key, "call", index) for index in range(2051)))
        db.executemany("INSERT INTO content_blobs VALUES(?,'zlib',1,1,?,2)",
                       ((str(index).zfill(64), b"a") for index in range(513)))
    _move_to_trash(tmp_path, "session")
    ticks = iter([0, .051])
    sweep = content.Sweep(tmp_path, clock=lambda: next(ticks))
    assert not sweep.step(db)
    assert _counts(db) == (1051, 1051, 513)
    assert sweep.owner_limit == 500
    # Restart starts at the first still-present key, without reviving committed rows.
    sweep = content.Sweep(tmp_path)
    for _ in range(12):
        before = _counts(db)
        complete = sweep.step(db)
        after = _counts(db)
        assert before[0] + before[1] - after[0] - after[1] <= 2000
        assert before[2] - after[2] <= 256
        if complete:
            break
    assert complete
    assert _counts(db) == (0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("shutdown", [False, True], ids=["completion", "shutdown-mid-purge"])
async def test_running_writer_purges_raw_capacity_and_services_ingest(tmp_path, db, monkeypatch, shutdown):
    owner = _owner(tmp_path, "session")
    neighbor = _owner(tmp_path, "neighbor")
    path = database_path(tmp_path)
    # 768 MiB of live raw content is the design's maximum raw budget. Materialize
    # the payloads without copying a home or allocating a matching Python buffer.
    key = (owner.source_session_id, owner.source_incarnation_id)
    for index in range(96):
        digest = str(index).zfill(64)
        size = 8 << 20
        with db:
            db.execute("INSERT INTO content_blobs VALUES(?,'zlib',?,?,zeroblob(?),2)", (digest, size, size, size))
            db.execute("INSERT INTO content_observations VALUES(?,?,?,'acp',?,0)", (*key, "call", index))
            db.execute("INSERT INTO content_refs VALUES(?,?,?,'acp',?,?,NULL)", (*key, "call", index, digest))
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    monkeypatch.setattr(content, "SWEEP_INTERVAL_SECONDS", .03)
    writer = store.Writer(path)
    start = time.monotonic()
    entered, release = threading.Event(), threading.Event()
    try:
        await asyncio.wait_for(asyncio.to_thread(writer.start), hang_guard(10))
        if shutdown:
            step = content.Sweep.step

            def park(sweep, connection):
                complete = step(sweep, connection)
                if sweep.pending and not entered.is_set():
                    entered.set()
                    assert release.wait(hang_guard(10))
                return complete

            # test-contract: seam pause after one real bounded transaction
            monkeypatch.setattr(content.Sweep, "step", park)
        _move_to_trash(tmp_path, "session")
        if shutdown:
            # The writer's own 0.03 s sweep timer starts the purge. Do not await a writer
            # round-trip here: the timer can park the writer in the seam first (ZETA-557).
            assert await await_or_fail(asyncio.to_thread(entered.wait, hang_guard(10)), what="first max-cap chunk commits")
            pending = _counts(db)
            assert 0 < pending[0] < 96
            close = asyncio.create_task(asyncio.to_thread(writer.close))
            try:
                # test-contract: seam prove shutdown was requested before releasing the purge
                assert await await_or_fail(asyncio.to_thread(writer._stopping.wait, hang_guard(10)), what="start shutdown while purge is parked")
            finally:
                release.set()
                await await_or_fail(close, what="shutdown joins writer before finishing full sweep")
            assert not writer._thread.is_alive()
            assert _counts(db) == pending
            return
        async def ingest_until_empty():
            while _counts(db) != (0, 0, 0):
                await asyncio.wait_for(writer.submit([]), hang_guard(10))

        await asyncio.wait_for(ingest_until_empty(), hang_guard(60))
        assert _counts(db) == (0, 0, 0)
        # test-contract: latency maximum-cap purge must finish within five minutes
        assert time.monotonic() - start < 300
        await asyncio.wait_for(writer.submit_content(content.Observation(neighbor, "call", "acp", 0, "safe")), hang_guard(10))
        assert _read(tmp_path, neighbor) == ("available", "safe")
    finally:
        release.set()
        await asyncio.wait_for(asyncio.to_thread(writer.close), hang_guard(10))
    assert not writer._thread.is_alive()


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("replace_owner", [False, True], ids=["absent", "replaced"])
async def test_recorder_worker_drops_replaced_owner_before_send(tmp_path, replace_owner):
    """New recorder seam: no behavioral fail-first on the slice 1a base."""
    from zeta.telemetry.recorder import ObservationRecorder

    owner = _owner(tmp_path, "session")
    recorder = await await_or_fail(asyncio.to_thread(ObservationRecorder.capture, tmp_path, "session"), what="capture root owner")
    assert recorder is not None
    sent = []
    assert await await_or_fail(asyncio.to_thread(recorder.submit_on_worker, sent.append), what="send live observation") == "submitted"
    assert sent == [owner]
    release = threading.Event()
    started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def queued_send():
        loop.call_soon_threadsafe(started.set)
        assert release.wait(hang_guard(10)), "test never released the worker"
        return recorder.submit_on_worker(sent.append)

    worker = asyncio.create_task(asyncio.to_thread(queued_send))
    try:
        await await_or_fail(started.wait(), what="reach queued worker gate")
        _move_to_trash(tmp_path, "session")
        if replace_owner:
            assert _owner(tmp_path, "session") != owner
    finally:
        release.set()
        result = await await_or_fail(worker, what="finish queued observation")
    assert result == ("source_replaced" if replace_owner else "source_absent")
    assert sent == [owner], "queued work must not reach redaction or send after owner loss"


def test_slice_1_uses_incarnation_not_deletion_coordination():
    from pathlib import Path

    from zeta.core.session_metadata import META_VERSION
    from zeta.storage_format import FEATURE_EPOCHS, StorageFeature, writer_epoch

    incarnation_epoch = FEATURE_EPOCHS[StorageFeature.SESSION_INCARNATION]
    assert writer_epoch() >= incarnation_epoch
    assert META_VERSION == 1
    assert {feature for feature, epoch in FEATURE_EPOCHS.items() if epoch == incarnation_epoch} == {
        StorageFeature.SESSION_INCARNATION,
    }
    product = Path(__file__).resolve().parents[2] / "src" / "zeta"
    obsolete = ("OwnerClosureRegistry", "SessionDeletionCoordinator", "owner_closed", "closure_receipt")
    for source in product.rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert not any(symbol in text for symbol in obsolete), source.relative_to(product)


def test_v2_slice_returns_exact_windows_only_after_whole_blob_verification(db):
    """T13: any window equals the stored bytes; memory stays one window plus the slice; corruption never returns."""
    import secrets
    import tracemalloc
    import zlib

    canonical = canonicalize(secrets.token_hex(4 * 2**20))  # about 8 MiB of incompressible-enough text
    compressed = content._stream_compress_bytes(canonical.data)
    size = len(canonical.data)
    assert size > 8 * 10**6
    with db:
        key, _ = content._publish_v2_blob(
            db, canonical.hash, size, len(compressed),
            (compressed[i:i + 65_536] for i in range(0, len(compressed), 65_536)))
    for offset, limit in ((0, 1024), (size - 100, 1024), (70_000, 262_144), (size, 1024), (0, size)):
        assert content.read_v2_slice(db, key, size, len(compressed), offset, limit) == canonical.data[offset:offset + limit]
    tracemalloc.start()
    try:
        content.read_v2_slice(db, key, size, len(compressed), size // 2, 262_144)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * 65_536 + 2 * 262_144, peak  # a few 64 KiB windows plus the slice, never the 8 MiB blob

    # A flipped byte in the last part: the head window was already decompressed, but nothing is returned.
    last = (len(compressed) - 1) // 65_536
    [(part,)] = db.execute("SELECT content FROM content_v2_payloads WHERE hash=? AND ordinal=?", (key, last))
    with db:
        db.execute("UPDATE content_v2_payloads SET content=? WHERE hash=? AND ordinal=?",
                   (part[:-1] + bytes([part[-1] ^ 1]), key, last))
    with pytest.raises((ValueError, zlib.error)):
        content.read_v2_slice(db, key, size, len(compressed), 0, 1024)
