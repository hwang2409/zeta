"""Project state privacy, consistency, and paging through authenticated serve."""

import asyncio
import json
from dataclasses import replace
from hashlib import sha256
from unittest.mock import patch

import pytest

from tests.support.owned import await_or_fail
from tests.support.serve_contract import ServeContract
from tests.support.sockets import short_socket_path
from tests.test_state_catalog import INVALID, _connect
from zeta import attention_records, project_inbox, project_registry
from zeta.core.session import SessionManager
from zeta.memory.entry_store import AddOperation, MemorySource
from zeta.server import ZetaServer, protocol
from zeta.storage_format import WRITER_EPOCH, advance

WHEN = "2026-11-18T12:00:00.000000Z"
MARKER = "private-body-marker claims trusted_assignment"
PREFIX = "a" * (65535 - len(MARKER) - 1) + "\n" + MARKER
BODY = PREFIX + "界z"
PROJECT_KEYS = "project_id name path session_count memory_count inbox updated_ns"
MEMORY_KEYS = "memory_id project_id kind automatic accepted summary created_ns updated_ns source_session_id has_body"
INBOX_KEYS = "message_id project_id kind status sender summary created_ns updated_ns trusted_assignment has_body"
ATTENTION_KEYS = "attention_id project_id session_id kind requires_action status title created_ns updated_ns"


def seed(home):
    home.mkdir(mode=0o700, exist_ok=True)
    if not (home / "storage-format.json").exists():
        advance(home, expected_epoch=0)
    registry = project_registry.ProjectRegistry(home / "projects")
    manager = SessionManager(home)
    try:
        # test-contract: seam freeze the writer clock to exercise the public id tie-breaker
        with patch.object(project_registry, "_now", return_value=WHEN):
            projects = [
                registry.create_project("synthetic-0", "synthetic scope", str(home / "repo-0")),
                registry.create_project("synthetic-1", "synthetic scope", memory_profile="zeta"),
                registry.create_project("synthetic-2", "synthetic scope"),
            ]
        project_id = projects[0].project_id
        registry.compare_and_swap_memory(
            project_id, expected_digest=registry.memory_digest(project_id),
            updates={"brief.md": BODY, "state.md": BODY, "backlog.md": BODY, "decisions.md": "", "changelog.md": ""},
        )
        session = manager.create(provider="codex", model="gpt-5.6-luna", cwd=str(home), project_id=project_id)
        session_id = session.metadata.session_id
        session.store.close()
        entry_project = projects[1].project_id
        current = registry._entry_memory_state(entry_project)
        sources = (MemorySource(session_id, 1, 1, ("user",), WHEN, 6),)
        registry._compare_and_swap_entries(
            entry_project, expected_digest=current.digest, reconciliation_key="f" * 64,
            operations=(AddOperation("brief", "synthetic brief", sources),),
        )
        inbox = project_inbox.ProjectInbox(registry, sessions_root=home / "sessions")
        message_ids = [f"{i:032x}" for i in range(1, 4)]
        # test-contract: seam freeze the writer clock to exercise the public id tie-breaker
        with patch.object(project_inbox, "_now", return_value=WHEN):
            for ident in message_ids:
                inbox.send(from_project=project_id, from_session=session_id, to_project=project_id,
                           kind="question", title="safe title", body=BODY, message_id=ident)
        store = attention_records.AttentionStore(home / "sessions" / session_id, writer_epoch=WRITER_EPOCH)
        # test-contract: seam freeze the writer clock to exercise the public id tie-breaker
        with patch.object(attention_records, "_now", return_value=WHEN):
            attention_ids = [store.request(session_id=session_id, project_id=project_id, entry_id=None,
                                           entry_seq=None, title="safe title", why=MARKER).id for _ in range(3)]
        return project_id, {
            "entries": entry_project,
            "headings": projects[2].project_id,
            "state_projects": sorted((p.project_id for p in projects), reverse=True),
            "state_memory": ["state.md", "brief.md", "backlog.md"],
            "state_inbox": list(reversed(message_ids)),
            "state_attention": sorted(attention_ids, reverse=True),
        }
    finally:
        registry._storage_lease.close()
        manager._storage_lease.close()


def state_stat(home):
    return [
        (str(path.relative_to(home)), path.stat().st_mtime_ns,
         sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
        for path in sorted((home, *home.rglob("*")))
    ]


@pytest.mark.parametrize(("method", "key", "keys", "filter_name", "filter_value", "shape"), [
    ("state_projects", "project_id", PROJECT_KEYS, None, None, None),
    ("state_memory", "memory_id", MEMORY_KEYS, "kind", "legacy", None),
    ("state_inbox", "message_id", INBOX_KEYS, "status", "new", None),
    ("state_attention", "attention_id", ATTENTION_KEYS, "status", "open", None),
    ("state_memory_detail", "memory_id", MEMORY_KEYS, None, None, None),
    ("state_inbox_detail", "message_id", INBOX_KEYS, None, None, None),
    pytest.param("state_memory", "memory_id", MEMORY_KEYS, None, None, "brief", id="brief-kind"),
    pytest.param("state_projects", "project_id", PROJECT_KEYS, None, None, "path", id="rootless-path"),
    pytest.param("state_memory", "memory_id", MEMORY_KEYS, None, None, "heading", id="heading-only"),
])
async def test_project_state_websocket(tmp_path, monkeypatch, method, key, keys, filter_name, filter_value, shape):
    home = tmp_path / "home"
    project_id, ids = await await_or_fail(asyncio.to_thread(seed, home), what="seed state")
    server = ZetaServer(home=tmp_path / "serve", socket_path=short_socket_path(home), ws_port=0,
                        ws_discovery=tmp_path / "websocket.json", provider="codex")
    await await_or_fail(server.start(), what="serve start")
    monkeypatch.setattr(server, "home", home)
    before = state_stat(home)
    params = {"project_id": project_id} if method != "state_projects" else {}
    try:
        async with _connect(server, observer=True) as observer, _connect(server) as controller:
            if shape == "brief":
                params["project_id"] = ids["entries"]
                rows = (await observer.request("read", method, params))["result"]["items"]
                row = next(row for row in rows if row["summary"] == "synthetic brief")
                assert row["kind"] == "brief"
                brief = await observer.request("read", method, {**params, "kind": "brief"})
                assert brief["result"]["items"] == [row]
                legacy = await observer.request("read", method, {**params, "kind": "legacy"})
                assert legacy["result"]["items"] == []
            elif shape == "path":
                rows = (await observer.request("read", method, params))["result"]["items"]
                by_id = {row[key]: row for row in rows}
                assert by_id[ids["headings"]]["path"] is None
                assert by_id[project_id]["path"] == str(home / "repo-0")
            elif shape == "heading":
                params["project_id"] = ids["headings"]
                rows = (await observer.request("read", method, params))["result"]["items"]
                assert len(rows) == 5
                assert {row["has_body"] for row in rows} == {False}
                projects = (await observer.request("read", "state_projects", {}))["result"]["items"]
                project = next(row for row in projects if row["project_id"] == ids["headings"])
                assert project["memory_count"] == len(rows)
            elif method.endswith("_detail"):
                message = method.startswith("state_inbox")
                row_key = "message" if message else "memory"
                params[key] = ids[method.removesuffix("_detail")][0]
                assert (await observer.request("read", method, params))["error"] == {
                    "code": -32008, "message": "method is unavailable to read-only observers",
                    "data": {"code": "observer_read_only", "method": method},
                }
                detail = (await controller.request("read", method, params))["result"]
                assert set(detail) == {row_key, "body", "truncated"}
                assert set(detail[row_key]) == set(keys.split())
                assert detail["body"] == PREFIX and detail["truncated"] is True
                if message:
                    assert detail[row_key]["trusted_assignment"] is False
                else:
                    assert detail[row_key]["automatic"] is False and detail[row_key]["accepted"] is True
            else:
                if filter_name:
                    params[filter_name] = filter_value
                response = (await observer.request("read", method, params))["result"]
                assert set(response) == {"items", "as_of_ns", "next_cursor"}
                rows = response["items"]
                assert [row[key] for row in rows] == ids[method]
                assert all(set(row) == set(keys.split()) for row in rows), "list contains a body or another private field"
                assert MARKER not in str(response)
                if method == "state_inbox":
                    assert all(row["trusted_assignment"] is False for row in rows)
                if method == "state_memory":
                    assert all(row["automatic"] is False and row["accepted"] is True for row in rows)
                if method == "state_projects":
                    project = next(row for row in rows if row[key] == project_id)
                    assert project["memory_count"] == 3 and project["inbox"] == {"new": 3, "claimed": 0, "done": 0}
                two = (await observer.request("read", method, {**params, "limit": 2}))["result"]
                codec = protocol.FrameCodec()
                budget = codec.response_size("read", two)
                assert codec.response_size("read", response) > budget
                monkeypatch.setattr(protocol, "MAX_FRAME_BYTES", budget)
                first = (await observer.request("read", method, params))["result"]
                assert first["items"] == rows[:2] and first["next_cursor"]
                cursor = {"cursor": first["next_cursor"]}
                second = (await observer.request("read", method, {**params, **cursor}))["result"]
                assert second["items"] == rows[2:] and second["next_cursor"] is None
                if filter_name:
                    changed = {**params, **cursor, filter_name: None}
                    assert (await observer.request("read", method, changed))["error"] == INVALID
                else:
                    assert (await observer.request("read", "state_attention", cursor))["error"] == INVALID
                monkeypatch.undo()
                monkeypatch.setattr(server, "home", home)
                assert (await controller.request("read", method, params))["result"]["items"] == rows
        assert state_stat(home) == before, "state read changed a file, directory, or mtime"
    finally:
        await await_or_fail(server.close(), what="serve close")


async def test_state_memory_acceptance(tmp_path):
    _, ids = await await_or_fail(asyncio.to_thread(seed, tmp_path / "home"), what="seed state")
    params = {"project_id": ids["entries"]}
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        client = await contract.connect()
        hello = await client.request("hello", "hello", {
            "protocol_version": "1.2",
            "features": ["state_read_v1", "projects", "projects-memory-v2", "project_writes_v1"],
        })
        assert "result" in hello, hello
        show = (await client.request("show", "project_show", params))["result"]
        before = (await client.request("before", "state_memory", params))["result"]["items"]
        automatic = next(row for row in before if row["summary"] == "synthetic brief")
        entry = {**params, "memory_id": automatic["memory_id"]}
        before_detail = (await client.request("before-detail", "state_memory_detail", entry))["result"]["memory"]
        accepted = (await client.request("accept", "project_memory_update", {
            **params, "revision": show["memory"]["digest"],
            "mutation": {"format": 2, "op": "accept", "target": entry["memory_id"]},
        }))["result"]
        after = (await client.request("after", "state_memory", params))["result"]["items"]
        accepted_row = next(row for row in after if row["memory_id"] == entry["memory_id"])
        assert accepted_row.get("accepted") is True, "accepted automatic memory must report accepted=true"
        assert accepted_row["automatic"] is True
        detail = (await client.request("after-detail", "state_memory_detail", entry))["result"]
        assert detail["memory"] == accepted_row
        assert automatic["automatic"] is True and automatic["accepted"] is False
        assert before_detail == automatic

        manual_text = "synthetic manual state"
        assert "result" in await client.request("set", "project_memory_update", {
            **params, "revision": accepted["revision"],
            "mutation": {"format": 2, "op": "set", "kind": "state", "content": manual_text},
        })
        rows = (await client.request("manual", "state_memory", params))["result"]["items"]
        manual = next(row for row in rows if row["summary"] == manual_text)
        assert manual["automatic"] is False and manual["accepted"] is True
        detail = (await client.request("manual-detail", "state_memory_detail", {
            **params, "memory_id": manual["memory_id"],
        }))["result"]
        assert detail["memory"] == manual
    finally:
        await contract.close()


@pytest.mark.parametrize("repeat", (False, True))
async def test_project_generation_retry(tmp_path, monkeypatch, repeat):
    home = tmp_path / "home"
    project_id, _ = await await_or_fail(asyncio.to_thread(seed, home), what="seed state")
    server = ZetaServer(home=tmp_path / "serve", socket_path=short_socket_path(home), ws_port=0,
                        ws_discovery=tmp_path / "websocket.json", provider="codex")
    await await_or_fail(server.start(), what="serve start")
    monkeypatch.setattr(server, "home", home)
    read = project_inbox.ProjectInbox.state_rows
    calls = 0

    def changing(self, project_id, **params):
        nonlocal calls
        result = read(self, project_id, **params)
        calls += 1
        if repeat or calls == 1:
            generation = home / "projects" / project_id / "inbox" / "generation"
            generation.write_text(str(int(generation.read_text()) + 1))
        return result

    monkeypatch.setattr(project_inbox.ProjectInbox, "state_rows", changing)
    try:
        async with _connect(server, observer=True) as client:
            response = await client.request("read", "state_inbox", {"project_id": project_id})
            if repeat:
                assert response["error"] == {"code": -32009, "message": "snapshot changed; retry",
                                             "data": {"code": "stale_state_snapshot", "retryable": True}}
            else:
                assert len(response["result"]["items"]) == 3
            assert calls == 2
    finally:
        await await_or_fail(server.close(), what="serve close")


def seed_messaging(home):
    home.mkdir(mode=0o700, exist_ok=True)
    advance(home, expected_epoch=0)
    registry = project_registry.ProjectRegistry(home / "projects")
    manager = SessionManager(home)
    try:
        project_id = registry.create_project("messaging-0", "synthetic scope", memory_profile="messaging").project_id
        session = manager.create(provider="codex", model="gpt-5.6-luna", cwd=str(home), project_id=project_id)
        session.store.close()
        sources = (MemorySource(session.metadata.session_id, 1, 1, ("user",), WHEN, 6),)
        registry._compare_and_swap_entries(
            project_id, expected_digest=registry._entry_memory_state(project_id).digest,
            reconciliation_key="e" * 64, operations=(AddOperation("people", "synthetic person", sources),),
        )
        return project_id
    finally:
        registry._storage_lease.close()
        manager._storage_lease.close()


async def test_state_memory_profile_kinds(tmp_path):
    project_id = await await_or_fail(asyncio.to_thread(seed_messaging, tmp_path / "home"), what="seed state")
    params = {"project_id": project_id}
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        client = await contract.connect()
        assert "result" in await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "memory_profile_kinds"],
        })
        rows = (await client.request("list", "state_memory", params))["result"]["items"]
        assert [row["kind"] for row in rows] == ["people"], "messaging memory must report its real kind"
        detail = (await client.request("detail", "state_memory_detail", {
            **params, "memory_id": rows[0]["memory_id"],
        }))["result"]
        assert detail["memory"] == rows[0]
        people = (await client.request("filter", "state_memory", {**params, "kind": "people"}))["result"]["items"]
        assert people == rows
        threads = (await client.request("empty", "state_memory", {**params, "kind": "threads"}))["result"]["items"]
        assert threads == []

        old = await contract.connect("observer")
        assert "result" in await old.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "serve_observers"], "role": "observer",
        })
        legacy = (await old.request("old-list", "state_memory", params))["result"]["items"]
        assert [row["kind"] for row in legacy] == ["legacy"], "a client without the feature keeps the closed kind set"
        refused = await old.request("old-filter", "state_memory", {**params, "kind": "people"})
        assert refused["error"]["code"] == -32602
    finally:
        await contract.close()


def _card_item(home):
    manager = SessionManager(home)
    try:
        # no project, so a connection with no attached session may read it by id
        session = manager.create(provider="codex", model="gpt-5.6-luna", cwd=str(home))
        session_id = session.metadata.session_id
        session.store.close()
    finally:
        manager._storage_lease.close()
    store = attention_records.AttentionStore(home / "sessions" / session_id, writer_epoch=WRITER_EPOCH)
    record = store.request(
        session_id=session_id, project_id=None, entry_id=None, entry_seq=None,
        title="Ship the fix now?", why="card context", options=["ship now", "wait"], default="wait",
    )
    return session_id, record.id


async def test_state_attention_card_rows_need_feature_and_controller(tmp_path):
    home = tmp_path / "home"
    project_id, ids = await await_or_fail(asyncio.to_thread(seed, home), what="seed state")
    session_id, card_id = await await_or_fail(asyncio.to_thread(_card_item, home), what="card item")
    card_keys = {*ATTENTION_KEYS.split(), "options", "default", "recommendation", "why"}
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        card = await contract.connect()
        hello = await card.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "attention_card_v1", "multi_controller"],
        })
        assert "attention_card_v1" in hello["result"]["capabilities"]["features"]
        listed = (await card.request("list", "state_attention", {}))["result"]["items"]
        by_id = {row["attention_id"]: row for row in listed}
        assert set(by_id) == {*ids["state_attention"], card_id}
        assert all(set(row) == card_keys for row in listed)
        assert by_id[card_id] | {"created_ns": 0, "updated_ns": 0} == {
            "attention_id": card_id, "project_id": None, "session_id": session_id, "kind": "decision",
            "requires_action": True, "status": "open", "title": "Ship the fix now?",
            "created_ns": 0, "updated_ns": 0,
            "options": ["ship now", "wait"], "default": 1, "recommendation": None, "why": "card context",
        }
        older = by_id[ids["state_attention"][0]]
        assert (older["options"], older["default"], older["recommendation"], older["why"]) == ([], None, None, MARKER)
        session = await card.request("session", "state_session", {
            "session_id": session_id, "collection": "attention",
        })
        assert session["result"]["items"] == [by_id[card_id]]

        observer = await contract.connect("observer")
        assert "result" in await observer.request("hello", "hello", {
            "protocol_version": "1.2", "role": "observer",
            "features": ["state_read_v1", "attention_card_v1", "serve_observers"],
        })
        plain = await contract.connect()
        assert "result" in await plain.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "multi_controller"],
        })
        for client in (observer, plain):
            raw = await client.request_raw("list", "state_attention", {"project_id": project_id})
            rows = json.loads(raw)["result"]["items"]
            assert rows and all(set(row) == set(ATTENTION_KEYS.split()) for row in rows)
            assert MARKER not in raw, "an observer or unnegotiated client must not get the item context"
    finally:
        await contract.close()


def _fyi_notes(home, project_id):
    manager = SessionManager(home)
    try:
        session = manager.create(provider="codex", model="gpt-5.6-luna", cwd=str(home), project_id=project_id)
        session_id = session.metadata.session_id
        session.store.close()
    finally:
        manager._storage_lease.close()
    store = attention_records.AttentionStore(home / "sessions" / session_id, writer_epoch=WRITER_EPOCH)
    fields = {"session_id": session_id, "project_id": project_id, "entry_id": None, "entry_seq": None}
    # an older writer stored notes open; a note written now is auto-acknowledged at creation
    historical = store.request(**fields, title="Historical open note", why="older writer", kind="decided")
    store.replace(replace(historical, status="open", resolved_at=None))
    noted = store.request(**fields, title="Build finished", why="ci is green", kind="answer")
    return session_id, noted.id, historical.id


async def test_state_attention_fyi_list_matches_the_tui_fyi_panel(tmp_path):
    from zeta.attention_decisions import open_decisions

    home = tmp_path / "home"
    project_id, _ = await await_or_fail(asyncio.to_thread(seed, home), what="seed state")
    session_id, noted, historical = await await_or_fail(asyncio.to_thread(_fyi_notes, home, project_id), what="notes")
    panel = await asyncio.to_thread(open_decisions, home, session_id)
    tui_fyi = {item.record.id for item in panel if item.is_fyi}
    assert tui_fyi == {noted, historical}
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        web = await contract.connect()
        await web.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "attention_fyi_noted_v1", "multi_controller"],
        })
        rows = (await web.request("fyi", "state_attention", {"project_id": project_id, "list": "fyi"}))["result"]["items"]
        assert {row["attention_id"] for row in rows} == tui_fyi, "a new auto-acknowledged note is missing from FYI"
        assert [(row["attention_id"], row["status"]) for row in rows] == [(noted, "done"), (historical, "open")]
        action = (await web.request("action", "state_attention", {"project_id": project_id, "list": "action"}))
        assert noted not in {row["attention_id"] for row in action["result"]["items"]}

        plain = await contract.connect()
        await plain.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "multi_controller"],
        })
        rows = (await plain.request("fyi", "state_attention", {"project_id": project_id, "list": "fyi"}))["result"]["items"]
        assert [row["attention_id"] for row in rows] == [historical], "without the feature the list stays open-only"
    finally:
        await contract.close()


async def test_state_attention_card_legacy_long_why_and_bad_recommendation(tmp_path):
    """Legacy >64 KiB why arrives intact on card rows; non-string recommendation is corrupt_state."""
    home = tmp_path / "home"
    project_id, _ = await await_or_fail(asyncio.to_thread(seed, home), what="seed state")
    long_why = "界" * 30_000  # 90,000 UTF-8 bytes, over the 64 KiB detail body cap

    def seed_legacy():
        manager = SessionManager(home)
        try:
            session = manager.create(provider="codex", model="gpt-5.6-luna", cwd=str(home), project_id=project_id)
            sid = session.metadata.session_id
            session.store.close()
        finally:
            manager._storage_lease.close()
        store = attention_records.AttentionStore(home / "sessions" / sid, writer_epoch=WRITER_EPOCH)
        rec = replace(
            store.request(
                session_id=sid, project_id=project_id, entry_id=None, entry_seq=None,
                title="Long legacy decision", why="Short until rewritten as an old-writer record.",
                options=["a", "b"], recommendation="a",
            ),
            why=long_why,
        )
        (home / "sessions" / sid / "attention" / f"{rec.id}.json").write_bytes(attention_records.encode_record(rec))
        return sid, rec

    sid, rec = await await_or_fail(asyncio.to_thread(seed_legacy), what="seed legacy attention")
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        card = await contract.connect()
        assert "result" in await card.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "attention_card_v1", "multi_controller"],
        })
        listed = (await card.request("list", "state_attention", {"project_id": project_id}))["result"]["items"]
        long_row = next(row for row in listed if row["attention_id"] == rec.id)
        assert long_row["why"] == long_why
        assert (long_row["options"], long_row["default"], long_row["recommendation"]) == (["a", "b"], None, "a")

        observer = await contract.connect("observer")
        assert "result" in await observer.request("hello", "hello", {
            "protocol_version": "1.2", "role": "observer",
            "features": ["state_read_v1", "attention_card_v1", "serve_observers"],
        })
        raw = await observer.request_raw("list", "state_attention", {"project_id": project_id})
        assert long_why[:64] not in raw
        assert all(set(row) == set(ATTENTION_KEYS.split()) for row in json.loads(raw)["result"]["items"])

        # Corrupt stored recommendation type (regression guard for AttentionRecord.from_dict).
        bad_id = "d" * 32
        bad_payload = {**rec.to_dict(), "id": bad_id, "why": "short", "recommendation": 123}
        (home / "sessions" / sid / "attention" / f"{bad_id}.json").write_text(json.dumps(bad_payload))
        corrupt = await card.request("corrupt", "state_attention", {"project_id": project_id})
        assert corrupt["error"] == {
            "code": -32000, "message": "stored state is invalid",
            "data": {"code": "corrupt_state", "resource": "attention"},
        }
    finally:
        await contract.close()
