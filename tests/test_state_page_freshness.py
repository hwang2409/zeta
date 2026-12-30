"""Live keyset pages use the same rows and order as a full walk."""

import asyncio
import json
import os
import shutil

import pytest

from tests.support.owned import await_or_fail
from tests.support.sockets import short_socket_path
from tests.test_server_agent_catalog import _child
from tests.test_state_catalog import _connect
from zeta.core.agent_progress import (
    publish_live_agent_lifecycle,
    remove_live_agent_lifecycle,
)
from zeta.core.session import SessionManager
from zeta.protocol.types import ToolCall
from zeta.server import ZetaServer, read_sessions


@pytest.fixture
async def listing(tmp_path):
    home = tmp_path / "home"
    manager = await asyncio.to_thread(SessionManager, home)
    def seed():
        opened = manager.create(provider="codex", model="offline", cwd=tmp_path, auto_project=False)
        opened.store.close()
        return opened.metadata.session_id
    sid = await asyncio.to_thread(seed)
    server = ZetaServer(home=home, socket_path=short_socket_path(home), ws_port=0,
                        ws_discovery=tmp_path / "websocket.json", provider="codex")
    try:
        await await_or_fail(server.start(), what="serve start")
        async with _connect(server) as client, _connect(server, observer=True) as other:
            yield home, sid, client, other
    finally:
        await await_or_fail(server.close(), what="serve close")


def _profile(home, name, description="synthetic"):
    folder = home / "agents"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.md"
    path.write_text(f"---\nname: '{name}'\ndescription: {description}\n---\nbody\n")
    return path


async def _page(client, method, params, **page):
    return (await client.request("page", method, {**params, **page}))["result"]


@pytest.mark.parametrize("status", [None, "finished", "idle"])
async def test_agent_pages_match_reference_full_walk(listing, status):
    from zeta.read_page import Key, page_result, resume

    home, sid, client, other = listing
    root = home / "sessions"
    # Ties use the run id; include a real Unix epoch key. Broken rows are absent.
    samples = [
        ("1", "2026-11-19T00:00:00+00:00", "completed"),
        ("1:2", "2026-11-19T00:00:00+00:00", "completed"),
        ("3", "1970-01-01T00:00:00+00:00", "idle"),
        ("4", "1970-01-02T00:00:00+00:00", "completed"),
        ("5", "2026-11-20T00:00:00+00:00", "completed"),
    ]
    expected = []
    for suffix, timestamp, state in samples:
        run_id = f"{sid}:{suffix}"
        path = _child(root, run_id) / "agent_lifecycle.json"
        lifecycle = json.loads(path.read_text())
        lifecycle.update(started_at=timestamp, state=state)
        if state == "idle":
            lifecycle["finished_at"] = None
        path.write_text(json.dumps(lifecycle))
        expected.append({
            "run_id": run_id, "session_id": sid, "parent_run_id": run_id.rsplit(":", 1)[0] if ":" in suffix else None,
            "profile": "worker", "status": "finished" if state == "completed" else state, "background": None,
            "started_ns": read_sessions._ns(timestamp), "ended_ns": read_sessions._ns(lifecycle["finished_at"]),
        })
    _child(root, f"{sid}:6", broken=True)
    params = {} if status is None else {"status": status}
    expected = [row for row in expected if status is None or row["status"] == status]

    def key(row):
        return (0 if row["started_ns"] is None else row["started_ns"] + 1, row["run_id"])

    # Reference algorithm: project all rows, filter and sort all eligible rows, then slice.
    order = (Key("started_ns", int, descending=True), Key("run_id", str, descending=True))
    expected.sort(key=key, reverse=True)
    for select in (None, sid):
        selected = params if select is None else {**params, "session_id": select}
        cursor = None
        for connection, limit in [(client, 1), (other, 2)] * len(expected):
            start = resume(cursor, ("state_agents", select, status), (), order)
            remaining = [row for row in expected if start.position is None or key(row) < start.position]
            reference = page_result(
                remaining[:limit], lambda i, rows=remaining: key(rows[i]), start, more=len(remaining) > limit,
                total=None, fits=lambda _: True, shape=lambda items, cursor: {"items": items, "next_cursor": cursor},
            )
            page = await _page(connection, "state_agents", selected, limit=limit, cursor=cursor)
            assert {k: page[k] for k in reference} == reference
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert cursor is None


async def test_agent_page_projects_only_returned_rows(listing, monkeypatch):
    home, sid, client, _ = listing
    for index in range(1, 10):
        _child(home / "sessions", f"{sid}:{index}")
    original = read_sessions._ns
    finished = 0

    def count_finished(value):
        nonlocal finished
        finished += value == "2026-11-19T00:00:02+00:00"
        return original(value)

    # test-contract: complexity count finished-at conversions, not elapsed time.
    monkeypatch.setattr(read_sessions, "_ns", count_finished)
    first = await _page(client, "state_agents", {}, limit=2)
    assert len(first["items"]) == 2
    assert finished == 2


@pytest.mark.parametrize("change", ["add", "delete", "replace", "in_place", "live"])
@pytest.mark.platform
async def test_agent_continuation_matches_fresh_walk_after_nested_change(listing, change):
    home, sid, client, _ = listing
    sessions = home / "sessions"
    parent = _child(sessions, f"{sid}:1")
    _child(sessions, f"{sid}:1:9")
    target = _child(sessions, f"{sid}:1:3")
    lifecycle = target / "agent_lifecycle.json"
    old = json.loads(lifecycle.read_text())
    if change == "live":
        old.update(state="running", finished_at=None)
        lifecycle.write_text(json.dumps(old))
    params = {"session_id": sid}
    first = await _page(client, "state_agents", params, limit=1)
    assert first["items"][0]["run_id"] == f"{sid}:1:9"
    try:
        if change == "add":
            _child(sessions, f"{sid}:1:5")
        elif change == "delete":
            shutil.rmtree(target)
        elif change == "live":
            publish_live_agent_lifecycle(lifecycle, {**old, "state": "idle", "agent_type": "fresh"})
        elif change == "replace":
            replacement = parent / "new-lifecycle"
            replacement.write_text(json.dumps({**old, "agent_type": "fresh"}))
            replacement.replace(lifecycle)
        else:
            lifecycle.write_text(json.dumps({**old, "agent_type": "fresh"}))
        continued = await _page(client, "state_agents", params, cursor=first["next_cursor"])
        full = await _page(client, "state_agents", params)
        assert continued["items"] == full["items"][1:]
        assert [row["run_id"] for row in continued["items"]] == (
            ([f"{sid}:1:5"] if change == "add" else [])
            + ([] if change == "delete" else [f"{sid}:1:3"]) + [f"{sid}:1"]
        )
        if change not in {"add", "delete"}:
            assert continued["items"][0]["profile"] == "fresh"
    finally:
        remove_live_agent_lifecycle(lifecycle)


async def test_catalog_cursor_sees_edits_and_manifest_errors(listing):
    home, _, client, _ = listing
    params = {"kind": "profiles"}
    _profile(home, "!a")
    _profile(home, "!c")
    deleted = _profile(home, "!d")
    first = await _page(client, "state_catalog", params, limit=1)
    _profile(home, "!b")
    _profile(home, "!c", "changed")
    deleted.unlink()
    result = await _page(client, "state_catalog", params, limit=2, cursor=first["next_cursor"])
    assert [(row["name"], row["description"]) for row in result["items"]] == [("!b", "synthetic"), ("!c", "changed")]
    (home / "storage-format.json").unlink()
    reply = await client.request("missing", "state_catalog", {**params, "cursor": result["next_cursor"]})
    assert reply["error"]["code"] == -32005


@pytest.mark.platform
async def test_agent_cursor_sees_equal_length_rewrite_with_held_mtime(listing):
    home, sid, client, _ = listing
    target = _child(home / "sessions", f"{sid}:1") / "agent_lifecycle.json"
    _child(home / "sessions", f"{sid}:2")
    original_stat = target.stat()
    first = await _page(client, "state_agents", {}, limit=1)
    original = target.read_bytes()
    changed = original.replace(b'"worker"', b'"helper"')
    assert changed != original and len(changed) == len(original)
    target.write_bytes(changed)
    os.utime(target, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    result = await _page(client, "state_agents", {}, cursor=first["next_cursor"])
    assert result["items"][0]["profile"] == "helper"


@pytest.mark.platform
async def test_catalog_cursor_sees_edit_without_membership_change(listing):
    home, _, client, _ = listing
    _profile(home, "!a")
    target = _profile(home, "!c")
    first = await _page(client, "state_catalog", {"kind": "profiles"}, limit=1)
    target.write_text(target.read_text().replace("synthetic", "edited"))
    result = await _page(client, "state_catalog", {"kind": "profiles"}, cursor=first["next_cursor"])
    assert result["items"][0]["description"] == "edited"


@pytest.mark.parametrize("change", ["add", "delete"])
@pytest.mark.platform
async def test_agent_cursor_sees_root_membership_change(listing, change):
    home, sid, client, _ = listing
    _child(home / "sessions", f"{sid}:1")
    _child(home / "sessions", f"{sid}:2")

    def add_root():
        opened = SessionManager(home).create(provider="codex", model="offline", cwd=home.parent, auto_project=False)
        opened.store.close()
        other = opened.metadata.session_id
        path = _child(home / "sessions", f"{other}:1") / "agent_lifecycle.json"
        path.write_text(path.read_text().replace("2026-11-19", "2026-11-18"))
        return other

    other = await asyncio.to_thread(add_root) if change == "delete" else None
    first = await _page(client, "state_agents", {}, limit=1)
    if other is None:
        other = await asyncio.to_thread(add_root)
    else:
        shutil.rmtree(home / "sessions" / other)
    result = await _page(client, "state_agents", {}, cursor=first["next_cursor"])
    assert [row["run_id"] for row in result["items"]] == [f"{sid}:1"] + ([f"{other}:1"] if change == "add" else [])


@pytest.mark.platform
async def test_agent_cursor_sees_parent_marker_only_change(listing):
    home, sid, client, _ = listing
    parent = _child(home / "sessions", f"{sid}:1")
    child = _child(home / "sessions", f"{sid}:1:2")
    _child(home / "sessions", f"{sid}:1:3")
    marker = {"tool_call": ToolCall(id="call", name="agent", arguments={}).to_dict(),
              "child_session_path": str(child), "description": "test", "child_instance_id": f"{sid}:1:2",
              "background": False}
    path = parent / "session_state.json"
    path.write_text(json.dumps({"agent_children": {"call": marker}}))
    params = {"session_id": sid}
    first = await _page(client, "state_agents", params, limit=1)
    marker["background"] = True
    path.write_text(json.dumps({"agent_children": {"call": marker}}))
    result = await _page(client, "state_agents", params, cursor=first["next_cursor"])
    assert result["items"][0]["run_id"] == f"{sid}:1:2"
    assert result["items"][0]["background"] is True


@pytest.mark.platform
async def test_catalog_cursor_refuses_newly_unsafe_ancestor(listing):
    home, _, client, _ = listing
    _profile(home, "!a")
    _profile(home, "!c")
    params = {"kind": "profiles"}
    first = await _page(client, "state_catalog", params, limit=1)
    mode = home.parent.stat().st_mode
    home.parent.chmod(0o777)
    try:
        fresh = await client.request("fresh", "state_catalog", params)
        continued = await client.request("continued", "state_catalog", {**params, "cursor": first["next_cursor"]})
    finally:
        home.parent.chmod(mode)
    assert "error" in fresh
    assert continued.get("error") == fresh["error"]
