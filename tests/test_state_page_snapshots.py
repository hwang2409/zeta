"""Continue live keyset listings through serve, even when a snapshot is lost."""

import asyncio
import json
import os
import shutil
import time
from collections import Counter
from types import SimpleNamespace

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
from zeta.server import ZetaServer, read_catalog


@pytest.fixture
def settled(monkeypatch):
    # Also run the owner-count assertions against revisions before snapshots existed.
    try:
        from zeta.server import page_snapshot
    except ImportError:
        return

    # test-contract: seam skip the wait for fixture timestamps outside the racy window.
    monkeypatch.setattr(page_snapshot, "_capture_cutoff_ns", lambda: time.time_ns() + 2_000_000_000, raising=False)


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


async def _walk(client, method, params, *, limit, first=None):
    page = await _page(client, method, params, limit=limit) if first is None else first
    rows = list(page["items"])
    while (cursor := page["next_cursor"]) is not None:
        page = await _page(client, method, params, limit=limit, cursor=cursor)
        rows.extend(page["items"])
    return rows


@pytest.mark.parametrize("method", ["state_agents", "state_catalog"])
async def test_listing_reads_owner_once(listing, settled, monkeypatch, method):
    home, sid, client, other = listing
    params = {} if method == "state_agents" else {"kind": "profiles"}
    for i in range(1, 10):
        if method == "state_agents":
            _child(home / "sessions", f"{sid}:1:{i}")
        else:
            _profile(home, f"!synthetic-{i}")
    expected = (await _page(client, method, params, limit=200))["items"]
    counts = Counter()
    # test-contract: complexity count owner operations, not elapsed time.
    original_open, original_owner = os.open, read_catalog._owner_rows

    def counted_open(path, *args, **kwargs):
        if os.path.basename(path) == "agent_lifecycle.json":
            counts["lifecycle"] += 1
        return original_open(path, *args, **kwargs)

    def counted_owner(*args, **kwargs):
        counts["catalog"] += 1
        return original_owner(*args, **kwargs)

    # test-contract: complexity count original owner operations via real requests.
    monkeypatch.setattr(os, "open", counted_open)
    # test-contract: complexity count catalog discovery calls.
    monkeypatch.setattr(read_catalog, "_owner_rows", counted_owner)
    first = await _page(client, method, params, limit=1)
    assert await _walk(client, method, params, limit=2, first=first) == expected
    if method == "state_agents":
        # test-contract: complexity one full lifecycle pass per walk.
        assert counts["lifecycle"] == 10  # Nine children and their missing-lifecycle parent slot.
    else:
        # test-contract: complexity one owner discovery per walk.
        assert counts["catalog"] == 1

    # Both clients may continue at different positions, without consuming a cursor.
    async def parallel(connection, limit):
        return await _walk(connection, method, params, limit=limit)
    walks = await await_or_fail(asyncio.gather(parallel(client, 2), parallel(other, 3)), what="parallel listings")
    assert walks == [expected, expected]
    wrong = {"status": "running"} if method == "state_agents" else {"kind": "skills"}
    cursor = first["next_cursor"]
    for bad in ({**params, **wrong, "cursor": cursor}, {**params, "cursor": cursor + "!"}):
        reply = await client.request("bad", method, bad)
        assert (reply["error"]["code"], reply["error"]["data"]) == (-32602, {"code": "invalid_params"})


@pytest.mark.parametrize("change", ["add", "delete", "replace", "in_place", "live"])
@pytest.mark.platform
async def test_agent_continuation_matches_fresh_walk_after_nested_change(listing, settled, change):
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


@pytest.mark.parametrize("policy", ["count", "bytes", "age"])
async def test_catalog_continues_after_snapshot_eviction(listing, settled, monkeypatch, policy):
    from zeta.server import page_snapshot

    home, _, client, _ = listing
    params = {"kind": "profiles"}
    for name in ("!a", "!c", "!d"):
        _profile(home, name)
    original_owner = read_catalog._owner_rows
    calls = []

    def owner(path, kind, *args):
        calls.append(kind)
        return original_owner(path, kind, *args)

    # test-contract: size exercise production admission/eviction with reduced limits.
    # test-contract: complexity count rebuilds after the bound is hit.
    monkeypatch.setattr(read_catalog, "_owner_rows", owner)
    if policy == "count":
        # test-contract: seam lower the production bound without a large fixture.
        monkeypatch.setattr(page_snapshot, "_MAX_ENTRIES", 1)
    elif policy == "bytes":
        # test-contract: seam lower the production bound without a large fixture.
        monkeypatch.setattr(page_snapshot, "_MAX_BYTES", 1)
    else:
        # test-contract: seam lower the production bound without a large fixture.
        monkeypatch.setattr(page_snapshot, "_MAX_AGE", 0)
    first = await _page(client, "state_catalog", params, limit=1)
    if policy == "count":
        await _page(client, "state_catalog", {"kind": "commands"}, limit=1)
    next_page = await _page(client, "state_catalog", params, limit=2, cursor=first["next_cursor"])
    assert [row["name"] for row in next_page["items"]] == ["!c", "!d"]
    assert calls.count("profiles") == 2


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
async def test_agent_cursor_sees_equal_length_rewrite_in_same_tick(listing, monkeypatch):
    home, sid, client, _ = listing
    target = _child(home / "sessions", f"{sid}:1") / "agent_lifecycle.json"
    _child(home / "sessions", f"{sid}:2")
    from zeta.server import page_snapshot

    original_lstat = os.lstat
    original_stat = original_lstat(target)
    cutoff = time.time_ns() + 1_000_000_000
    # Age the other sources but model the target ctime as one coarse tick inside the window.
    frozen = SimpleNamespace(st_dev=original_stat.st_dev, st_ino=original_stat.st_ino,
                             st_mode=original_stat.st_mode, st_size=original_stat.st_size,
                             st_mtime_ns=original_stat.st_mtime_ns, st_ctime_ns=cutoff + 100_000_000)
    # test-contract: seam model a coarse filesystem tick without waiting or changing the owner read.
    monkeypatch.setattr(page_snapshot, "_capture_cutoff_ns", lambda: cutoff, raising=False)

    def coarse_lstat(path, *args, **kwargs):
        if path == os.fspath(target):
            return frozen
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", coarse_lstat)
    first = await _page(client, "state_agents", {}, limit=1)
    original = target.read_bytes()
    changed = original.replace(b'"worker"', b'"helper"')
    assert changed != original and len(changed) == len(original)
    target.write_bytes(changed)
    os.utime(target, ns=(original_stat.st_atime_ns, frozen.st_mtime_ns))
    result = await _page(client, "state_agents", {}, cursor=first["next_cursor"])
    assert result["items"][0]["profile"] == "helper"


@pytest.mark.platform
async def test_catalog_cursor_sees_edit_without_membership_change(listing, settled):
    home, _, client, _ = listing
    _profile(home, "!a")
    target = _profile(home, "!c")
    first = await _page(client, "state_catalog", {"kind": "profiles"}, limit=1)
    target.write_text(target.read_text().replace("synthetic", "edited"))
    result = await _page(client, "state_catalog", {"kind": "profiles"}, cursor=first["next_cursor"])
    assert result["items"][0]["description"] == "edited"


@pytest.mark.parametrize("change", ["add", "delete"])
@pytest.mark.platform
async def test_agent_cursor_sees_root_membership_change(listing, settled, change):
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
async def test_agent_cursor_sees_parent_marker_only_change(listing, settled):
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
async def test_warm_catalog_cursor_refuses_newly_unsafe_ancestor(listing, settled):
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
