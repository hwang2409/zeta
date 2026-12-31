"""Child runs of a root that is not resident on this serve, read-only over the real socket.

A stored root and a root whose execution lease another process holds are both read
from their stored child files; the session visibility rule still decides who may read.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import wait_readable
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeClient
from tests.test_server_session_read import Harness, append_turn, out_of_scope
from tests.test_state_sessions import _HOLD_LEASE
from zeta.core.store import ConversationStore

FEATURES = ["serve_observers", "child_runs", "child_run_history", "multi_controller"]


def _child(parent_dir: Path, local_id: str, run_id: str, *, state: str, text: str) -> Path:
    with ConversationStore(parent_dir / "agents", session_id=local_id) as child:
        child.start_agent_lifecycle(
            model="offline", handle=run_id, started_at=f"2026-11-08T00:00:0{local_id}+00:00",
            depth=run_id.count(":"), agent_type="general", description=f"{state} {run_id}",
        )
        append_turn(child, text)
        if state != "running":
            child.finish_agent_lifecycle(
                state, final_result=f"{state} result", turns_used=1, finished_at="2026-11-08T00:01:00+00:00",
            )
        return child.session_dir


def _root_with_children(harness: Harness, project_id: str | None) -> str:
    session_id = harness.session(project_id)
    root = harness.server.home / "sessions" / session_id
    first = _child(root, "1", f"{session_id}:1", state="completed", text="first")
    _child(first, "1", f"{session_id}:1:1", state="completed", text="nested")
    _child(root, "2", f"{session_id}:2", state="failed", text="second")
    _child(root, "3", f"{session_id}:3", state="running", text="third")
    (root / "agents" / "4").mkdir()  # a child slot whose owner has not written its lifecycle yet
    return session_id


async def _client(harness: Harness, role: str) -> ServeClient:
    reader, writer = await asyncio.open_unix_connection(str(harness.server.socket_path), limit=2 * 1024 * 1024)
    harness.writers.append(writer)
    client = ServeClient(reader, writer)
    hello = {"protocol_version": "1.2", "features": FEATURES, **({"role": role} if role == "observer" else {})}
    reply = await client.request("hello", "hello", hello)
    assert {"child_runs", "child_run_history"} <= set(reply["result"]["capabilities"]["features"]), reply
    return client


def _hold_lease(root_dir: Path, session_id: str) -> subprocess.Popen:
    """Another process (a serve) holds this root's execution lease."""
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LEASE, str(root_dir), session_id, "serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    wait_readable(holder.stdout, what="lease holder start")
    assert holder.stdout.readline() == "held\n", "lease holder did not start"
    return holder


def _release_lease(holder: subprocess.Popen) -> int:
    holder.stdin.close()
    try:
        return holder.wait(hang_guard())
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(hang_guard())
        holder.stdout.close()


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["stored", "other_process"])
async def test_non_resident_root_children_are_read_only_and_scoped(tmp_path: Path, owner: str) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    sid = await asyncio.to_thread(_root_with_children, harness, harness.project)
    outside = await asyncio.to_thread(_root_with_children, harness, harness.other_project)
    root_dir = harness.server.home / "sessions" / sid
    holder = await asyncio.to_thread(_hold_lease, root_dir, sid) if owner == "other_process" else None
    try:
        await await_or_fail(harness.server.start(), what="serve start")
        before = await asyncio.to_thread(_snapshot, root_dir)
        observer = await _client(harness, "observer")
        listed = await observer.request("list", "child_run_list", {"session_id": sid})
        assert "result" in listed, f"a non-resident root's children must be readable: {listed}"
        rows = {row["run_id"]: row for row in listed["result"]["runs"]}
        # one level: the root's direct children, each saying how many slots it has under it
        assert {run_id: (row["parent_run_id"], row["status"], row["accepts_send"], row["accepts_follow_ups"],
                         row["child_count"]) for run_id, row in rows.items()} == {
            f"{sid}:1": (None, "completed", False, False, 1),
            f"{sid}:2": (None, "failed", False, False, 0),
            f"{sid}:3": (None, "running", False, False, 0),
        }, listed
        assert rows[f"{sid}:2"]["description"] == f"failed {sid}:2"
        assert (rows[f"{sid}:1"]["final_result"], "final_result" in rows[f"{sid}:3"]) == ("completed result", False)
        assert all(row["session_id"] == sid for row in rows.values())
        branch = await observer.request("branch", "child_run_list", {"session_id": sid, "parent_run_id": f"{sid}:1"})
        assert [(row["run_id"], row["parent_run_id"], row["child_count"]) for row in branch["result"]["runs"]] == [
            (f"{sid}:1:1", f"{sid}:1", 0)], branch
        paged = await observer.request("page", "child_run_list", {"session_id": sid, "offset": 1, "limit": 1})
        assert [row["run_id"] for row in paged["result"]["runs"]] == [row["run_id"] for row in listed["result"]["runs"][1:2]]
        assert paged["result"]["next_offset"] == 2
        for name, parent, code in (("no-run", f"{sid}:9", -32012), ("other-root", f"{outside}:1", -32602)):
            refused = await observer.request(name, "child_run_list", {"session_id": sid, "parent_run_id": parent})
            assert refused["error"]["code"] == code, refused

        for run_id, text in ((f"{sid}:1", "first"), (f"{sid}:1:1", "nested")):
            history = await observer.request(f"history-{run_id}", "child_run_history", {"session_id": sid, "run_id": run_id})
            assert f"{text} answer" in str(history["result"]["messages"]), history
            assert history["result"]["history_validator"] is not None
        missing = await observer.request("missing", "child_run_history", {"session_id": sid, "run_id": f"{sid}:9"})
        assert missing["error"]["code"] == -32012, missing

        # the visibility rule is unchanged: another project's root and an absent root stay refused
        for method, params in (("child_run_list", {}), ("child_run_list", {"parent_run_id": f"{outside}:1"}),
                               ("child_run_history", {"run_id": f"{outside}:1"})):
            refused = await observer.request(f"out-{method}-{len(params)}", method, {"session_id": outside, **params})
            assert refused.get("error") == out_of_scope(outside, harness.project), refused
        absent = await observer.request("absent", "child_run_list", {"session_id": "0" * 32})
        assert absent["error"]["data"]["code"] == "session_not_found", absent

        # writes stay resident-only: a controller cannot send to a non-resident root's child
        controller = await _client(harness, "controller")
        sent = await controller.request(
            "send", "child_run_send", {"session_id": sid, "run_id": f"{sid}:3", "text": "continue"},
        )
        assert sent["error"]["code"] == -32003, sent
        assert await asyncio.to_thread(_snapshot, root_dir) == before
    finally:
        await close_serve(harness.server, *harness.writers)
        if holder is not None:
            assert await asyncio.to_thread(_release_lease, holder) == 0


def _bulk_children(parent_dir: Path, parent_run_id: str, count: int) -> None:
    """test-contract: seam write bare lifecycle records (the stored list reads only these)."""
    for number in range(1, count + 1):
        slot = parent_dir / "agents" / str(number)
        slot.mkdir(parents=True)
        (slot / "agent_lifecycle.json").write_text(json.dumps({
            "agent_type": "general", "current_step": "done", "depth": parent_run_id.count(":") + 1,
            "description": f"bulk {number}", "elapsed": 1.0, "finished_at": "2026-11-08T00:01:00+00:00",
            "handle": f"{parent_run_id}:{number}", "model": "offline", "started_at": "2026-11-08T00:00:00+00:00",
            "state": "completed", "tool_calls": 0, "turns_used": 1,
        }))


@pytest.mark.asyncio
async def test_stored_tree_larger_than_one_thousand_runs_reaches_every_direct_child(tmp_path: Path) -> None:
    """A branch with more than 1,000 runs ahead of the root's later children hides none of them."""
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    sid = await asyncio.to_thread(harness.session, harness.project)
    root_dir = harness.server.home / "sessions" / sid
    first = await asyncio.to_thread(_child, root_dir, "1", f"{sid}:1", state="completed", text="first")
    await asyncio.to_thread(_bulk_children, first, f"{sid}:1", 1001)
    for local_id in ("2", "3"):
        await asyncio.to_thread(_child, root_dir, local_id, f"{sid}:{local_id}", state="completed", text=local_id)
    try:
        await await_or_fail(harness.server.start(), what="serve start")
        observer = await _client(harness, "observer")
        listed = await observer.request("list", "child_run_list", {"session_id": sid})
        assert sorted(row["run_id"] for row in listed["result"]["runs"]) == [f"{sid}:1", f"{sid}:2", f"{sid}:3"], (
            "every direct child must be listed, whatever the size of an earlier branch"
        )
        assert "next_offset" not in listed["result"], listed["result"].keys()
        assert {row["run_id"]: row["child_count"] for row in listed["result"]["runs"]}[f"{sid}:1"] == 1001
        nested, offset = [], 0
        while offset is not None:
            page = await observer.request(f"branch-{offset}", "child_run_list", {
                "session_id": sid, "parent_run_id": f"{sid}:1", "offset": offset, "limit": 100,
            })
            nested += [row["run_id"] for row in page["result"]["runs"]]
            offset = page["result"].get("next_offset")
        assert sorted(nested) == sorted(f"{sid}:1:{number}" for number in range(1, 1002))
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_stored_level_cache_reuses_pages_and_invalidates_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paging a level reads lifecycle files once across pages, stays identical to an
    unpaged read, and refreshes immediately when a new child appears or a child updates."""
    from zeta.server.handlers import child_runs as handler

    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    sid = await asyncio.to_thread(harness.session, harness.project)
    root_dir = harness.server.home / "sessions" / sid
    for idx in range(1, 6):
        state = "running" if idx == 5 else "completed"
        await asyncio.to_thread(_child, root_dir, str(idx), f"{sid}:{idx}", state=state, text=f"c{idx}")

    real_read = handler.stored_child_run_rows
    reads: list[str | None] = []

    def counted_read(directory_fd: int, session_dir: Path, session_id: str, parent_run_id: str | None = None):
        reads.append(parent_run_id)
        return real_read(directory_fd, session_dir, session_id, parent_run_id)

    # test-contract: seam count underlying level reads across paged requests
    monkeypatch.setattr(handler, "stored_child_run_rows", counted_read)
    try:
        await await_or_fail(harness.server.start(), what="serve start")
        observer = await _client(harness, "observer")

        async def collect_pages(limit: int) -> list[dict[str, object]]:
            rows, offset = [], 0
            while offset is not None:
                page = await observer.request(f"page-{limit}-{offset}", "child_run_list", {
                    "session_id": sid, "offset": offset, "limit": limit,
                })
                rows.extend(page["result"]["runs"])
                offset = page["result"].get("next_offset")
            return rows

        paged = await collect_pages(2)
        assert len(reads) == 1, f"3 pages should read the level once, got {len(reads)}"
        assert [row["run_id"] for row in paged] == [f"{sid}:{idx}" for idx in range(1, 6)]

        # Unpaged result matches the paged rows (ignoring wall-clock ages on the running child).
        unpaged = await collect_pages(100)
        age_keys = {"elapsed_seconds", "seconds_since_progress"}
        strip = lambda rows: [{k: v for k, v in row.items() if k not in age_keys} for row in rows]
        assert strip(paged) == strip(unpaged)

        # Adding a new child invalidates the cache on the very next page sequence.
        reads.clear()
        await asyncio.to_thread(_child, root_dir, "6", f"{sid}:6", state="completed", text="c6")
        after_add = await collect_pages(2)
        assert len(reads) == 1, f"new child must invalidate once and reuse across pages, got {len(reads)}"
        assert [row["run_id"] for row in after_add] == [f"{sid}:{idx}" for idx in range(1, 7)]

        # Finishing an existing child invalidates the cache even though the directory entry list is unchanged.
        def finish_fifth() -> None:
            with ConversationStore(root_dir / "agents", session_id="5") as child:
                child.finish_agent_lifecycle(
                    "completed", final_result="fifth done", turns_used=1, finished_at="2026-11-08T00:02:00+00:00",
                )

        reads.clear()
        await asyncio.to_thread(finish_fifth)
        after_finish = await collect_pages(2)
        assert len(reads) == 1
        by_id = {row["run_id"]: row for row in after_finish}
        assert by_id[f"{sid}:5"]["status"] == "completed"
        assert by_id[f"{sid}:5"]["final_result"] == "fifth done"

        # Now that every row is terminal, a subsequent fresh read (offset=0) also hits the cache.
        reads.clear()
        cached_again = await collect_pages(2)
        assert len(reads) == 0, f"all-terminal unchanged level should hit cache, got {len(reads)}"
        assert cached_again == after_finish
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_malformed_lifecycle_row_reports_state_unavailable_not_child_run_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A KeyError while projecting a malformed lifecycle row maps to state_unavailable,
    never child_run_not_found."""
    from zeta.core import child_runs as core_child_runs

    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    sid = await asyncio.to_thread(harness.session, harness.project)
    root_dir = harness.server.home / "sessions" / sid
    await asyncio.to_thread(_child, root_dir, "1", f"{sid}:1", state="completed", text="first")

    def malformed_status(lifecycle, handle, **kwargs):
        del lifecycle, kwargs
        return {"handle": handle}

    # test-contract: seam inject a malformed projected lifecycle row missing required keys
    monkeypatch.setattr(core_child_runs, "project_agent_status", malformed_status)
    try:
        await await_or_fail(harness.server.start(), what="serve start")
        observer = await _client(harness, "observer")
        response = await observer.request("malformed", "child_run_list", {"session_id": sid})
        assert "error" in response, response
        assert response["error"]["code"] == -32005, response
        assert response["error"]["data"]["code"] == "state_unavailable", response
    finally:
        await close_serve(harness.server, *harness.writers)
