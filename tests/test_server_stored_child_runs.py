"""Child runs of a root that is not resident on this serve, read-only over the real socket.

A stored root and a root whose execution lease another process holds are both read
from their stored child files; the session visibility rule still decides who may read.
"""

from __future__ import annotations

import asyncio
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
from zeta.server.handlers import child_runs as child_runs_handler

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
async def test_non_resident_root_children_are_read_only_and_scoped(
    tmp_path: Path, owner: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        assert {run_id: (row["parent_run_id"], row["status"], row["accepts_send"], row["accepts_follow_ups"])
                for run_id, row in rows.items()} == {
            f"{sid}:1": (None, "completed", False, False),
            f"{sid}:1:1": (f"{sid}:1", "completed", False, False),
            f"{sid}:2": (None, "failed", False, False),
            f"{sid}:3": (None, "running", False, False),
        }, listed
        assert rows[f"{sid}:2"]["description"] == f"failed {sid}:2"
        assert all(row["session_id"] == sid for row in rows.values())
        paged = await observer.request("page", "child_run_list", {"session_id": sid, "offset": 1, "limit": 2})
        assert [row["run_id"] for row in paged["result"]["runs"]] == [row["run_id"] for row in listed["result"]["runs"][1:3]]
        assert paged["result"]["next_offset"] == 3
        # a tree cut at the cap says so: the last listed page still points past it
        monkeypatch.setattr(child_runs_handler, "STORED_RUN_LIMIT", 3)
        cut = await observer.request("cut", "child_run_list", {"session_id": sid})
        assert (len(cut["result"]["runs"]), cut["result"].get("next_offset")) == (3, 3), cut
        past = await observer.request("past", "child_run_list", {"session_id": sid, "offset": 3})
        assert past["result"] == {"runs": []}, past
        monkeypatch.undo()

        for run_id, text in ((f"{sid}:1", "first"), (f"{sid}:1:1", "nested")):
            history = await observer.request(f"history-{run_id}", "child_run_history", {"session_id": sid, "run_id": run_id})
            assert f"{text} answer" in str(history["result"]["messages"]), history
            assert history["result"]["history_validator"] is not None
        missing = await observer.request("missing", "child_run_history", {"session_id": sid, "run_id": f"{sid}:9"})
        assert missing["error"]["code"] == -32012, missing

        # the visibility rule is unchanged: another project's root and an absent root stay refused
        for method, params in (("child_run_list", {}), ("child_run_history", {"run_id": f"{outside}:1"})):
            refused = await observer.request(f"out-{method}", method, {"session_id": outside, **params})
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
