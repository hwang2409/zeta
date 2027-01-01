"""A resident root's child list is one row snapshot per refresh, shared by its pages."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.sockets import short_socket_path
from tests.test_server_child_runs import _start_client
from zeta.core.child_runs import child_run_rows, child_slot_count
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.server.handlers import child_runs as handler
from zeta.server.server import ZetaServer

_AGES = {"elapsed_seconds", "seconds_since_progress", "last_progress_at"}


def _child_store(root: ConversationStore, number: int, *, finished: bool) -> ConversationStore:
    run_id = f"{root.session_id}:{number}"
    child = ConversationStore(root.session_dir / "agents", session_id=str(number))
    child.start_agent_lifecycle(
        model="offline", handle=run_id, started_at=f"2026-11-08T00:00:{number:02d}+00:00",
        depth=1, agent_type="general", description=run_id,
    )
    if finished:
        child.finish_agent_lifecycle(
            "completed", final_result="done", turns_used=1, finished_at="2026-11-08T00:01:00+00:00",
        )
    return child


def _receipt(root: ConversationStore, child: ConversationStore) -> ConversationStore:
    """Append the receipt a background `agent` call leaves in its parent."""
    run_id = f"{root.session_id}:{child.session_id}"
    call = ToolCall(f"call-{run_id}", "agent", {"prompt": "inspect", "description": run_id, "background": True})
    root.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    root.append_message(Message(
        MessageRole.TOOL_RESULT, [TextContent("started")],
        tool_result=ToolResult(call.id, "started", structured_content={
            "child_session_path": str(child.session_dir), "child_instance_id": run_id,
        }),
    ))
    return child


def _child(root: ConversationStore, number: int, *, finished: bool) -> ConversationStore:
    return _receipt(root, _child_store(root, number, finished=finished))


async def _served_child(root: ConversationStore, number: int) -> ConversationStore:
    """A finished child of a served root: its store off-loop, its receipt on the root's thread."""
    return _receipt(root, await asyncio.to_thread(_child_store, root, number, finished=True))


def _strip(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k not in _AGES} for row in rows]


@pytest.mark.asyncio
async def test_resident_listing_walks_each_child_once_per_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(
        provider="codex", home=tmp_path / "home", cwd=tmp_path, socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    walks: list[str] = []

    def counted_slot_count(directory_fd: int, run_id: str) -> int:
        walks.append(run_id)
        return child_slot_count(directory_fd, run_id)

    # test-contract: seam count per-child row work across the pages of one refresh
    monkeypatch.setattr(handler, "child_slot_count", counted_slot_count)
    client = await _start_client(server)
    children: list[ConversationStore] = []
    try:
        await client.request("hello", "hello", {"protocol_version": "1.2", "features": ["child_runs"]})
        created = await client.request("new", "new_session", {"provider": "codex"})
        sid = created["result"]["session"]["session_id"]
        root = server.controllers.attached().runtime.opened.store
        for number in range(1, 6):
            children.append(await _served_child(root, number))

        async def refresh() -> list[str]:
            run_ids, offset = [], 0
            while offset is not None:
                page = await client.request(f"page-{offset}", "child_run_list", {
                    "session_id": sid, "offset": offset, "limit": 2,
                })
                run_ids += [row["run_id"] for row in page["result"]["runs"]]
                offset = page["result"].get("next_offset")
            return run_ids

        assert await refresh() == [f"{sid}:{n}" for n in range(1, 6)]
        assert len(walks) == 5, f"a 3-page refresh must walk each of 5 children once, walked {len(walks)}"

        walks.clear()
        children.append(await _served_child(root, 6))
        assert await refresh() == [f"{sid}:{n}" for n in range(1, 7)], "a new refresh must see the spawned child"
        assert len(walks) == 6

        walks.clear()
        assert await refresh() == [f"{sid}:{n}" for n in range(1, 7)]
        assert walks == [], "an unchanged all-terminal level is served from its snapshot"
    finally:
        for child in children:
            await asyncio.to_thread(child.close)
        await client.close()
        await server.close()


def test_resident_pages_share_one_snapshot_that_a_change_replaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Continuation pages reuse the refresh's snapshot only while nothing changed: a child
    that finishes or spawns (or only reports live progress) between pages, and every new
    refresh, reads the level again and matches an uncached read."""
    reads: list[None] = []

    def counted_rows(store, *, running_handles=None):
        reads.append(None)
        return child_run_rows(store, running_handles=running_handles)

    # test-contract: seam count level reads across page continuations
    monkeypatch.setattr(handler, "child_run_rows", counted_rows)
    root = ConversationStore(tmp_path / "sessions", session_id="top")
    children = [_child(root, number, finished=number != 3) for number in range(1, 5)]
    running = frozenset({"top:3"})

    def page(offset: int) -> list[dict]:
        rows = handler.resident_level_rows(root, running, reuse_nonterminal=offset > 0)
        return rows[offset : offset + 2]

    def uncached() -> list[dict]:
        return _strip([
            {**row, "child_count": child_slot_count(root.directory_fd, str(row["run_id"]))}
            for row in child_run_rows(root, running_handles=running)
        ])

    try:
        first, second = page(0), page(2)
        assert len(reads) == 1, "an unchanged continuation reuses the snapshot"
        assert _strip(first + second) == uncached()
        assert [row["status"] for row in first + second] == ["completed", "completed", "running", "completed"]

        page(0)
        assert len(reads) == 2, "a new refresh of a level with a live child reads it again"

        children[2].update_agent_lifecycle(current_step="reading files")
        assert page(2)[0]["current_step"] == "reading files", "live progress replaces the snapshot"
        assert len(reads) == 3

        page(0)
        children[2].finish_agent_lifecycle(
            "completed", final_result="late", turns_used=2, finished_at="2026-11-08T00:02:00+00:00",
        )
        finished = page(2)
        assert finished[0]["status"] == "completed", "a child finished between pages is not served stale"
        assert _strip(page(0) + finished) == uncached()

        page(0)
        children.append(_child(root, 5, finished=False))
        spawned = page(4)
        assert [row["run_id"] for row in spawned] == ["top:5"], "a child spawned between pages joins the listing"
        assert _strip(page(0) + page(2) + spawned) == uncached()
    finally:
        for child in children:
            child.close()
        root.close()
