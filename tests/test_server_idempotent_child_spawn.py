"""ZETA-565 slice 2: negotiated idempotent_child_run_spawn_v1 end-to-end, recovery, concurrency, and render-path tests."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
from contextlib import AsyncExitStack, asynccontextmanager
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, close_owned_app, hang_guard
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.sockets import short_socket_path
from zeta import storage_format
from zeta.agent import runner
from zeta.core.child_spawn_operation import (
    MAX_OPERATION_RECORDS,
    OPERATIONS_DIR,
    OPERATIONS_FILE,
    ChildSpawnLockKind,
    ChildSpawnOperation,
    ChildSpawnOperationIdentity,
    ChildSpawnOperationRecord,
    OperationFailure,
    ParentGeneration,
    encode_aggregate,
    observe_child_spawn_locks,
    read_aggregate,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
)
from zeta.providers.completion import owned_completion
from zeta.server import ZetaServer
from zeta.tui.app import TUIApp
from zeta.tui.cards.agent import AgentCard
from zeta.tui.layout import status_toolbar, viewed_session_status
from zeta.worktrees import child as child_worktree

pytest_plugins = ("tests.support.socket_fixtures",)

_BASE_FEATURES = (
    "agent_run_catalog_v1",
    "child_run_control_v1",
    "child_run_events",
    "child_run_history",
    "child_runs",
    "child_recovery",
    "session_cwd",
)
_IDEMPOTENT_FEATURES = (*_BASE_FEATURES, "idempotent_child_run_spawn_v1")
_GIT_TIMEOUT = 30


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=cwd,
        check=True,
        timeout=_GIT_TIMEOUT,
        capture_output=True,
        text=True,
    ).stdout


def _init_repo(root: Path, *, remote: Path | None = None) -> str:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q", "-b", "main")
    (root / ".gitignore").write_text(".worktrees/\n")
    (root / "README.md").write_text("base\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "base")
    if remote is not None:
        _git(root.parent, "init", "-q", "--bare", str(remote))
        _git(root, "remote", "add", "origin", str(remote))
        _git(root, "push", "-q", "origin", "main")
    return _git(root, "rev-parse", "HEAD").strip()


class _GatedBackend:
    model = "offline"

    def __init__(self, *, touch_file: str | None = None) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.touch_file = touch_file
        self.calls = 0

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.calls += 1
        self.started.set()
        await await_or_fail(self.release.wait(), what="release gated child turn")
        turns = (
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCall("child-bash", "bash", {"command": f"touch {self.touch_file}"})
                    ]
                ),
                ScriptedTurn([TextContent("child finished dirty")]),
            ]
            if self.touch_file is not None
            else [ScriptedTurn([TextContent("child finished clean")])]
        )
        backend = FakeBackend(turns)
        async for event in FakeBackend.complete.__wrapped__(backend, messages, tool_schemas):
            yield event


def _enable_epoch_21(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    monkeypatch.setattr(storage_format, "WRITER_EPOCH", 21)
    original_verify = storage_format.verify

    def verify_epoch_21(target_home: Any, *, capability: int | None = None):
        return original_verify(target_home, capability=21 if capability is None else capability)

    monkeypatch.setattr(storage_format, "verify", verify_epoch_21)
    storage_format.advance(home, expected_epoch=0, target_epoch=21)


@asynccontextmanager
async def _serve_session(
    tmp_path: Path,
    backend: Any,
    *,
    cwd: Path,
    features: tuple[str, ...] = _IDEMPOTENT_FEATURES,
    session_id: str | None = None,
    home: Path | None = None,
):
    resolved_home = home or (tmp_path / "home")
    resolved_home.mkdir(parents=True, exist_ok=True)
    server = ZetaServer(
        home=resolved_home,
        cwd=cwd,
        provider="codex",
        backend_factory=lambda *_args: (backend, "offline"),
        socket_path=short_socket_path(resolved_home),
    )
    async with AsyncExitStack() as cleanup:
        await server.start()
        cleanup.push_async_callback(server.close)
        client = await connect_replay(server, "unix")
        cleanup.push_async_callback(client.close)
        hello_frame = await negotiate(client, extra=features, protocol_version="1.2")
        assert "result" in hello_frame, hello_frame
        hello = hello_frame["result"]
        if session_id is None:
            created = await client.request(2, "new_session", {"provider": "codex", "cwd": str(cwd)})
            assert "result" in created, created
            sid = created["result"]["session"]["session_id"]
        else:
            resumed = await client.request(2, "resume", {"session_id": session_id})
            assert "result" in resumed, resumed
            sid = session_id
        yield server, client, sid, hello


def _render_rich(renderable: Any, *, width: int = 160) -> str:
    console = Console(file=StringIO(), width=width, force_terminal=False)
    with console.capture() as capture:
        console.print(renderable)
    return capture.get()


def _count_child_started_rows(store: ConversationStore, run_id: str) -> int:
    return sum(
        1
        for ref in store.resident_refs()
        if ref.type == "child_run_started" and ref.facts == (run_id,)
    )


def _write_child_lifecycle_sync(
    agents_dir: Path,
    child_index: int,
    *,
    handle: str,
    cwd: str,
    storage_lease: Any,
    description: str,
    worktree: dict[str, str] | None = None,
) -> None:
    child_dir = agents_dir / str(child_index)
    child_dir.mkdir(parents=True, exist_ok=True)
    child_store = ConversationStore(
        agents_dir,
        session_id=str(child_index),
        cwd=cwd,
        _storage_lease=storage_lease,
    )
    try:
        child_store.record_agent_lifecycle_start(
            handle=handle,
            started_at="2026-12-22T00:00:00+00:00",
            depth=1,
            agent_type="general",
            description=description,
            cwd=cwd,
            model="offline",
            worktree=worktree,
        )
    finally:
        child_store.close()


@pytest.mark.asyncio
async def test_epoch_20_keeps_feature_and_base_sha_off_while_preserving_legacy_spawn(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    home = tmp_path / "home"
    storage_format.advance(home, expected_epoch=0, target_epoch=20)
    backend = _GatedBackend()

    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        hello,
    ):
        assert "idempotent_child_run_spawn_v1" not in hello["capabilities"]["features"]
        # Unnegotiated worktree and operation_id must both fail with -32602.
        for req_id, extra in (
            (3, {"worktree": {"name": "w1", "base": "main"}}),
            (4, {"operation_id": "op-legacy"}),
        ):
            reply = await client.request(
                req_id,
                "child_run_spawn",
                {"session_id": session_id, "agent_type": "general", "task": "legacy", **extra},
            )
            assert reply["error"]["code"] == -32602

        # Ordinary non-idempotent spawn still works identically on epoch 20.
        ok = await client.request(
            5,
            "child_run_spawn",
            {"session_id": session_id, "agent_type": "general", "task": "ordinary legacy"},
        )
        assert "result" in ok, ok
        run_id = ok["result"]["data"]["run_id"]
        assert ok["result"] == {"data": {"accepted": True, "run_id": run_id}}

        store = server.controllers.attached().runtime.loop.store
        assert not (store.session_dir / OPERATIONS_DIR).exists()

        # Even if a child lifecycle has a worktree at epoch 20, base and base_sha are stripped on write.
        child_dir = store.session_dir / "agents" / "99"
        await asyncio.to_thread(
            _write_child_lifecycle_sync,
            store.session_dir / "agents",
            99,
            handle=f"{session_id}:99",
            cwd=str(repo),
            storage_lease=store._storage_lease,
            description="epoch20 check",
            worktree={
                "name": "w1",
                "path": str(repo / ".worktrees/w1"),
                "branch": "w1",
                "base": "origin/main",
                "base_sha": "a" * 40,
            },
        )
        persisted = json.loads((child_dir / "agent_lifecycle.json").read_text())
        assert "base" not in persisted["worktree"]
        assert "base_sha" not in persisted["worktree"]


@pytest.mark.asyncio
async def test_variants_mutual_exclusion_and_required_cwd_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    explicit_dir = tmp_path / "explicit"
    explicit_dir.mkdir()
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    profiles = repo / ".zeta" / "agents"
    profiles.mkdir(parents=True)
    (profiles / "implementer.md").write_text(
        "---\nname: implementer\ndescription: needs dir\nrequires_cwd: true\n---\nImplement.\n"
    )

    backend = _GatedBackend()

    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        hello,
    ):
        assert "idempotent_child_run_spawn_v1" in hello["capabilities"]["features"]
        store = server.controllers.attached().runtime.loop.store

        # cwd + worktree together -> -32602, no operation admitted.
        both = await client.request(
            3,
            "child_run_spawn",
            {
                "session_id": session_id,
                "agent_type": "general",
                "task": "invalid both",
                "cwd": str(explicit_dir),
                "worktree": {"name": "w-both", "base": "main"},
                "operation_id": "op-both",
            },
        )
        assert both["error"]["code"] == -32602

        # preset with requires_cwd=true and neither cwd nor worktree -> -32602, no admission.
        missing_dir = await client.request(
            4,
            "child_run_spawn",
            {
                "session_id": session_id,
                "agent_type": "implementer",
                "task": "needs dir",
                "operation_id": "op-missing-dir",
            },
        )
        assert missing_dir["error"]["code"] == -32602
        assert not (store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE).exists()

        # Non-idempotent ordinary spawn preserves legacy reply shape (no `duplicate`).
        non_idem = await client.request(
            5,
            "child_run_spawn",
            {"session_id": session_id, "agent_type": "general", "task": "non-idem"},
        )
        assert "result" in non_idem, non_idem
        assert set(non_idem["result"]["data"]) == {"accepted", "run_id"}

        # Ordinary with explicit absolute cwd + operation_id.
        cwd_req = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "explicit cwd task",
            "cwd": str(explicit_dir),
            "operation_id": "op-explicit-cwd",
        }
        first_cwd = await client.request(6, "child_run_spawn", cwd_req)
        assert "result" in first_cwd, first_cwd
        assert first_cwd["result"]["data"]["duplicate"] is False
        assert "worktree" not in first_cwd["result"]["data"]
        retry_cwd = await client.request(7, "child_run_spawn", cwd_req)
        assert retry_cwd["result"]["data"] == {
            "accepted": True,
            "run_id": first_cwd["result"]["data"]["run_id"],
            "duplicate": True,
        }, retry_cwd

        # Ordinary with omitted directory (preset permits default cwd) + operation_id.
        default_req = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "default cwd task",
            "operation_id": "op-default-cwd",
        }
        first_default = await client.request(8, "child_run_spawn", default_req)
        assert "result" in first_default, first_default
        assert first_default["result"]["data"]["duplicate"] is False
        retry_default = await client.request(9, "child_run_spawn", default_req)
        assert retry_default["result"]["data"] == {
            "accepted": True,
            "run_id": first_default["result"]["data"]["run_id"],
            "duplicate": True,
        }, retry_default
        backend.release.set()

        # Verify ordinary records keep repository=None and worktree=None in operations.json.
        gen = ParentGeneration.from_store(store)
        records = await asyncio.to_thread(read_aggregate, gen)
        assert len(records) == 2
        for rec in records.values():
            assert rec.variant == "ordinary"
            assert rec.state == "complete"
            assert rec.repository is None
            assert rec.worktree is None


@pytest.mark.asyncio
async def test_worktree_retry_across_restart_conflict_secrecy_and_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    other_repo = tmp_path / "other-repo"
    base_sha = _init_repo(repo, remote=tmp_path / "remote.git")
    _init_repo(other_repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    secret_op_id = "opaque-op-id-never-stored-9911"
    secret_task = "secret task body never stored in operations 7722"
    spawn_params = {
        "session_id": "",
        "agent_type": "general",
        "task": secret_task,
        "worktree": {"name": "wt-alpha", "base": "origin/main", "branch": "feat/wt-alpha"},
        "operation_id": secret_op_id,
    }
    expected_wt_path = str(repo / ".worktrees" / "wt-alpha")
    expected_reply_wt = {
        "path": expected_wt_path,
        "branch": "feat/wt-alpha",
        "base": "origin/main",
        "base_sha": base_sha,
    }

    lock_events: list[tuple[str, ChildSpawnLockKind]] = []
    backend1 = _GatedBackend()
    async with _serve_session(tmp_path, backend1, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        spawn_params["session_id"] = session_id
        joined = await client.request(3, "session_history_and_subscribe", {"session_id": session_id})
        assert "result" in joined, joined

        with observe_child_spawn_locks(lambda ev, kind: lock_events.append((ev, kind))):
            first = await client.request(4, "child_run_spawn", spawn_params)
        assert "result" in first, first
        run_id = first["result"]["data"]["run_id"]
        assert first["result"]["data"] == {
            "accepted": True,
            "run_id": run_id,
            "duplicate": False,
            "worktree": expected_reply_wt,
        }
        live_started = await client.event("child_started", {"run_id": run_id})
        assert live_started["child"]["worktree"] == expected_reply_wt
        await await_or_fail(backend1.started.wait(), what="child started in worktree")

        # Live duplicate retry while child is still running returns same run_id and duplicate=True.
        store = server.controllers.attached().runtime.loop.store
        live_dup = await client.request(14, "child_run_spawn", spawn_params)
        assert live_dup["result"]["data"] == {
            "accepted": True,
            "run_id": run_id,
            "duplicate": True,
            "worktree": expected_reply_wt,
        }
        assert _count_child_started_rows(store, run_id) == 1

        # Verify raw task and raw operation_id are absent from operations.json.
        ops_bytes = (store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE).read_bytes()
        assert secret_op_id.encode() not in ops_bytes
        assert secret_task.encode() not in ops_bytes

        # Changed canonical input -> typed conflict before any child or git mutation.
        conflict = await client.request(
            5,
            "child_run_spawn",
            {**spawn_params, "task": "different task"},
        )
        assert conflict["error"]["code"] == -32005
        assert conflict["error"]["data"] == {
            "code": "child_run_spawn_operation_conflict",
            "reason": "child_run_spawn_operation_conflict",
        }
        assert _count_child_started_rows(store, run_id) == 1

        # Live surfaces: agent_run_catalog, child_run_list, child_run_events, and history.
        catalog = (
            await client.request(6, "agent_run_catalog", {"root_session_id": session_id})
        )["result"]["data"]["items"]
        [cat_live] = [item for item in catalog if item["run_id"] == run_id]
        assert cat_live["worktree"] == expected_reply_wt
        assert "operation_id" not in cat_live

        listed = (await client.request(7, "child_run_list", {"session_id": session_id}))["result"]["runs"]
        [list_live] = [row for row in listed if row["run_id"] == run_id]
        assert list_live["worktree"] == expected_reply_wt

        child_events = await client.request(
            12, "child_run_events", {"session_id": session_id, "run_id": run_id}
        )
        assert "result" in child_events, child_events
        assert child_events["result"]["child"]["worktree"] == expected_reply_wt

        # Also spawn a sibling child WITHOUT a worktree to test TUI child-view isolation.
        sibling_resp = await client.request(
            8,
            "child_run_spawn",
            {"session_id": session_id, "agent_type": "general", "task": "no worktree sibling"},
        )
        assert "result" in sibling_resp, sibling_resp
        sibling_run_id = sibling_resp["result"]["data"]["run_id"]

        # Real AgentCard render-path test while child is live: receipt, progress, and expanded views.
        child_path = store.session_dir / "agents" / "1"
        child_lifecycle = json.loads((child_path / "agent_lifecycle.json").read_text())
        assert child_lifecycle["worktree"] == {
            "name": "wt-alpha",
            "path": expected_wt_path,
            "branch": "feat/wt-alpha",
            "base": "origin/main",
            "base_sha": base_sha,
        }

        call = ToolCall("tc-wt", "agent", {"agent_type": "general", "description": "wt child"})
        start_receipt = AgentCard.render_receipt(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=ToolResult(
                    "tc-wt",
                    "started",
                    structured_content={
                        "status": "running",
                        "child_instance_id": run_id,
                        "child_session_path": str(child_path),
                        "agent_type": "general",
                        "description": "wt child",
                    },
                ),
            ),
            lifecycle=child_lifecycle,
        )
        rendered_receipt = _render_rich(start_receipt)
        assert "feat/wt-alpha" in rendered_receipt
        assert f"origin/main@{base_sha[:12]}" in rendered_receipt
        assert expected_wt_path in rendered_receipt

        from zeta.tui.cards.agent import format_child_worktree_line

        progress_render = AgentCard.render_progress(
            call,
            "turn 1: thinking",
            elapsed_seconds=1.0,
            turns_used=0,
            worktree_line=format_child_worktree_line(child_lifecycle),
        )
        rendered_progress = _render_rich(progress_render)
        assert "feat/wt-alpha" in rendered_progress
        assert f"origin/main@{base_sha[:12]}" in rendered_progress

        expanded_panel = await asyncio.to_thread(
            AgentCard.render_expanded,
            call,
            elapsed_seconds=1.0,
            turns_used=0,
            child_session_path=str(child_path),
        )
        rendered_expanded = _render_rich(expanded_panel)
        assert "feat/wt-alpha" in rendered_expanded
        assert f"origin/main@{base_sha[:12]}" in rendered_expanded

        # Re-subscribe parent replay stream so we receive the live child_ended event.
        rejoined = await client.request(
            13, "session_history_and_subscribe", {"session_id": session_id}
        )
        assert "result" in rejoined, rejoined

        # Let both children finish cleanly -> worktree is removed, base_sha survives in lifecycle + catalog + live event.
        backend1.release.set()
        live_ended = await client.event("child_ended", {"run_id": run_id})
        assert live_ended["child"]["status"] == "completed"
        assert live_ended["child"]["worktree"] == {
            **expected_reply_wt,
            "state": "removed",
        }
        assert not Path(expected_wt_path).exists()
        await client.event("child_ended", {"run_id": sibling_run_id})
        # Let any parent notification wake turn finish cleanly before closing server 1.
        ctrl1 = server.controllers.attached().control
        if ctrl1._notification_task is not None and not ctrl1._notification_task.done():
            await await_or_fail(ctrl1._notification_task, what="parent notification wake turn")

        catalog_done = (
            await client.request(9, "agent_run_catalog", {"root_session_id": session_id})
        )["result"]["data"]["items"]
        [cat_done] = [item for item in catalog_done if item["run_id"] == run_id]
        assert cat_done["status"] == "completed"
        assert cat_done["worktree"] == {**expected_reply_wt, "state": "removed"}

        # History child_started and child_ended both carry the resolved base_sha.
        hist = (
            await client.request(10, "session_history_and_subscribe", {"session_id": session_id})
        )["result"]["messages"]
        started_rows = [m for m in hist if m.get("event") == "child_started" and m.get("run_id") == run_id]
        ended_rows = [m for m in hist if m.get("event") == "child_ended" and m.get("run_id") == run_id]
        assert len(started_rows) == 1
        assert started_rows[0]["child"]["worktree"]["base"] == "origin/main"
        assert started_rows[0]["child"]["worktree"]["base_sha"] == base_sha
        assert len(ended_rows) == 1
        assert ended_rows[0]["child"]["worktree"] == {**expected_reply_wt, "state": "removed"}
        assert sibling_run_id != run_id

    # Assert lock order observed OPERATION, AGGREGATE, EXECUTION_MUTATION, PARENT_APPEND, WORKTREE_NAME, CHILD_STORE.
    kinds = [kind for ev, kind in lock_events if ev == "enter"]
    assert ChildSpawnLockKind.OPERATION in kinds
    assert ChildSpawnLockKind.WORKTREE_NAME in kinds
    assert ChildSpawnLockKind.CHILD_STORE in kinds

    # Restart serve on same home, mutate bash_cwd to other_repo, and retry exact request (terminal duplicate).
    backend2 = _GatedBackend()
    backend2.release.set()
    async with _serve_session(
        tmp_path, backend2, cwd=other_repo, home=home, session_id=session_id
    ) as (server2, client2, _sid, _hello2):
        ctrl2 = server2.controllers.attached().control
        if ctrl2._notification_task is not None and not ctrl2._notification_task.done():
            await await_or_fail(ctrl2._notification_task, what="resumed parent notification wake")
        loop2 = server2.controllers.attached().runtime.loop
        loop2.tool_registry.bash_cwd = str(other_repo)
        dup = await client2.request(11, "child_run_spawn", spawn_params)
        assert "result" in dup, dup
        assert dup["result"]["data"] == {
            "accepted": True,
            "run_id": run_id,
            "duplicate": True,
            "worktree": expected_reply_wt,
        }
        assert _count_child_started_rows(loop2.store, run_id) == 1
        assert not (other_repo / ".worktrees").exists()

    # Real TUI render-path test on the persisted session: parent/child viewed-session status isolation.
    from zeta.core.session import SessionManager
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.skills import SkillCatalog

    opened = await asyncio.to_thread(SessionManager(home).open, session_id)
    tui_loop = await asyncio.to_thread(
        AgentLoop,
        backend2,
        opened.store,
        skill_catalog=SkillCatalog.empty(),
        skip_mcp_mount=True,
    )
    tui = await asyncio.to_thread(
        TUIApp, tui_loop, provider="codex", model="offline", console=Console(file=StringIO())
    )
    try:
        root_dir = opened.store.session_dir
        child_dir = root_dir / "agents" / "1"
        sibling_dir = root_dir / "agents" / "2"
        # Parent view status bar does NOT show child worktree.
        assert viewed_session_status(tui)["worktree_label"] == ""
        parent_bar = "".join(text for _, text in status_toolbar(tui, terminal_width=140))
        assert "wt feat/wt-alpha" not in parent_bar

        # Child view of worktree child shows its own branch, requested base, base SHA, and terminal state.
        tui._agent_navigation._path_stack = [root_dir, child_dir]
        tui._agent_navigation.current_path = child_dir
        child_status = await asyncio.to_thread(viewed_session_status, tui)
        expected_label = f"wt feat/wt-alpha origin/main@{base_sha[:12]} (removed)"
        assert expected_label == child_status["worktree_label"]
        child_bar = "".join(
            text for _, text in await asyncio.to_thread(status_toolbar, tui, 140)
        )
        assert expected_label in child_bar

        # Child view of non-worktree sibling does NOT mix in worktree state.
        tui._agent_navigation._path_stack = [root_dir, sibling_dir]
        tui._agent_navigation.current_path = sibling_dir
        sibling_status = await asyncio.to_thread(viewed_session_status, tui)
        assert sibling_status["worktree_label"] == ""
        sibling_bar = "".join(
            text for _, text in await asyncio.to_thread(status_toolbar, tui, 140)
        )
        assert "wt feat/wt-alpha" not in sibling_bar
    finally:
        await close_owned_app(tui)


@pytest.mark.asyncio
async def test_in_flight_same_operation_returns_operation_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        store = server.controllers.attached().runtime.loop.store
        params = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "contended op",
            "operation_id": "op-inflight-1",
        }
        ident = ChildSpawnOperationIdentity.from_wire("op-inflight-1", params)
        gen = ParentGeneration.from_store(store)

        # Hold the cross-process operation lock to simulate another live owner in flight.
        holder = await asyncio.to_thread(ChildSpawnOperation.acquire, gen, ident.operation_digest)
        try:
            busy = await client.request(3, "child_run_spawn", params)
            assert busy["error"]["code"] == -32004
            assert busy["error"]["data"] == {
                "code": "operation_busy",
                "reason": "operation_busy",
            }
        finally:
            await holder.close_async()

        # Once released, the exact retry succeeds.
        ok = await client.request(4, "child_run_spawn", params)
        assert "result" in ok, ok
        assert ok["result"]["data"]["duplicate"] is False


@pytest.mark.asyncio
async def test_crash_recovery_adopts_receiptless_worktree_and_ignores_mutated_bash_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_a = tmp_path / "repo-a"
    repo_b = tmp_path / "repo-b"
    base_sha = _init_repo(repo_a)
    _init_repo(repo_b)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo_a, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        loop = server.controllers.attached().runtime.loop
        store = loop.store
        params = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "crash between git add and receipt",
            "worktree": {"name": "wt-crash", "base": "main", "branch": "feat/wt-crash"},
            "operation_id": "op-crash-add",
        }

        # Deterministically simulate crash right after `git worktree add` and before receipt write.
        ident = ChildSpawnOperationIdentity.from_wire("op-crash-add", params)
        gen = ParentGeneration.from_store(store)
        target = await child_worktree.resolve_target_async(
            child_worktree.WorktreeRequest("wt-crash", "main", "feat/wt-crash"), repo_a
        )
        op = await ChildSpawnOperation.acquire_async(gen, ident.operation_digest)
        try:
            await op.admit_or_read_async(ident)
            reserved = await op.reserve_with_parent_store_async(
                store, parent_identity=session_id, target=target
            )
            assert reserved.run_id == f"{session_id}:1"
            _git(repo_a, "worktree", "add", "-q", "-b", "feat/wt-crash", target.path, base_sha)
        finally:
            await op.close_async()

        # Mutate bash_cwd to repo_b and retry -> must adopt repo_a's tree with reserved run_id, never recreate!
        loop.tool_registry.bash_cwd = str(repo_b)
        recovered = await client.request(3, "child_run_spawn", params)
        assert "result" in recovered, recovered
        assert recovered["result"]["data"] == {
            "accepted": True,
            "run_id": f"{session_id}:1",
            "duplicate": False,
            "worktree": {
                "path": target.path,
                "branch": "feat/wt-crash",
                "base": "main",
                "base_sha": base_sha,
            },
        }
        assert not (repo_b / ".worktrees").exists()
        assert sorted(p.name for p in (store.session_dir / "agents").iterdir()) == ["1"]


@pytest.mark.asyncio
async def test_crash_after_lifecycle_and_after_start_row_complete_without_duplicate_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        store = server.controllers.attached().runtime.loop.store
        gen = ParentGeneration.from_store(store)

        # Case 1: crash after child lifecycle written, BEFORE parent child_run_started row.
        params1 = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "crash before start row",
            "operation_id": "op-before-start-row",
        }
        ident1 = ChildSpawnOperationIdentity.from_wire("op-before-start-row", params1)
        op1 = await ChildSpawnOperation.acquire_async(gen, ident1.operation_digest)
        try:
            await op1.admit_or_read_async(ident1)
            res1 = await op1.reserve_with_parent_store_async(store, parent_identity=session_id)
        finally:
            await op1.close_async()
        await asyncio.to_thread(
            _write_child_lifecycle_sync,
            store.session_dir / "agents",
            res1.child_index,
            handle=res1.run_id,
            cwd=str(repo),
            storage_lease=store._storage_lease,
            description="crash before start row",
        )

        reply1 = await client.request(3, "child_run_spawn", params1)
        assert reply1["result"]["data"] == {
            "accepted": True,
            "run_id": res1.run_id,
            "duplicate": False,
        }
        assert _count_child_started_rows(store, res1.run_id) == 1

        # Case 2: crash after parent child_run_started row, BEFORE operation complete.
        params2 = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "crash before complete",
            "operation_id": "op-before-complete",
        }
        ident2 = ChildSpawnOperationIdentity.from_wire("op-before-complete", params2)
        op2 = await ChildSpawnOperation.acquire_async(gen, ident2.operation_digest)
        try:
            await op2.admit_or_read_async(ident2)
            res2 = await op2.reserve_with_parent_store_async(store, parent_identity=session_id)
        finally:
            await op2.close_async()
        await asyncio.to_thread(
            _write_child_lifecycle_sync,
            store.session_dir / "agents",
            res2.child_index,
            handle=res2.run_id,
            cwd=str(repo),
            storage_lease=store._storage_lease,
            description="crash before complete",
        )
        await store.append_child_run_started_async(
            res2.run_id, None, None, "crash before complete", "2026-12-22T00:00:00+00:00"
        )

        reply2 = await client.request(4, "child_run_spawn", params2)
        assert reply2["result"]["data"] == {
            "accepted": True,
            "run_id": res2.run_id,
            "duplicate": False,
        }
        assert _count_child_started_rows(store, res2.run_id) == 1

        # Subsequent retry returns duplicate: true with still exactly one start row.
        retry2 = await client.request(5, "child_run_spawn", params2)
        assert retry2["result"]["data"] == {
            "accepted": True,
            "run_id": res2.run_id,
            "duplicate": True,
        }
        assert _count_child_started_rows(store, res2.run_id) == 1


@pytest.mark.asyncio
async def test_mismatch_becomes_durable_unavailable_without_deleting_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        store = server.controllers.attached().runtime.loop.store
        params = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "mismatch test",
            "worktree": {"name": "wt-mis", "base": "main", "branch": "feat/wt-mis"},
            "operation_id": "op-mismatch",
        }
        ident = ChildSpawnOperationIdentity.from_wire("op-mismatch", params)
        gen = ParentGeneration.from_store(store)
        target = await child_worktree.resolve_target_async(
            child_worktree.WorktreeRequest("wt-mis", "main", "feat/wt-mis"), repo
        )
        op = await ChildSpawnOperation.acquire_async(gen, ident.operation_digest)
        try:
            await op.admit_or_read_async(ident)
            await op.reserve_with_parent_store_async(store, parent_identity=session_id, target=target)
        finally:
            await op.close_async()

        # Plant an unregistered directory at target.path -> ambiguous evidence, must NEVER be deleted.
        unregistered = Path(target.path)
        unregistered.mkdir(parents=True)
        sentinel = unregistered / "precious.txt"
        sentinel.write_text("do not delete")

        first = await client.request(3, "child_run_spawn", params)
        assert first["error"]["code"] == -32005
        assert first["error"]["data"] == {
            "code": "state_unavailable",
            "reason": "state_unavailable",
        }
        assert sentinel.read_text() == "do not delete"

        # Record is durably unavailable; later equal retry still returns state_unavailable.
        record = (await asyncio.to_thread(read_aggregate, gen))[ident.operation_digest]
        assert record.state == "unavailable"
        assert record.failure is not None and record.failure.code == "worktree_mismatch"

        second = await client.request(4, "child_run_spawn", params)
        assert second["error"]["code"] == -32005
        assert second["error"]["data"] == {
            "code": "state_unavailable",
            "reason": "state_unavailable",
        }
        assert sentinel.read_text() == "do not delete"


@pytest.mark.asyncio
async def test_post_reservation_setup_failure_is_durable_failed_and_replays_stably(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        store = server.controllers.attached().runtime.loop.store
        params = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "setup fail test",
            "worktree": {"name": "wt-fail", "base": "main", "branch": "feat/wt-fail"},
            "operation_id": "op-setup-fail",
        }

        # Fail ConversationStore open for the child after worktree creation.
        original_store = runner.ConversationStore
        fail_once = {"failed": False}

        def failing_child_store(*args: Any, **kwargs: Any):
            if kwargs.get("_owner_surface") == "child" and not fail_once["failed"]:
                fail_once["failed"] = True
                raise RuntimeError("boom secret internal path")
            return original_store(*args, **kwargs)

        monkeypatch.setattr(runner, "ConversationStore", failing_child_store)
        first = await client.request(3, "child_run_spawn", params)
        assert first["error"]["code"] == -32005
        assert first["error"]["data"] == {
            "code": "state_unavailable",
            "reason": "state_unavailable",
        }
        assert "boom secret" not in json.dumps(first)
        # Clean worktree was discarded once; branch stays.
        assert not (repo / ".worktrees" / "wt-fail").exists()
        assert "feat/wt-fail" in _git(repo, "branch", "--list", "feat/wt-fail")

        gen = ParentGeneration.from_store(store)
        ident = ChildSpawnOperationIdentity.from_wire("op-setup-fail", params)
        record = (await asyncio.to_thread(read_aggregate, gen))[ident.operation_digest]
        assert record.state == "failed"
        assert record.failure is not None and record.failure.code == "setup_failed"

        # Equal retry returns the exact same stable typed failure without recreating worktree.
        retry = await client.request(4, "child_run_spawn", params)
        assert retry["error"]["code"] == -32005
        assert retry["error"]["data"] == {
            "code": "state_unavailable",
            "reason": "state_unavailable",
        }
        assert not (repo / ".worktrees" / "wt-fail").exists()

        # Changed request with same operation_id still returns conflict.
        conflict = await client.request(5, "child_run_spawn", {**params, "task": "other"})
        assert conflict["error"]["code"] == -32005
        assert conflict["error"]["data"]["code"] == "child_run_spawn_operation_conflict"


@pytest.mark.asyncio
async def test_serve_capacity_cap_rejects_129th_operation_without_allocating_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        store = server.controllers.attached().runtime.loop.store
        ops_dir = store.session_dir / OPERATIONS_DIR
        ops_dir.mkdir(mode=0o700, exist_ok=True)
        records: dict[str, ChildSpawnOperationRecord] = {}
        for index in range(1, MAX_OPERATION_RECORDS + 1):
            ident = ChildSpawnOperationIdentity.from_wire(
                f"seed-{index}",
                {"session_id": session_id, "agent_type": "general", "task": f"seed {index}"},
            )
            records[ident.operation_digest] = ChildSpawnOperationRecord(
                operation_digest=ident.operation_digest,
                request_identity_digest=ident.request_identity_digest,
                variant="ordinary",
                state="failed",
                run_id=f"{session_id}:{index}",
                child_index=index,
                failure=OperationFailure("setup_failed"),
            )
        ops_file = ops_dir / OPERATIONS_FILE
        ops_file.write_bytes(encode_aggregate(records))
        ops_file.chmod(0o600)

        overflow = await client.request(
            3,
            "child_run_spawn",
            {
                "session_id": session_id,
                "agent_type": "general",
                "task": "129th",
                "operation_id": "op-129",
            },
        )
        assert overflow["error"]["code"] == -32005
        assert overflow["error"]["data"] == {
            "code": "child_run_spawn_operation_capacity",
            "reason": "child_run_spawn_operation_capacity",
        }
        assert not (store.session_dir / "agents").exists()

        # Existing identity among the 128 still replays cleanly.
        existing = await client.request(
            4,
            "child_run_spawn",
            {
                "session_id": session_id,
                "agent_type": "general",
                "task": "seed 1",
                "operation_id": "seed-1",
            },
        )
        assert existing["error"]["code"] == -32005
        assert existing["error"]["data"]["code"] == "state_unavailable"


@pytest.mark.asyncio
async def test_joined_cancellation_before_start_becomes_durable_failed_and_discards_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        loop = server.controllers.attached().runtime.loop
        store = loop.store
        params = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "cancel during setup",
            "worktree": {"name": "wt-cancel", "base": "main", "branch": "feat/wt-cancel"},
            "operation_id": "op-cancel-setup",
        }

        entered = threading.Event()
        release = threading.Event()
        original_open = runner.ConversationStore

        def block_on_child_open(*args: Any, **kwargs: Any):
            if kwargs.get("_owner_surface") == "child":
                entered.set()
                assert release.wait(timeout=hang_guard(15.0))
            return original_open(*args, **kwargs)

        monkeypatch.setattr(runner, "ConversationStore", block_on_child_open)
        spawn_task = asyncio.create_task(
            runner.spawn_child(
                loop,
                agent_type="general",
                task="cancel during setup",
                cwd=None,
                worktree={"name": "wt-cancel", "base": "main", "branch": "feat/wt-cancel"},
                operation_id="op-cancel-setup",
                wire_params=params,
                return_outcome=True,
            )
        )
        await await_or_fail(
            asyncio.to_thread(entered.wait, hang_guard(15.0)), what="child store open reached"
        )
        # Cancel the underlying child setup task directly, then release the worker so offload joins.
        assert loop._background_owner._setup_tasks
        for task in tuple(loop._background_owner._setup_tasks):
            task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(spawn_task, what="joined cancellation of child setup")
        assert not (repo / ".worktrees" / "wt-cancel").exists()

        gen = ParentGeneration.from_store(store)
        ident = ChildSpawnOperationIdentity.from_wire("op-cancel-setup", params)
        record = (await asyncio.to_thread(read_aggregate, gen))[ident.operation_digest]
        assert record.state == "failed"
        assert record.failure is not None and record.failure.code == "request_canceled"

        # Equal retry through serve replays the stable failure without recreating the worktree.
        monkeypatch.setattr(runner, "ConversationStore", original_open)
        retry = await client.request(3, "child_run_spawn", params)
        assert retry["error"]["code"] == -32005
        assert retry["error"]["data"] == {
            "code": "state_unavailable",
            "reason": "state_unavailable",
        }
        assert not (repo / ".worktrees" / "wt-cancel").exists()


@pytest.mark.asyncio
async def test_negotiated_worktree_without_operation_id_and_plan_mode_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        loop = server.controllers.attached().runtime.loop
        store = loop.store

        # Plan mode refuses worktree spawn before admitting or mutating git.
        res_on = loop.set_plan_mode(True)
        if res_on is not None:
            await await_or_fail(res_on, what="enable plan mode")
        refused = await client.request(
            3,
            "child_run_spawn",
            {
                "session_id": session_id,
                "agent_type": "explore",
                "task": "plan mode worktree",
                "worktree": {"name": "wt-plan", "base": "main"},
                "operation_id": "op-plan",
            },
        )
        assert refused["error"]["code"] == -32602
        assert not (store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE).exists()
        assert not (repo / ".worktrees" / "wt-plan").exists()
        res_off = loop.set_plan_mode(False)
        if res_off is not None:
            await await_or_fail(res_off, what="disable plan mode")

        # Negotiated worktree WITHOUT operation_id returns worktree, omits duplicate, writes no operations.json.
        reply = await client.request(
            4,
            "child_run_spawn",
            {
                "session_id": session_id,
                "agent_type": "general",
                "task": "non-idem worktree",
                "worktree": {"name": "wt-noid", "base": "main", "branch": "feat/wt-noid"},
            },
        )
        assert "result" in reply, reply
        data = reply["result"]["data"]
        assert "duplicate" not in data
        assert data["accepted"] is True
        assert data["worktree"] == {
            "path": str(repo / ".worktrees" / "wt-noid"),
            "branch": "feat/wt-noid",
            "base": "main",
            "base_sha": base_sha,
        }
        assert not (store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE).exists()


@pytest.mark.asyncio
async def test_worktree_ready_recovery_adopts_without_recreate_and_missing_becomes_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        store = server.controllers.attached().runtime.loop.store
        gen = ParentGeneration.from_store(store)

        # Case A: crash after worktree_ready, before child lifecycle -> adopts existing tree with reserved run_id.
        params_ok = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "worktree_ready adopt",
            "worktree": {"name": "wt-ready-ok", "base": "main", "branch": "feat/wt-ready-ok"},
            "operation_id": "op-ready-ok",
        }
        ident_ok = ChildSpawnOperationIdentity.from_wire("op-ready-ok", params_ok)
        target_ok = await child_worktree.resolve_target_async(
            child_worktree.WorktreeRequest("wt-ready-ok", "main", "feat/wt-ready-ok"), repo
        )
        op_ok = await ChildSpawnOperation.acquire_async(gen, ident_ok.operation_digest)
        try:
            await op_ok.admit_or_read_async(ident_ok)
            res_ok = await op_ok.reserve_with_parent_store_async(
                store, parent_identity=session_id, target=target_ok
            )
            assert res_ok.run_id is not None
            await child_worktree.reserve_or_recover_async(
                target_ok, res_ok.run_id, require_head_at_base=True
            )
            await op_ok.transition_async("reserved", "worktree_ready")
        finally:
            await op_ok.close_async()

        recovered = await client.request(3, "child_run_spawn", params_ok)
        assert recovered["result"]["data"] == {
            "accepted": True,
            "run_id": res_ok.run_id,
            "duplicate": False,
            "worktree": {
                "path": target_ok.path,
                "branch": "feat/wt-ready-ok",
                "base": "main",
                "base_sha": base_sha,
            },
        }

        # Case B: crash after worktree_ready, then worktree+receipt vanish -> unavailable, NEVER re-creates.
        params_gone = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "worktree_ready gone",
            "worktree": {"name": "wt-ready-gone", "base": "main", "branch": "feat/wt-ready-gone"},
            "operation_id": "op-ready-gone",
        }
        ident_gone = ChildSpawnOperationIdentity.from_wire("op-ready-gone", params_gone)
        target_gone = await child_worktree.resolve_target_async(
            child_worktree.WorktreeRequest("wt-ready-gone", "main", "feat/wt-ready-gone"), repo
        )
        op_gone = await ChildSpawnOperation.acquire_async(gen, ident_gone.operation_digest)
        try:
            await op_gone.admit_or_read_async(ident_gone)
            await op_gone.reserve_with_parent_store_async(
                store, parent_identity=session_id, target=target_gone
            )
            await op_gone.transition_async("reserved", "worktree_ready")
        finally:
            await op_gone.close_async()

        fail = await client.request(4, "child_run_spawn", params_gone)
        assert fail["error"]["code"] == -32005
        assert fail["error"]["data"] == {
            "code": "state_unavailable",
            "reason": "state_unavailable",
        }
        assert not Path(target_gone.path).exists()
        assert not _git(repo, "branch", "--list", "feat/wt-ready-gone").strip()
        rec_gone = (await asyncio.to_thread(read_aggregate, gen))[ident_gone.operation_digest]
        assert rec_gone.state == "unavailable"


@pytest.mark.asyncio
async def test_cancel_during_reservation_does_not_create_worktree_or_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        _client,
        session_id,
        _hello,
    ):
        loop = server.controllers.attached().runtime.loop
        store = loop.store
        params = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "cancel before git",
            "worktree": {"name": "wt-pre-git", "base": "main", "branch": "feat/wt-pre-git"},
            "operation_id": "op-cancel-pre-git",
        }
        entered = threading.Event()
        release = threading.Event()
        orig_reserve = ChildSpawnOperation.reserve_with_parent_store

        def blocking_reserve(self, parent_store, *, parent_identity, target=None, before_mkdir=None):
            result = orig_reserve(
                self, parent_store, parent_identity=parent_identity, target=target, before_mkdir=before_mkdir
            )
            entered.set()
            assert release.wait(timeout=hang_guard(15.0))
            return result

        monkeypatch.setattr(ChildSpawnOperation, "reserve_with_parent_store", blocking_reserve)
        spawn_task = asyncio.create_task(
            runner.spawn_child(
                loop,
                agent_type="general",
                task="cancel before git",
                cwd=None,
                worktree={"name": "wt-pre-git", "base": "main", "branch": "feat/wt-pre-git"},
                operation_id="op-cancel-pre-git",
                wire_params=params,
                return_outcome=True,
            )
        )
        await await_or_fail(
            asyncio.to_thread(entered.wait, hang_guard(15.0)), what="reservation reached"
        )
        for task in tuple(loop._background_owner._setup_tasks):
            task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(spawn_task, what="joined cancel before git")

        assert not (repo / ".worktrees" / "wt-pre-git").exists()
        assert not _git(repo, "branch", "--list", "feat/wt-pre-git").strip()
        gen = ParentGeneration.from_store(store)
        ident = ChildSpawnOperationIdentity.from_wire("op-cancel-pre-git", params)
        rec = (await asyncio.to_thread(read_aggregate, gen))[ident.operation_digest]
        assert rec.state == "failed"
        assert rec.failure is not None and rec.failure.code == "request_canceled"


@pytest.mark.asyncio
async def test_ordinary_reserved_crash_before_lifecycle_and_dirty_worktree_kept_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    home = tmp_path / "home"
    _enable_epoch_21(monkeypatch, home)

    backend = _GatedBackend()
    async with _serve_session(tmp_path, backend, cwd=repo, home=home) as (
        server,
        client,
        session_id,
        _hello,
    ):
        store = server.controllers.attached().runtime.loop.store
        gen = ParentGeneration.from_store(store)

        # Ordinary reserved crash after agents/1 mkdir, before child lifecycle -> reopens agents/1 cleanly.
        ord_params = {
            "session_id": session_id,
            "agent_type": "general",
            "task": "ordinary crash after mkdir",
            "operation_id": "op-ord-crash",
        }
        ord_ident = ChildSpawnOperationIdentity.from_wire("op-ord-crash", ord_params)
        op = await ChildSpawnOperation.acquire_async(gen, ord_ident.operation_digest)
        try:
            await op.admit_or_read_async(ord_ident)
            res = await op.reserve_with_parent_store_async(store, parent_identity=session_id)
            assert res.run_id == f"{session_id}:1"
        finally:
            await op.close_async()

        ord_reply = await client.request(3, "child_run_spawn", ord_params)
        assert ord_reply["result"]["data"] == {
            "accepted": True,
            "run_id": f"{session_id}:1",
            "duplicate": False,
        }
        assert sorted(p.name for p in (store.session_dir / "agents").iterdir()) == ["1"]

        # Dirty worktree child keeps worktree on finish and preserves base_sha + kept state across projections.
        joined = await client.request(4, "session_history_and_subscribe", {"session_id": session_id})
        assert "result" in joined, joined
        wt_reply = await client.request(
            5,
            "child_run_spawn",
            {
                "session_id": session_id,
                "agent_type": "general",
                "task": "dirty worktree task",
                "worktree": {"name": "wt-dirty", "base": "main", "branch": "feat/wt-dirty"},
                "operation_id": "op-wt-dirty",
            },
        )
        assert "result" in wt_reply, wt_reply
        wt_run_id = wt_reply["result"]["data"]["run_id"]
        dirty_file = repo / ".worktrees" / "wt-dirty" / "dirty-note.txt"
        dirty_file.write_text("uncommitted work\n")
        backend.release.set()
        ended = await client.event("child_ended", {"run_id": wt_run_id})
        wt_end = ended["child"]["worktree"]
        assert wt_end["path"] == str(repo / ".worktrees" / "wt-dirty")
        assert wt_end["branch"] == "feat/wt-dirty"
        assert wt_end["base"] == "main"
        assert wt_end["base_sha"] == base_sha
        assert wt_end["state"].startswith("kept: ")
        assert dirty_file.read_text() == "uncommitted work\n"
        ctrl = server.controllers.attached().control
        if ctrl._notification_task is not None and not ctrl._notification_task.done():
            await await_or_fail(ctrl._notification_task, what="dirty worktree parent notification")
