from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.support.branch_reads import branch_messages, resident_entries
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._step_delivery import NotificationInput, PromptInput
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolUseContent,
    with_message_origin,
)
from zeta.runtime.loop.agent import AgentLoop
from zeta.server.runtime import ServerRuntime
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry


def _runtime(home: Path, cwd: Path) -> ServerRuntime:
    return ServerRuntime(
        home,
        cwd=cwd,
        provider="codex",
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )


def _seed_session(home: Path, cwd: Path, *, children: int = 0) -> str:
    opened = SessionManager(home).create(provider="codex", model="offline", cwd=cwd)
    store = opened.store
    calls = [
        ToolCall(
            f"call-{index}",
            "agent",
            {"prompt": "work", "description": f"child {index}"},
        )
        for index in range(children)
    ]
    if calls:
        store.append_message(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call) for call in calls])
        )
    for index, call in enumerate(calls):
        store.register_agent_child(
            call,
            child_session_path=str(store.session_dir / "missing" / str(index)),
            description=f"child {index}",
            background=index != 0,
            child_instance_id=f"{store.session_id}:{index}",
        )
    session_id = store.session_id
    store.close()
    return session_id


@pytest.mark.asyncio
async def test_resume_warm_writer_does_not_reload_root(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    session_id = await asyncio.to_thread(_seed_session, home, tmp_path)

    def fill_root() -> Path:
        opened = SessionManager(home).open(session_id)
        for index in range(512):
            opened.store.append_message(
                with_message_origin(
                    Message(
                        MessageRole.USER,
                        [TextContent(f"{index}:" + "x" * 1024)],
                    ),
                    MessageOrigin.USER,
                )
            )
        root_path = opened.store.path
        opened.store.close()
        return root_path

    root_path = await asyncio.to_thread(fill_root)

    full_root_loads = 0
    original = ConversationStore._load_full

    def count_root_loads(store: ConversationStore, *args: object, **kwargs: object) -> None:
        nonlocal full_root_loads
        if store.path == root_path:
            full_root_loads += 1
        original(store, *args, **kwargs)

    runtime = _runtime(home, tmp_path)
    with patch.object(ConversationStore, "_load_full", count_root_loads):
        await runtime.resume_session(session_id)
    try:
        assert full_root_loads == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_warm_writer_admits_pending_prompt_notification_and_terminal_after_resume(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    session_id = await asyncio.to_thread(_seed_session, home, tmp_path)
    runtime = _runtime(home, tmp_path)
    await runtime.resume_session(session_id)
    try:
        assert runtime.loop is not None
        flow = runtime.loop.step_delivery
        assert flow is not None
        prompt = await flow.produce(
            PromptInput("follow up", MessageOrigin.AGENT_SEND, None)
        )
        notification = await flow.produce(
            NotificationInput(
                "task_exit",
                {
                    "task_id": "warm-writer-task",
                    "headline": "command warm-writer-task",
                    "exit_code": 0,
                    "output_tail": "done",
                    "background_owner": "run_background",
                    "background_phase": "natural_exit",
                },
                dedupe_key="warm-writer-task",
            )
        )
        staged = await flow.prepare_request("terminal_fallback", [])
        assert staged.prompt_id == prompt.entries[0].id
        assert staged.notification_ids == (notification.entries[0].id,)
        await flow.acknowledge_active()
        assert (await flow.admit_terminal("finish")).pending is False
    finally:
        await runtime.close()


def _opened_store_with_writer_snapshot(
    tmp_path: Path, session_id: str
) -> ConversationStore:
    created = ConversationStore(tmp_path, session_id=session_id)
    created.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("resident payload")]),
            MessageOrigin.USER,
        )
    )
    created.close()
    resident = ConversationStore(tmp_path, session_id=session_id, _must_exist=True)
    resident._prepare_durable_writer_snapshot()
    return resident


@pytest.mark.asyncio
async def test_warm_writer_sees_external_append_between_open_and_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resident = _opened_store_with_writer_snapshot(tmp_path, "external-append")
    external = ConversationStore(
        tmp_path, session_id=resident.session_id, _must_exist=True
    )
    external.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("external")]), MessageOrigin.USER
        )
    )
    external.close()
    reloads = 0
    original = ConversationStore._load_full

    def count_reloads(store: ConversationStore, *args: object, **kwargs: object) -> None:
        nonlocal reloads
        reloads += 1
        original(store, *args, **kwargs)

    monkeypatch.setattr(ConversationStore, "_load_full", count_reloads)
    flow = StepDeliveryFlow(resident)
    await flow.initialize()
    try:
        assert reloads == 0
        assert branch_messages(resident)[-1].content == [TextContent("external")]
    finally:
        await asyncio.to_thread(resident.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["replaced", "truncated", "torn"])
async def test_warm_writer_falls_back_on_replaced_or_truncated_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    resident = _opened_store_with_writer_snapshot(tmp_path, f"fallback-{damage}")
    if damage == "replaced":
        replacement = resident.path.with_suffix(".replacement")
        replacement.write_bytes(resident.path.read_bytes())
        os.replace(replacement, resident.path)
    elif damage == "truncated":
        rows = resident.path.read_bytes().splitlines(keepends=True)
        resident.path.write_bytes(b"".join(rows[:-1]))
    else:
        with resident.path.open("ab") as handle:
            handle.write(b'{"type":"message"')

    reloads = 0
    original = ConversationStore._load_full

    def count_reloads(store: ConversationStore, *args: object, **kwargs: object) -> None:
        nonlocal reloads
        reloads += 1
        original(store, *args, **kwargs)

    monkeypatch.setattr(ConversationStore, "_load_full", count_reloads)
    flow = StepDeliveryFlow(resident)
    await flow.initialize()
    try:
        assert reloads == (2 if damage == "torn" else 1)
    finally:
        await asyncio.to_thread(resident.close)


@pytest.mark.asyncio
async def test_warm_writer_startup_and_close_are_cancellation_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resident = _opened_store_with_writer_snapshot(tmp_path, "cancel-warm-writer")
    entered = threading.Event()
    release = threading.Event()
    original = ConversationStore._warm_step_delivery_writer

    def gated_warm(store: ConversationStore) -> None:
        entered.set()
        assert release.wait(2)
        original(store)

    gated_warm.__name__ = "_warm_step_delivery_writer"
    monkeypatch.setattr(ConversationStore, "_warm_step_delivery_writer", gated_warm)
    flow = StepDeliveryFlow(resident)
    startup = asyncio.create_task(flow.initialize())
    assert await asyncio.to_thread(entered.wait, 2)
    startup.cancel()
    close = asyncio.create_task(asyncio.to_thread(resident.close))
    await asyncio.sleep(0)
    assert not close.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await startup
    await asyncio.wait_for(close, 2)


def test_writer_snapshot_uses_structural_copy(tmp_path: Path) -> None:
    resident = _opened_store_with_writer_snapshot(tmp_path, "structural-snapshot")
    try:
        with patch(
            "zeta.core.store._async_writes.copy.deepcopy",
            side_effect=AssertionError("resume writer copied the full state"),
        ):
            resident._prepare_durable_writer_snapshot()
    finally:
        resident.close()


@pytest.mark.asyncio
async def test_warm_writer_appends_are_structurally_isolated(tmp_path: Path) -> None:
    """existing payloads may alias after #638; newly appended entries must not."""
    resident = _opened_store_with_writer_snapshot(tmp_path, "payload-isolation")
    flow = StepDeliveryFlow(resident)
    await flow.initialize()
    try:
        writer = resident._durable_writer
        assert writer is not None
        original = resident_entries(resident)[0].data["message"]["content"][0]["text"]
        writer.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("writer payload")]),
                MessageOrigin.USER,
            )
        )
        assert resident_entries(resident)[0].data["message"]["content"][0]["text"] == original
        resident.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("resident payload 2")]),
                MessageOrigin.USER,
            )
        )
        assert resident_entries(writer)[0].data["message"]["content"][0]["text"] == original
    finally:
        await asyncio.to_thread(resident.close)


@pytest.mark.asyncio
async def test_resume_recovery_restores_durable_completion(tmp_path: Path) -> None:
    home = tmp_path / "home"
    session_id = await asyncio.to_thread(_seed_session, home, tmp_path, children=2)
    runtime = _runtime(home, tmp_path)

    await runtime.resume_session(session_id)
    try:
        assert runtime.opened is not None
        assert runtime.opened.store.agent_children() == {}
        results = [
            message.tool_result
            for message in branch_messages(runtime.opened.store)
            if message.tool_result is not None
        ]
        assert [result.tool_call_id for result in results] == ["call-0"]
        notifications = runtime.opened.store.agent_notifications(pending_only=False)
        assert [item.data["child_instance_id"] for item in notifications] == [
            f"{session_id}:1"
        ]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_resume_recovery_cancel_during_setup_is_safe(tmp_path: Path) -> None:
    home = tmp_path / "home"
    session_id = await asyncio.to_thread(_seed_session, home, tmp_path, children=2)
    runtime = _runtime(home, tmp_path)
    entered = threading.Event()
    release = threading.Event()

    import zeta.agent.background_lifecycle

    original_recover = zeta.agent.background_lifecycle.recover_agent_children

    def gated_recover(loop, home_epoch):
        entered.set()
        assert release.wait(2)
        return original_recover(loop, home_epoch)

    with patch.object(zeta.agent.background_lifecycle, "recover_agent_children", gated_recover):
        resume = asyncio.create_task(runtime.resume_session(session_id))
        assert await asyncio.to_thread(entered.wait, 2)
        resume.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(resume, what="resume cancellation")
        if runtime._setup_reapers:
            await await_or_fail(
                asyncio.gather(*tuple(runtime._setup_reapers)),
                what="resume setup reapers",
            )

    await runtime.resume_session(session_id)
    try:
        assert runtime.opened is not None
        assert runtime.opened.store.agent_children() == {}
        notifications = runtime.opened.store.agent_notifications(pending_only=False)
        assert [item.data["child_instance_id"] for item in notifications] == [
            f"{session_id}:1"
        ]
    finally:
        await runtime.close()


async def _resume_counting_recovery_reloads(
    home: Path, cwd: Path, session_id: str, monkeypatch: pytest.MonkeyPatch, *, tail: bool
) -> tuple[int, list[str], dict[str, object]]:
    """Activate a resumed root; count full log parses inside child recovery off the loop."""
    import zeta.agent.background_lifecycle as lifecycle
    from zeta.agent import recovery_lease

    recovering = threading.Event()
    reloads = 0
    worker_texts: list[str] = []
    original_full = ConversationStore._load_full
    original_offloop = recovery_lease.recover_agent_children_off_loop
    original_recover = lifecycle._recover_agent_children
    original_snapshot = ConversationStore._snapshot_log_state

    def count_full(store: ConversationStore, *args: object, **kwargs: object) -> None:
        nonlocal reloads
        reloads += recovering.is_set()
        original_full(store, *args, **kwargs)

    async def flag_offloop(loop: object, *, source: object = None):
        recovering.set()
        try:
            return await original_offloop(loop, source=source)
        finally:
            recovering.clear()

    def snapshot_then_tail(store: ConversationStore) -> object:
        state = original_snapshot(store)
        if recovering.is_set():
            # A tail that lands after the snapshot must reach the worker store.
            store.append_message(with_message_origin(
                Message(MessageRole.USER, [TextContent("tail after snapshot")]), MessageOrigin.USER))
        return state

    def capture(loop: object, *args: object, **kwargs: object):
        worker_texts.extend(
            block.text for message in branch_messages(loop.store) for block in message.content
            if isinstance(block, TextContent)
        )
        return original_recover(loop, *args, **kwargs)

    # test-contract: seam the claim is "no full parse in recovery", which only the loader call shows
    monkeypatch.setattr(ConversationStore, "_load_full", count_full)
    # test-contract: seam bounds the count to the off-loop recovery window
    monkeypatch.setattr(recovery_lease, "recover_agent_children_off_loop", flag_offloop)
    # test-contract: seam reads what the worker store loaded, which has no public view
    monkeypatch.setattr(lifecycle, "_recover_agent_children", capture)
    if tail:
        # test-contract: seam lands a tail exactly between the snapshot and the worker open
        monkeypatch.setattr(ConversationStore, "_snapshot_log_state", snapshot_then_tail)
    opened = await asyncio.to_thread(SessionManager(home).open, session_id)
    store = opened.store
    skills = SkillCatalog.empty()
    registry = ToolRegistry(cwd, session_store=store, skill_catalog=skills)
    loop = AgentLoop(FakeBackend([]), store, registry=registry, skill_catalog=skills, skip_mcp_mount=True)
    try:
        await await_or_fail(loop.activate(), what="activate with child recovery")
        outcome = {
            "children": store.agent_children(),
            "results": [m.tool_result.tool_call_id for m in branch_messages(store) if m.tool_result is not None],
            "notifications": [
                (item.data["child_instance_id"], item.data.get("kind"))
                for item in store.agent_notifications(pending_only=False)
            ],
        }
    finally:
        await await_or_fail(loop.close(), what="close recovered owner")
        await asyncio.to_thread(store.close)
    return reloads, worker_texts, outcome


@pytest.mark.asyncio
async def test_child_recovery_store_starts_from_the_root_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded_home, parsed_home = tmp_path / "seeded", tmp_path / "parsed"
    seeded_id = await asyncio.to_thread(_seed_session, seeded_home, tmp_path, children=2)
    parsed_id = await asyncio.to_thread(_seed_session, parsed_home, tmp_path, children=2)

    reloads, texts, seeded = await _resume_counting_recovery_reloads(
        seeded_home, tmp_path, seeded_id, monkeypatch, tail=True
    )
    assert reloads == 0
    assert "tail after snapshot" in texts

    monkeypatch.undo()
    with monkeypatch.context() as full_parse:
        # test-contract: seam the previous behavior: no snapshot, so the worker parses the whole log
        full_parse.setattr(ConversationStore, "_snapshot_log_state", lambda store: None)
        reloads, _, parsed = await _resume_counting_recovery_reloads(
            parsed_home, tmp_path, parsed_id, full_parse, tail=False
        )
    assert reloads == 1
    assert seeded == {
        **parsed,
        "notifications": [
            (child.replace(parsed_id, seeded_id), kind) for child, kind in parsed["notifications"]
        ],
    }
    assert seeded["results"] == ["call-0"]
