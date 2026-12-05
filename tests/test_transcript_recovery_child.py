import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from zeta.agent.background_lifecycle import recover_agent_children
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.transcript_recovery.runtime import (
    repair_transcript_for_runtime,
)
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH
from zeta.tui.slash_handlers import SlashHandlerMixin


@pytest.mark.asyncio
async def test_corrupt_child_stays_unavailable_until_tui_repair_then_reopens(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    opened = await await_or_fail(
        asyncio.to_thread(
            manager.create, provider="codex", model="offline", cwd=tmp_path
        ),
        what="create root session",
    )
    root = opened.store
    child = ConversationStore(
        root.session_dir / "agents", session_id="1", cwd=tmp_path
    )
    child.start_agent_lifecycle(
        model="gemini-4-neon-high", handle=f"{root.session_id}:1", started_at="2026-01-01T00:00:00+00:00",
        depth=1, agent_type="worker", description="worker", harness="agy",
    )
    child.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("retained")]),
            MessageOrigin.USER,
        )
    )
    child.close()
    child_path = root.session_dir / "agents" / "1"
    transcript = child_path / "conversation.jsonl"
    transcript.write_bytes(transcript.read_bytes() + b"{not json}\n")
    damaged = transcript.read_bytes()

    root.register_agent_child(
        ToolCall("child-call", "agent", {}),
        child_session_path=str(child_path),
        description="worker",
        agent_type="worker",
        child_instance_id=f"{root.session_id}:1",
        background=True,
        accepts_follow_ups=True,
    )
    restarted = AgentLoop(FakeBackend([]), root, skill_catalog=SkillCatalog.empty())
    try:
        recover_agent_children(restarted, WRITER_EPOCH)
        assert root.agent_notifications() == []
        assert transcript.read_bytes() == damaged
        assert len(root.agent_children()) == 1
        assert root.agent_notifications() == []

        tui = SimpleNamespace(loop=SimpleNamespace(manager=manager, store=root))
        output = await SlashHandlerMixin.slash_repair_transcript(
            tui, f"{root.session_id} {root.session_id}:1 confirm"
        )
        assert "repaired transcript" in output

        reopened = ConversationStore(
            root.session_dir / "agents", session_id="1", cwd=tmp_path
        )
        try:
            reopened.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent("usable")]),
                    MessageOrigin.USER,
                )
            )
            assert [message.content[0].text for message in branch_messages(reopened)] == [
                "retained",
                "usable",
            ]
        finally:
            reopened.close()

        notices = root.agent_notifications()
        assert len(notices) == 1
        recovery = root.agent_notifications()[0]
        assert recovery.data["status"] == "error"
        assert "child transcript repaired" in recovery.data["text"]
        assert recovery.data.get("harness") == "agy"
    finally:
        await restarted.close()
        root.close()


@pytest.mark.asyncio
async def test_child_repair_notice_finishes_off_loop_before_cancellation_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.core.checkpoints.mutation import MutationCancellationPolicy
    from zeta.core.store._async_writes import _AppendAgentNotificationIfAbsentCommand

    manager = SessionManager(tmp_path)
    opened = await await_or_fail(
        asyncio.to_thread(
            manager.create, provider="codex", model="offline", cwd=tmp_path
        ),
        what="create root session",
    )
    root = opened.store
    root.bind_owner_thread()
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    child.close()
    transcript = child.path
    transcript.write_bytes(transcript.read_bytes() + b"{not json}\n")
    before = root.path.read_bytes()

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    commands = []
    writes = []
    cancellation_policies = []
    caller_data = None
    append = root.append_agent_notification_if_absent_async
    apply = _AppendAgentNotificationIfAbsentCommand.apply
    commit = root._commit_storage_command

    async def record_command(command):
        commands.append(command)
        return await commit(command)

    async def submit_notice(data):
        nonlocal caller_data
        data["stats"] = {
            "turns_used": 0, "elapsed": 0, "tool_calls": 0, "error": True, "canceled": False,
        }
        data["killed_task_ids"] = ["original-task"]
        caller_data = data
        return await append(data)

    def gated_apply(command, store):
        writes.append((store, threading.get_ident()))
        loop.call_soon_threadsafe(started.set)
        assert release.wait(10)
        return apply(command, store)

    # test-contract: seam observe command submission without replacing the durable writer.
    monkeypatch.setattr(root, "_commit_storage_command", record_command)
    # test-contract: durability observe the policy selected when the caller cancels.
    monkeypatch.setattr(root, "_submitted_mutation_cancelled", cancellation_policies.append)
    # test-contract: seam retain the submitted caller data and gate the detached apply.
    monkeypatch.setattr(root, "append_agent_notification_if_absent_async", submit_notice)
    monkeypatch.setattr(_AppendAgentNotificationIfAbsentCommand, "apply", gated_apply)
    repair = asyncio.create_task(repair_transcript_for_runtime(
        manager, root.session_id, f"{root.session_id}:1", parent_store=root,
    ))
    try:
        await await_or_fail(started.wait(), what="repair notice append entered")
        data = caller_data
        assert data is not None
        original_text = data["text"]
        data["text"] = "changed after submission"
        data["stats"]["turns_used"] = 42
        data["killed_task_ids"].append("added-task")
        repair.cancel()
        await asyncio.sleep(0)
        assert not repair.done()
        assert root.agent_notifications() == []
        assert root.path.read_bytes() == before
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(repair, what="canceled repair notice append drained")

        command, = commands
        assert isinstance(command, _AppendAgentNotificationIfAbsentCommand)
        assert cancellation_policies == [MutationCancellationPolicy.FINALIZE_ONCE_SUBMITTED]
        writer, writer_thread = writes[0]
        assert writer is not root and writer_thread != loop_thread
        notice, = root.agent_notifications()
        assert notice.data["text"] == original_text
        assert notice.data["stats"]["turns_used"] == 0
        assert notice.data["killed_task_ids"] == ["original-task"]
        assert notice.data["status"] == "error"
        assert "child transcript repaired" in notice.data["text"]
        assert root.agent_notifications(pending_only=False) == [notice]
        durable = root.path.read_bytes()
        assert durable.startswith(before)
        (row,) = durable[len(before):].splitlines()
        assert json.loads(row)["data"] == notice.data
        duplicate, appended = await append(
            {**notice.data, "text": "not the first writer"}
        )
        assert (duplicate, appended) == (notice, False)
        assert root.agent_notifications() == [notice]
        with pytest.raises(ValueError, match="invalid agent notification"):
            await append({**notice.data, "text": ""})
        assert len(commands) == 2, "invalid notice reached mutation submission"
        assert root.path.read_bytes() == durable
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(repair, return_exceptions=True), 10)
        root.close()


@pytest.mark.parametrize(
    "invalid",
    [(), float("nan"), float("inf"), float("-inf"), {1: "not a string key"}],
    ids=["tuple", "nan", "positive-infinity", "negative-infinity", "non-string-key"],
)
@pytest.mark.asyncio
async def test_repair_notice_rejects_non_json_before_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: object,
) -> None:
    store = ConversationStore(tmp_path, session_id="invalid-repair-notice")

    async def unexpected_submission(_command):
        pytest.fail("non-JSON notice reached mutation submission")

    try:
        # test-contract: seam reject before submitting to the durable writer.
        monkeypatch.setattr(store, "_commit_storage_command", unexpected_submission)
        with pytest.raises(ValueError):
            await store.append_agent_notification_if_absent_async({
                "child_instance_id": "child",
                "child_session_path": "agents/1",
                "description": "worker",
                "status": "error",
                "text": "child transcript repaired",
                "extra": [{"nested": invalid}],
            })
    finally:
        store.close()
