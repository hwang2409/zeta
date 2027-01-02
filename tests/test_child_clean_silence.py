from __future__ import annotations

import asyncio
import shlex
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path

import pytest

from tests.support.fake_backend import OfflineBackend
from tests.support.owned import await_or_fail
from zeta.agent.pending_delivery import (
    PreparedRequest,
    StepDeliveryFlow,
    delivery_disposition,
)
from zeta.agent.presets import AgentPreset
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    CompletionBackend,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolSchema,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools import ToolRegistry
from zeta.tools.agent import _read_agent_status

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


def _message_events(
    blocks: list[TextContent | ThinkingContent | ToolUseContent],
) -> AsyncIterator[StreamEvent]:
    async def events() -> AsyncIterator[StreamEvent]:
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )

    return events()


class _ParentBackend(OfflineBackend):
    def __init__(self, profile: str) -> None:
        self.profile = profile
        self.calls = 0

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.calls += 1
        blocks: list[TextContent | ToolUseContent]
        if self.calls == 1:
            blocks = [
                ToolUseContent(
                    ToolCall(
                        "child",
                        "agent",
                        {
                            "prompt": "own live work",
                            "description": "silence regression child",
                            "agent_type": self.profile,
                            "background": True,
                        },
                    )
                )
            ]
        else:
            blocks = [TextContent("parent remains available")]
        async for event in _message_events(blocks):
            yield event


class _ChildBackend(OfflineBackend):
    def __init__(self, ending: str) -> None:
        self.ending = ending
        self.calls = 0
        self.work_started = asyncio.Event()
        self.release_initial = asyncio.Event()
        self.notification_called = asyncio.Event()
        self.notification_ready = asyncio.Event()
        self.release_notification = asyncio.Event()

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.calls += 1
        if self.calls == 1:
            if self.ending == "low_capacity":
                blocks: list[TextContent | ThinkingContent | ToolUseContent] = [
                    ToolUseContent(
                        ToolCall(
                            f"grandchild-{index}",
                            "agent",
                            {
                                "prompt": f"grandchild {index}",
                                "description": "d" * 120,
                                "agent_type": "explicit-test",
                                "background": True,
                            },
                        )
                    )
                    for index in (1, 2)
                ]
            else:
                command = f"{shlex.quote(sys.executable)} -c {shlex.quote('input()')}"
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            f"task-{index}",
                            "run_background",
                            {"command": command},
                        )
                    )
                    for index in (1, 2)
                ]
        elif self.calls == 2:
            self.work_started.set()
            if self.ending == "non_explicit":
                await await_or_fail(
                    self.release_initial.wait(), what="plain child initial response"
                )
            if self.ending == "empty_turn":
                blocks = [ThinkingContent("still thinking")]
            else:
                blocks = [TextContent("working")]
        elif self.calls >= 3 and self.ending == "empty_turn":
            blocks = [ThinkingContent("still thinking")]
        else:
            self.notification_called.set()
            thinking = ThinkingContent("still working")
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=thinking)
            self.notification_ready.set()
            await await_or_fail(
                self.release_notification.wait(), what="notification response release"
            )
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [thinking]),
            )
            return
        async for event in _message_events(blocks):
            yield event


class _GrandchildBackend(CompletionBackend):
    def __init__(self, index: int, *, rich_report: bool) -> None:
        self.index = index
        self.rich_report = rich_report
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.started.set()
        await await_or_fail(self.release.wait(), what=f"grandchild {self.index} release")
        report = {"status": "done", "summary": "done"}
        if self.rich_report:
            report.update(
                # the estimator counts each non-ASCII char as its 6-char escape, so this digest exceeds the 512-token notification budget.
                summary="界" * 256, verdict="pass", head_sha="a" * 40
            )
        blocks = [
            ToolUseContent(
                ToolCall(
                    f"finish-grandchild-{self.index}", "finish", report
                )
            )
        ]
        async for event in _message_events(blocks):
            yield event


def _catalog() -> AgentCatalog:
    return AgentCatalog(
        (
            AgentPreset(
                name="explicit-test",
                preamble="test explicit child",
                selection_guidance="test only",
                tool_names=None,
                accepts_follow_ups=True,
                explicit_finish=True,
            ),
            AgentPreset(
                name="plain-test",
                preamble="test plain child",
                selection_guidance="test only",
                tool_names=None,
                accepts_follow_ups=True,
                explicit_finish=False,
            ),
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "profile", "expected_state"),
    [
        # An explicit child that still owns running work rests parked; with none left it rests idle.
        ("thinking_only", "explicit-test", "parked"),
        ("low_capacity", "explicit-test", "idle"),
        ("empty_turn", "explicit-test", "parked"),
        ("non_explicit", "plain-test", "failed"),
    ],
)
async def test_real_child_clean_silence_preserves_only_explicit_finish_idle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
    profile: str,
    expected_state: str,
) -> None:
    parent_backend = _ParentBackend(profile)
    child_backend = _ChildBackend(ending)
    grandchildren = [
        _GrandchildBackend(index, rich_report=True) for index in (1, 2)
    ]
    store = ConversationStore(tmp_path, cwd=tmp_path)
    child_registries: list[ToolRegistry] = []
    original_clone = ToolRegistry.clone_for_session

    def capture_child_registry(
        registry: ToolRegistry, *args: object, **kwargs: object
    ) -> ToolRegistry:
        child = original_clone(registry, *args, **kwargs)
        child_registries.append(child)
        return child

    def child_backend_for(loop: AgentLoop, _model: object):
        return (
            (child_backend, None)
            if loop.agent_depth == 0
            else (grandchildren.pop(0), None)
        )

    monkeypatch.setattr(ToolRegistry, "clone_for_session", capture_child_registry)
    monkeypatch.setattr(
        "zeta.agent.runner.resolve_child_backend", child_backend_for
    )
    loop = AgentLoop(
        parent_backend,
        store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=_catalog(),
        token_budget=8_192,
        max_turns=2,
    )
    loop.explicit_finish = True
    idle_count = 0
    status_at_clean_silence: dict[str, object] | None = None
    initial_idle = asyncio.Event()
    silence_done = asyncio.Event()
    child_ended = asyncio.Event()
    terminal_done = asyncio.Event()
    reparked = asyncio.Event()
    reparked_state: object = None
    handle: str | None = None
    deferred_update = False
    child_flow: StepDeliveryFlow | None = None

    def record_disposition(
        flow: StepDeliveryFlow,
        prepared: PreparedRequest,
        *,
        notification_turn: bool,
        notice_sink: Callable[[str], None] | None,
    ):
        nonlocal deferred_update
        disposition = delivery_disposition(
            flow, prepared, notification_turn=notification_turn, notice_sink=notice_sink
        )
        if disposition == "deferred" and flow is child_flow:
            deferred_update = True
        return disposition

    if ending == "low_capacity":
        # test-contract: seam record actual admission, not a mutable capacity hint
        monkeypatch.setattr("zeta.runtime.loop.agent.delivery_disposition", record_disposition)

    def rest(child_instance_id: str) -> None:
        # The child rests either idle (idle notice) or parked on owned work (park commit).
        nonlocal idle_count, status_at_clean_silence, reparked_state
        idle_count += 1
        if idle_count == 1:
            initial_idle.set()
            if ending == "empty_turn":
                status_at_clean_silence = _read_agent_status(
                    store,
                    requested_handle=child_instance_id,
                    running_handles=loop._background_owner.active_instance_ids,
                )[0]
                silence_done.set()
                terminal_done.set()
        elif ending != "low_capacity" or deferred_update:
            if ending == "low_capacity" and loop._background_owner.owns_wake_source(child_instance_id):
                # A deferred completion while a grandchild is still registered is a
                # legitimate park; clean silence is the rest after the last one leaves.
                reparked_state = _read_agent_status(
                    store,
                    requested_handle=child_instance_id,
                    running_handles=loop._background_owner.active_instance_ids,
                )[0]["state"]
                reparked.set()
                return
            status_at_clean_silence = _read_agent_status(
                store,
                requested_handle=child_instance_id,
                running_handles=loop._background_owner.active_instance_ids,
            )[0]
            silence_done.set()

    commit_storage_command = ConversationStore._commit_storage_command

    async def observe_park(child_store: ConversationStore, command):
        before = (child_store.agent_lifecycle() or {}).get("state")
        result = await commit_storage_command(child_store, command)
        lifecycle = child_store.agent_lifecycle() or {}
        child_id = lifecycle.get("handle")
        if (
            before != "parked"
            and lifecycle.get("state") == "parked"
            and isinstance(child_id, str)
            and (child_id == handle if handle is not None else child_id.count(":") == 1)
        ):
            rest(child_id)
        return result

    # test-contract: seam observes the child's exact park commit without a sleep
    monkeypatch.setattr(ConversationStore, "_commit_storage_command", observe_park)

    def observe(event: StreamEvent) -> None:
        if (
            event.type is StreamEventType.AGENT_NOTIFICATION
            and event.data.get("kind") == "child_idle"
            and (handle is None or event.data.get("child_instance_id") == handle)
        ):
            rest(str(event.data["child_instance_id"]))
        if (
            event.type is StreamEventType.TOOL_EXECUTION_END
            and event.tool_call
            and event.tool_call.id == "child"
        ):
            child_ended.set()
            silence_done.set()
            terminal_done.set()

    loop.set_background_event_sink(observe)
    first, second = grandchildren
    try:
        await await_or_fail(
            _collect(loop.run_turn("start", origin=MessageOrigin.USER)),
            what=f"parent starts {ending} child",
        )
        handle = next(iter(store.agent_children()))
        child_flow = (
            loop._background_owner.conversation_channel._delivery_targets[handle].flow
            if ending == "low_capacity"
            else None
        )
        await await_or_fail(child_backend.work_started.wait(), what="live child work")
        if ending not in {"non_explicit", "empty_turn"}:
            await await_or_fail(initial_idle.wait(), what="child initial idle")
        if ending == "low_capacity":
            await await_or_fail(first.started.wait(), what="first grandchild starts")
            await await_or_fail(second.started.wait(), what="second grandchild starts")
            first.release.set()
            # The first completion is deferred while the second grandchild still runs,
            # so the child parks again on it before it can go idle.
            await await_or_fail(reparked.wait(), what="child parks on the second grandchild")
            assert reparked_state == "parked"
            second.release.set()
        else:
            registry = child_registries[0]
            running = [
                task for task in registry.background_tasks.snapshot() if task.running
            ]
            assert len(running) == 2
            await await_or_fail(
                registry.background_tasks.input(
                    running[0].task_id, "done\n", eof=True
                ),
                what="first background task exit",
            )
            if ending == "thinking_only":
                await await_or_fail(
                    child_backend.notification_ready.wait(),
                    what="thinking-only notification response",
                )
            if ending == "non_explicit":
                await await_or_fail(
                    registry.background_tasks.input(
                        running[1].task_id, "done\n", eof=True
                    ),
                    what="second background task exit",
                )
            if ending == "non_explicit":
                await await_or_fail(
                    asyncio.gather(
                        *(record.process.wait() for record in registry.background_tasks.records)
                    ),
                    what="background tasks finish",
                )
                child_backend.release_initial.set()
        if ending == "non_explicit":
            await await_or_fail(
                child_backend.notification_ready.wait(), what="plain notification turn"
            )
        if ending in {"thinking_only", "non_explicit"}:
            child_backend.release_notification.set()
        if ending == "non_explicit":
            await await_or_fail(child_ended.wait(), what="plain child failure")
        elif ending == "empty_turn":
            await await_or_fail(terminal_done.wait(), what="empty-turn child terminal")
            if status_at_clean_silence is None:
                status_at_clean_silence = _read_agent_status(
                    store,
                    requested_handle=handle,
                    running_handles=loop._background_owner.active_instance_ids,
                )[0]
            assert status_at_clean_silence["state"] == expected_state
        else:
            await await_or_fail(silence_done.wait(), what="clean silence result")
            if ending == "thinking_only":
                assert child_backend.notification_called.is_set()
            else:
                assert not child_ended.is_set(), "child ended instead of deferring the update"
                assert child_flow is not None
                assert any(
                    entry.data.get("kind") == "agent_completion"
                    for entry in child_flow.store.delivery_fold.active_notifications.values()
                ), "deferred completion must remain pending"
        if ending == "non_explicit":
            rows = _read_agent_status(
                store,
                requested_handle=handle,
                running_handles=loop._background_owner.active_instance_ids,
            )
            assert rows[0]["state"] == expected_state
        elif ending != "empty_turn":
            assert status_at_clean_silence is not None
            assert status_at_clean_silence["state"] == expected_state
    finally:
        child_backend.release_initial.set()
        child_backend.release_notification.set()
        first.release.set()
        second.release.set()
        active = loop._background_owner.active_instance_ids
        if active:
            handle = min(active, key=lambda item: item.count(":"))
            result = await await_or_fail(
                loop.tool_registry.execute(
                    ToolCall("cancel-child", "agent_cancel", {"handle": handle})
                ),
                what="agent_cancel cleanup",
            )
            assert result["structuredContent"]["status"] in {
                "cancellation_confirmed",
                "already_finished",
                "cancellation_unconfirmed",
            }
        await loop.close()
        store.close()


async def _collect(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


@pytest.mark.asyncio
async def test_agent_cancel_racing_child_finish_reports_already_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Forced order: the cancel request reaches the child's store only after its
    # accepted finish has unregistered the child and closed that store.
    from zeta.agent.child_run_owner import ChildRunTransitionOwner

    child_backend = _GrandchildBackend(1, rich_report=False)
    monkeypatch.setattr(
        "zeta.agent.runner.resolve_child_backend",
        lambda _loop, _model: (child_backend, None),
    )
    store = ConversationStore(tmp_path, cwd=tmp_path)
    loop = AgentLoop(
        _ParentBackend("explicit-test"),
        store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=_catalog(),
        token_budget=8_192,
        max_turns=2,
    )
    loop.explicit_finish = True
    original_cancel = ChildRunTransitionOwner.cancel

    async def cancel_after_finish_cleanup(owner: ChildRunTransitionOwner, reason: str) -> bool:
        child_backend.release.set()
        await await_or_fail(
            loop._background_owner.wait(), what="child finish cleanup"
        )
        return await original_cancel(owner, reason)

    # test-contract: seam park the cancel write until the finish path closed the store
    monkeypatch.setattr(ChildRunTransitionOwner, "cancel", cancel_after_finish_cleanup)
    try:
        await await_or_fail(
            _collect(loop.run_turn("start", origin=MessageOrigin.USER)),
            what="parent starts child",
        )
        handle = next(iter(store.agent_children()))
        await await_or_fail(child_backend.started.wait(), what="child starts")
        result = await await_or_fail(
            loop.tool_registry.execute(
                ToolCall("cancel-child", "agent_cancel", {"handle": handle})
            ),
            what="agent_cancel during child finish",
        )
        assert result["structuredContent"]["status"] == "already_finished", result
        assert result["isError"] is False
    finally:
        child_backend.release.set()
        await await_or_fail(loop._background_owner.wait(), what="child drains")
        await loop.close()
        store.close()
