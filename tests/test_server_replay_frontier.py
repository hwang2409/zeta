"""Replay frames that a joiner's history already shows are not sent again.

Every test runs a real ``zeta serve`` over a unix socket and a websocket with a
real store. A replay frame with a history row carries ``covers``, the seq of that
row; a stream drops it when the row is inside the history it joined with.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.support.branch_reads import resident_entries
from tests.support.fake_backend import FakeBackend, PerActorFakeBackend, ScriptedTurn
from tests.support.notification_fixtures import (
    notification_payloads,
    seed_child_idle,
    seed_child_question,
    seed_completion,
)
from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    ReplayClient,
    Transport,
    connect_replay,
    negotiate,
    replay_server,
)
from tests.test_notification_context_registry import TASK, _params, _task_catalog
from zeta.core.store import ConversationStore, _row_history
from zeta.model_input import ModelInputEnvelope
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.server import ZetaServer, session_replay
from zeta.server.event_contract import NOTIFICATION_WIRE_EVENTS
from zeta.server.protocol import EventDescriptor
from zeta.server.server import _Client
from zeta.server.session_replay import DeferredFrame, rows
from zeta.session_incarnation import current_owner
from zeta.storage_format import advance

pytest_plugins = ("tests.support.socket_fixtures",)

TRANSPORTS: tuple[Transport, ...] = ("unix", "websocket")
CONTROLLER_FEATURES = (
    "delivery_id",
    "delivery_tool_policy_v1",
    "notification_context_v1",
    "user_message_event",
    "user_message_delivery_id",
    "model_input_ids",
    "session_replay_seq",
    "child_runs",
    "child_run_history",
    "child_run_events",
    "child_recovery",
)
WINDOW_FEATURES = ("session_tree_budget_v1", "session_tree_budget_windows_v1")
WATCH_FEATURES = ("watch_v1",)
Route = tuple[EventDescriptor, str]


@dataclass
class Serve:
    server: ZetaServer
    transport: Transport
    controller: ReplayClient
    observer: ReplayClient
    session_id: str
    clients: list[ReplayClient] = field(default_factory=list)
    # (event, fields, publisher facts, covers) of every replay-routed publication
    published: list[tuple[EventDescriptor, dict[str, Any], rows.RowFacts, Any]] = field(
        default_factory=list
    )
    next_id: int = 100

    def request_id(self) -> int:
        self.next_id += 1
        return self.next_id

    @property
    def store(self) -> Any:
        return self.server.controllers.attached().runtime.opened.store

    async def client(self, *, extra: tuple[str, ...] = ()) -> ReplayClient:
        client = await connect_replay(self.server, self.transport)
        self.clients.append(client)
        await negotiate(client, observer=True, extra=CONTROLLER_FEATURES + extra, protocol_version="1.2")
        return client

    async def join(self, client: ReplayClient) -> dict[str, Any]:
        response = await client.request(
            self.request_id(), "session_history_and_subscribe", {"session_id": self.session_id}
        )
        assert "error" not in response, response
        return response["result"]

    async def approve(self, request_id: str) -> None:
        response = await self.controller.request(
            self.request_id(), "approve", {"request_id": request_id}
        )
        assert response["result"]["accepted"] is True, response

    async def live(self, client: ReplayClient) -> list[dict[str, Any]]:
        """Every frame the client received before a later status response."""
        status = self.request_id()
        await client.send(status, "status", {})
        frames: list[dict[str, Any]] = []
        while (frame := await client.read()).get("id") != status:
            if "params" in frame:
                frames.append(frame["params"])
        return frames

    def records(self, route: Route) -> list[tuple[dict[str, Any], rows.RowFacts, Any]]:
        event, variant = route
        return [
            (fields, facts, covers)
            for published, fields, facts, covers in self.published
            if published is event and rows.variant(event, fields, facts) == variant
        ]


async def _serve(
    tmp_path: Path, transport: Transport, backend: Any, *, controller_extra: tuple[str, ...] = (),
    observer_extra: tuple[str, ...] = (), create_params: dict[str, Any] | None = None,
) -> Serve:
    server = replay_server(tmp_path, transport, lambda provider, model, home: (backend, model or "offline"))
    await server.start()
    controller = await connect_replay(server, transport)
    observer = await connect_replay(server, transport)
    await negotiate(controller, extra=CONTROLLER_FEATURES + controller_extra, protocol_version="1.2")
    created = await controller.request(2, "new_session", {"provider": "codex", **(create_params or {})})
    await negotiate(
        observer, observer=True, extra=("child_runs", "child_recovery", "content_read", "delivery_id", "delivery_tool_policy_v1", "notification_context_v1", *observer_extra), protocol_version="1.2",
    )
    serve = Serve(server, transport, controller, observer, created["result"]["session"]["session_id"])
    assert server.connections is not None
    original = server.connections._replay_covers
    deferred_facts: dict[DeferredFrame, rows.RowFacts] = {}

    def recorded(
        event: EventDescriptor, session_id: str | None, fields: dict[str, Any], replay_row: Any, *rest: Any
    ) -> Any:
        covers = original(event, session_id, fields, replay_row, *rest)
        # a publish-first frame is recorded when its deferred copy is admitted
        facts = replay_row or rows.RowFacts()
        if isinstance(covers, DeferredFrame):
            deferred_facts[covers] = facts
        else:
            serve.published.append((event, dict(fields), facts, covers))
        return covers

    publish_session = server.connections.publish_session

    def recorded_session(owner: Any, event: EventDescriptor, session_id: str | None, **fields: Any):
        if fields.get("replay_scope") is not None:
            payload = {key: value for key, value in fields.items() if key not in {"replay_scope", "covers"}}
            serve.published.append((event, payload, rows.RowFacts(), fields.get("covers")))
        return publish_session(owner, event, session_id, **fields)

    admit_deferred = server.connections._admit_deferred

    def recorded_deferred(record: DeferredFrame, scope: Any, covers: Any) -> None:
        serve.published.append((record.event, dict(record.fields), deferred_facts.pop(record), covers))
        admit_deferred(record, scope, covers)

    # test-contract: seam observe each publication's internal covers before the wire strips it
    server.connections._replay_covers = recorded  # type: ignore[method-assign]
    # test-contract: seam observe child lifecycle publication at its scope router
    server.connections.publish_session = recorded_session  # type: ignore[method-assign]
    # test-contract: seam observe each deferred copy's covers when its row is found
    server.connections._admit_deferred = recorded_deferred  # type: ignore[method-assign]
    return serve


async def _close(serve: Serve) -> None:
    for client in (serve.controller, serve.observer, *serve.clients):
        await client.close()
    await serve.server.close()


def _texts(rows_: list[dict[str, Any]]) -> list[str]:
    return [
        block["text"]
        for row in rows_
        for block in row.get("content") or []
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    ]


def _history_rows_for(
    event: EventDescriptor, fields: dict[str, Any], facts: rows.RowFacts, history: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The history rows that present the same effect as one live frame."""
    data = fields.get("data") or {}
    if event is EventDescriptor.TURN_START:
        return [
            row for row in history
            if row.get("event") == event.value and row["data"]["cause"] == data["cause"]
        ]
    if isinstance(data, dict) and "notification_id" in data:
        return [row for row in history if row.get("id") == data["notification_id"]]
    if event in {EventDescriptor.APPROVAL_REQUEST, EventDescriptor.APPROVAL_END}:
        return [
            row
            for row in history
            if row.get("event") == event.value and row.get("request_id") == fields["request_id"]
        ]
    if event in {
        EventDescriptor.DELIVERY_TOOL_POLICY_CHANGED,
        EventDescriptor.SESSION_TREE_BUDGET_WINDOW_CHANGED,
        EventDescriptor.NOTIFICATION_CONTEXT_CLAIMED,
        EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED,
    }:
        return [row for row in history if row.get("event") == event.value and row.get("data") == data]
    if event is EventDescriptor.DELIVERY_STATUS:
        return [
            row
            for row in history
            if row.get("event") == event.value and row.get("delivery_id") == fields["delivery_id"]
        ]
    if event is EventDescriptor.USER_MESSAGE and facts.delivery_id is None:
        return [row for row in history if row.get("role") == "user" and any(fields["text"] in text for text in _texts([row]))]
    if event is EventDescriptor.ASSISTANT_MESSAGE:
        return [
            row
            for row in history
            if row.get("role") == "assistant" and _texts([row]) == _texts([fields["message"]])
        ]
    if event is EventDescriptor.USER_MESSAGE:
        return [
            row
            for row in history
            if row.get("role") == "user" and row.get("delivery_id") == facts.delivery_id
        ]
    if event is EventDescriptor.TOOL_END:
        call_id = fields["tool_result"]["tool_call_id"]
        return [
            row
            for row in history
            if isinstance(row.get("tool_result"), dict)
            and row["tool_result"].get("tool_call_id") == call_id
        ]
    if event in {EventDescriptor.CHILD_STARTED, EventDescriptor.CHILD_ENDED}:
        return [
            row
            for row in history
            if row.get("event") == event.value
            and row.get("run_id") == fields["run_id"]
        ]
    raise AssertionError(f"no history-row matcher for {event.value}")


async def _wait_event(
    client: ReplayClient,
    name: str,
    *,
    diagnostic: Callable[[], str] | None = None,
    **match: Any,
) -> dict[str, Any]:
    return await client.event(name, match=match, diagnostic=diagnostic)


def _background_diagnostic(serve: Serve, backend: PerActorFakeBackend, parent_started: bool) -> str:
    active = tuple(serve.server.controllers.attached().control._approvals.active_keys())
    published = [event.value for event, _fields, _facts, _covers in serve.published]
    buffered = [frame.get("params", {}).get("event") for frame in serve.observer.buffered]
    milestones = {
        "parent_agent_tool_started": parent_started,
        "child_model_turn_started": backend.child_started["child-work"].is_set(),
        "approval_created": bool(active),
        "admitted_for_controller": "approval_request" in published,
        "admitted_for_observer": any(event == "approval_request" for event in buffered),
        # frames in buffered arrived from the real unix/websocket reader.
        "bytes_read_by_observer": any(event == "approval_request" for event in buffered),
    }
    return "milestones=" + repr(milestones) + f"; active_approvals={active!r}; buffered={buffered!r}"


# --- scenarios: each drives one real serve flow with the observer already joined ---


def _text_backend(*texts: str) -> FakeBackend:
    return FakeBackend([ScriptedTurn([TextContent(text)]) for text in texts])


class BlockingBackend:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(self, messages: Any, tool_schemas: Any) -> Any:
        del messages, tool_schemas
        self.started.set()
        await await_or_fail(self.release.wait(), what="blocked turn release")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


async def _delivery(serve: Serve) -> None:
    sent = await serve.controller.request(serve.request_id(), "send", {
        "text": "delivery-marker", "delivery_id": "d-1", "delivery_tool_policy": {"tools": []},
    })
    assert "result" in sent, sent
    change = await _wait_event(serve.observer, "delivery_tool_policy_changed")
    assert change["data"] == sent["result"]["delivery_tool_policy"]
    await _wait_event(serve.observer, "user_message", text="delivery-marker")
    await _wait_event(serve.observer, "agent_end")


async def _send_plain(serve: Serve) -> None:
    await serve.controller.request(serve.request_id(), "send", {"text": "plain-marker"})
    await _wait_event(serve.observer, "user_message", text="plain-marker")
    await _wait_event(serve.observer, "agent_end")


async def _window_budget_warning(serve: Serve, _backend: Any) -> None:
    sent = await serve.controller.request(serve.request_id(), "send", {"text": "budget-marker"})
    assert "error" not in sent, sent
    live = await _wait_event(serve.observer, "session_tree_budget_window_changed")
    assert live["data"]["transition"] == "warning"
    assert live["data"]["metric"] == "tokens"
    assert live["data"]["threshold_percent"] == 70
    await _wait_event(serve.observer, "agent_end")


PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
)


async def _send_images(serve: Serve) -> None:
    image = {"name": "shot.png", "mime_type": "image/png", "data": base64.b64encode(PNG).decode()}
    await serve.controller.request(
        serve.request_id(), "send_images", {"session_id": serve.session_id, "text": "image-marker", "images": [image]}
    )
    echo = await _wait_event(serve.observer, "user_message", text="image-marker")
    (attachment,) = echo["attachments"]
    response = await serve.observer.request(serve.request_id(), "content_read", {"handle": attachment["handle"]})
    assert base64.b64decode(response["result"]["data"]) == PNG
    await _wait_event(serve.observer, "agent_end")


async def _send_skill(serve: Serve) -> None:
    input_id = serve.server.controllers.attached().control._model_inputs.register(
        serve.session_id,
        ModelInputEnvelope("skill-marker expanded body", "skill-marker", MessageOrigin.SKILL_EXPANSION),
    )
    await serve.controller.request(serve.request_id(), "send", {"input_id": input_id})
    await _wait_event(serve.observer, "user_message", text="skill-marker")
    await _wait_event(serve.observer, "agent_end")


class TruncatedBackend:
    """A reply cut off mid-stream: its row is written as ``failed``."""

    @owned_completion
    async def complete(self, messages: Any, tool_schemas: Any) -> Any:
        del messages, tool_schemas
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("failed-marker")]),
            data={"truncated": True},
        )


async def _assistant_failed(serve: Serve) -> None:
    await serve.controller.request(serve.request_id(), "send", {"text": "go"})
    await _wait_event(serve.observer, "assistant_message")
    await _wait_event(serve.observer, "agent_end")


async def _delivery_after_newer_row(serve: Serve) -> None:
    """The echo is admitted after a newer row installed, so its row is not the newest."""
    release = asyncio.Event()
    entered = asyncio.Event()
    original = serve.server.controllers.attached().control.user_message

    async def held(*args: Any, **kwargs: Any) -> None:
        entered.set()
        await await_or_fail(release.wait(), what="release user echo")
        await original(*args, **kwargs)

    # test-contract: seam hold the echo after its delivery row installed
    serve.server.controllers.attached().control.user_message = held  # type: ignore[method-assign]
    send = asyncio.create_task(
        serve.controller.request(serve.request_id(), "send", {"text": "delivery-marker", "delivery_id": "d-1"})
    )
    try:
        await await_or_fail(entered.wait(), what="delivery row installed")
        serve.store.append_task_notification(task_id="newer", command="true", exit_code=0)
        release.set()
        await await_or_fail(send, what="send response")
    finally:
        release.set()
        serve.server.controllers.attached().control.user_message = original  # type: ignore[method-assign]
    await _wait_event(serve.observer, "user_message", text="delivery-marker")
    await _wait_event(serve.observer, "agent_end")


def _read_call(tmp_path: Path, call_id: str = "call-fg") -> ToolCall:
    target = tmp_path / f"{call_id}.txt"
    target.write_text("data", encoding="utf-8")
    return ToolCall(call_id, "read", {"path": str(target)})


async def _foreground_tool(serve: Serve) -> None:
    await serve.controller.request(serve.request_id(), "send", {"text": "run"})
    request = await _wait_event(serve.observer, "approval_request")
    await serve.approve(request["request_id"])
    await _wait_event(serve.observer, "tool_end", **{"tool_call.id": "call-fg"})
    await _wait_event(serve.observer, "agent_end")


def _foreground_tool_backend(tmp_path: Path) -> FakeBackend:
    return FakeBackend(
        [ScriptedTurn(tool_calls=[_read_call(tmp_path)]), ScriptedTurn([TextContent("done")])]
    )


def _background_backend(
    tmp_path: Path,
    *,
    parent_second_started: asyncio.Event | None = None,
    release_parent_second: asyncio.Event | None = None,
) -> PerActorFakeBackend:
    agent = ToolCall(
        "agent-bg", "agent", {"prompt": "child-work", "description": "child", "background": True}
    )
    return PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[agent]),
            ScriptedTurn([TextContent("parent done")]),
            ScriptedTurn([TextContent("noted")]),
        ],
        {
            "child-work": [
                ScriptedTurn(tool_calls=[_read_call(tmp_path, "call-child")]),
                ScriptedTurn([TextContent("child done")]),
            ]
        },
        parent_prompt="delegate",
        parent_second_started=parent_second_started,
        release_parent_second=release_parent_second,
    )


async def _background(
    serve: Serve, backend: PerActorFakeBackend, *, wait_for_parent_idle: bool = False
) -> None:
    await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
    request = await _wait_event(
        serve.observer,
        "approval_request",
        delegated=True,
        diagnostic=lambda: _background_diagnostic(serve, backend, bool(backend.parent.calls)),
    )
    if wait_for_parent_idle:
        # The parent is idle before approval, so its completion cannot be folded into its turn.
        await _wait_event(serve.observer, "agent_end")
    await serve.approve(request["request_id"])
    terminal = await _wait_event(serve.observer, "tool_end", **{"tool_call.id": "agent-bg"})
    while "notification_id" not in terminal["data"]:
        terminal = await _wait_event(serve.observer, "tool_end", **{"tool_call.id": "agent-bg"})
    await _wait_event(
        serve.observer, "sub_agent_receipt", **{"data.notification_id": terminal["data"]["notification_id"]}
    )


def _seed_child_watch_result(store: Any) -> None:
    owner = current_owner(store._storage_lease.home, store.session_id)
    assert owner is not None
    store._append_row("notification", {
        **notification_payloads()["watch_result"],
        "owner": {"session_id": store.session_id, "incarnation_id": owner.source_incarnation_id, "run_id": None},
        "result": {"selector": "child", "handle": f"{store.session_id}:1", "state": "completed"},
    })


NOTIFICATIONS: dict[EventDescriptor, Callable[[Any], None]] = {
    EventDescriptor.SUB_AGENT_RECEIPT: lambda store: seed_completion(store,
        "child-done", child_session_path="/tmp/child", description="child", status="completed", text="done"
    ),
    EventDescriptor.CHILD_IDLE: lambda store: seed_child_idle(store,
        "child-idle", child_session_path="/tmp/child", description="child", text="idle"
    ),
    EventDescriptor.CHILD_HOLD: lambda store: store._append_row(
        "notification", {**notification_payloads()["child_hold"], "child_instance_id": "child-hold"}
    ),
    EventDescriptor.CHILD_STALL: lambda store: store._append_row(
        "notification", {**notification_payloads()["child_stall"], "child_instance_id": "child-stall"}
    ),
    EventDescriptor.TASK_EXIT_NOTIFICATION: lambda store: store.append_task_notification(
        task_id="task-1", command="true", exit_code=0
    ),
    EventDescriptor.FLEET_MESSAGE: lambda store: store._append_row(
        "notification", notification_payloads()["fleet_message"],
    ),
    EventDescriptor.PROJECT_INBOX_NOTIFICATION: lambda store: store.append_inbox_notification_if_absent(
        "project-1", ["message-1"]
    ),
    EventDescriptor.CHILD_QUESTION: lambda store: seed_child_question(store,
        child_instance_id="child-q", question_id="question-1", question="which?"
    ),
    EventDescriptor.WATCH_RESULT: lambda store: _seed_child_watch_result(store),
    EventDescriptor.CHILD_QUESTION_WITHDRAWN: lambda store: (
        seed_child_question(store,
            child_instance_id="child-w", question_id="question-2", question="which?"
        ),
        store.close_child_questions("child-w", reason="finished", root=False),
    ),
}


def _notification(event: EventDescriptor) -> Callable[[Serve, Any], Awaitable[None]]:
    async def run(serve: Serve, backend: Any) -> None:
        if event in {EventDescriptor.CHILD_RECOVERED, EventDescriptor.CHILD_SUSPENDED}:
            # Recovery publishes immediately, not as part of the next model turn.
            store = serve.store
            kind = "child_suspended" if event is EventDescriptor.CHILD_SUSPENDED else "child_recovered"
            data = {**notification_payloads()[kind], "child_instance_id": f"{store.session_id}:1",
                    "logical_id": f"{kind.replace('_', '-')}:{store.session_id}:1:1"}
            notice, _ = store.append_child_recovered(data)
            await serve.server.controllers.attached().control._event(
                StreamEvent(StreamEventType.AGENT_NOTIFICATION,
                            data={"notification_id": notice.id, **notice.data}, row_seq=notice.seq),
                session_id=store.session_id, background=True,
            )
        else:
            NOTIFICATIONS[event](serve.store)
        await serve.controller.request(serve.request_id(), "send", {"text": "go"})
        await _wait_event(serve.observer, event.value)
        await _wait_event(serve.observer, "agent_end")

    return run


async def _notification_wake(serve: Serve, _backend: Any) -> None:
    NOTIFICATIONS[EventDescriptor.TASK_EXIT_NOTIFICATION](serve.store)
    serve.server.controllers.attached().runtime.loop.notify_background_persisted()
    await _wait_event(serve.observer, "agent_end")


async def _context_claim(serve: Serve, _backend: Any) -> None:
    await asyncio.to_thread(_task_catalog, serve.store, [TASK])
    reply = await serve.controller.request(
        serve.request_id(), "notification_context_register", _params(serve.session_id),
    )
    assert reply["result"]["accepted"] is True
    serve.store.append_task_notification(task_id=TASK, command="true", exit_code=0)
    serve.server.controllers.attached().runtime.loop.notify_background_persisted()
    await _wait_event(serve.observer, "agent_end")


async def _dropped_steer(serve: Serve, backend: BlockingBackend) -> None:
    await serve.controller.request(serve.request_id(), "send", {"text": "go"})
    await await_or_fail(backend.started.wait(), what="turn running")
    steered = await serve.controller.request(
        serve.request_id(), "steer", {"text": "steer-marker", "delivery_id": "steer-1"}
    )
    assert steered["result"]["accepted"] is True, steered
    aborted = await serve.controller.request(serve.request_id(), "abort", {})
    assert aborted["result"]["aborted"] is True, aborted
    await _wait_event(serve.observer, "delivery_status", delivery_id="steer-1")


async def _synthetic_abort(serve: Serve) -> None:
    """A failing store makes the session unhealthy; the next abort has no row."""
    calls = [ToolCall(f"call-{index}", "read", {"path": f"/tmp/input-{index}"}) for index in (1, 2)]
    serve.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call) for call in calls]),
        [(call.id, call) for call in calls],
    )
    control = serve.server.controllers.attached().control
    for call in calls:
        await control._event(StreamEvent(StreamEventType.TOOL_APPROVAL_START, tool_call=call))

    async def failing(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk failed")

    # test-contract: seam the durable approval write fails
    serve.store.resolve_approval_async = failing
    response = await serve.controller.request(serve.request_id(), "approve", {"request_id": "call-1"})
    assert "error" in response, response
    assert control.unhealthy()
    await await_or_fail(control.request_approval_abort("call-2"), what="abort second approval")
    await _wait_event(serve.observer, "approval_end", request_id="call-2")


@dataclass(frozen=True)
class Scenario:
    name: str
    backend: Callable[[Path], Any]
    run: Callable[[Serve, Any], Awaitable[None]]


SCENARIOS = {
    "delivery_idle": Scenario("delivery_idle", lambda tmp: _text_backend("ok"), lambda s, b: _delivery(s)),
    "delivery_after_newer_row": Scenario(
        "delivery_after_newer_row", lambda tmp: _text_backend("ok"), lambda s, b: _delivery_after_newer_row(s)
    ),
    "send_plain": Scenario("send_plain", lambda tmp: _text_backend("ok"), lambda s, b: _send_plain(s)),
    "send_images": Scenario("send_images", lambda tmp: _text_backend("ok"), lambda s, b: _send_images(s)),
    "send_images_content_read": Scenario(
        "send_images_content_read", lambda tmp: _text_backend("ok"), lambda s, b: _send_images(s)
    ),
    "send_skill": Scenario("send_skill", lambda tmp: _text_backend("ok"), lambda s, b: _send_skill(s)),
    "assistant_failed": Scenario(
        "assistant_failed", lambda tmp: TruncatedBackend(), lambda s, b: _assistant_failed(s)
    ),
    "foreground_tool": Scenario("foreground_tool", _foreground_tool_backend, lambda s, b: _foreground_tool(s)),
    "background_child": Scenario("background_child", _background_backend, _background),
    "background_child_idle": Scenario(
        "background_child_idle", _background_backend, lambda s, b: _background(s, b, wait_for_parent_idle=True)
    ),
    "window_budget_warning": Scenario(
        "window_budget_warning",
        lambda tmp: FakeBackend([ScriptedTurn([TextContent("ok")], usage={"input_tokens": 7, "output_tokens": 1})]),
        _window_budget_warning,
    ),
    "context_claim": Scenario("context_claim", lambda tmp: _text_backend("ok"), _context_claim),
    "context_association": Scenario("context_association", lambda tmp: _text_backend("ok"), _context_claim),
    "notification_wake": Scenario("notification_wake", lambda tmp: _text_backend("ok"), _notification_wake),
    "dropped_steer": Scenario("dropped_steer", lambda tmp: BlockingBackend(), _dropped_steer),
    "synthetic_abort": Scenario("synthetic_abort", lambda tmp: FakeBackend([]), lambda s, b: _synthetic_abort(s)),
    **{
        f"notification_{event.value}": Scenario(
            f"notification_{event.value}",
            lambda tmp: _text_backend("ok"),
            _notification(event),
        )
        for event in (*NOTIFICATIONS, EventDescriptor.CHILD_RECOVERED, EventDescriptor.CHILD_SUSPENDED)
    },
}

# which scenarios produce each row-backed route; a new table entry without one fails P
PREMISE_SCENARIOS: dict[Route, tuple[str, ...]] = {
    (EventDescriptor.TURN_START, "durable"): ("notification_wake",),
    (EventDescriptor.USER_MESSAGE, "committed"): ("send_images_content_read",),
    (EventDescriptor.USER_MESSAGE, "delivered"): ("delivery_idle", "delivery_after_newer_row"),
    (EventDescriptor.USER_MESSAGE, "undelivered"): ("send_plain", "send_images", "send_skill"),
    (EventDescriptor.ASSISTANT_MESSAGE, ""): ("delivery_idle", "assistant_failed"),
    (EventDescriptor.TOOL_END, "foreground"): ("foreground_tool",),
    (EventDescriptor.TOOL_END, "background_terminal"): ("background_child",),
    (EventDescriptor.APPROVAL_REQUEST, "foreground"): ("foreground_tool",),
    (EventDescriptor.APPROVAL_REQUEST, "delegated"): ("background_child",),
    (EventDescriptor.APPROVAL_END, "foreground"): ("foreground_tool",),
    (EventDescriptor.APPROVAL_END, "delegated"): ("background_child_idle",),
    (EventDescriptor.DELIVERY_STATUS, ""): ("dropped_steer",),
    (EventDescriptor.DELIVERY_TOOL_POLICY_CHANGED, ""): ("delivery_idle",),
    (EventDescriptor.SESSION_TREE_BUDGET_WINDOW_CHANGED, ""): ("window_budget_warning",),
    (EventDescriptor.NOTIFICATION_CONTEXT_CLAIMED, ""): ("context_claim",),
    (EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED, ""): ("context_association",),
    (EventDescriptor.CHILD_STARTED, ""): ("background_child",),
    (EventDescriptor.CHILD_ENDED, ""): ("background_child",),
    **{(event, "durable"): (f"notification_{event.value}",)
       for event in (*NOTIFICATIONS, EventDescriptor.CHILD_RECOVERED, EventDescriptor.CHILD_SUSPENDED)},
}
ROW_BACKED = [
    route for route, source in rows.ROUTES.items() if source is not rows.LIVE
]
PREMISE_CASES = [
    (route, scenario) for route in ROW_BACKED for scenario in PREMISE_SCENARIOS.get(route, ("missing",))
]
NO_ROW_CASES: list[tuple[Route, str]] = [
    ((EventDescriptor.APPROVAL_END, "write_failed"), "synthetic_abort"),
    ((EventDescriptor.TOOL_END, "child"), "background_child_idle"),
    ((EventDescriptor.TOOL_START, ""), "background_child"),
    ((EventDescriptor.USER_MESSAGE, "steer"), "dropped_steer"),
    ((EventDescriptor.TURN_ABORTED, ""), "dropped_steer"),
]


def _case_id(case: tuple[Route, str]) -> str:
    (event, variant), scenario = case
    return f"{event.value}-{variant or 'any'}-{scenario}"


async def _run_scenario(tmp_path: Path, transport: Transport, name: str) -> tuple[Serve, list[dict[str, Any]]]:
    scenario = SCENARIOS[name]
    backend = scenario.backend(tmp_path)
    controller_extra = ("content_read",) if name == "send_images_content_read" else ()
    join_extra = observer_extra = ()
    create_params = None
    if name == "context_claim":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=16)
    elif name == "context_association":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=17)
        controller_extra = join_extra = ("notification_context_terminal_association_v1",)
    elif name == "notification_watch_result":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
        controller_extra = observer_extra = join_extra = WATCH_FEATURES
    elif name == "window_budget_warning":
        await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=17)
        controller_extra = observer_extra = join_extra = WINDOW_FEATURES
        create_params = {
            "session_tree_budget": {"request_limit": 10, "token_limit": 10, "provider_turn_limit": 10},
            "session_tree_budget_window": {"kind": "utc_day", "warning_percents": [70, 90]},
        }
    serve = await _serve(
        tmp_path, transport, backend, controller_extra=controller_extra,
        observer_extra=observer_extra, create_params=create_params,
    )
    try:
        await serve.join(serve.observer)
        await scenario.run(serve, backend)
        later = await serve.client(extra=join_extra)
        reply = await later.request(
            serve.request_id(), "session_history_and_subscribe", {"session_id": serve.session_id}
        )
        assert "error" not in reply, reply
        history = reply["result"]["messages"]
    except BaseException:
        if isinstance(backend, BlockingBackend):
            backend.release.set()
        await _close(serve)
        raise
    return serve, history


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_background_child_completion_can_arrive_during_parent_turn(
    tmp_path: Path, transport: Transport
) -> None:
    """A child completion is still published while the parent model turn is held."""
    parent_second_started = asyncio.Event()
    release_parent_second = asyncio.Event()
    backend = _background_backend(
        tmp_path,
        parent_second_started=parent_second_started,
        release_parent_second=release_parent_second,
    )
    serve = await _serve(tmp_path, transport, backend)
    try:
        await serve.join(serve.observer)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        request = await _wait_event(serve.observer, "approval_request", delegated=True)
        await await_or_fail(parent_second_started.wait(), what="parent second turn started")
        await serve.approve(request["request_id"])
        approval_end = await _wait_event(serve.observer, "approval_end", request_id=request["request_id"])
        assert approval_end["request_id"] == request["request_id"]
        terminal_frames = [
            await _wait_event(serve.observer, "tool_end", **{"tool_call.id": "agent-bg"})
        ]
        while "notification_id" not in terminal_frames[-1]["data"]:
            terminal_frames.append(
                await _wait_event(serve.observer, "tool_end", **{"tool_call.id": "agent-bg"})
            )
        terminal = terminal_frames[-1]
        assert "notification_id" not in terminal_frames[0]["data"]
        release_parent_second.set()
        receipt = await _wait_event(
            serve.observer, "sub_agent_receipt", **{"data.notification_id": terminal["data"]["notification_id"]}
        )
        assert receipt["data"]["notification_id"] == terminal["data"]["notification_id"]
        await _wait_event(serve.observer, "agent_end")
    finally:
        release_parent_second.set()
        await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("case", PREMISE_CASES, ids=[_case_id(case) for case in PREMISE_CASES])
async def test_premise_row_backed_frame_covers_its_history_row(
    tmp_path: Path, transport: Transport, case: tuple[Route, str]
) -> None:
    route, scenario = case
    assert scenario != "missing", f"route table entry {route} has no premise scenario"
    serve, history = await _run_scenario(tmp_path, transport, scenario)
    try:
        seqs = {entry.id: entry.seq for entry in resident_entries(serve.store)}
        records = serve.records(route)
        assert records, f"{scenario} published no {route} frame"
        for fields, facts, covers in records:
            matched = _history_rows_for(route[0], fields, facts, history)
            assert len({row["id"] for row in matched}) == 1, (route, fields, matched)
            row_id = matched[0]["id"]
            if route[0] in {EventDescriptor.NOTIFICATION_CONTEXT_CLAIMED, EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED}:
                suffix = f":{route[0].value}"
                assert row_id.endswith(suffix)
                row_id = row_id.removesuffix(suffix)
            covered_seq = matched[0].get("sequence", seqs.get(row_id))
            assert covers == covered_seq, (route, covers, matched[0])
    finally:
        await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("case", NO_ROW_CASES, ids=[_case_id(case) for case in NO_ROW_CASES])
async def test_premise_frame_without_history_row_covers_none(
    tmp_path: Path, transport: Transport, case: tuple[Route, str]
) -> None:
    route, scenario = case
    serve, _history = await _run_scenario(tmp_path, transport, scenario)
    try:
        records = serve.records(route)
        assert records, f"{scenario} published no {route} frame"
        assert [covers for _fields, _facts, covers in records] == [None] * len(records)
    finally:
        await _close(serve)


UNROUTED = "replay event has no route table entry"


@pytest.fixture(autouse=True)
def fail_on_unrouted_event(caplog: pytest.LogCaptureFixture) -> Any:
    """A publication with no route table entry fails the test that produced it."""
    caplog.set_level(logging.WARNING)
    yield
    unrouted = [record.getMessage() for record in caplog.records if UNROUTED in record.getMessage()]
    assert not unrouted, unrouted


def test_every_serve_event_kind_has_a_route_or_is_never_published() -> None:
    routed = {event for event, _variant in rows.ROUTES}
    assert set(EventDescriptor) - routed - rows.NOT_PUBLISHED == set()
    assert routed & rows.NOT_PUBLISHED == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_every_notification_kind_reaches_every_replay_stream(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    # watch_result is gated on watch_v1, which needs the current stored epoch
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0)
    serve = await _serve(
        tmp_path, transport, FakeBackend([]), controller_extra=WATCH_FEATURES, observer_extra=WATCH_FEATURES
    )
    assert serve.server.connections is not None
    entered, release = asyncio.Event(), asyncio.Event()
    run_read = serve.server.connections.run_read

    async def held_read(*args: Any, **kwargs: Any) -> Any:
        if not entered.is_set():
            entered.set()
            await await_or_fail(release.wait(), what="release the observer's join read")
        return await run_read(*args, **kwargs)

    try:
        controller_stream = (await serve.join(serve.controller))["replay"]["stream_id"]
        # test-contract: seam hold the observer's join mid-read, so its stream is still pending
        monkeypatch.setattr(serve.server.connections, "run_read", held_read)
        join_id = serve.request_id()
        await serve.observer.send(join_id, "session_history_and_subscribe", {"session_id": serve.session_id})
        await await_or_fail(entered.wait(), what="observer join pending")
        payloads = {
            **notification_payloads(),
            "project_inbox_health": {"kind": "project_inbox_health", "state": "degraded", "session_id": serve.session_id},
        }
        control = serve.server.controllers.attached().control
        for kind in NOTIFICATION_WIRE_EVENTS:
            await control._event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=payloads[kind]), session_id=serve.session_id)
        release.set()
        joined = await serve.observer.response(join_id)
        assert "error" not in joined, f"a notification kind ended the pending join: {joined}"
        observer_stream = joined["result"]["replay"]["stream_id"]
        for client, stream_id in ((serve.controller, controller_stream), (serve.observer, observer_stream)):
            frames = await serve.live(client)
            assert [(frame["event"], frame.get("stream_id")) for frame in frames] == [
                (event.value, stream_id) for event in NOTIFICATION_WIRE_EVENTS.values()
            ], "a notification kind ended or skipped a replay stream"
    finally:
        release.set()
        await _close(serve)


async def _delta_burst(serve: Serve, count: int) -> None:
    control = serve.server.controllers.attached().control

    async def publish() -> None:
        await control._event(StreamEvent(StreamEventType.AGENT_START), session_id=serve.session_id)
        await control._event(StreamEvent(StreamEventType.MESSAGE_START), session_id=serve.session_id)
        for index in range(count):
            text = f"delta-{index}"
            await control._event(
                StreamEvent(StreamEventType.MESSAGE_UPDATE, content=TextContent(text), delta=text),
                session_id=serve.session_id,
            )

    await await_or_fail(publish(), what=f"publish {count} deltas")


def _stream_frames(frames: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    return [
        (frame["event"], frame.get("stream_id"))
        for frame in frames
        if frame["event"] in {"assistant_delta", "replay_stream_ended"}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_a_delta_burst_keeps_every_observer_stream(tmp_path: Path, transport: Transport) -> None:
    serve = await _serve(tmp_path, transport, FakeBackend([]))
    try:
        clients = [serve.controller, serve.observer, *[await serve.client() for _ in range(6)]]
        streams = [(await serve.join(client))["replay"]["stream_id"] for client in clients]
        await _delta_burst(serve, 8)
        for client, stream_id in zip(clients, streams, strict=True):
            assert _stream_frames(await serve.live(client)) == [("assistant_delta", stream_id)] * 8, (
                "an 8-delta burst ended a stream of the controller or one of 7 observers"
            )
    finally:
        await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_a_stalled_observer_is_evicted_alone(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve = await _serve(tmp_path, transport, FakeBackend([]))
    entered, release = asyncio.Event(), asyncio.Event()
    original_write = _Client._write_physical

    async def stall_observer(owner: _Client, payload: bytes) -> bool:
        if owner.role == "observer" and b"assistant_delta" in payload and not entered.is_set():
            entered.set()
            await await_or_fail(release.wait(), what="release stalled observer")
        return await original_write(owner, payload)

    try:
        controller_stream = (await serve.join(serve.controller))["replay"]["stream_id"]
        observer_stream = (await serve.join(serve.observer))["replay"]["stream_id"]
        # test-contract: seam one observer's socket stops draining after its first delta
        monkeypatch.setattr(_Client, "_write_physical", stall_observer)
        # its pending write already counts as a stopped peer, not a burst
        monkeypatch.setattr("zeta.server.session_replay.output.WRITER_STALL_SECONDS", 0)
        count = 72  # past one stream's record cap, checked below
        await _delta_burst(serve, count)
        assert _stream_frames(await serve.live(serve.controller)) == [("assistant_delta", controller_stream)] * count, (
            "a stalled observer ended the controller's stream"
        )
        assert entered.is_set()
        release.set()
        assert _stream_frames(await serve.live(serve.observer)) == [
            ("assistant_delta", observer_stream), ("replay_stream_ended", observer_stream)
        ], "the stalled observer was not evicted alone after its in-flight frame"
        assert count > session_replay.REPLAY_STREAM_MAX_RECORDS
    finally:
        release.set()
        await _close(serve)


async def _turn_start(serve: Serve) -> None:
    await serve.server.controllers.attached().control._notify(EventDescriptor.TURN_START, serve.session_id, data={})


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_unrouted_event_ends_the_stream_and_is_logged(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    serve = await _serve(tmp_path, transport, FakeBackend([]))
    try:
        stream_id = (await serve.join(serve.observer))["replay"]["stream_id"]
        monkeypatch.delitem(rows.ROUTES, (EventDescriptor.TURN_START, ""))
        await _turn_start(serve)
        ended = await serve.observer.event("replay_stream_ended")
        assert (ended["stream_id"], ended["reason"]) == (stream_id, "evicted")
        assert [r.getMessage() for r in caplog.records if UNROUTED in r.getMessage()] == [
            f"{UNROUTED}: turn_start/-"
        ]
        caplog.clear()  # the expected failure; the autouse check rejects any other
    finally:
        await _close(serve)


async def _publish_tool_end(serve: Serve, call_id: str) -> None:
    await serve.server.controllers.attached().control._notify(
        EventDescriptor.TOOL_END,
        serve.session_id,
        tool_call={"id": call_id, "name": "read", "arguments": {}},
        tool_result={"tool_call_id": call_id, "content": "late", "is_error": False},
        data={},
    )


def _tool_ends(frames: list[dict[str, Any]], call_id: str) -> int:
    return sum(
        frame["event"] == "tool_end" and frame["tool_result"]["tool_call_id"] == call_id for frame in frames
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_missing_row_with_whole_log_in_view_is_sent_live_and_logged(
    tmp_path: Path, transport: Transport, caplog: pytest.LogCaptureFixture
) -> None:
    serve = await _serve(tmp_path, transport, FakeBackend([]))
    try:
        await serve.join(serve.observer)
        await _publish_tool_end(serve, "ghost-call")
        assert _tool_ends(await serve.live(serve.observer), "ghost-call") == 1
        assert "replay row missing for tool_end; sent as live-only" in caplog.text
    finally:
        await _close(serve)


def _tool_rows(store: Any, call_id: str) -> None:
    call = ToolCall(call_id, "read", {"path": "/tmp/input"})
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(MessageRole.TOOL_RESULT, [TextContent("ok")], tool_result=ToolResult(call_id, "ok"))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_row_older_than_lookup_window_ends_older_streams_only(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve = await _serve(tmp_path, transport, FakeBackend([]))
    try:
        old_stream = (await serve.join(serve.observer))["replay"]["stream_id"]
        monkeypatch.setattr(_row_history, "RECENT_ROW_WINDOW", 4)
        _tool_rows(serve.store, "late-call")
        for index in range(5):
            serve.store.append_task_notification(task_id=f"filler-{index}", command="true", exit_code=0)
        later = await serve.client()
        history = (await serve.join(later))["messages"]
        await _publish_tool_end(serve, "late-call")
        frames = await serve.live(serve.observer)
        ended = [(f["stream_id"], f["reason"]) for f in frames if f["event"] == "replay_stream_ended"]
        assert ended == [(old_stream, "evicted")], frames
        in_history = sum(
            (row.get("tool_result") or {}).get("tool_call_id") == "late-call" for row in history
        )
        assert in_history + _tool_ends(await serve.live(later), "late-call") == 1
    finally:
        await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pending_join", "renumber", "empty_frontier"),
    (
        pytest.param(False, False, False, id="live-over-count"),
        pytest.param(True, False, False, id="pending-join-over-count"),
        pytest.param(False, True, False, id="live-renumber"),
        pytest.param(True, True, False, id="pending-join-renumber"),
        pytest.param(False, False, True, id="live-empty-frontier-over-count"),
    ),
)
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_replay_frontier_table(
    tmp_path: Path,
    pending_join: bool,
    renumber: bool,
    empty_frontier: bool,
    transport: Transport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = await _serve(tmp_path, transport, _text_backend("ok"))
    connections = serve.server.connections
    assert connections is not None
    run_read = connections.run_read
    read_entered, read_release = asyncio.Event(), asyncio.Event()
    write_entered, write_release = threading.Event(), threading.Event()

    async def held_read(*args: Any, **kwargs: Any) -> Any:
        result = await run_read(*args, **kwargs)
        read_entered.set()
        await await_or_fail(read_release.wait(), what="release held history read")
        return result

    def pause_before_write() -> None:
        write_entered.set()
        # test-contract: seam holds the real async store write before its public install
        assert write_release.wait(10)

    try:
        for index in range(0 if empty_frontier else 6):
            serve.store.append_task_notification(task_id=f"before-{index}", command="true", exit_code=0)
        if pending_join:
            connections.run_read = held_read  # type: ignore[method-assign]
            join = asyncio.create_task(
                serve.observer.request(
                    serve.request_id(),
                    "session_history_and_subscribe",
                    {"session_id": serve.session_id},
                )
            )
            await await_or_fail(read_entered.wait(), what="join history read held")
        else:
            stream_id = (await serve.join(serve.observer))["replay"]["stream_id"]
            _tool_rows(serve.store, "covered-call")

        if renumber:
            log = serve.store.path
            log.write_bytes(b"".join(log.read_bytes().splitlines(keepends=True)[:3]))
            serve.store.append_task_notification(task_id="after-reset", command="true", exit_code=0)
            if not pending_join:
                await serve.controller.request(
                    serve.request_id(), "send", {"text": "after-reset", "delivery_id": "d-reset"}
                )
                await _wait_event(serve.controller, "agent_end")
        else:
            # test-contract: seam forces the generation over-count before install
            monkeypatch.setattr(serve.store, "_before_committed_mutation", pause_before_write)
            append = asyncio.create_task(
                serve.store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("trigger")]))
            )
            await await_or_fail(asyncio.to_thread(write_entered.wait, 10), what="async store write")
            external = await asyncio.to_thread(ConversationStore, serve.store.root_dir, session_id=serve.session_id)
            try:
                external.append_message(Message(MessageRole.ASSISTANT, [TextContent("external")]))
            finally:
                external.close()
            write_release.set()
            await await_or_fail(append, what="async store append")
            if pending_join:
                _tool_rows(serve.store, "pending-covered-call")
                await _publish_tool_end(serve, "pending-covered-call")

        if pending_join:
            read_release.set()
            response = await await_or_fail(join, what="join response")
            assert response.get("error", {}).get("code") == -32009, response
            if not renumber:
                retry = await serve.join(serve.observer)
                assert "error" not in retry, retry
            return

        if renumber:
            frames = await serve.live(serve.observer)
            ended = [(f["stream_id"], f["reason"]) for f in frames if f["event"] == "replay_stream_ended"]
            assert ended == [(stream_id, "session_replaced")], frames
            return

        await _publish_tool_end(serve, "covered-call")
        frames = await serve.live(serve.observer)
        assert [(frame["event"], frame.get("seq")) for frame in frames] == [("tool_end", 1)], frames
    finally:
        read_release.set()
        write_release.set()
        connections.run_read = run_read  # type: ignore[method-assign]
        await _close(serve)
