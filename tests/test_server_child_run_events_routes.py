
"""child_run_events: terminal routes and delegated approvals over real ``zeta serve``.

Every test runs a real ``zeta serve`` over a unix socket and an authenticated websocket
with a real store and the real agent runtime. A wire reducer counts lifecycle facts by
``(run_id, sequence)``: the joined durable baseline plus the live continuation.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import threading
from collections.abc import Collection, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tests.support.branch_reads import resident_entries
from tests.support.fake_backend import FakeBackend, OfflineBackend, ScriptedTurn
from tests.support.notification_fixtures import seed_completion, seed_completion_once
from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    ReplayClient,
    Transport,
    connect_replay,
    negotiate,
    replay_server,
)
from tests.support.storage_homes import initialize_storage_home
from zeta.agent.presets import AGENT_PRESETS
from zeta.core.checkpoints import load_session_json
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._async_writes import _AppendApprovalHistoryCommand
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.server.approval_settlement.owner import queue_traceback
from zeta.tui.render import render_event

pytest_plugins = ("tests.support.socket_fixtures",)

TRANSPORTS: tuple[Transport, ...] = ("unix", "websocket")
FEATURES = (
    "child_run_history",
    "child_run_events",
    "child_runs",
    "tool_approval_origin",
)
TERMINAL = {"completed", "failed", "canceled"}


class Actors(OfflineBackend):
    """One scripted backend per actor, chosen by the actor's first prompt.

    A gated actor holds its first model call until the test releases it; a failing
    actor's model call raises, so its run ends ``failed``.
    """

    def __init__(
        self,
        scripts: dict[str, list[ScriptedTurn]],
        *,
        gate: Collection[str] = (),
        fail: Collection[str] = (),
    ) -> None:
        self.backends = {prompt: FakeBackend(turns) for prompt, turns in scripts.items()}
        self.entered = {prompt: asyncio.Event() for prompt in gate}
        self.release = {prompt: asyncio.Event() for prompt in gate}
        self.fail = set(fail)

    def actor(self, messages: Sequence[Message]) -> str:
        for message in messages:
            if message.role is MessageRole.USER:
                for block in message.content:
                    if isinstance(block, TextContent) and block.text in self.backends:
                        return block.text
        raise AssertionError("no scripted actor for this model call")

    def release_all(self) -> None:
        for event in self.release.values():
            event.set()

    @owned_completion
    async def complete(self, messages: Any, tool_schemas: Any) -> Any:
        prompt = self.actor(messages)
        if prompt in self.entered and not self.entered[prompt].is_set():
            self.entered[prompt].set()
            await await_or_fail(self.release[prompt].wait(), what=f"release {prompt}")
        if prompt in self.fail:
            raise RuntimeError(f"{prompt} backend failed")
        stream = FakeBackend.complete.__wrapped__(self.backends[prompt], messages, tool_schemas)
        async for event in stream:
            yield event


@dataclass
class Serve:
    server: ZetaServer
    transport: Transport
    controller: ReplayClient
    session_id: str
    clients: list[ReplayClient] = field(default_factory=list)
    next_id: int = 100

    def request_id(self) -> int:
        self.next_id += 1
        return self.next_id

    @property
    def store(self) -> Any:
        return self.server.controllers.attached().runtime.opened.store

    async def observer(self) -> ReplayClient:
        client = await connect_replay(self.server, self.transport)
        self.clients.append(client)
        hello = await negotiate(client, observer=True, extra=FEATURES, protocol_version="1.2")
        assert "child_run_events" in hello["result"]["capabilities"]["features"], hello
        return client

    async def join(self, client: ReplayClient, parent: str | None) -> dict[str, Any]:
        """Join the scope where ``parent``'s children report: the top or one run."""
        method, params = (
            ("child_run_events", {"session_id": self.session_id, "run_id": parent})
            if parent is not None
            else ("session_history_and_subscribe", {"session_id": self.session_id})
        )
        reply = await client.request(self.request_id(), method, params)
        assert "error" not in reply, reply
        return reply["result"]

    async def drain(self, client: ReplayClient) -> list[dict[str, Any]]:
        """Every event the client received before a later status response."""
        status = self.request_id()
        await client.send(status, "status", {})
        events: list[dict[str, Any]] = []
        while (frame := await client.read()).get("id") != status:
            if "params" in frame:
                events.append(frame["params"])
        return events


async def _open(
    tmp_path: Path, transport: Transport, backend: Any, *, extra: tuple[str, ...] = (),
) -> Serve:
    server = replay_server(tmp_path, transport, lambda provider, model, home: (backend, model or "offline"))
    await server.start()
    controller = await connect_replay(server, transport)
    await negotiate(controller, extra=(*FEATURES, *extra), protocol_version="1.2")
    created = await controller.request(2, "new_session", {"provider": "codex"})
    return Serve(server, transport, controller, created["result"]["session"]["session_id"])


async def _close(serve: Serve) -> None:
    for client in (serve.controller, *serve.clients):
        await client.close()
    await serve.server.close()


def _lifecycle_path(home_session_dir: Path, run_id: str) -> Path:
    path = home_session_dir
    for number in run_id.split(":")[1:]:
        path = path / "agents" / number
    return path / "agent_lifecycle.json"


@dataclass
class EndProbe:
    """The lifecycle owner's ``child_ended`` publications, with the run's durable
    lifecycle read from disk at the moment of publication."""

    session_dir: Path
    ended: list[tuple[str, int, Path]] = field(default_factory=list)

    def sink(
        self,
        kind: str,
        run_id: str,
        row: dict[str, object],
        number: int,
        store: object | None,
    ) -> None:
        del store
        if kind == "ended":
            self.ended.append((run_id, number, _lifecycle_path(self.session_dir, run_id)))

    async def for_run(self, run_id: str) -> list[tuple[int, dict[str, Any]]]:
        return [
            (number, await asyncio.to_thread(load_session_json, path))
            for run, number, path in self.ended
            if run == run_id
        ]


async def _until(client: ReplayClient, name: str, run_id: str | None = None) -> list[dict[str, Any]]:
    """Every event in wire order up to and including the first ``name`` (for ``run_id``)."""
    events: list[dict[str, Any]] = []
    while True:
        frame = await await_or_fail(client.read(), what=f"wait for {name}")
        params = frame.get("params")
        if not isinstance(params, dict):
            continue
        events.append(params)
        if params.get("event") == name and run_id in {None, params.get("run_id")}:
            return events


def _lifecycle(events: list[dict[str, Any]], name: str, run_id: str) -> list[dict[str, Any]]:
    return [event for event in events if event.get("event") == name and event.get("run_id") == run_id]


def _reduced(events: list[dict[str, Any]], name: str, run_id: str) -> set[tuple[str, int]]:
    return {(event["run_id"], event["sequence"]) for event in _lifecycle(events, name, run_id)}


def _agent(call_id: str, prompt: str, background: bool) -> ToolCall:
    arguments: dict[str, object] = {"prompt": prompt, "description": prompt}
    if background:
        arguments["background"] = True
    return ToolCall(call_id, "agent", arguments)


def _text(text: str) -> ScriptedTurn:
    return ScriptedTurn([TextContent(text)])


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_child_assistant_delta_is_live_and_scoped(tmp_path, transport, monkeypatch):
    text = "live child reply"
    observed, finish = asyncio.Event(), asyncio.Event()
    run_turn = AgentLoop.run_turn

    async def gated_turn(loop, *args, **kwargs):
        async with aclosing(run_turn(loop, *args, **kwargs)) as events:
            async for event in events:
                yield event
                if loop.agent_instance_id and event.type is StreamEventType.MESSAGE_UPDATE:
                    observed.set()
                    await await_or_fail(finish.wait(), what="release child completion")

    monkeypatch.setattr(AgentLoop, "run_turn", gated_turn)
    backend = Actors({
        "delegate": [ScriptedTurn(tool_calls=[_agent("spawn", "child-work", True)]), _text("parent done")],
        "child-work": [_text(text)],
    }, gate={"child-work"})
    serve = await _open(tmp_path, transport, backend)
    try:
        run_id = f"{serve.session_id}:1"
        parent = await serve.observer()
        await serve.join(parent, None)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        await await_or_fail(backend.entered["child-work"].wait(), what="child model reached gate")
        child = await serve.observer()
        joined = await serve.join(child, run_id)
        backend.release["child-work"].set()
        await await_or_fail(observed.wait(), what="child delta reached its consumer")
        child_events = await serve.drain(child)
        deltas = [event for event in child_events if event.get("event") == "assistant_delta"]
        assert [event["delta"] for event in deltas] == [text], child_events
        assert deltas[0]["agent_instance_id"] == run_id
        assert deltas[0]["stream_id"] == joined["replay"]["stream_id"]
        assert not any(event.get("delta") == text for event in await serve.drain(parent))
    finally:
        finish.set()
        backend.release_all()
        await _close(serve)


@pytest.mark.asyncio
async def test_oversize_finish_completes_and_shows_truncation_in_serve_and_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(AGENT_PRESETS, "run", replace(AGENT_PRESETS["run"], explicit_finish=True))
    (tmp_path / "settings.toml").write_text("[agents]\nexplicit_finish = true\n")
    spawn = ToolCall("spawn", "agent", {
        "prompt": "child-work", "description": "worker", "agent_type": "run", "background": True,
    })
    finish = ToolCall("finish-long", "finish", {
        "status": "done", "verdict": "pass", "head_sha": "0123456789abcdef",
        "summary": "verified the change. " * 500,
    })
    backend = Actors({
        "delegate": [ScriptedTurn(tool_calls=[spawn]), _text("parent done")],
        "child-work": [ScriptedTurn(tool_calls=[finish]), _text("fallback without a report")],
    }, gate={"child-work"})
    serve = await _open(tmp_path, "unix", backend)
    try:
        observer = await serve.observer()
        await serve.join(observer, None)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        await await_or_fail(backend.entered["child-work"].wait(), what="child model reached gate")
        child = await serve.observer()
        await serve.join(child, f"{serve.session_id}:1")
        backend.release["child-work"].set()

        finish_events = await _until(child, "tool_end")
        result = finish_events[-1]["tool_result"]
        assert result["tool_call_id"] == "finish-long"
        assert result["is_error"] is False, result["content"]
        assert "[summary truncated]" in result["structured_content"]["summary"]
        ended = await _until(observer, "child_ended", f"{serve.session_id}:1")
        assert ended[-1]["child"]["status"] == "completed"
        history = await observer.request(serve.request_id(), "session_history", {
            "session_id": serve.session_id,
        })
        report, = (
            row["notification"] for row in history["result"]["messages"]
            if row.get("notification", {}).get("report_status") == "done"
        )
        assert report.get("report_status") == "done", report
        assert report["status"] == "completed"
        assert report["verdict"] == "pass"
        assert report["head_sha"] == "0123456789abcdef"
        assert len(report["summary"]) <= 8_000
        assert "[summary truncated]" in report["summary"]
        assert "verified the change." in report["summary"]

        card = render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=report))
        assert card is not None
        output = StringIO()
        Console(file=output, width=80, color_system=None).print(card)
        assert "[summary truncated]" in output.getvalue()
        assert "verdict: pass" in output.getvalue()
    finally:
        backend.release_all()
        await _close(serve)


# --- live terminal routes --------------------------------------------------------


@dataclass(frozen=True)
class LiveRoute:
    background: bool
    nested: bool
    outcome: str

    @property
    def name(self) -> str:
        mode = "background" if self.background else "foreground"
        return f"{mode}-{'nested' if self.nested else 'direct'}-live-{self.outcome}"

    @property
    def target_prompt(self) -> str:
        return "grand-work" if self.nested else "child-work"

    def actors(self) -> Actors:
        target = _agent("agent-2" if self.nested else "agent-1", self.target_prompt, self.background)
        target_turns = [_text("target done"), _text("target noted")]
        if self.nested:
            scripts = {
                "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", False)]), _text("parent done")],
                "child-work": [ScriptedTurn(tool_calls=[target]), _text("child done"), _text("child noted")],
                "grand-work": target_turns,
            }
        else:
            scripts = {
                "delegate": [ScriptedTurn(tool_calls=[target]), _text("parent done"), _text("parent noted")],
                "child-work": target_turns,
            }
        gate = {"child-work", self.target_prompt}
        fail = {self.target_prompt} if self.outcome == "failed" else set()
        return Actors(scripts, gate=gate, fail=fail)


LIVE_ROUTES = [
    LiveRoute(False, False, "completed"),
    LiveRoute(False, False, "canceled"),
    LiveRoute(False, True, "completed"),
    LiveRoute(False, True, "failed"),
    LiveRoute(True, False, "completed"),
    LiveRoute(True, False, "failed"),
    LiveRoute(True, True, "completed"),
]


def _receipt_entry(store: Any, route: LiveRoute, run_id: str, call_id: str) -> Any:
    """The immediate parent's durable terminal receipt: a tool result or a notification."""
    matches = []
    for entry in resident_entries(store):
        if route.background:
            if (
                entry.type == "notification"
                and entry.data.get("child_instance_id") == run_id
                and not entry.data.get("display_only")
            ):
                matches.append(entry)
        elif entry.type == "message":
            result = entry.data["message"].get("tool_result")
            if isinstance(result, dict) and result.get("tool_call_id") == call_id:
                matches.append(entry)
    assert len(matches) == 1, matches
    return matches[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("owner_subscribed", (False, True), ids=("live-owner", "replay-owner"))
async def test_multi_child_lifecycle_reaches_owner_and_parent_replay_once(
    tmp_path: Path, transport: Transport, owner_subscribed: bool,
) -> None:
    backend = Actors({
        "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", False)]), _text("done")],
        "child-work": [_text("child done")],
    })
    server = replay_server(tmp_path, transport, lambda *_: (backend, "offline"))
    await server.start()
    owner = await connect_replay(server, transport)
    extra = (*FEATURES, "multi_controller")
    serve = Serve(server, transport, owner, "")
    try:
        unrelated = await connect_replay(server, transport)
        serve.clients.append(unrelated)
        for client in (owner, unrelated):
            hello = await negotiate(client, extra=extra, protocol_version="1.2")
            assert {"multi_controller", "child_run_events"} <= set(hello["result"]["capabilities"]["features"])
            created = await client.request(2, "new_session", {})
            if client is owner:
                serve.session_id = created["result"]["session"]["session_id"]
            else:
                assert created["result"]["session"]["session_id"] != serve.session_id
        observer = await serve.observer()
        await serve.join(observer, None)
        if owner_subscribed:
            await serve.join(owner, None)

        await owner.request(serve.request_id(), "send", {"text": "delegate"})
        owner_events = await _until(owner, "agent_end") + await serve.drain(owner)
        observer_events = await serve.drain(observer)
        unrelated_events = await serve.drain(unrelated)
        run_id = f"{serve.session_id}:1"
        for kind in ("child_started", "child_ended"):
            observed = _lifecycle(observer_events, kind, run_id)
            assert len(observed) == 1
            owned = _lifecycle(owner_events, kind, run_id)
            assert len(owned) == 1, f"owner received {len(owned)} {kind} events"
            assert owned[0]["child"] == observed[0]["child"]
            assert ("stream_id" in owned[0]) == owner_subscribed
            assert _lifecycle(unrelated_events, kind, run_id) == []
        progress = _lifecycle(observer_events, "child_progress", run_id)
        assert progress
        assert [row["revision"] for row in _lifecycle(owner_events, "child_progress", run_id)] == [
            row["revision"] for row in progress
        ]
        assert _lifecycle(unrelated_events, "child_progress", run_id) == []
    finally:
        await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("route", LIVE_ROUTES, ids=[route.name for route in LIVE_ROUTES])
async def test_live_terminal_route_publishes_one_child_ended_after_the_receipt(
    tmp_path: Path, transport: Transport, route: LiveRoute
) -> None:
    backend = route.actors()
    serve = await _open(tmp_path, transport, backend)
    from zeta.core.agent_progress import register_child_run_sink

    probe = EndProbe(serve.store.session_dir)
    unregister = register_child_run_sink(probe.sink)
    try:
        session_id = serve.session_id
        direct = f"{session_id}:1"
        target = f"{direct}:1" if route.nested else direct
        parent = direct if route.nested else None
        top = await serve.observer()
        top_stream = (await serve.join(top, None))["replay"]["stream_id"]
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        await await_or_fail(backend.entered["child-work"].wait(), what="direct child started")
        watcher = top
        if route.nested:
            watcher = await serve.observer()
            await serve.join(watcher, direct)
            backend.release["child-work"].set()
            await await_or_fail(backend.entered["grand-work"].wait(), what="nested child started")
        before_end = await serve.drain(watcher)
        # 1. the parent discovers the run by its durable start row; 2. no end yet
        started = _lifecycle(before_end, "child_started", target)
        assert len(started) == 1, before_end
        # the live start row carries the one-owner parent_run_id: null for a direct
        # child, the parent run's id for a nested child
        assert started[0]["child"]["parent_run_id"] == parent, started[0]
        if route.nested:
            child_started_at = before_end.index(started[0])
            agent_started_at = next(
                index
                for index, event in enumerate(before_end)
                if index > child_started_at and event.get("event") == "agent_start"
            )
            assert child_started_at < agent_started_at, (
                "nested child_started must precede its forwarded agent_start"
            )
        assert _lifecycle(before_end, "child_ended", target) == []
        assert await probe.for_run(target) == []
        if route.outcome == "canceled":
            aborted = await serve.controller.request(serve.request_id(), "abort", {})
            assert aborted["result"]["aborted"] is True, aborted
        backend.release_all()
        settled = "turn_aborted" if route.outcome == "canceled" else "agent_end"
        live = [*before_end, *await _until(watcher, "child_ended", target)]
        top_live = live if watcher is top else []
        if route.nested:
            top_live += await _until(top, "child_ended", direct)
        # A root success is board-only: it starts no wake turn, so the root
        # settles at its own turn's end, which may already be on the stream.
        board_only = route.background and not route.nested and route.outcome == "completed"
        if not (board_only and any(event.get("event") == settled for event in top_live)):
            top_live += await _until(top, settled)
        live += await serve.drain(watcher)
        if watcher is not top:
            top_live += await serve.drain(top)

        # 3. exactly one end for the run on its immediate parent's stream
        ends = _lifecycle(live, "child_ended", target)
        assert len(ends) == 1, ends
        end = ends[0]
        assert end["run_id"] == target
        # 4. the row is terminal and its sequence is the immediate-parent receipt
        assert end["child"]["status"] == route.outcome, end
        assert "finished_at" in end["child"], end
        assert end["child"]["parent_run_id"] == parent, end
        receipt_store = serve.store
        child_store = None
        if route.nested:
            from zeta.core.store import ConversationStore

            child_store = await asyncio.to_thread(
                ConversationStore,
                serve.store.session_dir / "agents", session_id="1",
                _storage_lease=serve.store._storage_lease,
            )
            receipt_store = child_store
        try:
            receipt = _receipt_entry(
                receipt_store, route, target, "agent-2" if route.nested else "agent-1"
            )
        finally:
            if child_store is not None:
                child_store.close()
        assert end["sequence"] == receipt.seq, (end, receipt)
        # the lifecycle was terminal on disk when the receipt published the end
        published = await probe.for_run(target)
        assert [number for number, _durable in published] == [receipt.seq]
        assert published[0][1]["state"] in TERMINAL and published[0][1].get("finished_at")
        # 5. a nested run's root display mirror is not a second parent event
        if route.nested:
            assert _lifecycle(top_live, "child_ended", target) == []
            assert _lifecycle(top_live, "child_started", target) == []

        # 7. reconnect: one durable end row, and a new stream from zero
        later = await serve.observer()
        rejoined = await serve.join(later, parent)
        assert rejoined["replay"]["stream_id"] != top_stream
        assert rejoined["replay"]["history_seq"] == 0
        history = rejoined["messages"]
        assert _reduced(history, "child_started", target) == {(target, started[0]["sequence"])}
        assert _reduced(history, "child_ended", target) == {(target, receipt.seq)}
        [ended_row] = _lifecycle(history, "child_ended", target)
        assert ended_row["id"] == f"{receipt.id}:child_ended"
        assert ended_row["child"]["status"] == route.outcome
        # both durable history rows carry the one-owner parent_run_id
        [started_row] = _lifecycle(history, "child_started", target)
        assert started_row["child"]["parent_run_id"] == parent, started_row
        assert ended_row["child"]["parent_run_id"] == parent, ended_row
        after = await serve.drain(later)
        assert _lifecycle(after, "child_ended", target) == []
        assert all(event["seq"] == index for index, event in enumerate(after, 1)), after
        # the reducer over baseline plus continuation holds one fact on both streams
        assert _reduced(live, "child_ended", target) | _reduced(history, "child_ended", target) == {
            (target, receipt.seq)
        }
        if route.nested:
            top_history = (await serve.join(later, None))["messages"]
            assert _lifecycle(top_history, "child_ended", target) == []
        # a child_run_events join of the ended run the live projection no longer
        # holds reads the fallback row from disk; it carries the same parent_run_id
        fallback = await serve.observer()
        fallback_child = (await serve.join(fallback, target))["child"]
        assert fallback_child["run_id"] == target, fallback_child
        assert fallback_child["parent_run_id"] == parent, fallback_child
    finally:
        unregister()
        backend.release_all()
        await _close(serve)


# --- recovered terminal routes ---------------------------------------------------


@dataclass(frozen=True)
class RecoveredRoute:
    background: bool
    nested: bool
    # canceled: the run was still running at the crash; completed: its lifecycle was
    # final but the parent had no receipt; existing: the receipt was installed but the
    # marker was not cleared, so recovery must find it and publish nothing; mirrored:
    # a nested run's root display mirror was written but not its parent's receipt
    state: str

    @property
    def name(self) -> str:
        mode = "background" if self.background else "foreground"
        return f"{mode}-{'nested' if self.nested else 'direct'}-recovered-{self.state}"

    @property
    def outcome(self) -> str:
        return "canceled" if self.state == "canceled" else "completed"


RECOVERED_ROUTES = [
    RecoveredRoute(False, False, "canceled"),
    RecoveredRoute(False, False, "completed"),
    RecoveredRoute(False, False, "existing"),
    RecoveredRoute(False, True, "canceled"),
    RecoveredRoute(False, True, "completed"),
    RecoveredRoute(True, False, "canceled"),
    RecoveredRoute(True, False, "completed"),
    RecoveredRoute(True, False, "existing"),
    RecoveredRoute(True, True, "canceled"),
    RecoveredRoute(True, True, "completed"),
    RecoveredRoute(True, True, "mirrored"),
]

NOW = "2026-01-01T00:00:00+00:00"


def _seed_child(
    parent: Any, call_id: str, prompt: str, run_id: str, parent_run_id: str | None,
    *, background: bool, depth: int,
) -> Any:
    """Durable state the runner writes before a child's first turn."""
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import ToolUseContent

    call = _agent(call_id, prompt, background)
    parent.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    number = parent.allocate_agent_index()
    child = ConversationStore(parent.session_dir / "agents", session_id=str(number), cwd=parent.cwd)
    child.mark_agent_parent(call_id, agent_type="general")
    parent.register_agent_child(
        call, child_session_path=str(child.session_dir), description=prompt,
        agent_type="general", background=background, child_instance_id=run_id,
    )
    parent.append_child_run_started(run_id, parent_run_id, "general", prompt, NOW)
    child.start_agent_lifecycle(
        model="offline", handle=run_id, started_at=NOW, depth=depth, agent_type="general", description=prompt,
    )
    return child


def _install_receipt(parent: Any, child: Any, route: RecoveredRoute, run_id: str, call_id: str) -> None:
    """The receipt a live run installed just before the process exited."""
    from zeta.protocol.types import ToolResult

    child.finish_agent_lifecycle("completed", final_result="target done")
    if route.background:
        seed_completion(parent,
            run_id, child_session_path=str(child.session_dir), description="target",
            status="completed", text="target done",
        )
        return
    parent.append_message(
        Message(
            MessageRole.TOOL_RESULT, [TextContent("target done")],
            tool_result=ToolResult(
                call_id, "target done",
                structured_content={"status": "completed", "child_instance_id": run_id},
            ),
        )
    )


def _seed_crashed_session(home: Path, route: RecoveredRoute) -> tuple[str, Path]:
    opened = SessionManager(home).create(provider="codex", model="offline", cwd=home)
    top = opened.store
    session_id = top.session_id
    direct = f"{session_id}:1"
    stores = [top]
    try:
        child = _seed_child(
            top, "agent-1", "child-work", direct, None,
            background=route.background and not route.nested, depth=1,
        )
        stores.append(child)
        parent, target_store, target, call_id = top, child, direct, "agent-1"
        if route.nested:
            target = f"{direct}:1"
            target_store = _seed_child(
                child, "agent-2", "grand-work", target, direct,
                background=route.background, depth=2,
            )
            stores.append(target_store)
            parent, call_id = child, "agent-2"
        if route.state == "completed":
            target_store.finish_agent_lifecycle("completed", final_result="target done")
        elif route.state == "existing":
            _install_receipt(parent, target_store, route, target, call_id)
        elif route.state == "mirrored":
            target_store.finish_agent_lifecycle("completed", final_result="target done")
            seed_completion(top,
                target, child_session_path=str(target_store.session_dir), description="target",
                status="completed", text="target done", display_only=True,
            )
    finally:
        for store in reversed(stores):
            store.close()
    return session_id, top.session_dir


def _receipts(store: Any, run_id: str) -> list[Any]:
    found = []
    for entry in resident_entries(store):
        if entry.type == "notification":
            if entry.data.get("child_instance_id") == run_id and not entry.data.get("display_only"):
                found.append(entry)
        elif entry.type == "message":
            result = entry.data["message"].get("tool_result")
            structured = result.get("structured_content") if isinstance(result, dict) else None
            if isinstance(structured, dict) and structured.get("child_instance_id") == run_id:
                found.append(entry)
    return found


async def _resumed(tmp_path: Path, transport: Transport, session_id: str) -> Serve:
    server = replay_server(tmp_path, transport, lambda provider, model, home: (FakeBackend([]), model or "offline"))
    await server.start()
    controller = await connect_replay(server, transport)
    serve = Serve(server, transport, controller, session_id)
    try:
        await negotiate(controller, extra=FEATURES, protocol_version="1.2")
        resumed = await controller.request(2, "resume", {"session_id": session_id})
        assert "error" not in resumed, resumed
    except BaseException:
        await _close(serve)
        raise
    return serve


@pytest.mark.asyncio
async def test_relocated_session_replays_terminal_child(tmp_path: Path) -> None:
    source_home = tmp_path / "source"
    opened = await asyncio.to_thread(
        SessionManager(source_home).create, provider="codex", model="offline", cwd=tmp_path
    )
    root = opened.store
    session_id = root.session_id
    run_id = f"{session_id}:1"
    source = root.session_dir
    try:
        child = _seed_child(root, "call", "child work", run_id, None, background=True, depth=1)
        with child:
            child.append_message(Message(MessageRole.ASSISTANT, [TextContent("child answer")]))
            child.finish_agent_lifecycle("completed", final_result="child answer")
            receipt, appended = seed_completion_once(
                root, run_id, child_session_path=str(child.session_dir), description="child work",
                status="completed", text="child answer",
            )
            assert appended is True
            root.append_many([("notification_ack", {"notification_id": receipt.id})])
    finally:
        root.close()

    def transcripts(tree: Path) -> dict[Path, tuple[bytes, list[str]]]:
        snapshot = {}
        for path in sorted(tree.rglob("conversation.jsonl")):
            data = path.read_bytes()
            rows = [load_session_json(line) for line in data.splitlines()]
            snapshot[path.relative_to(tree)] = (data, [row["id"] for row in rows if row["type"] != "header"])
        return snapshot

    original = transcripts(source)
    assert len(original) == 2
    home = initialize_storage_home(tmp_path / "relocated")
    target = home / "sessions" / session_id
    assert shutil.disk_usage(tmp_path).free >= 20 * 1024**3
    shutil.copytree(source, target)
    offline = source.rename(source.with_name("offline"))
    assert not source.exists()

    # The serve resume route reopens through SessionManager.open.
    serve = await _resumed(home, "unix", session_id)
    try:
        observer = await serve.observer()
        internal = (await serve.join(observer, None))["messages"]
        params = {"session_id": session_id}
        plain = (await serve.controller.request(10, "session_history", params))["result"]["messages"]
        runs = (await serve.controller.request(11, "child_run_list", params))["result"]["runs"]
        assert not any(row.get("event") in {"child_started", "child_ended"} for row in plain)
        actual = (
            len(_lifecycle(internal, "child_started", run_id)),
            len(_lifecycle(internal, "child_ended", run_id)),
            [(row["run_id"], row["status"]) for row in runs],
        )
        assert actual == (1, 1, [(run_id, "completed")]), "expected one start, one end and one terminal run"
    finally:
        await _close(serve)
    assert transcripts(offline) == transcripts(target) == original


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("route", RECOVERED_ROUTES, ids=[route.name for route in RECOVERED_ROUTES])
async def test_recovered_terminal_route_presents_one_durable_child_ended(
    tmp_path: Path, transport: Transport, route: RecoveredRoute
) -> None:
    session_id, session_dir = await asyncio.to_thread(_seed_crashed_session, tmp_path, route)
    direct = f"{session_id}:1"
    target = f"{direct}:1" if route.nested else direct
    parent = direct if route.nested else None
    from zeta.core.agent_progress import register_child_run_sink

    probe = EndProbe(session_dir)
    unregister = register_child_run_sink(probe.sink)
    serve = None
    try:
        for attempt in range(2):
            # the second resume is a second recovery process over the same home
            serve = await _resumed(tmp_path, transport, session_id)
            parent_store = serve.store
            child_store = None
            if route.nested:
                from zeta.core.store import ConversationStore

                child_store = await asyncio.to_thread(
                ConversationStore,
                    serve.store.session_dir / "agents", session_id="1",
                    _storage_lease=serve.store._storage_lease,
                )
                parent_store = child_store
            try:
                receipts = _receipts(parent_store, target)
            finally:
                if child_store is not None:
                    child_store.close()
            assert len(receipts) == 1, receipts
            receipt = receipts[0]
            # a run recovery finishes publishes once, and only after its lifecycle is
            # final on disk; an existing receipt and a later recovery publish nothing
            published = await probe.for_run(target)
            expected = [] if route.state == "existing" or attempt else [receipt.seq]
            assert [number for number, _durable in published] == expected, published
            for _number, durable in published:
                assert durable["state"] in TERMINAL and durable.get("finished_at"), durable
            watcher = await serve.observer()
            joined = await serve.join(watcher, parent)
            history = joined["messages"]
            assert len(_lifecycle(history, "child_started", target)) == 1, history
            assert _reduced(history, "child_ended", target) == {(target, receipt.seq)}
            [ended_row] = _lifecycle(history, "child_ended", target)
            assert ended_row["id"] == f"{receipt.id}:child_ended"
            assert ended_row["child"]["status"] == route.outcome, ended_row
            assert "finished_at" in ended_row["child"]
            assert joined["replay"]["history_seq"] == 0
            live = await serve.drain(watcher)
            assert _lifecycle(live, "child_ended", target) == []
            if route.nested:
                top_history = (await serve.join(watcher, None))["messages"]
                assert _lifecycle(top_history, "child_ended", target) == []
            await _close(serve)
            serve = None
            probe.ended.clear()
    finally:
        unregister()
        if serve is not None:
            await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("nested", (False, True), ids=("direct", "nested"))
async def test_recovery_that_loses_the_receipt_race_publishes_nothing(
    tmp_path: Path, transport: Transport, nested: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second recovery process installs the receipt between this one's check and its
    atomic append; the append reports not-created, so this process publishes nothing."""
    from zeta.core.store import ConversationStore

    route = RecoveredRoute(True, nested, "canceled")
    session_id, session_dir = await asyncio.to_thread(_seed_crashed_session, tmp_path, route)
    target = f"{session_id}:1:1" if nested else f"{session_id}:1"
    raced: list[bool] = []
    original = ConversationStore.append_agent_notification_if_absent

    def racing(self: Any, data: dict[str, Any]) -> Any:
        if data["child_instance_id"] == target and not data.get("display_only") and not raced:
            # the other process's receipt commits first
            original(self, data)
            entry, created = original(self, data)
            raced.append(created)
            return entry, created
        return original(self, data)

    # test-contract: seam force the other writer's commit inside the check-then-append window
    monkeypatch.setattr(ConversationStore, "append_agent_notification_if_absent", racing)
    from zeta.core.agent_progress import register_child_run_sink

    probe = EndProbe(session_dir)
    unregister = register_child_run_sink(probe.sink)
    serve = None
    try:
        serve = await _resumed(tmp_path, transport, session_id)
        assert raced == [False]
        assert await probe.for_run(target) == []
        watcher = await serve.observer()
        history = (await serve.join(watcher, f"{session_id}:1" if nested else None))["messages"]
        ended = _lifecycle(history, "child_ended", target)
        assert len(ended) == 1, history
        assert ended[0]["child"]["status"] == "canceled"
    finally:
        unregister()
        if serve is not None:
            await _close(serve)


# --- delegated child-view approval round trip -------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("history", "settlement"), [
    ("held", "settles"),
    ("held", "fails"),
    ("fails", "fails"),
])
async def test_close_settles_background_approval_after_history_write(
    tmp_path, monkeypatch, caplog, history, settlement,
) -> None:
    write = ToolCall("call-write", "write", {"path": str(tmp_path / "approved.txt"), "content": "written"})
    backend = Actors({
        "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", True)]), _text("parent done")],
        "child-work": [ScriptedTurn(tool_calls=[write]), _text("child done")],
    }, gate={"child-work"})
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    commit = ConversationStore._run_committed_mutation
    append = ConversationStore.append_approval_history_async
    failure = RuntimeError("approval settlement failed")
    settled = asyncio.Event()

    def hold(store, command, *args):
        if isinstance(command, _AppendApprovalHistoryCommand) and command.payload["event"] == "approval_request":
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(10), "release the approval history writer"
        return commit(store, command, *args)

    async def fail_history(store, payload):
        if payload["event"] == "approval_request":
            entered.set()
            raise OSError("approval history write failed")
        return await append(store, payload)

    async def fail_settlement(*args, **kwargs):
        settled.set()
        raise failure

    if history == "held":
        # test-contract: durability hold the submitted history mutation through controller close.
        monkeypatch.setattr(ConversationStore, "_run_committed_mutation", hold)
    else:
        # test-contract: durability fail the approval history write before admission.
        monkeypatch.setattr(ConversationStore, "append_approval_history_async", fail_history)
    serve = await _open(tmp_path, "unix", backend)
    close = None
    try:
        controller = serve.server.controllers.attached()
        control = controller.control
        if settlement == "fails":
            # test-contract: seam fail the settlement task its owner starts and logs.
            monkeypatch.setattr(control._approvals, "_settle_record", fail_settlement)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        await await_or_fail(backend.entered["child-work"].wait(), what="start the background child")
        await serve.controller.event("agent_end")
        backend.release_all()
        await await_or_fail(entered.wait(), what="submit approval history")
        # test-contract: seam observe the admission gate on the held approval.
        approval = next(record for record in control._approvals._state.records.values()
                        if isinstance(record.target.key, tuple))
        if history == "held":
            released = asyncio.Event()
            close_control = control.close

            async def signal_control_closed():
                await close_control()
                released.set()

            monkeypatch.setattr(control, "close", signal_control_closed)
            close = serve.server.controllers.retire(controller)
            await await_or_fail(released.wait(), what="release the controller")
            release.set()
        else:
            await await_or_fail(settled.wait(), what="fail the approval settlement")
            close = serve.server.controllers.retire(controller)
        await await_or_fail(asyncio.shield(close), what="retire the controller")
        if settlement == "settles":
            assert approval.admitted.done(), "background approval admission was not settled"
        # every traceback queued before this flush record is written before it
        flushed = asyncio.Event()

        class _Flush(logging.Handler):
            def emit(self, record):
                loop.call_soon_threadsafe(flushed.set)

        flush, handler = logging.getLogger("tests.approval_publisher_flush"), _Flush()
        flush.addHandler(handler)
        try:
            queue_traceback(flush, "flush", exc_info=(Exception, Exception("flush"), None))
            await await_or_fail(flushed.wait(), what="flush the traceback writer")
        finally:
            flush.removeHandler(handler)
        logged = [entry.name for entry in caplog.records if entry.exc_info and entry.exc_info[1] is failure]
        assert len(logged) == (1 if settlement == "fails" else 0), f"one owner logs a settlement failure: {logged}"
    finally:
        release.set()
        backend.release_all()
        if close is not None:
            await await_or_fail(asyncio.shield(close), what="finish controller retirement")
        await await_or_fail(_close(serve), what="close serve and its client")


def _consecutive(events: list[dict[str, Any]], stream_id: str) -> None:
    assert [event["stream_id"] for event in events] == [stream_id] * len(events), events
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1)), events


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("decision", ("approve", "deny"))
@pytest.mark.parametrize("nested", (False, True), ids=("direct", "nested"))
async def test_delegated_child_approval_round_trip_on_parent_and_child_streams(
    tmp_path: Path, transport: Transport, decision: str, nested: bool
) -> None:
    target_file = tmp_path / "approved.txt"
    write = ToolCall("call-write", "write", {"path": str(target_file), "content": "written"})
    target_prompt = "grand-work" if nested else "child-work"
    target_turns = [ScriptedTurn(tool_calls=[write]), _text("target done")]
    if nested:
        scripts = {
            "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", False)]), _text("parent done")],
            "child-work": [ScriptedTurn(tool_calls=[_agent("agent-2", "grand-work", False)]), _text("child done")],
            "grand-work": target_turns,
        }
    else:
        scripts = {
            "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", False)]), _text("parent done")],
            "child-work": target_turns,
        }
    backend = Actors(scripts, gate={"child-work", target_prompt})
    serve = await _open(tmp_path, transport, backend)
    try:
        session_id = serve.session_id
        direct = f"{session_id}:1"
        target = f"{direct}:1" if nested else direct
        top = await serve.observer()
        top_stream = (await serve.join(top, None))["replay"]["stream_id"]
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        await await_or_fail(backend.entered["child-work"].wait(), what="direct child started")
        parent, parent_stream = top, top_stream
        if nested:
            parent = await serve.observer()
            parent_stream = (await serve.join(parent, direct))["replay"]["stream_id"]
            backend.release["child-work"].set()
            await await_or_fail(backend.entered["grand-work"].wait(), what="nested child started")
        child = await serve.observer()
        joined = await child.request(
            serve.request_id(), "child_run_events", {"session_id": session_id, "run_id": target}
        )
        # a nested run is joinable by its run id, with its own current row
        assert joined.get("result", {}).get("child", {}).get("run_id") == target, joined
        child_stream = joined["result"]["replay"]["stream_id"]
        backend.release_all()

        parent_events = await _until(parent, "approval_request")
        parent_request = parent_events[-1]
        request_id = parent_request["request_id"]
        # the child copy is admitted with the parent copy, so it is queued by now
        child_events = await serve.drain(child)
        child_requests = [e for e in child_events if e["event"] == "approval_request"]
        assert [e["request_id"] for e in child_requests] == [request_id], child_events
        child_request = child_requests[0]
        assert (child_request["stream_id"], parent_request["stream_id"]) == (child_stream, parent_stream)
        status = await serve.controller.request(serve.request_id(), "status", {})
        assert [item["request_id"] for item in status["result"]["pending_approvals"]] == [request_id]
        # observers can see both streams but cannot settle the approval
        for method in ("approve", "deny"):
            refused = await child.request(serve.request_id(), method, {"request_id": request_id})
            assert refused["error"]["code"] == -32008, refused
        settled = await serve.controller.request(serve.request_id(), decision, {"request_id": request_id})
        assert "error" not in settled, settled

        parent_events += await _until(parent, "child_ended", target)
        await await_or_fail(top.event("agent_end"), what="session settles")
        child_events += await serve.drain(child)
        parent_events += await serve.drain(parent)
        status = await serve.controller.request(serve.request_id(), "status", {})
        assert status["result"]["pending_approvals"] == []

        for events, stream_id in ((child_events, child_stream), (parent_events, parent_stream)):
            # 1/5: one request and one end on each stream, each with its own seq run
            requests = [e for e in events if e["event"] == "approval_request" and e["request_id"] == request_id]
            ends = [e for e in events if e["event"] == "approval_end" and e["request_id"] == request_id]
            assert (len(requests), len(ends)) == (1, 1), events
            assert requests[0]["seq"] < ends[0]["seq"]
            _consecutive(events, stream_id)
        # 3: approve runs the gated tool once; deny settles without running it
        tool_ends = [
            e for e in child_events
            if e["event"] == "tool_end" and e["tool_result"]["tool_call_id"] == "call-write"
        ]
        assert len(tool_ends) == 1, child_events
        if decision == "approve":
            assert target_file.exists(), "the approved tool did not run"
            assert target_file.read_text() == "written"
            assert tool_ends[0]["tool_result"]["is_error"] is False, tool_ends
            starts = [
                event
                for event in child_events
                if event["event"] == "tool_start"
                and event["tool_call"]["id"] == "call-write"
            ]
            assert starts[0]["tool_call"]["approval_origin"] == "user"
            history = await child.request(
                serve.request_id(),
                "child_run_history",
                {"session_id": session_id, "run_id": target},
            )
            replayed = next(
                block["tool_call"]
                for row in history["result"]["messages"]
                for block in row.get("content", [])
                if block.get("type") == "tool_use"
                and block["tool_call"]["id"] == "call-write"
            )
            assert replayed["approval_origin"] == "user"
        else:
            assert not target_file.exists()
            assert tool_ends[0]["tool_result"]["is_error"] is True, tool_ends
    finally:
        backend.release_all()
        await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_late_delegated_approval_end_after_the_run_ends_holds_the_child_stream(
    tmp_path: Path, transport: Transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delegated ``approval_end`` admitted after the target run already ended must
    not end the child stream with ``session_replaced``: an ended run's rows are frozen
    and cannot renumber. This forces deny -> the target's ``child_ended`` (its store is
    popped) -> the late ``approval_end`` admit, the ordering that races in the
    round-trip test above.
    """
    from zeta.server.approval_lifecycle import ApprovalLifecycle

    entered, release = asyncio.Event(), asyncio.Event()
    original = ApprovalLifecycle._append_delegated_history

    async def gated(self: Any, record: Any, payload: Any) -> Any:
        # test-contract: hold the delegated copy's approval_end until the run has ended.
        # persist_durably has already woken the target's tool, so the run proceeds while
        # this settlement waits; holding it does not block the run from ending.
        if isinstance(record.target.key, tuple):
            entered.set()
            await await_or_fail(release.wait(), what="release delegated approval_end")
        return await original(self, record, payload)

    monkeypatch.setattr(ApprovalLifecycle, "_append_delegated_history", gated)  # test-contract: seam force the late delegated approval_end to admit after the run ends

    target_file = tmp_path / "approved.txt"
    write = ToolCall("call-write", "write", {"path": str(target_file), "content": "written"})
    scripts = {
        "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", False)]), _text("parent done")],
        "child-work": [ScriptedTurn(tool_calls=[_agent("agent-2", "grand-work", False)]), _text("child done")],
        "grand-work": [ScriptedTurn(tool_calls=[write]), _text("target done")],
    }
    backend = Actors(scripts, gate={"child-work", "grand-work"})
    serve = await _open(tmp_path, transport, backend)
    try:
        session_id = serve.session_id
        direct = f"{session_id}:1"
        target = f"{direct}:1"
        top = await serve.observer()
        await serve.join(top, None)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        await await_or_fail(backend.entered["child-work"].wait(), what="direct child started")
        # the direct child's scope is where the target run's child_ended reports
        parent = await serve.observer()
        await serve.join(parent, direct)
        backend.release["child-work"].set()
        await await_or_fail(backend.entered["grand-work"].wait(), what="nested child started")
        child = await serve.observer()
        joined = await child.request(
            serve.request_id(), "child_run_events", {"session_id": session_id, "run_id": target}
        )
        assert joined.get("result", {}).get("child", {}).get("run_id") == target, joined
        child_stream = joined["result"]["replay"]["stream_id"]
        backend.release_all()

        parent_events = await _until(parent, "approval_request")
        request_id = parent_events[-1]["request_id"]
        # deny persists the decision and wakes the target's tool, then holds the delegated
        # approval_end at its history write; send without awaiting so the run can end first
        deny_id = serve.request_id()
        await serve.controller.send(deny_id, "deny", {"request_id": request_id})
        await await_or_fail(entered.wait(), what="delegated approval_end reached its write")
        # the target run ends and its store is popped before the held approval_end admits
        await _until(parent, "child_ended", target)
        release.set()
        settled = await serve.controller.response(deny_id)
        assert "error" not in settled, settled
        await await_or_fail(top.event("agent_end"), what="session settles")

        child_events = await serve.drain(child)
        stream_ended = [e for e in child_events if e["event"] == "replay_stream_ended"]
        ends = [e for e in child_events if e["event"] == "approval_end" and e["request_id"] == request_id]
        # the ended run's rows are frozen, so the late approval_end holds the stream
        assert stream_ended == [], child_events
        assert [e["stream_id"] for e in ends] == [child_stream], child_events
    finally:
        release.set()
        backend.release_all()
        await _close(serve)


# --- existing paths this feature changed (each fails on the base 7cc04469) ---------


async def _plain_observer(serve: Serve, features: tuple[str, ...]) -> ReplayClient:
    client = await connect_replay(serve.server, serve.transport)
    serve.clients.append(client)
    await negotiate(client, observer=True, extra=features, protocol_version="1.2")
    return client


@dataclass(frozen=True)
class CancelRoute:
    background: bool
    nested: bool
    live: bool

    @property
    def name(self) -> str:
        mode = "background" if self.background else "foreground"
        where = "live" if self.live else "recovered"
        return f"{mode}-{'nested' if self.nested else 'direct'}-{where}-canceled"


CANCEL_ROUTES = [
    CancelRoute(False, False, True),
    CancelRoute(False, False, False),
    CancelRoute(False, True, False),
    CancelRoute(True, False, False),
    CancelRoute(True, True, False),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("route", CANCEL_ROUTES, ids=[route.name for route in CANCEL_ROUTES])
async def test_parent_receipt_installs_only_after_the_canceled_lifecycle_is_final(
    tmp_path: Path, transport: Transport, route: CancelRoute, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A canceled run's lifecycle is final on disk before its parent installs the receipt,
    so no reader sees an installed terminal receipt next to a running lifecycle."""
    from zeta.core.store import ConversationStore

    target_call = "agent-2" if route.nested else "agent-1"
    installed: list[tuple[str | None, object]] = []
    state: dict[str, Any] = {}

    def observe(store: Any) -> None:
        durable = load_session_json(_lifecycle_path(state["session_dir"], state["target"]))
        installed.append((durable.get("state"), durable.get("finished_at")))

    append_message = ConversationStore.append_message

    def receipt_message(self: Any, message: Message, *args: Any, **kwargs: Any) -> Any:
        entry = append_message(self, message, *args, **kwargs)
        result = message.tool_result
        if result is not None and result.tool_call_id == target_call and "target" in state:
            observe(self)
        return entry

    append_if_absent = ConversationStore.append_agent_notification_if_absent

    def receipt_notification(self: Any, data: dict[str, Any]) -> Any:
        entry, created = append_if_absent(self, data)
        if created and data["child_instance_id"] == state.get("target") and not data.get("display_only"):
            observe(self)
        return entry, created

    # test-contract: seam read the durable lifecycle the moment the parent receipt installs
    monkeypatch.setattr(ConversationStore, "append_message", receipt_message)
    monkeypatch.setattr(ConversationStore, "append_agent_notification_if_absent", receipt_notification)
    serve = None
    backend = None
    try:
        if route.live:
            mark_canceled = ConversationStore.mark_agent_canceled_async
            commit_entered, allow_commit = asyncio.Event(), asyncio.Event()

            async def hold_cancellation(self: Any, parent_tool_call_id: str, **kwargs) -> None:
                if parent_tool_call_id == "agent-1":
                    commit_entered.set()
                    await await_or_fail(allow_commit.wait(), what="allow durable cancellation")
                await mark_canceled(self, parent_tool_call_id, **kwargs)

            # test-contract: seam hold the owner's durable cancellation write
            monkeypatch.setattr(ConversationStore, "mark_agent_canceled_async", hold_cancellation)
            backend = Actors(
                {
                    "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", False)]), _text("parent done")],
                    "child-work": [_text("child done")],
                },
                gate={"child-work"},
            )
            serve = await _open(tmp_path, transport, backend)
            state.update(session_dir=serve.store.session_dir, target=f"{serve.session_id}:1")
            top = await _plain_observer(serve, ())
            await serve.join(top, None)
            await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
            await await_or_fail(backend.entered["child-work"].wait(), what="child started")
            abort = asyncio.create_task(serve.controller.request(serve.request_id(), "abort", {}))
            try:
                await await_or_fail(commit_entered.wait(), what="owner enters terminal write")
                assert not installed
            finally:
                allow_commit.set()
                backend.release_all()
                aborted = await await_or_fail(abort, what="abort completes after terminal write")
            assert aborted["result"]["aborted"] is True, aborted
            await _until(top, "turn_aborted")
        else:
            seeded = RecoveredRoute(route.background, route.nested, "canceled")
            session_id, session_dir = await asyncio.to_thread(_seed_crashed_session, tmp_path, seeded)
            target = f"{session_id}:1:1" if route.nested else f"{session_id}:1"
            state.update(session_dir=session_dir, target=target)
            serve = await _resumed(tmp_path, transport, session_id)
        assert len(installed) == 1, installed
        lifecycle_state, finished_at = installed[0]
        assert (lifecycle_state, finished_at is not None) == ("canceled", True), installed
        if not route.nested and not route.background:
            # the served history shows that receipt once
            watcher = await _plain_observer(serve, ())
            history = (await serve.join(watcher, None))["messages"]
            receipts = [
                row for row in history
                if (row.get("tool_result") or {}).get("tool_call_id") == target_call
            ]
            assert len(receipts) == 1, history
    finally:
        if backend is not None:
            backend.release_all()
        if serve is not None:
            await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_child_lifecycle_rows_reach_only_child_run_events_connections(
    tmp_path: Path, transport: Transport
) -> None:
    backend = Actors(
        {
            "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", False)]), _text("parent done")],
            "child-work": [_text("child done")],
        }
    )
    serve = await _open(tmp_path, transport, backend)
    try:
        run_id = f"{serve.session_id}:1"
        plain = await _plain_observer(serve, ())
        child = await _plain_observer(serve, FEATURES)
        await serve.join(plain, None)
        await serve.join(child, None)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        child_live = await _until(child, "agent_end")
        plain_live = await _until(plain, "agent_end")
        # live: only the child_run_events connection receives lifecycle events
        assert [e["event"] for e in child_live if e["event"].startswith("child_")][:1] == ["child_started"]
        assert len(_lifecycle(child_live, "child_ended", run_id)) == 1, child_live
        assert [e for e in plain_live if e["event"].startswith("child_")] == []
        # history: only the child_run_events connection sees the durable rows
        later_plain = await _plain_observer(serve, ())
        later_child = await _plain_observer(serve, FEATURES)
        plain_history = (await serve.join(later_plain, None))["messages"]
        child_history = (await serve.join(later_child, None))["messages"]
        assert [row.get("event") for row in child_history if str(row.get("event")).startswith("child_")] == [
            "child_started", "child_ended",
        ], child_history
        assert [row for row in plain_history if str(row.get("event")).startswith("child_")] == []
        assert len(plain_history) == len(child_history) - 2
    finally:
        await _close(serve)


@pytest.mark.asyncio
async def test_live_and_rejoined_child_projection_keeps_park_scoped(tmp_path: Path) -> None:
    home = initialize_storage_home(tmp_path)
    (home / "settings.toml").write_text("[agents]\nexplicit_finish = true\n")
    profile = home / "agents" / "parker.md"
    profile.parent.mkdir(exist_ok=True)
    profile.write_text(
        "---\nname: parker\ndescription: park test\naccepts_follow_ups: true\n"
        "explicit_finish: true\n---\nPark while waiting on owned work.\n"
    )
    spawn_owner = ToolCall("parent-spawn", "agent", {
        "prompt": "owner-work", "description": "owner-work", "background": True, "preset": "parker",
    })
    backend = Actors({
        "delegate": [ScriptedTurn(tool_calls=[spawn_owner]), _text("root done")],
        "owner-work": [ScriptedTurn(tool_calls=[_agent("owner-spawn", "owned-work", True)]), _text("waiting"), _text("done")],
        "owned-work": [_text("owned result")],
    }, gate=("owned-work",))
    serve = await _open(home, "unix", backend, extra=("watch_v1",))
    try:
        run = f"{serve.session_id}:1"
        observer = await serve.observer()
        await serve.join(observer, None)
        plain = await _plain_observer(serve, ())
        await serve.join(plain, None)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})

        async def parked_event(count: int | None = None):
            while True:
                event = await observer.event()
                if (event.get("event") == "child_progress" and event.get("run_id") == run
                        and event["child"]["status"] == "parked"
                        and count in (None, event["child"]["parked_count"])):
                    return event["child"]

        parked = await await_or_fail(parked_event(), what="parked child lifecycle over serve")
        assert parked["parked_count"] == 1
        registered = await serve.controller.request(serve.request_id(), "watch", {
            "action": "register", "child_run_id": run,
            "spec": {"selector": "child", "handle": f"{run}:1"},
        })
        [watch] = registered["result"]["watches"]
        assert watch["state"] == "pending" and "result" not in watch
        listed = await serve.controller.request(serve.request_id(), "watch", {
            "action": "list", "child_run_id": run,
        })
        assert listed["result"]["watches"] == [watch]
        denied = await serve.controller.request(serve.request_id(), "watch", {
            "action": "register", "child_run_id": run,
            "spec": {"selector": "gh_run", "repo": "octocat/hello-world", "run_id": 7, "attempt": 2},
        })
        assert denied["error"]["data"]["code"] == "watch_access_refused", denied
        canceled = await serve.controller.request(serve.request_id(), "watch", {
            "action": "cancel", "child_run_id": run, "watch_id": watch["watch_id"],
        })
        assert canceled["result"]["watches"][0]["state"] == "canceled"
        # The cancel reply precedes the child's park re-commit; wait for that commit.
        await await_or_fail(parked_event(1), what="park count back to the owned child after cancel")
        assert not any(row.get("event") == "child_progress" for row in await serve.drain(plain))
        rejoined = await serve.observer()
        await serve.join(rejoined, None)
        rows = await rejoined.request(serve.request_id(), "child_run_list", {"session_id": serve.session_id})
        child = next(item for item in rows["result"]["runs"] if item["run_id"] == run)
        assert (child["status"], child["parked_count"]) == ("parked", 1)
    finally:
        backend.release_all()
        await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
async def test_nested_delegated_approval_reaches_the_controller_and_resumes(
    tmp_path: Path, transport: Transport
) -> None:
    """A nested child's approval keeps its own run id up the chain, so serve matches
    it to the request the nested child registered instead of denying it."""
    target_file = tmp_path / "approved.txt"
    write = ToolCall("call-write", "write", {"path": str(target_file), "content": "written"})
    backend = Actors(
        {
            "delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", False)]), _text("parent done")],
            "child-work": [ScriptedTurn(tool_calls=[_agent("agent-2", "grand-work", False)]), _text("child done")],
            "grand-work": [ScriptedTurn(tool_calls=[write]), _text("target done")],
        }
    )
    serve = await _open(tmp_path, transport, backend)
    try:
        top = await _plain_observer(serve, ())
        await serve.join(top, None)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        event: dict[str, Any] = {}
        while event.get("event") not in {"approval_request", "error"}:
            event = await top.event()
        assert event["event"] == "approval_request", event
        assert event["agent_instance_id"] == f"{serve.session_id}:1:1", event
        settled = await serve.controller.request(serve.request_id(), "approve", {"request_id": event["request_id"]})
        assert "error" not in settled, settled
        await _until(top, "agent_end")
        assert target_file.exists(), "the approved nested tool did not run"
        assert target_file.read_text() == "written"
    finally:
        await _close(serve)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("background", (False, True), ids=("foreground", "background"))
async def test_child_setup_failure_ends_once_after_its_failed_lifecycle(
    tmp_path: Path, transport: Transport, background: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child whose loop cannot be built is finalized ``failed`` before its receipt."""
    from zeta.agent import runner
    from zeta.core.agent_progress import register_child_run_sink

    async def broken_setup(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("child setup failed")

    # test-contract: seam the child loop cannot be built after its start row is durable
    monkeypatch.setattr(runner, "_build_child_loop", broken_setup)
    backend = Actors(
        {"delegate": [ScriptedTurn(tool_calls=[_agent("agent-1", "child-work", background)]), _text("parent done")]}
    )
    serve = await _open(tmp_path, transport, backend)
    probe = EndProbe(serve.store.session_dir)
    unregister = register_child_run_sink(probe.sink)
    try:
        run_id = f"{serve.session_id}:1"
        top = await serve.observer()
        await serve.join(top, None)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        live = await _until(top, "agent_end")
        live += await serve.drain(top)
        assert len(_lifecycle(live, "child_started", run_id)) == 1, live
        ends = _lifecycle(live, "child_ended", run_id)
        assert len(ends) == 1, live
        assert ends[0]["child"]["status"] == "failed" and "finished_at" in ends[0]["child"]
        [receipt] = [
            entry for entry in resident_entries(serve.store)
            if entry.type == "message"
            and (entry.data["message"].get("tool_result") or {}).get("tool_call_id") == "agent-1"
        ]
        assert ends[0]["sequence"] == receipt.seq
        published = await probe.for_run(run_id)
        assert [number for number, _durable in published] == [receipt.seq]
        assert published[0][1]["state"] == "failed" and published[0][1].get("finished_at")
    finally:
        unregister()
        await _close(serve)


# --- cancellation inside the background terminal transition ----------------------

def _coro_name(task: asyncio.Task[Any]) -> str:
    """Name a task's coroutine; ``get_coro()`` may be None or an object with no ``__qualname__``."""
    return getattr(task.get_coro(), "__qualname__", "")


@pytest.mark.asyncio
async def test_coro_name_tolerates_a_task_whose_coro_has_no_qualname() -> None:
    async def gen():
        yield None

    agen = gen()
    await agen.__anext__()
    # an athrow awaitable has no __qualname__; macOS CI saw one from get_coro()
    task = asyncio.ensure_future(agen.athrow(GeneratorExit))
    try:
        assert not hasattr(task.get_coro(), "__qualname__")
        assert _coro_name(task) == ""
    finally:
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="athrow task")


TRANSITION_AWAITS = (
    ("store", "finalize_background_agent"),
    ("channel", "close_questions"),
    ("channel", "drain_terminal"),
    ("channel", "publish_completion"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("owner,method", TRANSITION_AWAITS, ids=[name for _owner, name in TRANSITION_AWAITS])
async def test_cancel_at_each_background_transition_await_still_publishes_one_consistent_end(
    tmp_path: Path, transport: Transport, owner: str, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design 9.1: the finalize/adopt/receipt transition is shielded from the watcher's cancel.

    The watcher is canceled while the transition waits at one of its awaits. The
    lifecycle still becomes terminal, the receipt installs once, and exactly one
    ``child_ended`` reaches the wire after the durable lifecycle is terminal.
    """
    from zeta.agent.conversation_channel import ConversationChannel
    from zeta.core.agent_progress import register_child_run_sink
    from zeta.core.store import ConversationStore

    entered, release = asyncio.Event(), asyncio.Event()
    holder = ConversationStore if owner == "store" else ConversationChannel
    original = getattr(holder, method)

    async def gated(self: Any, *args: Any, **kwargs: Any) -> Any:
        current = asyncio.current_task()
        if current is not None and _coro_name(current).endswith("publish_background"):
            entered.set()
            await await_or_fail(release.wait(), what=f"release {method}")
        return await original(self, *args, **kwargs)

    # test-contract: seam hold the background terminal transition at one of its awaits
    monkeypatch.setattr(holder, method, gated)
    route = LiveRoute(True, False, "completed")
    backend = route.actors()
    serve = await _open(tmp_path, transport, backend)
    probe = EndProbe(serve.store.session_dir)
    unregister = register_child_run_sink(probe.sink)
    try:
        target = f"{serve.session_id}:1"
        top = await serve.observer()
        await serve.join(top, None)
        await serve.controller.request(serve.request_id(), "send", {"text": "delegate"})
        await await_or_fail(backend.entered["child-work"].wait(), what="background child started")
        backend.release_all()
        await await_or_fail(entered.wait(), what=f"transition reached {method}")
        [watcher] = [
            task for task in asyncio.all_tasks()
            if _coro_name(task).endswith("finish_background")
        ]
        # the cancel is delivered to the watcher before the held transition resumes
        watcher.cancel()
        release.set()
        await await_or_fail(asyncio.wait({watcher}), what="background watcher ended")
        assert watcher.cancelled(), "the deferred cancel was not re-raised"
        # Status is not a replay barrier; wait for the target's end on the wire.
        live = await _until(top, "child_ended", target)
        live += await serve.drain(top)

        ends = _lifecycle(live, "child_ended", target)
        assert len(ends) == 1, live
        assert ends[0]["child"]["status"] == "completed" and "finished_at" in ends[0]["child"]
        receipt = _receipt_entry(serve.store, route, target, "agent-1")
        assert ends[0]["sequence"] == receipt.seq
        published = await probe.for_run(target)
        assert [number for number, _durable in published] == [receipt.seq]
        assert published[0][1]["state"] == "completed" and published[0][1].get("finished_at")
        durable = await asyncio.to_thread(
            load_session_json, _lifecycle_path(serve.store.session_dir, target)
        )
        assert durable["state"] == "completed"
    finally:
        unregister()
        release.set()
        backend.release_all()
        await _close(serve)
