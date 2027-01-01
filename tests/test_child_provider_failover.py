"""A held or refused native child continues on another account or class model (ZETA-174, ZETA-630)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import multiprocessing
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.pool_alert_processes import spawn_in_other_root
from tests.test_accounts_exhaustion import _codex_token
from tests.test_anthropic import SSE, client_for
from tests.test_anthropic_exhaustion import (
    EXTRA_USAGE_400,
    FIVE_HOUR,
    OUT_OF_EXTRA_USAGE_400,
    _unified_429,
)
from tests.test_child_hold_wake import _plain, _serve_frames, _usage_limit_reached
from tests.test_rate_limit_hold import _collect
from zeta.accounts import SessionAccountContext
from zeta.accounts.exhaustion import classify_subscription_limit
from zeta.accounts.pool import Choice, Mark, PoolFact, clear_login_mark, pool_wake_stamp
from zeta.accounts.store import AccountId, AccountStore
from zeta.accounts.usage import UsageSnapshot, UsageWindow, record_usage_snapshot
from zeta.agent import provider_failover, runner
from zeta.agent.conversation_channel import HoldWake, StallWake
from zeta.agent.presets import AgentPreset
from zeta.agent.provider_failover import SwitchOutcome, engine, runtime_hook
from zeta.agent.recovery_lease import activate_agent_children
from zeta.agent.resume_descriptor import preset_snapshot
from zeta.core.child_runs import read_child_lifecycle
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._async_writes import (
    _RecordProviderSwitchCommand,
    _SwitchChildModelCommand,
)
from zeta.oauth import OAuthTokens
from zeta.protocol.types import (
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
)
from zeta.providers.anthropic import AnthropicBackend
from zeta.providers.anthropic_errors import http_error
from zeta.providers.completion import owned_completion
from zeta.runtime._async_close import CloseOutcome
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.storage_format import advance

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

OPUS = "claude-opus-5-5"
MODEL_CLASSES = {
    "frontier": ("gpt-6.2-sol", OPUS),
    "codex_only": ("gpt-6.2-sol",),
}
CODEX_FIRST = AccountId("codex", "first")
CLAUDE_FIRST = AccountId("anthropic", "first")


def _profile(
    name: str, model_class: str | None = "frontier", *, model: str | None = None,
) -> AgentPreset:
    return AgentPreset(
        name=name, tool_names=None, preamble="", selection_guidance=name,
        model=model, model_class=model_class, source="home", accepts_follow_ups=True,
    )


WORKER = _profile("worker")


class ChildBackend(FakeBackend):
    """An owned backend: scripted failures, then scripted turns; the Nth hold wait blocks."""

    connection_setup_count = 0

    def __init__(self, provider, model, turns=(), failures=(), *, block_wait: int = 1) -> None:
        super().__init__(list(turns) or [ScriptedTurn([TextContent("child done")])])
        self.provider, self.model = provider, model
        self.failures = list(failures)
        self.waits: list[float] = []
        self.block_wait = block_wait
        self.held = asyncio.Event()
        self.release = asyncio.Event()
        # a test that pins the hold's wake sets this to the tree's parent_idle (ZETA-592)
        self.parent_idle: asyncio.Event | None = None
        self.closed = False
        self._completion_wait = self._wait

    async def _wait(self, delay: float) -> None:
        self.waits.append(delay)
        if len(self.waits) == self.block_wait:
            self.held.set()
            await asyncio.wait_for(self.release.wait(), 10)

    def retire(self) -> None:
        pass

    async def aclose(self, *, report_failure=None) -> CloseOutcome:
        self.closed = True
        return CloseOutcome(())

    @owned_completion
    async def complete(self, messages, tool_schemas):
        if self.failures and (failure := self.failures.pop(0)) is not None:
            if self.parent_idle is not None:
                # the limit lands after the root's start turn, so the hold wakes the frontend
                await await_or_fail(self.parent_idle.wait(), what="root start turn end")
            raise failure
        async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
            yield event


def _codex_limit(seconds: float = 3 * 86400) -> BaseException:
    return _usage_limit_reached(int(time.time() + seconds))


def _claude_limit(recorded: tuple[int, dict[str, str], bytes] = EXTRA_USAGE_400) -> BaseException:
    status, headers, body = recorded
    return http_error(status, body, headers, account=CLAUDE_FIRST)


def _seed_usage(home: Path, account: AccountId, percent: float) -> None:
    now = datetime.now(UTC)
    window = UsageWindow("primary", percent, 300, now + timedelta(hours=5))
    record_usage_snapshot(AccountStore(home), account, UsageSnapshot(now, "usage_endpoint", (window,)), now)


class Tree:
    """A parent with codex and claude accounts that spawns one profiled child."""

    def __init__(
        self, tmp_path: Path, *, parent_provider: str, parent_model: str, call: dict[str, object],
        catalog: tuple[AgentPreset, ...] = (WORKER,), lead: str | None = None,
    ) -> None:
        self.home = tmp_path / "home"
        advance(self.home, expected_epoch=0)
        for account in (CODEX_FIRST, AccountId("codex", "second"), CLAUDE_FIRST):
            token = _codex_token(account.name) if account.provider == "codex" else "token-first"
            named_account_credentials(self.home, account.provider, account.name).save(
                OAuthTokens(token, "refresh", 4_000_000_000)
            )
        store = AccountStore(self.home)
        store.set_default(CODEX_FIRST)
        store.set_default(CLAUDE_FIRST)
        manager = SessionManager(self.home)
        session_provider = "anthropic" if parent_provider == "claude" else parent_provider
        self.opened = manager.create(provider=session_provider, model=parent_model, cwd=tmp_path)
        context = SessionAccountContext.load(self.home, manager, self.opened.metadata)
        if lead is not None:
            # the parent is a lead: its frozen snapshot has a claude pin only if the root resolved one
            if lead == "with_claude_pin":
                context.resolve("claude")
            context = context.child_snapshot("codex")
        spawn = ToolCall("spawn", "agent", {
            "prompt": "inspect", "description": "worker", "agent_type": "worker", "background": True, **call,
        })
        backend = FakeBackend([ScriptedTurn(tool_calls=[spawn])])
        backend.provider, backend.model = parent_provider, parent_model
        self.loop = AgentLoop(
            backend, self.opened.store, max_turns=1, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog(catalog),
        )
        self.loop.manager = manager
        self.loop.session_metadata = self.opened.metadata
        self.loop.account_context = context
        self.loop.tool_registry.account_context = context
        self.loop.tool_registry.model_classes = MODEL_CLASSES
        self.wakes = 0
        self.parent_idle = asyncio.Event()
        self.loop._background_owner.set_wake_callback(self._woke)
        self.events: list[StreamEvent] = []
        self.loop.set_background_event_sink(self.events.append)
        self.child_ended: asyncio.Future[object] | None = None

    def _woke(self) -> None:
        self.wakes += 1

    async def start(self) -> list[StreamEvent]:
        events = await await_or_fail(
            _collect(self.loop.run_turn("start", origin=MessageOrigin.USER)), what="parent turn"
        )
        self.parent_idle.set()
        self.watch_child_end()
        return events

    def watch_child_end(self) -> None:
        self.child_ended = asyncio.ensure_future(asyncio.wait_for(self.loop._background_owner.wait(), 10))

    async def ended(self) -> None:
        assert self.child_ended is not None
        await await_or_fail(self.child_ended, what="child end")

    def holds(self) -> list[dict[str, object]]:
        return [
            entry.data for entry in self.opened.store.agent_notifications(pending_only=False)
            if entry.data.get("kind") == "child_hold"
        ]

    def failovers(self) -> list[dict[str, object]]:
        return [event.data for event in self.events if event.type is StreamEventType.ACCOUNT_FAILOVER]

    def lifecycle(self) -> dict[str, object]:
        loaded, _ = read_child_lifecycle(self.opened.store, self.opened.store.session_dir / "agents" / "1")
        return loaded.value

    def child_loop(self) -> AgentLoop:
        return self.loop._background_owner.project_context_loops["1"]

    def run_id(self) -> str:
        return f"{self.opened.store.session_id}:1"

    async def status(self) -> dict[str, object]:
        result = await self.loop.tool_registry.execute(
            ToolCall("status", "agent_status", {"handle": self.run_id()})
        )
        return result["structuredContent"]["children"][0]

    async def close(self) -> None:
        await self.loop.close()
        if self.child_ended is not None:
            await asyncio.wait_for(asyncio.gather(self.child_ended, return_exceptions=True), 10)
        self.opened.store.close()


def _spawn_on(monkeypatch, child: ChildBackend) -> None:
    monkeypatch.setattr(runner, "resolve_child_backend", lambda loop, model, **kwargs: (child, None))


def _switch_to(monkeypatch, target: object, seen: list[tuple[str, dict[str, str]]] | None = None) -> None:
    def resolve(parent, model, *, pinned_context):
        if seen is not None:
            seen.append((model, {name: str(pin) for name, pin in pinned_context.snapshot().items()}))
        return target, None

    monkeypatch.setattr(provider_failover, "resolve_child_backend", resolve)


class TargetBackend(ChildBackend):
    """The switch target; it records the parent marker when the child first reaches it."""

    def __init__(self, provider, model, tree_ref: list[Tree], turns=(), failures=(), **kwargs) -> None:
        super().__init__(provider, model, turns, failures, **kwargs)
        self.tree_ref = tree_ref
        self.marker: dict[str, object] | None = None

    @owned_completion
    async def complete(self, messages, tool_schemas):
        tree = self.tree_ref[0]
        self.marker = tree.opened.store.agent_children().get(tree.run_id(), {}).get("resume")
        async for event in ChildBackend.complete.__wrapped__(self, messages, tool_schemas):
            yield event


@pytest.mark.asyncio
async def test_codex_held_child_switches_to_claude_and_replays_safely(tmp_path: Path, monkeypatch) -> None:
    # explicit model equal to the profile model is not a pin (R9)
    child = ChildBackend(
        "codex", "gpt-6.2-sol",
        [ScriptedTurn([ThinkingContent("plan", signature="gAAAA-codex-blob"), TextContent("checking")],
                      tool_calls=[ToolCall("call_x", "no_such_tool", {})])],
        [None, _codex_limit()], block_wait=0,
    )
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={"model": "gpt-6.2-sol"},
    )
    bodies: list[dict[str, object]] = []
    markers: list[dict[str, object]] = []
    wakes: list[int] = []
    child.parent_idle = tree.parent_idle

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        markers.append(tree.opened.store.agent_children()[tree.run_id()]["resume"])
        # the hold lands after the root's turn; the child cannot complete while this
        # request is open, so every wake counted here is the hold's
        wakes.append(tree.wakes)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=SSE, request=request)

    target = AnthropicBackend(
        model=OPUS, client=client_for(handler), base_url="https://test.invalid/v1/messages",
        token_store=named_account_credentials(tree.home, "anthropic", "first"),
    )
    seen: list[tuple[str, dict[str, str]]] = []
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target, seen)
    try:
        await tree.start()
        await tree.ended()
        assert seen == [(OPUS, {"codex": "codex:first", "anthropic": "anthropic:first"})]
        assert tree.holds() == [], "a continuing switch wakes no parent"
        (failover,) = tree.failovers()
        assert failover == {
            "agent_instance_id": tree.run_id(), "cause": "usage_limit", "class": "frontier",
            "from_account": "codex:first", "to_account": "anthropic:first",
            "from_model": "gpt-6.2-sol", "to_model": OPUS,
        }
        assert (markers[0]["provider"], markers[0]["model"]) == ("claude", OPUS)
        assert markers[0]["selected_accounts"] == {"codex": "codex:first", "anthropic": "anthropic:first"}
        lifecycle = tree.lifecycle()
        assert {key: value for key, value in lifecycle["provider_switch"].items() if key != "at"} == {
            "state": "switched", "reason": "usage_limit", "class": "frontier", "from_model": "gpt-6.2-sol",
            "from_account": "codex:first", "to_model": OPUS, "to_account": "anthropic:first", "detail": None,
        }
        assert lifecycle["model"] == OPUS
        assert lifecycle["account_status"]["account"] == "anthropic:first"
        assert lifecycle["account_status"]["held"] is False
        status = await tree.status()
        assert status["model"] == OPUS and status["provider_switch"]["to_model"] == OPUS
        assert child.closed, "the retired codex backend is closed"
        assert wakes == [0], "the switch wakes no agent (the completion wakes later)"
        # the first claude request carries no codex reasoning and keeps the tool pair
        (body,) = bodies
        blocks = [block for message in body["messages"] for block in message["content"] if isinstance(block, dict)]
        assert not [block for block in blocks if block["type"] in {"thinking", "redacted_thinking"}]
        assert "gAAAA-codex-blob" not in json.dumps(body)
        uses = {block["id"] for block in blocks if block["type"] == "tool_use"}
        results = {block["tool_use_id"] for block in blocks if block["type"] == "tool_result"}
        assert uses == results == {"call_x"}
        assert body["messages"][-1]["role"] == "user"
        assert body["messages"][-1]["content"][-1]["tool_use_id"] == "call_x", "the held request is replayed"
        # TUI and serve render the switch from the live event
        await _assert_failover_surfaces(StreamEvent(StreamEventType.ACCOUNT_FAILOVER, data=failover), tmp_path)
    finally:
        await target.aclose()
        await tree.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("profile_body", ["", "Inspect the code."])
async def test_switch_during_provider_recovery_redispatch_still_replays_safely(
    tmp_path: Path, monkeypatch, profile_body,
) -> None:
    # request 2 fails and is suspended for provider recovery; its redispatch then hits the codex limit
    child = ChildBackend(
        "codex", "gpt-6.2-sol",
        [ScriptedTurn([ThinkingContent("plan", signature="gAAAA-codex-blob"), TextContent("checking")],
                      tool_calls=[ToolCall("call_x", "no_such_tool", {})])],
        [None, RuntimeError("provider offline"), _codex_limit()], block_wait=0,
    )
    # a profile file with a body makes the child reload it before each request, the other redispatch branch
    worker = WORKER
    if profile_body:
        path = tmp_path / "worker.md"
        path.write_text(f"---\nname: worker\ndescription: worker\nmodel_class: frontier\n---\n{profile_body}\n")
        worker = dataclasses.replace(WORKER, prompt_suffix=profile_body, path=path, agents_root=tmp_path)
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={}, catalog=(worker,),
    )
    bodies: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=SSE, request=request)

    target = AnthropicBackend(
        model=OPUS, client=client_for(handler), base_url="https://test.invalid/v1/messages",
        token_store=named_account_credentials(tree.home, "anthropic", "first"),
    )
    recoveries: list[str] = []

    def can_recover(owner, budget) -> bool:
        recoveries.append("checked")
        return len(recoveries) == 1

    async def suspend(owner, budget, *, reset):
        return
        yield

    # test-contract: seam stand in for the provider-recovery owner, so the next pass is a "provider" redispatch
    monkeypatch.setattr(runtime_hook, "_recovers", can_recover)
    # test-contract: seam the recovery suspend itself is the provider-recovery owner's, tested there
    monkeypatch.setattr(runtime_hook, "_suspend", suspend)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target)
    try:
        await tree.start()
        await tree.ended()
        assert recoveries[:1] == ["checked"] and not child.failures, "recovery ran, then the limit hit"
        assert [item["to_model"] for item in tree.failovers()] == [OPUS]
        (body,) = bodies
        assert "gAAAA-codex-blob" not in json.dumps(body), "codex reasoning never reaches anthropic"
    finally:
        await target.aclose()
        await tree.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "claude_to_codex", "claude_out_of_extra_usage_to_codex", "claude_five_hour_to_codex",
        "nested_lead_with_claude_pin", "foreground",
    ],
)
async def test_held_child_switches_and_finishes_on_the_target(tmp_path: Path, monkeypatch, case) -> None:
    tree_ref: list[Tree] = []
    if case.startswith("claude_"):
        # spawned on explicit opus (the usual case): the profile model is the codex target
        recorded = {
            "claude_to_codex": EXTRA_USAGE_400,
            "claude_out_of_extra_usage_to_codex": OUT_OF_EXTRA_USAGE_400,
            "claude_five_hour_to_codex": _unified_429(*FIVE_HOUR),
        }[case]
        child = ChildBackend("claude", OPUS, failures=[_claude_limit(recorded)], block_wait=0)
        target = TargetBackend("codex", "gpt-6.2-sol", tree_ref)
        kwargs = {"parent_provider": "claude", "parent_model": OPUS, "call": {"model": OPUS}}
        expected = ("codex", "gpt-6.2-sol", "codex:first")
    else:
        child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=0)
        target = TargetBackend("claude", OPUS, tree_ref)
        call = {"background": False} if case == "foreground" else {}
        lead = "with_claude_pin" if case.startswith("nested") else None
        kwargs = {"parent_provider": "codex", "parent_model": "gpt-6.2-sol", "call": call, "lead": lead}
        expected = ("claude", OPUS, "anthropic:first")
    tree = await asyncio.to_thread(Tree, tmp_path, **kwargs)
    tree_ref.append(tree)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target)
    try:
        events = await tree.start()
        await tree.ended()
        assert target.calls, "the child continued on the target"
        lifecycle = tree.lifecycle()
        assert (lifecycle["model"], lifecycle["provider_switch"]["to_account"]) == expected[1:]
        if case == "foreground":
            assert tree.holds() == [], "a foreground child has no notice path"
            receipt = next(
                event.tool_result for event in events
                if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_call.name == "agent"
            )
            assert not receipt.is_error and receipt.structured_content["model"] == OPUS
            return
        assert target.marker is not None
        assert (target.marker["provider"], target.marker["model"]) == expected[:2]
        assert tree.holds() == [], "a continuing switch wakes no parent"
        (failover,) = tree.failovers()
        assert (failover["to_model"], failover["to_account"]) == expected[1:]
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_completed_switched_background_child_receipt_keeps_switched_from(
    tmp_path: Path, monkeypatch
) -> None:
    from zeta.tui.cards.agent import AgentCard

    tree_ref: list[Tree] = []
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=0)
    target = TargetBackend("claude", OPUS, tree_ref)
    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    tree_ref.append(tree)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target)
    background: list[StreamEvent] = []
    tree.loop.set_background_event_sink(background.append)
    try:
        await tree.start()
        await tree.ended()
        assert tree.lifecycle()["provider_switch"]["state"] == "switched"
        # the terminal event arrives after the live lifecycle is unpublished
        (terminal,) = [
            event for event in background
            if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_call.name == "agent"
        ]
        receipt = AgentCard.render_receipt(terminal)
        assert receipt is not None
        assert "switched from gpt-6.2-sol" in receipt.plain, receipt.plain
    finally:
        await tree.close()


async def _held_notice(tree: Tree, child: ChildBackend) -> dict[str, object]:
    child.parent_idle = tree.parent_idle
    await tree.start()
    await await_or_fail(child.held.wait(), what="child hold")
    (hold,) = tree.holds()
    assert tree.child_loop().backend is child, "a child that does not switch keeps its backend"
    return hold


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "reason", "text"),
    [
        ("single_model_profile", "exhausted", "no account has room for any model of gpt-6.2-sol"),
        ("single_provider_class", "exhausted", "no account has room for any model of codex_only"),
        ("both_providers_out", "exhausted", "no account has room for any model of frontier"),
        ("api_key_target", "exhausted", "no account has room for any model of frontier"),
    ],
)
async def test_held_child_that_cannot_switch_stays_held_and_says_why(
    tmp_path: Path, monkeypatch, case, reason, text,
) -> None:
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()])
    catalog: tuple[AgentPreset, ...] = (WORKER,)
    if case == "single_model_profile":
        catalog = (_profile("worker", None, model="gpt-6.2-sol"),)
    elif case == "single_provider_class":
        catalog = (_profile("worker", "codex_only"),)
    elif case == "api_key_target":
        monkeypatch.setenv("ZETA_ALLOW_API_KEY", "1")
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={}, catalog=catalog,
    )
    if case == "both_providers_out":
        await asyncio.to_thread(_seed_usage, tree.home, CLAUDE_FIRST, 100.0)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, AssertionError("no target backend is built"))
    try:
        hold = await _held_notice(tree, child)
        assert hold["provider_switch"]["state"] == "not_switched"
        assert hold["provider_switch"]["reason"] == reason
        assert hold["provider_switch"]["to_model"] is None
        assert f"No account switch: {text}" in str(hold["text"]), hold["text"]
        # The codex reset is known, so the hold recovers by itself: board-only at root, no wake.
        assert hold["child_category"] == "recovering_hold" and hold["child_disposition"] == "board_only"
        assert tree.wakes == 0, "a recovering hold wakes nothing and does not loop"
        assert tree.failovers() == []
        assert "provider_switch" not in tree.lifecycle()
        (item,) = await asyncio.to_thread(_attention_items, tree.home)
        assert item["session_id"] == tree.opened.store.session_id and item["kind"] == "deferred"
        assert item["title"].startswith("deferred: no usable account for model class "), item["title"]
        assert "codex:first resets " in item["why"], item["why"]
    finally:
        await tree.close()


def _attention_items(home: Path) -> list[dict[str, object]]:
    return [json.loads(path.read_bytes()) for path in sorted((home / "sessions").glob("*/attention/*.json"))]


@pytest.mark.platform
@pytest.mark.asyncio
async def test_two_roots_see_one_switch_and_only_the_moved_child_reports_it(tmp_path: Path, monkeypatch) -> None:
    tree_ref: list[Tree] = []
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=0)
    moved = TargetBackend("codex", "gpt-6.2-sol", tree_ref)
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={},
        catalog=(_profile("worker", "codex_only"),),
    )
    tree_ref.append(tree)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_FIRST, 10.0)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_SECOND, 40.0)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, moved)
    out = tmp_path / "root-b.json"
    try:
        await tree.start()
        await tree.ended()
        assert [item["to_account"] for item in tree.failovers()] == ["codex:second"], "root A's child moved"
        assert await asyncio.to_thread(tree.loop.account_context.store.pool.marks.wait_idle, 10)
        # root B is another zeta process on the same host
        process = multiprocessing.get_context("spawn").Process(
            target=spawn_in_other_root, args=(str(tree.home), str(out)),
        )
        process.start()
        await asyncio.to_thread(process.join, hang_guard(30))
        assert process.exitcode == 0
        process.close()
        seen = json.loads(out.read_text())
        assert seen["pin"] == "codex:second", "B's next spawn skips the account A's child left"
        (row,) = [row for row in seen["pool"]["accounts"] if row["account"] == "codex:first"]
        assert row["mark"] is not None and row["mark"]["until"] > time.time(), row
        assert seen["pool"]["alert"] is None and seen["attention"] == [], "B gets no notice"
        assert await asyncio.to_thread(_attention_items, tree.home) == [], "a move files no attention item"
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_recovering_hold_that_lands_in_the_parent_turn_is_never_staged_or_woken(
    tmp_path: Path, monkeypatch,
) -> None:
    """A recovering hold during the parent's turn is board-only: no claim stages it and nothing wakes."""
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()])
    # a codex-only class with no other codex account in fresh use: the child stays held
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={},
        catalog=(_profile("worker", "codex_only"),),
    )
    from zeta.agent.conversation_channel import ConversationChannel

    armed = asyncio.Event()
    publish_hold = ConversationChannel.publish_hold

    async def published(self, **kwargs) -> None:
        await publish_hold(self, **kwargs)
        armed.set()

    async def parent_turn() -> None:
        async for event in tree.loop.run_turn("start", origin=MessageOrigin.USER):
            if event.type is StreamEventType.TURN_END:
                # the hold lands before the parent's turn decides whether to continue
                await await_or_fail(armed.wait(), what="hold commit")

    # test-contract: seam orders the child's committed hold inside the parent's one scripted turn
    monkeypatch.setattr(ConversationChannel, "publish_hold", published)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, AssertionError("no target backend is built"))
    try:
        await await_or_fail(parent_turn(), what="parent turn")
        tree.watch_child_end()
        await await_or_fail(child.held.wait(), what="child hold")
        (hold,) = tree.holds()
        assert hold["child_disposition"] == "board_only"
        assert len(tree.loop.backend.calls) == 1, "the parent's turn never tries to deliver a board-only hold"
        assert not tree.loop.step_delivery.has_pending_edge, "a board-only hold is never pending"
        assert tree.wakes == 0
    finally:
        await tree.close()


CODEX_SECOND = AccountId("codex", "second")


@pytest.mark.asyncio
async def test_held_child_moves_account_then_switches_provider_on_the_next_hold(tmp_path: Path, monkeypatch) -> None:
    tree_ref: list[Tree] = []
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=0)
    # the moved child holds again on its new account, then continues down its class
    again = _codex_limit()
    again.subscription_limit = classify_subscription_limit("codex", CODEX_SECOND, again)
    moved = TargetBackend("codex", "gpt-6.2-sol", tree_ref, failures=[again], block_wait=0)
    target = TargetBackend("claude", OPUS, tree_ref)
    builds: list[tuple[str, str]] = []

    def resolve(parent, model, *, pinned_context):
        builds.append((model, str(pinned_context.snapshot()["codex" if model == "gpt-6.2-sol" else "anthropic"])))
        return (moved, None) if model == "gpt-6.2-sol" else (target, None)

    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    tree_ref.append(tree)
    # the child spawns on codex:first (most headroom); codex:second has headroom left after the first hold
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_FIRST, 10.0)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_SECOND, 40.0)
    monkeypatch.setattr(provider_failover, "resolve_child_backend", resolve)
    _spawn_on(monkeypatch, child)
    try:
        await tree.start()
        await tree.ended()
        assert tree.holds() == [], "neither switch wakes the parent"
        first, second = tree.failovers()
        assert (first["cause"], first["from_account"], first["to_account"], first["to_model"]) == (
            "usage_limit", "codex:first", "codex:second", "gpt-6.2-sol",
        )
        assert child.closed, "the retired backend is closed"
        assert moved.marker["model"] == "gpt-6.2-sol", "the move keeps the model"
        assert moved.marker["selected_accounts"]["codex"] == "codex:second", "a resume uses the new account"
        assert builds == [("gpt-6.2-sol", "codex:second"), (OPUS, "anthropic:first")]
        assert (second["from_account"], second["to_account"], second["to_model"]) == (
            "codex:second", "anthropic:first", OPUS,
        ), "a move never blocks the next switch"
        lifecycle = tree.lifecycle()
        assert lifecycle["model"] == OPUS and lifecycle["provider_switch"]["state"] == "switched"
        assert moved.closed and target.calls
    finally:
        await tree.close()


class _ReseedOnFirstCall(TargetBackend):
    """The first target: before its own limit, another codex account gets room."""

    def __init__(self, *args, reseed, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.reseed = reseed

    @owned_completion
    async def complete(self, messages, tool_schemas):
        if self.failures:
            await asyncio.to_thread(self.reseed)
        async for event in TargetBackend.complete.__wrapped__(self, messages, tool_schemas):
            yield event


@pytest.mark.asyncio
async def test_flap_guard_keeps_a_switched_child_off_the_account_it_just_left(tmp_path: Path, monkeypatch) -> None:
    tree_ref: list[Tree] = []
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=0)
    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    tree_ref.append(tree)
    pool = AccountStore(tree.home).pool
    left_marks: list[object] = []

    def clear_left_mark() -> None:
        # codex:first is usable again before the next hold: no mark, only the guard keeps the child off it
        assert tree.loop.account_context.store.pool.marks.wait_idle(10)
        assert pool.commit([PoolFact(str(CODEX_FIRST), "mark", None)])
        _seed_usage(tree.home, CODEX_FIRST, 10.0)
        state = pool.read()
        left_marks.append(None if state is None else state.marks.get(str(CODEX_FIRST)))

    target = _ReseedOnFirstCall("claude", OPUS, tree_ref, failures=[_claude_limit()], reseed=clear_left_mark)
    # codex:first has the most headroom; the guard still keeps the child off it for 10 minutes
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_FIRST, 10.0)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_SECOND, 100.0)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target)
    try:
        await tree.start()
        await await_or_fail(target.held.wait(), what="second hold on the target")
        assert left_marks == [None], "the account the child left is unmarked"
        (again,) = tree.holds()
        assert again["provider_switch"]["reason"] == "exhausted"
        assert [item["to_account"] for item in tree.failovers()] == ["anthropic:first"], "no A -> B -> A"
        assert tree.child_loop().backend is target
        assert tree.lifecycle()["model"] == OPUS
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_second_cross_provider_switch_keeps_the_conversation_and_worktree(
    tmp_path: Path, monkeypatch,
) -> None:
    tree_ref: list[Tree] = []
    child = ChildBackend(
        "codex", "gpt-6.2-sol",
        [ScriptedTurn([TextContent("checking")], tool_calls=[ToolCall("call_x", "no_such_tool", {})])],
        [None, _codex_limit()], block_wait=0,
    )
    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    tree_ref.append(tree)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_SECOND, 100.0)
    claude = _ReseedOnFirstCall(
        "claude", OPUS, tree_ref, failures=[_claude_limit()], block_wait=0,
        reseed=lambda: _seed_usage(tree.home, CODEX_SECOND, 10.0),
    )
    back = TargetBackend("codex", "gpt-6.2-sol", tree_ref)
    def resolve(parent, model, *, pinned_context):
        return (claude, None) if model == OPUS else (back, None)

    monkeypatch.setattr(provider_failover, "resolve_child_backend", resolve)
    _spawn_on(monkeypatch, child)
    try:
        await tree.start()
        cwd = tree.lifecycle()["cwd"]
        await tree.ended()
        assert [(item["to_account"], item["to_model"]) for item in tree.failovers()] == [
            ("anthropic:first", OPUS), ("codex:second", "gpt-6.2-sol"),
        ]
        assert back.calls and claude.closed, "the claude backend it left is closed"
        # the same conversation: the codex request after two switches replays the first codex turn
        first = [message.content for message in child.calls[0][0]]
        last = [message.content for message in back.calls[-1][0]]
        assert last[: len(first)] == first
        assert "call_x" in repr(last), "the tool pair is kept"
        lifecycle = tree.lifecycle()
        assert lifecycle["cwd"] == cwd, "the same worktree"
        assert lifecycle["model"] == "gpt-6.2-sol"
        assert lifecycle["provider_switch"]["to_account"] == "codex:second"
        assert lifecycle["selected_accounts"]["codex"] == "codex:second"
        assert (back.marker["provider"], back.marker["model"]) == ("codex", "gpt-6.2-sol"), "the marker follows"
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_duplicate_hold_events_decide_once_and_a_pool_wake_decides_again() -> None:
    published: list[dict[str, object]] = []
    attempts: list[tuple[str, object]] = []
    outcomes = [
        SwitchOutcome({"state": "not_switched", "reason": "exhausted"}, "No account switch: none."),
        SwitchOutcome({"state": "switched", "to_model": OPUS}),
    ]

    class Channel:
        async def publish_hold(self, **data: object) -> None:
            published.append(data)

    class Failover:
        def __init__(self) -> None:
            self.accounts = {"anthropic": "anthropic:first"}

        async def attempt(self, cause, held):
            attempts.append((cause, held))
            return outcomes.pop(0)

    wake = HoldWake(Channel(), "child", "/child", "worker", {"codex": "codex:first"}, failover=Failover())
    data = {
        "kind": "provider_rate_limit_hold", "limit": "subscription", "provider": "codex",
        "account": "codex:first", "retry_after": 600.0, "until": int(time.time()) + 600,
    }
    hold = StreamEvent(StreamEventType.RETRY, data=data)
    assert [await wake.observe(hold) for _ in range(3)] == [True, True, True]
    assert attempts == [("usage_limit", CODEX_FIRST)] and len(published) == 1, "one decision, one wake"
    # the pool woke: Deciding runs again (no bare retry), and a continuing switch wakes nobody
    assert not await wake.observe(StreamEvent(StreamEventType.RETRY, data={**data, "wake": "pool"}))
    assert len(attempts) == 2 and len(published) == 1


def _gate(monkeypatch, step: str, tree: Tree, targets: list[ChildBackend]) -> tuple[threading.Event, asyncio.Event]:
    """Hold the attempt inside one switch step until the test releases it."""
    released = threading.Event()
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    def wait_in_thread() -> None:
        loop.call_soon_threadsafe(entered.set)
        released.wait(10)

    if step == "S2":
        def resolve(parent, model, *, pinned_context):
            wait_in_thread()
            targets.append(target := ChildBackend("claude", OPUS))
            return target, None

        monkeypatch.setattr(provider_failover, "resolve_child_backend", resolve)
        return released, entered
    targets.append(ChildBackend("claude", OPUS))
    _switch_to(monkeypatch, targets[0])
    if step == "S1":
        original = SessionAccountContext.child_snapshot

        def child_snapshot(self, *args, **kwargs):
            if kwargs.get("account") is not None:
                wait_in_thread()
            return original(self, *args, **kwargs)

        # test-contract: seam hold the attempt inside the S1 pin snapshot of the chosen account
        monkeypatch.setattr(SessionAccountContext, "child_snapshot", child_snapshot)
    elif step == "S3":
        commit = tree.opened.store._commit_storage_command

        async def gated_commit(command):
            if isinstance(command, _SwitchChildModelCommand):
                entered.set()
                await asyncio.wait_for(asyncio.Event().wait(), 10)
            return await commit(command)

        # test-contract: seam hold the attempt at the S3 marker commit await
        monkeypatch.setattr(tree.opened.store, "_commit_storage_command", gated_commit)
    else:
        commit_on = ConversationStore._commit_storage_command

        async def gated_child_commit(store, command):
            if isinstance(command, _RecordProviderSwitchCommand):
                entered.set()
                await asyncio.wait_for(asyncio.Event().wait(), 10)
            return await commit_on(store, command)

        # test-contract: seam hold the attempt at the S4 lifecycle commit await
        monkeypatch.setattr(ConversationStore, "_commit_storage_command", gated_child_commit)
    return released, entered


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["S1", "S2", "S3", "S4"])
async def test_cancel_at_each_switch_step_leaks_nothing(tmp_path: Path, monkeypatch, step) -> None:
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()])
    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    targets: list[ChildBackend] = []
    released, entered = _gate(monkeypatch, step, tree, targets)
    _spawn_on(monkeypatch, child)
    try:
        await tree.start()
        await await_or_fail(entered.wait(), what=f"attempt reaches {step}")
        run_id = tree.run_id()
        child_loop = tree.child_loop()
        owner = tree.loop._background_owner.run_transition(run_id)
        interrupted = asyncio.Event()
        cleanup = owner._cleanup_runtime

        async def observed_cleanup() -> None:
            # the cancel confirms durably first; its cleanup then cancels the child task
            running = asyncio.ensure_future(cleanup())
            await asyncio.sleep(0)
            interrupted.set()
            await await_or_fail(running, what="child cleanup")

        owner._cleanup_runtime = observed_cleanup
        cancel = asyncio.ensure_future(
            tree.loop.tool_registry.execute(ToolCall("cancel", "agent_cancel", {"handle": run_id}))
        )
        await await_or_fail(interrupted.wait(), what="the child task is canceled")
        released.set()
        await await_or_fail(cancel, what="cancel the child")
        await tree.ended()
        assert tree.holds() == [], "a canceled attempt sends no notice"
        if step == "S4":
            assert child_loop.backend is targets[0], "a cancel after the marker commit still swaps memory"
        else:
            assert child_loop.backend is child
            assert all(target.closed for target in targets[step == "S1":]), "a built target backend is closed"
        marker = tree.opened.store.agent_children().get(run_id)
        assert marker is None or marker["resume"]["model"] == ("gpt-6.2-sol" if step != "S4" else OPUS)
    finally:
        released.set()
        await tree.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["S1", "S3"])
async def test_failed_switch_step_keeps_the_hold(tmp_path: Path, monkeypatch, step) -> None:
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()])
    target = ChildBackend("claude", OPUS)
    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    loop = asyncio.get_running_loop()
    if step == "S1":
        original = SessionAccountContext.child_snapshot

        def broken(self, *args, **kwargs):
            if kwargs.get("account") is not None:
                raise OSError("credentials unreadable")
            return original(self, *args, **kwargs)

        # test-contract: seam fail the S1 pin snapshot of the chosen account
        monkeypatch.setattr(SessionAccountContext, "child_snapshot", broken)
        _switch_to(monkeypatch, target)
    else:
        # the marker moves under the attempt, so the compare-and-set refuses
        def resolve(parent, model, *, pinned_context):
            moved = _SwitchChildModelCommand(
                run_id=tree.run_id(), expected=("codex", "gpt-6.2-sol"), provider="codex",
                model="gpt-5.6-sol", pins={"codex": "codex:first"},
            )
            asyncio.run_coroutine_threadsafe(tree.opened.store._commit_storage_command(moved), loop).result(10)
            return target, None

        monkeypatch.setattr(provider_failover, "resolve_child_backend", resolve)
    _spawn_on(monkeypatch, child)
    try:
        hold = await _held_notice(tree, child)
        assert hold["provider_switch"]["reason"] == "switch_failed"
        assert hold["provider_switch"]["detail"]
        assert "provider_switch" not in tree.lifecycle()
        if step == "S3":
            assert target.closed, "the refused target backend is closed"
            assert tree.opened.store.agent_children()[tree.run_id()]["resume"]["model"] == "gpt-5.6-sol"
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_failed_build_retries_only_in_the_next_hold_episode(tmp_path: Path, monkeypatch) -> None:
    tree_ref: list[Tree] = []
    # probe 2 succeeds with a tool call (the episode ends); the next request holds again
    child = ChildBackend(
        "codex", "gpt-6.2-sol", [ScriptedTurn(tool_calls=[ToolCall("call_y", "no_such_tool", {})])],
        [_codex_limit(12), None, _codex_limit()], block_wait=0,
    )
    target = TargetBackend("claude", OPUS, tree_ref)
    builds: list[str] = []

    def resolve(parent, model, *, pinned_context):
        builds.append(model)
        return (None, "agent error: claude is busy") if len(builds) == 1 else (target, None)

    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    tree_ref.append(tree)
    monkeypatch.setattr(provider_failover, "resolve_child_backend", resolve)
    _spawn_on(monkeypatch, child)
    try:
        await tree.start()
        await tree.ended()
        (failed,) = tree.holds()
        assert failed["provider_switch"]["reason"] == "switch_failed"
        assert failed["provider_switch"]["detail"] == "agent error: claude is busy"
        assert [item["to_model"] for item in tree.failovers()] == [OPUS], "the next episode decides again"
        assert builds == [OPUS, OPUS] and target.calls
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_failed_lifecycle_write_still_switches(tmp_path: Path, monkeypatch) -> None:
    tree_ref: list[Tree] = []
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=0)
    target = TargetBackend("claude", OPUS, tree_ref, failures=[_claude_limit()])

    def broken(self, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ConversationStore, "record_agent_provider_switch", broken)
    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    tree_ref.append(tree)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target)
    try:
        await tree.start()
        await await_or_fail(target.held.wait(), what="later hold on the target")
        assert target.marker["model"] == OPUS, "the marker commit is the truth"
        assert [item["to_model"] for item in tree.failovers()] == [OPUS]
        assert "provider_switch" not in tree.lifecycle(), "restart reconciles it"
        # memory remembers the account the disk lost: the flap guard keeps it off codex:first
        (again,) = tree.holds()
        assert again["provider_switch"]["reason"] == "exhausted"
        assert tree.child_loop().backend is target
    finally:
        await tree.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "crash", ["after_marker_commit", "before_marker_commit", "after_account_move", "after_second_marker_commit"],
)
async def test_restart_mid_switch_resumes_where_the_marker_points(tmp_path: Path, monkeypatch, crash) -> None:
    resolved: list[str] = []
    entered = asyncio.Event()

    def resolve(loop, model, *, pinned_context):
        resolved.append(model)
        backend = FakeBackend([])
        backend.provider, backend.model = ("claude" if model == OPUS else "codex"), model
        return backend, None

    async def park(child, prompt, **kwargs):
        entered.set()
        await await_or_fail(asyncio.Event().wait(), timeout=60, what="resumed child runs until close")

    restored: list[dict[str, str]] = []

    def restore(provider, pins):
        restored.append(dict(pins))
        return SimpleNamespace(snapshot=lambda: dict(pins), backend_kwargs=lambda provider, model=None: {})

    accounts = SimpleNamespace(restore_child_snapshot=restore)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", resolve)
    monkeypatch.setattr(runner, "consume_child", park)
    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store:
        session_id = store.session_id
        run_id = f"{session_id}:1"
        with ConversationStore(store.session_dir / "agents", session_id="1") as child:
            child.start_agent_lifecycle(
                model="gpt-6.2-sol", handle=run_id, started_at="2026-12-07T00:00:00+00:00", depth=1,
                agent_type="worker", description="work", selected_accounts={"codex": "codex:first"},
            )
            second = crash == "after_second_marker_commit"
            if second:
                # an earlier switch is already recorded; the crash hits the next one
                child.record_agent_provider_switch(
                    model=OPUS, selected_accounts={"codex": "codex:first", "anthropic": "anthropic:first"},
                    record={"state": "switched", "reason": "usage_limit", "from_model": "gpt-6.2-sol", "to_model": OPUS},
                )
            path = child.session_dir
        first_pins = {"codex": "codex:first", **({"anthropic": "anthropic:first"} if second else {})}
        store.register_agent_child(
            ToolCall("spawn", "agent", {"prompt": "work"}), child_session_path=str(path),
            child_instance_id=run_id, description="work", background=True, agent_type="worker",
            resume={
                "preset": preset_snapshot(WORKER), "requested_model": None, "model": OPUS if second else "gpt-6.2-sol",
                "provider": "claude" if second else "codex", "requested_max_turns": None,
                "effective_max_turns": None, "depth": 1,
                "cwd": str(tmp_path), "description": "work", "background": True, "follow_up": False,
                "explicit_finish": False, "account_pins": "selected", "selected_accounts": first_pins,
            },
        )
        if second:
            await store._commit_storage_command(_SwitchChildModelCommand(
                run_id=run_id, expected=("claude", OPUS), provider="codex", model="gpt-6.2-sol",
                pins={"codex": "codex:second", "anthropic": "anthropic:first"},
            ))
        if crash == "after_marker_commit":
            pins = {"codex": "codex:first", "anthropic": "anthropic:first"}
            switch = _SwitchChildModelCommand(
                run_id=run_id, expected=("codex", "gpt-6.2-sol"), provider="claude", model=OPUS, pins=pins,
            )
            await store._commit_storage_command(switch)
            await store._commit_storage_command(switch)  # a replay of the same switch is accepted
        if crash == "after_account_move":
            await store._commit_storage_command(_SwitchChildModelCommand(
                run_id=run_id, expected=("codex", "gpt-6.2-sol"), provider="codex", model="gpt-6.2-sol",
                pins={"codex": "codex:second"},
            ))

    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        backend = FakeBackend([])
        backend.provider, backend.model = "codex", "gpt-6.2-sol"
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), agent_catalog=AgentCatalog((WORKER,)))
        loop.account_context = accounts
        try:
            await await_or_fail(activate_agent_children(loop), what="resume the child")
            await await_or_fail(entered.wait(), what="resumed child runs")
            lifecycle = store.agent_children()[run_id]
            child_lifecycle = loop._agent_child_stores["spawn"].agent_lifecycle()
        finally:
            await await_or_fail(loop.close(), what="close the resumed parent")
    if crash == "after_marker_commit":
        assert resolved == [OPUS], "never resume on the exhausted account"
        assert child_lifecycle["model"] == OPUS
        assert child_lifecycle["provider_switch"]["state"] == "recovered"
        assert child_lifecycle["provider_switch"]["reason"] == "recovered"
        assert lifecycle["resume"]["provider"] == "claude"
    elif crash == "after_second_marker_commit":
        assert resolved == ["gpt-6.2-sol"], "resume where the marker points"
        assert child_lifecycle["model"] == "gpt-6.2-sol", "an earlier recorded switch does not hide this one"
        assert (child_lifecycle["provider_switch"]["state"], child_lifecycle["provider_switch"]["from_model"]) == (
            "recovered", OPUS,
        )
    elif crash == "after_account_move":
        assert resolved == ["gpt-6.2-sol"] and restored == [{"codex": "codex:second"}], "resume on the new account"
        assert child_lifecycle["selected_accounts"] == {"codex": "codex:second"}, "restart repairs a lost move"
        assert child_lifecycle["provider_switch"]["state"] == "recovered"
    else:
        assert resolved == ["gpt-6.2-sol"]
        assert "provider_switch" not in child_lifecycle, "still eligible on the next hold"


def test_child_hold_cards_render_switch_outcomes() -> None:
    from zeta.tui.cards.agent_message import (
        AgentIdentityIndex,
        render_agent_notification_message,
    )

    base = {
        "origin": "notification", "kind": "child_hold", "child_instance_id": "root:1",
        "child_session_path": "/child", "description": "worker", "status": "held",
        "reason": "subscription_limit", "until": "2026-12-10T00:00:00+00:00", "provider": "codex",
        "account": "codex:first", "retry_after": 600.0, "text": "child root:1 hit the limit",
    }
    identities = AgentIdentityIndex()
    switched = render_agent_notification_message(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
        **base, "provider_switch": {"state": "switched", "from_model": "gpt-6.2-sol", "to_model": OPUS},
    }), identities)
    text = _plain(switched)
    assert "switch ←" in text and "switched" in text and f"gpt-6.2-sol → {OPUS}" in text
    assert identities.resolve("root:1").model == OPUS, "later cards show the new model"
    moved = render_agent_notification_message(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
        **base, "provider_switch": {
            "state": "moved", "from_model": "gpt-6.2-sol", "to_model": "gpt-6.2-sol",
            "from_account": "codex:first", "to_account": "codex:second",
        },
    }), identities)
    assert "move ←" in _plain(moved) and "moved" in _plain(moved) and "codex:first → codex:second" in _plain(moved)
    for reason, shown in (("target_account_held", "no switch: target account held"), ("a_newer_reason", "no switch: unknown")):
        card = render_agent_notification_message(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data={
            **base, "provider_switch": {"state": "not_switched", "reason": reason},
        }), AgentIdentityIndex())
        assert "hold ←" in _plain(card) and shown in _plain(card)


# ZETA-538: one provider login under two names shares one usage limit.
DUP_EMAIL = "same.person@example.test"
DEFAULT = AccountId("anthropic", "default")
DEFAULT2 = AccountId("anthropic", "default2")


def _same_identity_logins(home: Path) -> None:
    for account in (DEFAULT, DEFAULT2):
        named_account_credentials(home, "anthropic", account.name).save(
            OAuthTokens(f"token-{account.name}", "refresh", 4_000_000_000, DUP_EMAIL, "Same Org")
        )
    AccountStore(home).set_default(DEFAULT2)
    _seed_usage(home, DEFAULT2, 10.0)
    _seed_usage(home, DEFAULT, 10.0)


@pytest.mark.asyncio
async def test_held_child_never_moves_to_a_same_identity_account(
    tmp_path: Path, monkeypatch, caplog,
) -> None:
    tree_ref: list[Tree] = []
    status, headers, body = EXTRA_USAGE_400
    child = ChildBackend(
        "claude", OPUS, failures=[http_error(status, body, headers, account=DEFAULT2)], block_wait=0,
    )
    target = TargetBackend("codex", "gpt-6.2-sol", tree_ref)
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="claude", parent_model=OPUS, call={"model": OPUS},
    )
    tree_ref.append(tree)
    await asyncio.to_thread(_same_identity_logins, tree.home)
    seen: list[tuple[str, dict[str, str]]] = []
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target, seen)
    caplog.set_level("DEBUG")
    try:
        events = await tree.start()
        await tree.ended()
        (failover,) = tree.failovers()
        assert failover["from_account"] == str(DEFAULT2)
        assert failover["to_account"] != str(DEFAULT), (
            "anthropic:default signs in to the same provider account as the held anthropic:default2"
        )
        assert all(pins.get("anthropic") != str(DEFAULT) for _model, pins in seen), seen
        frames = await _serve_frames(StreamEvent(StreamEventType.ACCOUNT_FAILOVER, data=failover))
        emitted = json.dumps([frames, [event.data for event in events + tree.events]], default=str)
        assert DUP_EMAIL not in emitted and "Same Org" not in emitted
        assert DUP_EMAIL not in caplog.text and "Same Org" not in caplog.text
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_provider_switch_skips_extra_usage_rejected_parent_pin(tmp_path: Path, monkeypatch) -> None:
    tree_ref: list[Tree] = []
    # a short hold: the child that does not switch waits it out in 5-second steps
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit(60)], block_wait=0)
    target = TargetBackend("claude", OPUS, tree_ref)
    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    tree_ref.append(tree)

    def reject_claude_pin() -> None:
        # the real limit path, on a context that shares the parent's account store
        claude = tree.loop.account_context.child_snapshot("claude")
        assert claude._subscription_limit_event(_claude_limit()) is not None
        # the 5-minute probe snapshot is gone: a plan-window poll says 49%
        _seed_usage(tree.home, CLAUDE_FIRST, 49.0)

    await asyncio.to_thread(reject_claude_pin)
    seen: list[tuple[str, dict[str, str]]] = []
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target, seen)
    try:
        await tree.start()
        await tree.ended()
        (hold,) = tree.holds()
        assert (hold["provider_switch"]["state"], hold["provider_switch"]["reason"]) == (
            "not_switched", "exhausted",
        ), "a plan-window poll cannot show that extra usage is back"
        assert seen == [], "no anthropic backend is built"
        assert not target.calls
    finally:
        await tree.close()


async def _assert_failover_surfaces(event: StreamEvent, root: Path) -> None:
    """The switch event through the real TUI background path and the serve contract."""
    from io import StringIO

    from tests.support.owned import owned_app
    from tests.support.serve_contract import check_schema
    from tests.test_tui import _test_tui_app, wait_until

    data = event.data
    output = StringIO()
    with ConversationStore(root / "tui-store") as store:
        app = _test_tui_app(store, output)
        async with owned_app(app):
            app._handle_background_event(event)
            await wait_until(lambda: "switched" in output.getvalue())
    shown = " ".join(output.getvalue().split())
    source = data["from_account"] or "its account"
    assert f"switched {source} -> {data['to_account']} ({data['cause'].replace('_', ' ')})" in shown, shown
    frames = await _serve_frames(event)
    (name, fields), = frames
    assert name == "account_failover" and fields["data"] == data
    check_schema({"event": name, **fields}, "/events/account_failover/params")


@pytest.mark.parametrize(
    ("cause", "held_open", "next_open", "expected"),
    [
        # a limit or a refused login blocks the held account for every model
        ("usage_limit", False, False, None),
        ("usage_limit", False, True, ("codex:first", "claude")),
        ("usage_limit", True, True, ("codex:second", "gpt")),
        ("account_limit", True, False, ("codex:second", "gpt")),
        ("login_required", False, True, ("codex:first", "claude")),
        ("login_required", True, False, ("codex:second", "gpt")),
        # a model refusal blocks only that model there: the held account may serve the next model
        ("model_unavailable", False, False, ("codex:held", "claude")),
        ("model_unavailable", True, False, ("codex:second", "gpt")),
    ],
)
def test_deciding_walks_the_current_model_then_the_class_for_each_cause(cause, held_open, next_open, expected) -> None:
    held, other, claude = AccountId("codex", "held"), AccountId("codex", "second"), AccountId("codex", "first")
    walk = engine.class_walk(("claude", "gpt", "o"), "gpt")
    assert walk == ("gpt", "o", "claude")

    def choose(models, exclude) -> Choice | None:
        # gpt: the held account and (when open) another; claude: an account when open, or the held one
        for model in models:
            if model == "gpt" and held_open and other not in exclude:
                return Choice(other, "gpt")
            if model == "claude" and next_open and claude not in exclude:
                return Choice(claude, "claude")
            if model == "claude" and cause == "model_unavailable" and held not in exclude:
                return Choice(held, "claude")
        return None

    step: engine.Step = engine.Exhausted(walk)
    for query in engine.plan(cause, walk, held, {}, 0.0):
        assert held in query.exclude or (cause == "model_unavailable" and query.models != ("gpt",))
        if (choice := choose(query.models, query.exclude)) is not None:
            step = engine.decide("gpt", choice, walk)
            break
    if expected is None:
        assert step == engine.Exhausted(walk)
    else:
        kind = engine.Move if expected[1] == "gpt" else engine.Switch
        assert step == kind(AccountId(*expected[0].split(":")), expected[1])


def test_flap_guard_expires_and_never_blocks_a_retry_of_the_held_account() -> None:
    held, left = AccountId("codex", "held"), AccountId("codex", "left")
    (query,) = engine.plan("usage_limit", ("gpt",), held, {left: 1000.0}, 1000.0 + engine.FLAP_GUARD_SECONDS - 1)
    assert query.exclude == {held, left}
    (query,) = engine.plan("usage_limit", ("gpt",), held, {left: 1000.0}, 1000.0 + engine.FLAP_GUARD_SECONDS)
    assert query.exclude == {held}, "the guard ends after 10 minutes"
    (query,) = engine.plan("usage_limit", ("gpt",), held, {}, 0.0, exclude_held=False)
    assert query.exclude == frozenset(), "a waiting child may return to its account once the pool woke"


@pytest.mark.asyncio
async def test_one_login_clear_wakes_a_logged_out_child_once_and_it_moves_through_deciding(
    tmp_path: Path, monkeypatch,
) -> None:
    from zeta.oauth import ProviderLoginRequiredError

    tree_ref: list[Tree] = []
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[ProviderLoginRequiredError("codex login required")])
    resumed = TargetBackend("codex", "gpt-6.2-sol", tree_ref)
    builds: list[tuple[str, str]] = []
    decisions: list[str] = []

    def resolve(parent, model, *, pinned_context):
        builds.append((model, str(pinned_context.snapshot()["codex"])))
        return resumed, None

    # a codex-only class, and codex:second spent: no target, so the child waits
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={},
        catalog=(_profile("worker", "codex_only"),),
    )
    tree_ref.append(tree)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_FIRST, 10.0)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_SECOND, 100.0)
    original = provider_failover.ChildFailover.attempt

    async def counted(self, cause, held, **kwargs):
        decisions.append(cause)
        return await original(self, cause, held, **kwargs)

    waiting = asyncio.Event()
    publish = HoldWake.publish_waiting

    async def published(self, *args, **kwargs):
        await publish(self, *args, **kwargs)
        waiting.set()

    # test-contract: seam count Deciding passes of the one waiting child
    monkeypatch.setattr(provider_failover.ChildFailover, "attempt", counted)
    # test-contract: seam observe the waiting notice before the operator logs in
    monkeypatch.setattr(HoldWake, "publish_waiting", published)
    monkeypatch.setattr(provider_failover, "resolve_child_backend", resolve)
    _spawn_on(monkeypatch, child)
    try:
        await tree.start()
        await await_or_fail(waiting.wait(), what="the waiting notice")
        (hold,) = tree.holds()
        assert hold["reason"] == "login_required" and hold["provider_switch"]["reason"] == "exhausted"
        assert tree.wakes == 1 and decisions == ["login_required"], "one wake, one decision, no retry loop"
        assert builds == [], "never a bare retry of the refused account"
        # an hour of quiet while waiting for a login is a hold, never a stall
        stalls = _StallChannel()
        stall = StallWake(
            stalls, tree.run_id(), tree.opened.store.session_dir / "agents" / "1", "worker", 60.0,  # type: ignore[arg-type]
            clock=lambda: time.time() + 3600,
        )
        await stall.check()
        assert stalls.notices == [], "a waiting child sends no child_stall"
        status = await tree.status()
        assert status["account_status"]["held"] is True, "agent_status shows the waiting child as held"
        assert status["current_step"] == "waiting for an account (login required)", status
        stamp = await asyncio.to_thread(pool_wake_stamp, tree.home)
        assert await asyncio.to_thread(tree.loop.account_context.store.pool.marks.wait_idle, 10)
        # the operator logs codex:first in again: one usable-again fact wakes the pool once
        store = AccountStore(tree.home)
        (item,) = await asyncio.to_thread(_attention_items, tree.home)
        assert item["status"] == "open" and "codex:first needs login" in item["why"], item
        # S5's login publication step: the same call every login path makes
        assert await asyncio.to_thread(clear_login_mark, store.credential_path(CODEX_FIRST))
        assert await asyncio.to_thread(pool_wake_stamp, tree.home) != stamp
        await tree.ended()
        assert decisions == ["login_required", "login_required"], "the wake runs Deciding once"
        assert builds == [], "the same account and model resume on the child's own backend"
        # a completed child is board-only at root, so the hold stays the only wake
        assert tree.wakes == 1 and len(tree.holds()) == 1, "the completion adds no wake"
        (item,) = await asyncio.to_thread(_attention_items, tree.home)
        assert (item["status"], item["decision"]) == ("resolved", "accounts available again: codex:first")
    finally:
        await tree.close()


class _StallChannel:
    def __init__(self) -> None:
        self.notices: list[dict[str, object]] = []

    async def publish_stall(self, **data: object) -> None:
        self.notices.append(data)



@pytest.mark.asyncio
async def test_a_pool_wake_in_a_provider_hold_decides_again_and_never_retries_the_held_account(
    tmp_path: Path, monkeypatch,
) -> None:
    tree_ref: list[Tree] = []
    # a three-day subscription hold; its first poll step blocks until the pool wakes
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=1)
    moved = TargetBackend("codex", "gpt-6.2-sol", tree_ref)
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={},
        catalog=(_profile("worker", "codex_only"),),
    )
    tree_ref.append(tree)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_FIRST, 10.0)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_SECOND, 40.0)
    pool = AccountStore(tree.home).pool
    # codex:second is marked, so the first Deciding pass finds no target
    assert await asyncio.to_thread(
        pool.commit, [PoolFact(str(CODEX_SECOND), "mark", Mark("usage_limit", time.time() + 3600))],
    )
    retries: list[dict[str, object]] = []
    decisions: list[object] = []
    observe, original = HoldWake.observe, provider_failover.ChildFailover.attempt

    async def observed(self, event):
        if event.type is StreamEventType.RETRY:
            retries.append(dict(event.data))
        return await observe(self, event)

    async def counted(self, cause, held, **kwargs):
        decisions.append((cause, str(held)))
        return await original(self, cause, held, **kwargs)

    # test-contract: seam record each hold notice the child's consumer sees
    monkeypatch.setattr(HoldWake, "observe", observed)
    # test-contract: seam count Deciding passes
    monkeypatch.setattr(provider_failover.ChildFailover, "attempt", counted)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, moved)
    try:
        await tree.start()
        await await_or_fail(child.held.wait(), what="the provider hold")
        assert decisions == [("usage_limit", "codex:first")] and tree.failovers() == []
        # the mark on codex:second ends early: one usable-again fact wakes the pool
        assert await asyncio.to_thread(pool.commit, [PoolFact(str(CODEX_SECOND), "mark", None)])
        child.release.set()
        await tree.ended()
        assert [retry.get("wake") for retry in retries] == [None, "pool"], "exactly one pool wake re-emits the hold"
        assert "usage" not in retries[1], "the re-emitted notice repeats no usage"
        assert decisions == [("usage_limit", "codex:first")] * 2, "the wake runs Deciding once more"
        assert child.calls == [], "no request on the held account before the move"
        assert [item["to_account"] for item in tree.failovers()] == ["codex:second"]
        assert moved.calls, "the child continues on the account it moved to"
    finally:
        await tree.close()
