"""A held native child moves once to its profile model on the other provider (ZETA-174)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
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
from zeta.accounts.store import AccountId, AccountStore
from zeta.accounts.usage import UsageSnapshot, UsageWindow, record_usage_snapshot
from zeta.agent import provider_failover, runner
from zeta.agent.conversation_channel import HoldWake
from zeta.agent.presets import AgentPreset
from zeta.agent.provider_failover import ChildFailover, SwitchOutcome, _named_provider
from zeta.agent.recovery_lease import activate_agent_children
from zeta.agent.resume_descriptor import preset_snapshot
from zeta.core.child_runs import read_child_lifecycle
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._async_writes import (
    _RecordProviderSwitchCommand,
    _SwitchChildModelCommand,
)
from zeta.models.catalog import DEFAULT_MODELS
from zeta.models.classes import (
    DEFAULT_MODEL_CLASS,
    next_model_for_other_provider,
    resolve_model_class,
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
from zeta.skills.agent_catalog import AgentCatalog, build_agent
from zeta.skills.discovery import MarkdownDocument
from zeta.storage_format import advance

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

PROFILE_MODELS = {
    "lead": "gpt-5.6-sol", "planner": "gpt-5.6-sol", "worker": "gpt-6.2-sol",
    "reviewer": "gpt-5.6-sol", "investigator": "gpt-5.6-sol", "ux-tester": "gpt-5.6-luna",
}
OPUS = "claude-opus-5-5"
MODEL_CLASSES = {
    "frontier": ("gpt-6.2-sol", OPUS),
    "codex_only": ("gpt-6.2-sol",),
    **{f"class_{role}": (model, OPUS) for role, model in PROFILE_MODELS.items()},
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


@pytest.mark.parametrize(
    ("role", "held", "target"),
    [(role, "codex", OPUS) for role in PROFILE_MODELS]
    + [(role, "anthropic", model) for role, model in PROFILE_MODELS.items()],
)
def test_failover_target_is_the_next_class_model_on_another_provider(role, held, target) -> None:
    models = resolve_model_class(f"class_{role}", MODEL_CLASSES)
    current = PROFILE_MODELS[role] if held == "codex" else OPUS
    assert next_model_for_other_provider(
        models, current_model=current, held_provider=held, provider_of=_named_provider,
    ) == target


def test_default_class_and_single_provider_class_resolution() -> None:
    default_models = resolve_model_class(DEFAULT_MODEL_CLASS)
    assert next_model_for_other_provider(
        default_models, current_model=DEFAULT_MODELS["codex"], held_provider="codex", provider_of=_named_provider,
    ) == DEFAULT_MODELS["claude"]
    assert next_model_for_other_provider(
        default_models, current_model=DEFAULT_MODELS["claude"], held_provider="anthropic", provider_of=_named_provider,
    ) == DEFAULT_MODELS["codex"]
    codex_only = resolve_model_class("codex_only", MODEL_CLASSES)
    assert next_model_for_other_provider(
        codex_only, current_model="gpt-6.2-sol", held_provider="codex", provider_of=_named_provider,
    ) is None, "no model on another provider"
    assert next_model_for_other_provider(
        codex_only, current_model=OPUS, held_provider="anthropic", provider_of=_named_provider,
    ) == "gpt-6.2-sol"


def test_model_class_loads_from_profiles_and_external_profiles_reject_it(tmp_path: Path) -> None:
    def document(metadata: dict[str, object]) -> MarkdownDocument:
        path = tmp_path / f"{metadata['name']}.md"
        return MarkdownDocument(path=path, entry_path=path, root=tmp_path, metadata=metadata, body="body", raw=b"")

    notices: list[str] = []
    worker = build_agent(document({"name": "worker", "description": "w", "model_class": "frontier"}), "home", notices)
    plain = build_agent(document({"name": "plain", "description": "p", "model": "gpt-6.2-sol"}), "home", notices)
    assert (worker.model_class, plain.model_class) == ("frontier", None)
    assert notices == []
    restored = AgentCatalog.from_snapshot(AgentCatalog((worker, plain)).to_snapshot())
    assert restored.find("worker").model_class == "frontier"
    assert "model_class" not in AgentCatalog((plain,)).to_snapshot()[0]
    with pytest.raises(ValueError, match="model_class"):
        build_agent(document({"name": "agy", "description": "a", "harness": "agy", "model_class": "frontier"}), "home", [])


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
        # the hold lands after the root's turn and wakes at once; the child cannot complete
        # while this request is open, so every wake counted here is the hold's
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
        (hold,) = tree.holds()
        assert hold["provider_switch"] == {
            "state": "switched", "reason": "subscription_limit", "from_model": "gpt-6.2-sol",
            "from_account": "codex:first", "to_model": OPUS, "to_account": "anthropic:first", "detail": None,
        }
        assert "switched from gpt-6.2-sol to claude-opus-5-5 on anthropic:first" in str(hold["text"])
        assert (markers[0]["provider"], markers[0]["model"]) == ("claude", OPUS)
        assert markers[0]["selected_accounts"] == {"codex": "codex:first", "anthropic": "anthropic:first"}
        lifecycle = tree.lifecycle()
        assert lifecycle["model"] == OPUS and lifecycle["provider_switch"]["state"] == "switched"
        assert lifecycle["account_status"]["account"] == "anthropic:first"
        assert lifecycle["account_status"]["held"] is False
        status = await tree.status()
        assert status["model"] == OPUS and status["provider_switch"]["to_model"] == OPUS
        assert child.closed, "the retired codex backend is closed"
        assert wakes == [1], "the switch notice is the hold's one wake (the completion wakes later)"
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
        # TUI and serve render the switch from the delivered notice
        event = StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=hold)
        frames = await _serve_frames(event)
        assert frames[0][0] == "child_hold" and frames[0][1]["data"]["provider_switch"]["state"] == "switched"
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
    monkeypatch.setattr(AgentLoop, "_can_recover_provider", staticmethod(can_recover))
    # test-contract: seam the recovery suspend itself is the provider-recovery owner's, tested there
    monkeypatch.setattr(AgentLoop, "_suspend_for_provider", staticmethod(suspend))
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target)
    try:
        await tree.start()
        await tree.ended()
        assert recoveries[:1] == ["checked"] and not child.failures, "recovery ran, then the limit hit"
        (hold,) = tree.holds()
        assert hold["provider_switch"]["state"] == "switched"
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
async def test_held_child_switches_once_and_finishes_on_the_target(tmp_path: Path, monkeypatch, case) -> None:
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
        (hold,) = tree.holds()
        assert hold["provider_switch"]["state"] == "switched" and hold["provider_switch"]["to_model"] == expected[1]
        # the recorded extra-usage 400s carry no reset: the notice must not call the probe a reset
        no_reset = case in {"claude_to_codex", "claude_out_of_extra_usage_to_codex"}
        reset_words = "(no reset time from the provider)" if no_reset else "(resets "
        assert reset_words in str(hold["text"]), hold["text"]
        assert no_reset is ("(resets " not in str(hold["text"]))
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
        ("pinned", "pinned", "this child is pinned to its model"),
        ("single_model_profile", "no_target_model", "the worker profile names a single model"),
        ("single_provider_class", "no_target_model", "model class 'codex_only' has no model on another provider"),
        ("both_providers_out", "target_account_held", "the claude account anthropic:first is also at its limit"),
        ("api_key_target", "no_target_account", "the parent has no claude account"),
        ("nested_lead_without_claude_pin", "no_target_account", "the parent has no claude account"),
    ],
)
async def test_held_child_that_cannot_switch_stays_held_and_says_why(
    tmp_path: Path, monkeypatch, case, reason, text,
) -> None:
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()])
    call: dict[str, object] = {}
    catalog: tuple[AgentPreset, ...] = (WORKER,)
    if case == "pinned":
        call = {"pin_provider": True}
    elif case == "single_model_profile":
        catalog = (_profile("worker", None, model="gpt-6.2-sol"),)
    elif case == "single_provider_class":
        catalog = (_profile("worker", "codex_only"),)
    elif case == "api_key_target":
        monkeypatch.setenv("ZETA_ALLOW_API_KEY", "1")
    lead = "without_claude_pin" if case.startswith("nested") else None
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call=call, catalog=catalog, lead=lead,
    )
    if case == "both_providers_out":
        await asyncio.to_thread(_seed_usage, tree.home, CLAUDE_FIRST, 100.0)
    checks: list[str] = []
    original = ChildFailover._target_account

    def counted(self, provider, target):
        checks.append(provider)
        return original(self, provider, target)

    # test-contract: seam count S1 account checks of the one attempt
    monkeypatch.setattr(ChildFailover, "_target_account", counted)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, AssertionError("no target backend is built"))
    try:
        hold = await _held_notice(tree, child)
        assert hold["provider_switch"]["state"] == "not_switched"
        assert hold["provider_switch"]["reason"] == reason
        assert hold["provider_switch"]["to_model"] is None
        assert f"No provider switch: {text}" in str(hold["text"])
        reaches_s1 = reason in {"target_account_held", "no_target_account"}
        assert len(checks) == (1 if reaches_s1 else 0), "S1 runs only after every memory-only refusal"
        assert tree.wakes == 1, "one wake for the hold, no loop"
        assert "provider_switch" not in tree.lifecycle() or case == "pinned"
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_hold_that_lands_in_the_parent_turn_and_is_not_delivered_still_wakes_once(
    tmp_path: Path, monkeypatch,
) -> None:
    """ZETA-588: the parent's in-turn claim stages the hold, its request fails, the hold must still wake."""
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()])
    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={"pin_provider": True},
    )
    armed = asyncio.Event()
    on_edge = tree.loop._on_step_delivery_edge

    def edge(source: str) -> None:
        armed.set()
        on_edge(source)

    async def parent_turn() -> None:
        async for event in tree.loop.run_turn("start", origin=MessageOrigin.USER):
            if event.type is StreamEventType.TURN_END:
                # the hold lands before the parent's turn decides whether to continue
                await await_or_fail(armed.wait(), what="hold edge")

    # test-contract: seam orders the child's hold inside the parent's one scripted turn
    monkeypatch.setattr(tree.loop, "_on_step_delivery_edge", edge)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, AssertionError("no target backend is built"))
    try:
        await await_or_fail(parent_turn(), what="parent turn")
        tree.watch_child_end()
        await await_or_fail(child.held.wait(), what="child hold")
        # the parent's backend has no second scripted turn, so the request carrying the hold fails
        assert len(tree.loop.backend.calls) == 2, "the parent's turn tried to deliver the hold"
        assert tree.loop.step_delivery.has_pending_edge, "the hold is still pending"
        assert tree.wakes == 1, "the pending hold woke nothing"
    finally:
        await tree.close()


CODEX_SECOND = AccountId("codex", "second")


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [False, True])
async def test_held_child_moves_account_then_switches_provider_on_the_next_hold(
    tmp_path: Path, monkeypatch, pinned,
) -> None:
    tree_ref: list[Tree] = []
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=0)
    # the moved child holds again on its new account; a pinned child then waits there
    again = _codex_limit()
    again.subscription_limit = classify_subscription_limit("codex", CODEX_SECOND, again)
    moved = TargetBackend("codex", "gpt-6.2-sol", tree_ref, failures=[again], block_wait=1 if pinned else 0)
    target = TargetBackend("claude", OPUS, tree_ref)
    builds: list[tuple[str, str]] = []

    def resolve(parent, model, *, pinned_context):
        builds.append((model, str(pinned_context.snapshot()["codex" if model == "gpt-6.2-sol" else "anthropic"])))
        return (moved, None) if model == "gpt-6.2-sol" else (target, None)

    tree = await asyncio.to_thread(
        Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={"pin_provider": True} if pinned else {},
    )
    tree_ref.append(tree)
    # the child spawns on codex:first (most headroom); codex:second has headroom left after the first hold
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_FIRST, 10.0)
    await asyncio.to_thread(_seed_usage, tree.home, CODEX_SECOND, 40.0)
    monkeypatch.setattr(provider_failover, "resolve_child_backend", resolve)
    _spawn_on(monkeypatch, child)
    try:
        await tree.start()
        if pinned:
            await await_or_fail(moved.held.wait(), what="second hold on the moved account")
        else:
            await tree.ended()
        first, second = tree.holds()
        assert first["provider_switch"] == {
            "state": "moved", "reason": "subscription_limit", "from_model": "gpt-6.2-sol",
            "from_account": "codex:first", "to_model": "gpt-6.2-sol", "to_account": "codex:second", "detail": None,
        }
        assert "moved to codex:second on the same model gpt-6.2-sol" in str(first["text"])
        assert child.closed, "the retired backend is closed"
        assert moved.marker["model"] == "gpt-6.2-sol", "the move keeps the model"
        assert moved.marker["selected_accounts"]["codex"] == "codex:second", "a resume uses the new account"
        assert second["account"] == "codex:second", "a hold on the new account is a new hold"
        if pinned:
            assert builds == [("gpt-6.2-sol", "codex:second")]
            assert second["provider_switch"]["reason"] == "pinned", "a move keeps the pinned record"
            assert tree.lifecycle()["provider_switch"]["state"] == "pinned"
            assert tree.child_loop().backend is moved
            assert tree.lifecycle()["selected_accounts"]["codex"] == "codex:second"
        else:
            assert builds == [("gpt-6.2-sol", "codex:second"), (OPUS, "anthropic:first")]
            assert second["provider_switch"]["state"] == "switched", "a move never blocks the provider switch"
            assert second["provider_switch"]["from_account"] == "codex:second"
            lifecycle = tree.lifecycle()
            assert lifecycle["model"] == OPUS and lifecycle["provider_switch"]["state"] == "switched"
            assert moved.closed and target.calls
        # TUI and serve render the move from the delivered notice
        event = StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=first)
        frames = await _serve_frames(event)
        assert frames[0][0] == "child_hold" and frames[0][1]["data"]["provider_switch"]["state"] == "moved"
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_switched_child_held_again_never_switches_back(tmp_path: Path, monkeypatch) -> None:
    tree_ref: list[Tree] = []
    child = ChildBackend("codex", "gpt-6.2-sol", failures=[_codex_limit()], block_wait=0)
    target = TargetBackend("claude", OPUS, tree_ref, failures=[_claude_limit()])
    tree = await asyncio.to_thread(Tree, tmp_path, parent_provider="codex", parent_model="gpt-6.2-sol", call={})
    tree_ref.append(tree)
    _spawn_on(monkeypatch, child)
    _switch_to(monkeypatch, target)
    try:
        await tree.start()
        await await_or_fail(target.held.wait(), what="second hold on the target")
        switched, again = tree.holds()
        assert switched["provider_switch"]["state"] == "switched"
        assert again["provider_switch"]["reason"] == "already_switched"
        assert tree.child_loop().backend is target, "never a move back"
        assert tree.lifecycle()["model"] == OPUS
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_duplicate_hold_events_attempt_once_and_publish_once() -> None:
    published: list[dict[str, object]] = []
    attempts: list[object] = []

    class Channel:
        async def publish_hold(self, **data: object) -> None:
            published.append(data)

    class Failover:
        async def attempt(self, hold, status):
            attempts.append(hold)
            return SwitchOutcome({"state": "switched", "to_model": OPUS}, "", accounts={"anthropic": "anthropic:first"})

        async def close_retired(self, retired) -> None:
            pass

    wake = HoldWake(Channel(), "child", "/child", "worker", {"codex": "codex:first"}, failover=Failover())
    hold = StreamEvent(StreamEventType.RETRY, data={
        "kind": "provider_rate_limit_hold", "limit": "subscription", "provider": "codex",
        "account": "codex:first", "retry_after": 600.0, "until": int(time.time()) + 600,
    })
    assert [await wake.observe(hold) for _ in range(3)] == [False, True, True]
    assert len(attempts) == 1 and len(published) == 1


@pytest.mark.asyncio
async def test_unknown_account_state_does_not_switch() -> None:
    published: list[dict[str, object]] = []

    class Channel:
        async def publish_hold(self, **data: object) -> None:
            published.append(data)

    child = SimpleNamespace(backend=SimpleNamespace(model="gpt-6.2-sol", provider="codex"), account_context=None)
    store = SimpleNamespace(agent_lifecycle=lambda: {"model": "gpt-6.2-sol"})
    failover = ChildFailover(None, child, preset_name="worker", run_id="child", child_store=store)
    # a mapping of pins has no account state to read, like an unknown account state
    wake = HoldWake(Channel(), "child", "/child", "worker", {"codex": "codex:first"}, failover=failover)
    hold = StreamEvent(StreamEventType.RETRY, data={
        "kind": "provider_rate_limit_hold", "limit": "subscription", "provider": "codex",
        "account": "codex:first", "retry_after": 600.0, "until": int(time.time()) + 600,
    })
    assert await wake.observe(hold)
    (notice,) = published
    assert notice["provider_switch"].record["reason"] == "switch_failed"
    assert notice["provider_switch"].record["detail"] == "account state unknown"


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
        original = ChildFailover._target_account

        def target_account(self, provider, target):
            wait_in_thread()
            return original(self, provider, target)

        # test-contract: seam hold the attempt inside the S1 account read
        monkeypatch.setattr(ChildFailover, "_target_account", target_account)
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
        def broken(self, provider, target):
            raise RuntimeError("usage file unreadable")

        # test-contract: seam fail the S1 account read
        monkeypatch.setattr(ChildFailover, "_target_account", broken)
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
        failed, switched = tree.holds()
        assert failed["provider_switch"]["detail"] == "agent error: claude is busy"
        assert switched["provider_switch"]["state"] == "switched"
        assert builds == [OPUS, OPUS] and target.calls
    finally:
        await tree.close()


@pytest.mark.asyncio
async def test_failed_lifecycle_write_still_switches_once(tmp_path: Path, monkeypatch) -> None:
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
        switched, again = tree.holds()
        assert switched["provider_switch"]["state"] == "switched"
        assert "provider_switch" not in tree.lifecycle(), "restart reconciles it"
        # memory remembers the switch the disk lost: no second switch, no move back
        assert again["provider_switch"]["reason"] == "already_switched"
        assert tree.child_loop().backend is target
    finally:
        await tree.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("crash", ["after_marker_commit", "before_marker_commit", "after_account_move"])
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
            path = child.session_dir
        store.register_agent_child(
            ToolCall("spawn", "agent", {"prompt": "work"}), child_session_path=str(path),
            child_instance_id=run_id, description="work", background=True, agent_type="worker",
            resume={
                "preset": preset_snapshot(WORKER), "requested_model": None, "model": "gpt-6.2-sol",
                "provider": "codex", "requested_max_turns": None, "effective_max_turns": None, "depth": 1,
                "cwd": str(tmp_path), "description": "work", "background": True, "follow_up": False,
                "explicit_finish": False, "account_pins": "selected", "selected_accounts": {"codex": "codex:first"},
            },
        )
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
        assert child_lifecycle["provider_switch"]["state"] == "switched"
        assert child_lifecycle["provider_switch"]["reason"] == "recovered"
        assert lifecycle["resume"]["provider"] == "claude"
    elif crash == "after_account_move":
        assert resolved == ["gpt-6.2-sol"] and restored == [{"codex": "codex:second"}], "resume on the new account"
        assert "provider_switch" not in child_lifecycle, "a move is not a provider switch"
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
        (hold,) = tree.holds()
        assert hold["account"] == str(DEFAULT2)
        assert hold["provider_switch"]["state"] != "moved", (
            "anthropic:default signs in to the same provider account as the held anthropic:default2"
        )
        assert all(pins.get("anthropic") != str(DEFAULT) for _model, pins in seen), seen
        frames = await _serve_frames(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=hold))
        emitted = json.dumps([frames, [event.data for event in events]], default=str)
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
            "not_switched", "target_account_held",
        ), "a plan-window poll cannot show that extra usage is back"
        assert seen == [], "no anthropic backend is built"
        assert not target.calls
    finally:
        await tree.close()
