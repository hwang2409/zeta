"""F053: `agent` refuses to start a child on an account with a long cached hold."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import PerActorFakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.test_accounts_exhaustion import (
    DUP_EMAIL,
    DUP_WORKSPACE,
    _account_context,
    _codex_token,
    _identity_home,
    _pinned,
    _reject_extra_usage,
    _seed_fresh,
)
from tests.test_rate_limit_hold import _collect
from zeta.accounts.availability import AccountDisplay
from zeta.accounts.status import account_status, pick_child_account
from zeta.accounts.store import AccountId
from zeta.accounts.usage import (
    UsageSnapshot,
    UsageState,
    UsageWindow,
    record_usage_snapshot,
)
from zeta.oauth import OAuthTokens
from zeta.protocol.types import MessageOrigin, StreamEventType, TextContent, ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog


class SpawnBackend(PerActorFakeBackend):
    provider = "codex"

    def __init__(self, arguments: dict[str, object]) -> None:
        call = ToolCall(
            "spawn",
            "agent",
            {
                "prompt": "inspect",
                "description": "worker",
                "background": True,
                **arguments,
            },
        )
        super().__init__(
            [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("noted")])],
            {"inspect": [ScriptedTurn([TextContent("child done")])]},
            parent_prompt="start",
            gated_child_prompts=set(),
            parent_waits_for_children=False,
        )


def _seed(
    context,
    account: AccountId,
    *,
    used: float,
    resets_in: timedelta,
    also_resets_in: timedelta | None = None,
    age: timedelta = timedelta(0),
) -> None:
    now = datetime.now(UTC)
    windows = [UsageWindow("primary", used, 10_080, now + resets_in)]
    if also_resets_in is not None:
        windows.append(UsageWindow("five_hour", used, 300, now + also_resets_in))
    record_usage_snapshot(
        context.store,
        account,
        UsageSnapshot(now - age, "usage_endpoint", tuple(windows)),
        now,
    )


async def _spawn(tmp_path: Path, arguments: dict[str, object], seed):
    """Run one real parent turn that calls `agent`; return (result, loop, opened)."""

    context, opened, first, second = await asyncio.to_thread(_account_context, tmp_path)
    await asyncio.to_thread(seed, context, first, second)
    loop = AgentLoop(
        SpawnBackend(arguments),
        opened.store,
        max_turns=2,
        skill_catalog=SkillCatalog.empty(),
    )
    loop.manager = context.manager
    loop.session_metadata = context.metadata
    loop.account_context = context
    loop.tool_registry.account_context = context
    events = await await_or_fail(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER)), what="parent turn"
    )
    [result] = [
        event.tool_result
        for event in events
        if event.type is StreamEventType.TOOL_EXECUTION_END
        and event.tool_call is not None
        and event.tool_call.name == "agent"
    ]
    return result, loop, opened


async def _child_count(loop: AgentLoop) -> int:
    # finished children leave the no-handle list, so count them too
    status = await loop.tool_registry.execute(ToolCall("status", "agent_status", {}))
    content = status["structuredContent"]
    return len(content.get("children", [])) + content.get("finished_omitted", 0)


async def _close(loop: AgentLoop, opened) -> None:
    try:
        await asyncio.wait_for(loop._background_owner.wait(), 10)
    finally:
        await loop.close()
        opened.store.close()


@pytest.mark.asyncio
async def test_spawn_on_codex_model_refuses_a_four_day_cached_hold(
    tmp_path: Path,
) -> None:
    hold = timedelta(days=4)

    def seed(context, first, second) -> None:
        # the session pins codex:first; it is held for days (its other spent
        # window resets sooner), codex:second is held too, so the spawn stays on
        # first; codex:third only has a stale low reading, so it is not a pick
        _seed(
            context,
            first,
            used=100.0,
            resets_in=hold,
            also_resets_in=timedelta(hours=2),
        )
        _seed(context, second, used=100.0, resets_in=timedelta(days=1))
        third = AccountId("codex", "third")
        named_account_credentials(context.store.home, "codex", "third").save(
            OAuthTokens(_codex_token("third"), "refresh", 4_000_000_000)
        )
        _seed(
            context,
            third,
            used=10.0,
            resets_in=timedelta(hours=1),
            age=timedelta(hours=1),
        )

    before = datetime.now(UTC)
    result, loop, opened = await _spawn(tmp_path, {"model": "gpt-5.6-luna"}, seed)
    try:
        text = result.content
        assert result.is_error, text
        assert "codex:first" in text, text
        end = datetime.fromisoformat(text.split(" until ", 1)[1].split(" ", 1)[0])
        assert (
            before + hold - timedelta(minutes=1) <= end <= datetime.now(UTC) + hold
        ), f"the hold must end at the last spent window's reset: {text}"
        assert "codex:second" not in text and "codex:third" not in text, (
            "the child already took the best codex account"
        )
        assert "pass model=" not in text and "other provider" not in text, (
            f"the spawn refusal gives no manual switch advice: {text}"
        )
        assert await _child_count(loop) == 0, (
            "a refused spawn must not create a child row"
        )
        assert not (opened.store.session_dir / "agents").exists()
    finally:
        await _close(loop, opened)


def _no_hold(context, first, second) -> None:
    del context, first, second


def _short_hold_on_pin(context, first, second) -> None:
    del second
    _seed(context, first, used=100.0, resets_in=timedelta(minutes=5))


def _long_hold_on_unpinned_default(context, first, second) -> None:
    # the session keeps its codex:first pin; only the new default is held
    context.store.set_default(second)
    _seed(context, second, used=100.0, resets_in=timedelta(days=4))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seed", [_no_hold, _short_hold_on_pin, _long_hold_on_unpinned_default]
)
async def test_spawn_without_a_long_hold_on_the_child_account_starts(
    tmp_path: Path, seed
) -> None:
    result, loop, opened = await _spawn(tmp_path, {}, seed)
    try:
        assert not result.is_error, result.content
        assert await _child_count(loop) == 1
    finally:
        await _close(loop, opened)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "parent_used", "parent_resets_in", "expected"),
    [
        ({}, 90.0, timedelta(hours=1), "codex:second"),
        ({"pin_provider": True}, 90.0, timedelta(hours=1), "codex:first"),
        # a parent held for days must not refuse a child that moved to a free account
        ({}, 100.0, timedelta(days=4), "codex:second"),
    ],
)
async def test_new_child_runs_on_the_same_provider_account_with_most_headroom(
    tmp_path: Path, monkeypatch, arguments, parent_used, parent_resets_in, expected
) -> None:
    from zeta.agent import child_context

    built = []
    original_build = child_context.build_backend

    def build_backend(provider, model, **kwargs):
        built.append(str(kwargs.get("account")))
        return original_build(provider, model, **kwargs)

    # test-contract: seam record which account the real child backend is built on.
    monkeypatch.setattr(child_context, "build_backend", build_backend)

    def seed(context, first, second) -> None:
        # the parent is pinned to codex:first; codex:second is at 10%
        _seed(context, first, used=parent_used, resets_in=parent_resets_in)
        _seed(context, second, used=10.0, resets_in=timedelta(hours=1))

    result, loop, opened = await _spawn(
        tmp_path, {"model": "gpt-5.6-luna", **arguments}, seed
    )
    try:
        assert not result.is_error, result.content
        lifecycle = json.loads(
            (opened.store.session_dir / "agents" / "1" / "agent_lifecycle.json").read_text()
        )
        assert lifecycle["selected_accounts"]["codex"] == expected, lifecycle
        assert built == [expected]
        assert loop.account_context.snapshot()["codex"] == AccountId("codex", "first"), (
            "the parent keeps its own account"
        )
    finally:
        await _close(loop, opened)


_NOW = datetime(2026, 12, 9, 12, tzinfo=UTC)


def _display(name, *windows, freshness="now", error=None, available=True, provider="anthropic"):
    """``windows`` are (five_hour %, week %) pairs or one codex %; a negative reset means past."""
    usage = UsageState(
        UsageSnapshot(_NOW, "usage_endpoint", tuple(
            UsageWindow(kind, abs(used), 300, _NOW + timedelta(hours=1 if used >= 0 else -1))
            for kind, used in windows
        )),
        freshness, error,
    )
    return AccountDisplay(AccountId(provider, name), name, usage=usage, available=available)


_PARENT = AccountId("anthropic", "parent")


@pytest.mark.parametrize(
    ("displays", "default", "expected"),
    [
        # the most headroom wins; headroom counts the higher of 5h and week
        ([_display("parent", ("five_hour", 90)), _display("b", ("five_hour", 10))], None, "b"),
        ([_display("parent", ("five_hour", 50)), _display("b", ("five_hour", 5), ("seven_day", 95))], None, "parent"),
        # a window past its reset counts as 0
        ([_display("parent", ("five_hour", 50)), _display("b", ("five_hour", -99))], None, "b"),
        # stale, unknown, auth-failed, logged-out, spent and other-provider accounts are not candidates
        ([_display("parent", ("five_hour", 90)), _display("b", ("five_hour", 0), freshness="stale")], None, "parent"),
        ([_display("parent", ("five_hour", 90)), _display("b", ("five_hour", 0), error="authentication failed; log in again")], None, "parent"),
        ([_display("parent", ("five_hour", 90)), _display("b", ("five_hour", 0), available=False)], None, "parent"),
        ([_display("parent", ("five_hour", 100)), _display("b", ("seven_day", 100))], None, None),
        ([_display("parent", ("five_hour", 90)), _display("b", ("primary", 0), provider="codex")], None, "parent"),
        ([_display("parent", ("five_hour", 90), freshness="stale")], None, None),
        # within 5 points the parent stays, then the default, then the lowest name
        ([_display("parent", ("five_hour", 14)), _display("b", ("five_hour", 10))], None, "parent"),
        ([_display("parent", ("five_hour", 90)), _display("b", ("five_hour", 12)), _display("c", ("five_hour", 10))], AccountId("anthropic", "c"), "c"),
        ([_display("parent", ("five_hour", 90)), _display("c", ("five_hour", 10)), _display("b", ("five_hour", 12))], None, "b"),
        ([_display("parent", ("five_hour", 90)), _display("b", ("five_hour", 20)), _display("c", ("five_hour", 10))], AccountId("anthropic", "b"), "c"),
    ],
)
def test_pick_child_account(displays, default, expected) -> None:
    chosen = pick_child_account(_PARENT, displays, _NOW, default=default)
    assert (chosen.name if chosen else None) == expected


def test_auth_failed_alternative_counts_as_no_headroom() -> None:
    # a held child moves only when the count says so; the count must agree with the pick
    now = datetime.now(UTC)

    def display(name, error=None):
        window = UsageWindow("five_hour", 10, 300, now + timedelta(hours=1))
        usage = UsageState(UsageSnapshot(now, "usage_endpoint", (window,)), "now", error)
        return AccountDisplay(AccountId("anthropic", name), name, usage=usage)

    displays = [display("parent"), display("b", error="authentication failed; log in again")]
    assert account_status(displays, _PARENT)["usable_alternatives"] == 0
    assert pick_child_account(_PARENT, displays[1:], now) is None


def test_status_and_pick_skip_same_identity_and_rejected_accounts(tmp_path: Path) -> None:
    # built through the real path: oauth.json identities, usage snapshots, and an extra-usage 400
    same = (DUP_EMAIL, DUP_WORKSPACE)
    home, runtime = _identity_home(
        tmp_path, {"default": same, "default2": same, "other": ("other@example.test", "Other Org")}
    )
    for name in ("default", "default2", "other"):
        _seed_fresh(runtime.store, name, 10.0)
    held, held_opened = _pinned(home, runtime, tmp_path, "default2")
    other, other_opened = _pinned(home, runtime, tmp_path, "other")
    try:
        _reject_extra_usage(held)
        _reject_extra_usage(other)
        # the 5-minute probe snapshot is gone: a plan-window poll says 49%
        _seed_fresh(runtime.store, "other", 49.0)
        displays = runtime.store.list_display()
        current = AccountId("anthropic", "default2")
        # default shares default2's spent login; other was rejected for extra usage
        assert account_status(displays, current, held=True)["usable_alternatives"] == 0
        assert pick_child_account(current, displays, datetime.now(UTC)) is None
    finally:
        held_opened.store.close()
        other_opened.store.close()
