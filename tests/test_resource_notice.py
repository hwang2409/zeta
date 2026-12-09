"""The hidden per-loop resources line: format, throttle, and where it shows."""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.accounts.registry import AccountId
from zeta.accounts.usage import UsageSnapshot, UsageState, UsageWindow, usage_freshness
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageOrigin, TextContent
from zeta.providers.anthropic_payload import build_messages_payload
from zeta.runtime.loop import AgentLoop, resource_notice
from zeta.runtime.loop.resource_notice import ResourceNotice, format_resources
from zeta.server.handlers.history import history
from zeta.skills import SkillCatalog
from zeta.tui.transcript.child_history_source import ChildLogHistorySource

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
FIVE_HOUR = UsageWindow("five_hour", 62, 300, datetime(2026, 12, 9, 15, 0, tzinfo=UTC))
WEEK = UsageWindow("seven_day", 88, 10_080, datetime(2026, 12, 13, 8, 59, tzinfo=UTC))
CODEX = UsageWindow("primary", 40, 300, datetime(2026, 12, 9, 22, 10, tzinfo=UTC))


@pytest.fixture(autouse=True)
def utc_local_time(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture
def quiet_resource_notice() -> None:
    """Override the conftest fixture: this module tests the real line."""


def _state(windows: tuple[UsageWindow, ...], age: timedelta) -> UsageState:
    snapshot = UsageSnapshot(NOW - age, "usage_endpoint", windows)
    return UsageState(snapshot, usage_freshness(snapshot, NOW))


@pytest.mark.parametrize(
    ("account", "state", "started_ago", "expected"),
    [
        (
            "anthropic:work2", _state((FIVE_HOUR, WEEK), timedelta(minutes=5)), timedelta(minutes=42),
            "account anthropic:work2 · 5h 62% · week 88% · resets 12-13 08:59 · started 42 min ago",
        ),
        (
            "codex:work2", _state((CODEX,), timedelta(minutes=1)), timedelta(hours=3),
            "account codex:work2 · 5h 40% · resets 12-09 22:10 · started 3 h ago",
        ),
        (
            "anthropic:work2", _state((FIVE_HOUR, WEEK), timedelta(minutes=118)), timedelta(minutes=119),
            (
                "account anthropic:work2 · 5h 62% · week 88% · resets 12-13 08:59 · as of 10:02"
                " · started 119 min ago"
            ),
        ),
        (
            "anthropic:work2", _state((FIVE_HOUR, WEEK), timedelta(hours=7)), timedelta(hours=50),
            "account anthropic:work2 · usage unknown · started 2 d ago",
        ),
        (
            "anthropic:work2", UsageState(None, "usage unknown"), timedelta(minutes=42),
            "account anthropic:work2 · usage unknown · started 42 min ago",
        ),
        (None, None, timedelta(minutes=42), "started 42 min ago"),
    ],
    ids=["known", "codex", "stale", "too-old", "unknown", "no-account"],
)
def test_resources_line_formats(account, state, started_ago, expected) -> None:
    text, key = format_resources(account, state, NOW - started_ago, NOW)
    assert text == expected
    assert "started" not in key
    assert format_resources(None, None, None, NOW) is None


class _Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


@pytest.mark.asyncio
async def test_resources_notice_throttles_on_interval_and_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = {"state": _state((FIVE_HOUR, WEEK), timedelta(0))}
    changed = _state((FIVE_HOUR, UsageWindow("seven_day", 90, 10_080, WEEK.resets_at)), timedelta(0))

    def read_usage(store, account, *, now):
        if isinstance(usage["state"], Exception):
            raise usage["state"]
        return usage["state"]

    # test-contract: seam replaces the cached usage file read with a fixed state
    monkeypatch.setattr(resource_notice, "read_usage", read_usage)
    clock = _Clock()
    account_context = SimpleNamespace(
        active_provider="anthropic",
        account_state_unknown=False,
        snapshot=lambda: {"anthropic": AccountId("anthropic", "work2")},
        store=None,
    )
    loop = SimpleNamespace(
        store=SimpleNamespace(agent_lifecycle=lambda: {"started_at": NOW.isoformat()}),
        account_context=account_context,
    )
    notices = ResourceNotice(clock=clock)

    async def at(minutes: int) -> str | None:
        clock.now = NOW + timedelta(minutes=minutes)
        notice = await notices.due(loop)
        if notice is None:
            return None
        assert notice.metadata["zeta.notice_visible"] is False
        return notice.content[0].text

    assert await at(0) == (
        "[zeta] resources: account anthropic:work2 · 5h 62% · week 88% · resets 12-13 08:59"
        " · started 0 min ago"
    )
    assert await at(9) is None, "a second line came within 10 min"
    assert await at(11) is None, "unchanged usage repeated before 30 min"
    usage["state"] = changed
    assert "week 90%" in (await at(12) or ""), "changed usage after 10 min was not shown"
    assert await at(41) is None, "unchanged usage repeated before 30 min"
    usage["state"] = OSError("unreadable")
    assert await at(43) is None, "a read error must show no line"
    usage["state"] = changed
    assert "started 43 min ago" in (await at(43) or ""), "unchanged usage after 30 min was not shown"


@pytest.mark.asyncio
async def test_resources_notice_is_model_only_and_after_cached_history(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "sessions")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    child.start_agent_lifecycle(
        model="offline", handle=f"{root.session_id}:1", started_at=NOW.isoformat(),
        depth=1, agent_type="worker", description="child",
    )
    backend = FakeBackend([
        ScriptedTurn([TextContent("first answer")]),
        ScriptedTurn([TextContent("second answer")]),
    ])
    loop = AgentLoop(backend, child, skill_catalog=SkillCatalog.empty())
    clock = _Clock()
    loop._resource_notice = ResourceNotice(clock=clock)
    try:
        for prompt, minutes in (("first task", 5), ("second task", 40)):
            clock.now = NOW + timedelta(minutes=minutes)
            async for _event in loop.run_turn(prompt, origin=MessageOrigin.USER):
                pass
    finally:
        await loop.close()

    first, second = (build_messages_payload(
        messages, [], model="claude-test", max_tokens=1024, thinking_budget=0
    ) for messages, _tools in backend.calls)

    def plain(payload):
        return [
            {**message, "content": [
                {key: value for key, value in block.items() if key != "cache_control"}
                for block in message["content"]
            ]}
            for message in payload["messages"]
        ]

    assert second.get("system") == first.get("system")
    cached = plain(first)
    assert plain(second)[: len(cached)] == cached, "the notice changed cached history"
    added = [block["text"] for message in plain(second)[len(cached):] for block in message["content"]]
    assert added[-2] == "second task"
    assert added[-1].endswith("[zeta] resources: started 40 min ago"), added

    page = history(SimpleNamespace(opened=SimpleNamespace(store=child)), {"offset": 0})
    served = repr(page["messages"])
    assert "second answer" in served
    assert "resources" not in served, "serve history showed the hidden notice"
    child.close()

    source = ChildLogHistorySource(child.session_dir)
    try:
        units = [
            unit for segment in (await source.page()).segments for unit in segment.units
        ]
    finally:
        await source.close()
    rendered = repr([unit.value for unit in units])
    assert "second answer" in rendered
    assert "resources" not in rendered, "TUI child history showed the hidden notice"
    root.close()
