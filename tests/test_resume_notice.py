"""The one resume line a restarted root gets, through the TUI and serve render paths."""

from __future__ import annotations

import asyncio
from io import StringIO

import pytest
from rich.console import Console

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from tests.support.storage_homes import initialize_storage_home
from zeta.core.session import SessionManager
from zeta.protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEventType,
    TextContent,
)
from zeta.runtime.loop import AgentLoop
from zeta.server.event_contract import notification_wire_event
from zeta.skills import SkillCatalog
from zeta.telemetry import health
from zeta.tui.render import render_event

pytestmark = pytest.mark.asyncio
SHA = "0123456789abcdef0123456789abcdef01234567"


def _resume_lines(store) -> list[str]:
    return [
        message.content[0].text for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "session_resumed"
    ]


def _rendered(event) -> str:
    output = StringIO()
    Console(file=output, width=200, color_system=None).print(render_event(event))
    return output.getvalue()


async def _root_with_history(home):
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="gpt-5.6-sol", cwd=home)
    with opened.store as store:
        store.append_message(Message(
            MessageRole.USER, [TextContent("before restart")],
            metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value},
        ))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("done")]))
    return manager, opened.metadata.session_id


async def _activate(manager, session_id):
    opened = await asyncio.to_thread(manager.open, session_id)
    events = []
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.set_background_event_sink(events.append)
    await await_or_fail(loop.activate(), what="activate resumed root")
    return opened, loop, [event for event in events if event.type is StreamEventType.AGENT_NOTIFICATION]


@pytest.mark.parametrize(("sha", "label"), [(SHA, SHA[:7]), (None, "unknown")])
async def test_resume_line_once_per_lease_incarnation(tmp_path, monkeypatch, sha, label):
    home = tmp_path / "home"
    initialize_storage_home(home)
    # test-contract: seam pin the build identity the line reports.
    monkeypatch.setattr(health, "build_identity", lambda: ("0.0", sha))
    manager, session_id = await _root_with_history(home)
    expected = f"[zeta] session: resumed on {label}, 0 children re-attached, 0 watches re-armed"

    first, loop, events = await _activate(manager, session_id)
    try:
        event, = events
        assert event.data["kind"] == "harness_notice" and event.data["text"] == expected
        assert notification_wire_event(event.data["kind"], "1.2").value == "sub_agent_receipt"
        assert expected in _rendered(event)
        # A second runtime on the retained lease is the same incarnation.
        second, other, again = await _activate(manager, session_id)
        try:
            assert second.store.execution_lease.epoch == first.store.execution_lease.epoch
            assert again == []
        finally:
            await other.close()
            second.store.close()
        assert _resume_lines(first.store) == [expected]
    finally:
        await loop.close()
        first.store.close()

    reopened, loop, events = await _activate(manager, session_id)
    try:
        assert [event.data["text"] for event in events] == [expected]
        assert _resume_lines(reopened.store) == [expected, expected]
    finally:
        await loop.close()
        reopened.store.close()


async def test_new_session_gets_no_resume_line(tmp_path):
    home = tmp_path / "home"
    initialize_storage_home(home)
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="gpt-5.6-sol", cwd=home)
    events = []
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.set_background_event_sink(events.append)
    try:
        await await_or_fail(loop.activate(), what="activate new root")
        assert events == [] and _resume_lines(opened.store) == []
    finally:
        await loop.close()
        opened.store.close()
