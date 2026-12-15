"""A background child whose subtree makes no progress tells its parent once per stall."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pytest

import zeta.agent.runner as runner_module
from tests.support.fake_backend import PerActorFakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.test_child_hold_wake import _plain, _serve_frames
from tests.test_rate_limit_hold import _collect
from zeta.agent.conversation_channel import StallWake
from zeta.core.agent_progress import (
    publish_live_agent_lifecycle,
    remove_live_agent_lifecycle,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.render import render_event

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

T = 30 * 60.0
NOW = 1_800_000_000.0


def _iso(stamp: float) -> str:
    return datetime.fromtimestamp(stamp, UTC).isoformat()


class _Channel:
    def __init__(self) -> None:
        self.notices: list[dict[str, object]] = []

    async def publish_stall(self, **data: object) -> None:
        self.notices.append(data)


class _Tree:
    """Live lifecycles for one child and its descendants, removed on close."""

    def __init__(self, root: Path) -> None:
        self.child = root / "child"
        self.paths: list[Path] = []

    def publish(self, session_dir: Path, **fields: object) -> None:
        path = session_dir / "agent_lifecycle.json"
        self.paths.append(path)
        publish_live_agent_lifecycle(path, {
            "state": "running", "current_step": "running bash", "turns_used": 41, **fields,
        })

    def close(self) -> None:
        for path in self.paths:
            remove_live_agent_lifecycle(path)


@pytest.mark.asyncio
async def test_stall_notifies_once_and_progress_rearms(tmp_path: Path) -> None:
    tree, channel, now = _Tree(tmp_path), _Channel(), [NOW]
    wake = StallWake(channel, "root:7", tree.child, "worker", T, clock=lambda: now[0])  # type: ignore[arg-type]
    try:
        tree.publish(tree.child, last_progress_at=_iso(NOW))
        assert await wake.check() == 60 and channel.notices == []
        now[0] = NOW + T - 10
        assert await wake.check() == pytest.approx(10), "the next check lands when the stall begins"
        now[0] = NOW + 34 * 60
        await wake.check()
        await wake.check()
        assert len(channel.notices) == 1, "one notice per stall, not one per check"
        notice = channel.notices[0]
        assert notice["stalled_seconds"] == 34 * 60
        assert notice["current_step"] == "running bash"
        assert notice["text"] == (
            "child root:7 has made no progress for 34 min (last progress "
            f"{datetime.fromtimestamp(NOW, UTC):%Y-%m-%dT%H:%M:%SZ}; step: running bash; turns 41). "
            "It is still running and is not in a provider hold. "
            "agent_status shows details; agent_send or agent_cancel act on it."
        )

        tree.publish(tree.child, last_progress_at=_iso(NOW + 35 * 60))
        now[0] = NOW + 36 * 60
        await wake.check()
        assert len(channel.notices) == 1, "progress ends the stall"
        now[0] = NOW + 35 * 60 + T
        await wake.check()
        assert len(channel.notices) == 2, "progress re-arms the notice for the next stall"
    finally:
        tree.close()


@pytest.mark.asyncio
async def test_descendant_progress_hold_and_idle_suppress_the_stall(tmp_path: Path) -> None:
    tree, channel = _Tree(tmp_path), _Channel()
    now = [NOW + T + 60]
    wake = StallWake(channel, "root:7", tree.child, "worker", T, clock=lambda: now[0])  # type: ignore[arg-type]
    grandchild = tree.child / "agents" / "1" / "agents" / "2"
    try:
        tree.publish(tree.child, last_progress_at=_iso(NOW))
        tree.publish(grandchild, last_progress_at=_iso(NOW + T))
        await wake.check()
        assert channel.notices == [], "a working descendant means the subtree progresses"

        tree.publish(grandchild, last_progress_at=_iso(NOW))
        tree.publish(tree.child, last_progress_at=_iso(NOW), account_status={"held": True})
        await wake.check()
        assert channel.notices == [], "a provider hold already woke the parent"
        tree.publish(tree.child, last_progress_at=_iso(NOW), state="idle")
        await wake.check()
        assert channel.notices == [], "an idle child waits for follow-ups"

        tree.publish(tree.child, last_progress_at=_iso(NOW))
        now[0] += T
        await wake.check()
        assert len(channel.notices) == 1
        assert "Its subtree made no progress either." in str(channel.notices[0]["text"])
    finally:
        tree.close()


@pytest.mark.asyncio
async def test_hold_time_counts_as_progress_and_a_stall_reports_once(tmp_path: Path) -> None:
    tree, channel, now = _Tree(tmp_path), _Channel(), [NOW + 5 * 60]
    wake = StallWake(channel, "root:7", tree.child, "worker", T, clock=lambda: now[0])  # type: ignore[arg-type]
    grandchild = tree.child / "agents" / "1"
    try:
        tree.publish(tree.child, last_progress_at=_iso(NOW + 5 * 60), account_status={"held": True})
        for minute in (6, 60, 120, 184):
            now[0] = NOW + minute * 60
            await wake.check()
        tree.publish(tree.child, last_progress_at=_iso(NOW + 5 * 60))
        now[0] = NOW + 185 * 60
        await wake.check()
        assert channel.notices == [], "the end of a provider hold is not a stall"
        now[0] = NOW + 184 * 60 + T + 60
        await wake.check()
        assert len(channel.notices) == 1, "the stall counts from the end of the hold"

        tree.publish(grandchild, last_progress_at=_iso(NOW + 230 * 60))
        now[0] = NOW + 230 * 60 + T + 60
        await wake.check()
        assert len(channel.notices) == 2
        remove_live_agent_lifecycle(grandchild / "agent_lifecycle.json")
        await wake.check()
        assert len(channel.notices) == 2, "an ended descendant does not report the same stall again"
    finally:
        tree.close()


class _FakeTimer:
    """A fake clock whose sleeps wait until the test releases them."""

    def __init__(self) -> None:
        self.now = time.time()
        self.sleeps: asyncio.Queue[asyncio.Event] = asyncio.Queue()
        self.canceled = asyncio.Event()

    def clock(self) -> float:
        return self.now

    async def sleep(self, _seconds: float) -> None:
        tick = asyncio.Event()
        self.sleeps.put_nowait(tick)
        try:
            await asyncio.wait_for(tick.wait(), hang_guard(10))
        except asyncio.CancelledError:
            self.canceled.set()
            raise

    async def next_sleep(self) -> asyncio.Event:
        return await await_or_fail(self.sleeps.get(), what="stall check")


async def _spawn_gated_child(tmp_path: Path, minutes: int, *, recorder=None) -> tuple[AgentLoop, PerActorFakeBackend, ConversationStore]:
    store = ConversationStore(tmp_path)
    call = ToolCall(
        "background-agent", "agent",
        {"prompt": "inspect", "description": "worker", "background": True},
    )
    backend = PerActorFakeBackend(
        [ScriptedTurn(tool_calls=[call])],
        {"inspect": [ScriptedTurn([TextContent("child done")])]},
        parent_prompt="start",
        gated_child_prompts={"inspect"},
        parent_waits_for_children=False,
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty(), capture_recorder=recorder)
    loop.stall_notice_minutes = minutes
    await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    await await_or_fail(backend.child_started["inspect"].wait(), what="child model call")
    return loop, backend, store


def _stalls(store: ConversationStore) -> list[dict[str, object]]:
    return [
        entry.data
        for entry in store.agent_notifications(pending_only=False)
        if entry.data.get("kind") == "child_stall"
    ]


@pytest.mark.asyncio
async def test_stalled_child_wakes_parent_and_timer_ends_with_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timer = _FakeTimer()
    monkeypatch.setattr(
        runner_module, "StallWake", partial(StallWake, clock=timer.clock, sleep=timer.sleep)
    )
    loop, backend, store = await _spawn_gated_child(tmp_path, 30)
    try:
        first = await timer.next_sleep()
        assert _stalls(store) == [], "a fresh child is not stalled"
        timer.now += 32 * 60
        first.set()
        second = await timer.next_sleep()
        stalls = _stalls(store)
        assert len(stalls) == 1, "the parent store receives one stall notice"
        stall = stalls[0]
        assert stall["status"] == "stalled" and stall["description"] == "worker"
        assert stall["stalled_seconds"] >= 31 * 60
        second.set()
        await timer.next_sleep()
        assert len(_stalls(store)) == 1, "the same stall does not repeat"

        event = StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=stall)
        rendered = _plain(render_event(event))
        assert "stall ←" in rendered and "stalled" in rendered
        assert "no progress for 31m" in rendered
        frames = await _serve_frames(event)
        assert [name for name, _fields in frames] == ["child_stall"]
        assert frames[0][1]["data"]["stalled_seconds"] == stall["stalled_seconds"]
        backend.release_children.set()
        await await_or_fail(loop._background_owner.wait(), what="background child end")
        assert timer.canceled.is_set(), "the stall timer is canceled when the child ends"
    finally:
        backend.release_children.set()
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_zero_minutes_starts_no_stall_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[object] = []
    monkeypatch.setattr(runner_module, "StallWake", lambda *args, **kwargs: started.append(args))
    loop, backend, store = await _spawn_gated_child(tmp_path, 0)
    try:
        backend.release_children.set()
        await await_or_fail(loop._background_owner.wait(), what="background child end")
        assert started == [], "stall_notice_minutes = 0 turns the notice off"
    finally:
        await loop.close()
        store.close()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_background_stall_at_receiver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.telemetry.test_capture_v2 import _capture_env
    from zeta.storage_format import advance
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.receiver.reader import iter_operations

    timer = _FakeTimer()
    monkeypatch.setattr(runner_module, 'StallWake', partial(StallWake, clock=timer.clock, sleep=timer.sleep))
    with _capture_env(tmp_path, use_default_socket=True, seed_db=lambda path: advance(path.parent.parent, expected_epoch=0)) as env:
        (env.telemetry_dir / 'home-id').write_text('a' * 32 + '\n')
        session_dir = env.home / 'sessions' / env.owner.source_session_id
        loop, backend, store = await _spawn_gated_child(session_dir, 30, recorder=env.recorder)
        try:
            first = await timer.next_sleep()
            await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            timer.now += 32 * 60
            first.set()
            second = await timer.next_sleep()
            second.set()
            await timer.next_sleep()
            notice, = _stalls(store)
            await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            stalled, = [row for row in iter_operations(env.home, env.owner) if row['operation_kind'] == 'child'
                        and any(record['subtype'] == 'stall' for record in row['records'])]
            assert stalled['terminal_kind'] == 'success'
            link, = [record['scalar'] for record in stalled['records'] if record['record_kind'] == 'link']
            assert link == {'kind': 'child', 'identity': notice['child_instance_id']}
        finally:
            backend.release_children.set()
            await loop.close()
            store.close()
