from __future__ import annotations

import asyncio
import inspect
from dataclasses import replace
from io import StringIO
from pathlib import Path
from threading import Event as ThreadEvent
from threading import Lock as ThreadLock
from threading import Thread
from types import SimpleNamespace

import pytest
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout.mouse_handlers import MouseHandlers
from prompt_toolkit.layout.screen import Screen, WritePosition
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import get_cwidth
from rich.console import Console

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from zeta.attention_decisions import DecisionItem, open_decisions
from zeta.attention_forks import create_discussion_fork, release_discussion_fork
from zeta.attention_records import AttentionStore
from zeta.attention_replies import AttentionReplies
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.project_inbox import ProjectInbox
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools.registry import ToolRegistry
from zeta.tools.resolve_attention import register_fork
from zeta.tui.agent_card import AgentNavigation
from zeta.tui.app import TUIApp
from zeta.tui.cards.decisions import DecisionsPanel
from zeta.tui.layout import status_toolbar
from zeta.tui.overlay import OverlayControl
from zeta.tui.overlay_text_field import OverlayTextField
from zeta.tui.render import format_status
from zeta.tui.slash_handlers.decisions_panel import DecisionsMixin


def _plain(lines: list[list[tuple[str, str]]]) -> str:
    return "\n".join("".join(text for _style, text in line) for line in lines)


def _session(home: Path, project_id: str):
    return SessionManager(home).create(
        provider="codex",
        model="fake",
        cwd=home,
        project_id=project_id,
        auto_project=False,
    )


def _request(opened, project_id, title, why, **kw):
    return AttentionStore(opened.store.session_dir, writer_epoch=5).request(
        session_id=opened.store.session_id,
        project_id=project_id,
        entry_id=kw.get("entry_id"),
        entry_seq=kw.get("entry_seq"),
        title=title,
        why=why,
        options=kw.get("options", ()),
    )


# -- status-bar count -------------------------------------------------------


def test_status_bar_shows_decisions_only_when_present() -> None:
    with_count = format_status("codex", "fake", "idle", decisions_count=2).plain
    assert "● 2 decisions" in with_count
    singular = format_status("codex", "fake", "idle", decisions_count=1).plain
    assert "● 1 decision" in singular
    none = format_status("codex", "fake", "idle", decisions_count=0).plain
    assert "decision" not in none


def test_status_bar_shows_main_indicator_during_discussion() -> None:
    shown = format_status("codex", "fake", "idle", main_active=True).plain
    assert "◆ main" in shown
    hidden = format_status("codex", "fake", "idle", main_active=False).plain
    assert "◆ main" not in hidden


# -- session-scoped scan ----------------------------------------------------


def _decisions_app(home: Path, opened) -> TUIApp:
    return TUIApp(
        AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="fake",
        zeta_home=home,
        console=Console(file=StringIO(), force_terminal=True),
    )


def _rendered_decisions_status(app: TUIApp) -> str:
    return "".join(text for _style, text in status_toolbar(app, 160))


async def _stop_decisions(app: TUIApp) -> None:
    stopped = app.stop_decisions_poll()
    if inspect.isawaitable(stopped):
        await asyncio.wait_for(stopped, 10)


def _resolved_event(*, child: bool = False) -> StreamEvent:
    call = ToolCall("resolve-1", "resolve_attention", {})
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "resolved"),
        data={"agent_instance_id": "child-1"} if child else {},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["dismiss", "recover_open"])
async def test_direct_tick_discards_scan_delivered_before_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    import zeta.tui.slash_handlers.decisions_panel as panel_module

    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(_session, tmp_path, project.project_id)
    record = await asyncio.to_thread(
        _request, current, project.project_id, "Current", "This one."
    )
    app = _decisions_app(tmp_path, current)
    scan_ready = asyncio.Event()
    direct_started = asyncio.Event()
    held_delivery = []
    hold_delivery = True
    read_calls = 0
    loop = asyncio.get_running_loop()
    real_call_soon_threadsafe = loop.call_soon_threadsafe
    real_read = app._read_decisions

    async def wrapped_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        if read_calls == 2:
            direct_started.set()
        return await real_read(*args, **kwargs)

    async def release_delivery() -> None:
        nonlocal hold_delivery
        hold_delivery = False
        callback, args = held_delivery.pop()
        real_call_soon_threadsafe(callback, *args)

    app._read_decisions = wrapped_read

    def hold_first_delivery(callback, *args):
        if callback is panel_module._deliver_decisions_scan and hold_delivery:
            held_delivery.append((callback, args))
            real_call_soon_threadsafe(scan_ready.set)
            return
        real_call_soon_threadsafe(callback, *args)

    monkeypatch.setattr(loop, "call_soon_threadsafe", hold_first_delivery)
    try:
        app.start_decisions_poll()
        await await_or_fail(scan_ready.wait(), what="completed old decision scan")
        if mutation == "dismiss":
            await asyncio.to_thread(
                AttentionReplies(tmp_path, current.store.session_id).resolve_local,
                record.id,
                "done",
            )
            direct_tick = asyncio.create_task(app._decisions_tick())
        else:
            session = app._make_session()
            app._active_session = session
            app._install_full_screen_layout(session)

            def prepare_recovery() -> None:
                replies = AttentionReplies(tmp_path, current.store.session_id)
                with replies._operation():
                    replies._prepare_locked(
                        [(record.id, "done")],
                        from_session=current.store.session_id,
                    )

            await asyncio.to_thread(prepare_recovery)
            direct_tick = asyncio.create_task(app._open_decisions_panel())
        await await_or_fail(direct_started.wait(), what="direct decision tick")
        await release_delivery()
        await await_or_fail(direct_tick, what="direct decision refresh")
        assert app.decisions_count == 0
        assert "● " not in _rendered_decisions_status(app)
    finally:
        if held_delivery:
            await release_delivery()
        await _stop_decisions(app)
        await app.close()
        current.store.close()


@pytest.mark.asyncio
async def test_decisions_tick_counts_project_while_viewing_agent(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(lambda: _session(tmp_path, project.project_id))
    other = await asyncio.to_thread(lambda: _session(tmp_path, project.project_id))
    await asyncio.to_thread(_request, current, project.project_id, "Current", "This one.")
    await asyncio.to_thread(_request, other, project.project_id, "Other", "Not this one.")

    app = _decisions_app(tmp_path, current)
    child = ConversationStore(current.store.session_dir / "agents", session_id="child")
    app._agent_navigation.current_path = child.session_dir
    await app._decisions_tick()

    assert app.decisions_count == 2

    await app.close()
    child.close()
    current.store.close()
    other.store.close()


@pytest.mark.asyncio
async def test_decisions_poll_reads_no_records_while_the_home_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import time

    import zeta.tui.slash_handlers.decisions_panel as panel_module

    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(_session, tmp_path, project.project_id)
    other = await asyncio.to_thread(_session, tmp_path, project.project_id)
    await asyncio.to_thread(_request, current, project.project_id, "Current", "This one.")
    await asyncio.to_thread(_request, other, project.project_id, "Other", "That one.")
    app = _decisions_app(tmp_path, current)
    # Age every stamp past the racy window, as on a home that sat idle.
    aged = time.time_ns() - 10 * 10**9
    for path in (tmp_path, *tmp_path.rglob("*")):
        os.utime(path, ns=(aged, aged), follow_symlinks=False)
    reads = 0
    real_state = AttentionStore.record_state

    def counted_state(self, attention_id):
        nonlocal reads
        reads += 1
        return real_state(self, attention_id)

    ticks: list[int] = []
    polled = asyncio.Event()
    real_tick = app._decisions_tick

    async def counted_tick(*args, **kwargs):
        await real_tick(*args, **kwargs)
        ticks.append(reads)
        if len(ticks) >= 6:
            polled.set()

    monkeypatch.setattr(AttentionStore, "record_state", counted_state)
    app._decisions_tick = counted_tick
    # test-contract: seam poll cadence is shortened; the gate and its stamps are unchanged
    monkeypatch.setattr(panel_module, "_POLL_INTERVAL", 0.01)
    try:
        app.start_decisions_poll()
        await await_or_fail(polled.wait(), what="six decision polls")
        assert app.decisions_count == 2
        assert ticks[0] > 0
        assert ticks[-1] == ticks[0], f"polls re-read records: {ticks}"
    finally:
        await _stop_decisions(app)
        await app.close()
        current.store.close()
        other.store.close()


@pytest.mark.asyncio
async def test_decisions_tick_clears_after_resolve_attention(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(lambda: _session(tmp_path, project.project_id))
    anchor = current.store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("Need a choice")])
    )
    record = await asyncio.to_thread(
        _request,
        current,
        project.project_id,
        "Current",
        "This one.",
        entry_id=anchor.id,
        entry_seq=anchor.seq,
    )
    app = _decisions_app(tmp_path, current)
    await app._decisions_tick()
    assert app.decisions_count == 1

    fork_id = await asyncio.to_thread(
        lambda: create_discussion_fork(tmp_path, current.store.session_id, record.id)
    )
    fork = (await asyncio.to_thread(manager.open, fork_id))
    registry = ToolRegistry(
        tmp_path,
        session_store=fork.store,
        skill_catalog=SkillCatalog.empty(),
        project_id=project.project_id,
        project_registry=manager.project_registry,
        tool_allow=fork.metadata.tool_allow,
    )
    register_fork(registry)
    result = await registry.definitions_by_name["resolve_attention"].handler(
        {"decision": "Use SQLite."}
    )
    assert result["isError"] is False

    refreshed = asyncio.Event()
    app._invalidate_prompt = lambda: (
        refreshed.set() if "● " not in _rendered_decisions_status(app) else None
    )
    app._handle_background_event_now(_resolved_event(child=True))
    await await_or_fail(refreshed.wait(), what="child resolution decision refresh")
    assert app.decisions_count == 0
    assert "● " not in _rendered_decisions_status(app)

    await registry.close()
    fork.store.close()
    await app.close()
    current.store.close()


@pytest.mark.asyncio
async def test_resolve_attention_event_refreshes_rendered_count_immediately(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(_session, tmp_path, project.project_id)
    record = await asyncio.to_thread(
        _request, current, project.project_id, "Current", "This one."
    )
    app = _decisions_app(tmp_path, current)
    refreshed = asyncio.Event()
    try:
        await app._decisions_tick()
        assert "1 decision" in _rendered_decisions_status(app)
        app._invalidate_prompt = lambda: (
            refreshed.set() if "● " not in _rendered_decisions_status(app) else None
        )
        result = await app.loop.tool_registry.definitions_by_name[
            "resolve_attention"
        ].handler({"attention_id": record.id, "decision": "done"})
        assert result["isError"] is False

        app._handle_tool_event(_resolved_event())
        try:
            await asyncio.wait_for(refreshed.wait(), 10)
        except TimeoutError:
            pass

        assert "● " not in _rendered_decisions_status(app)
    finally:
        await _stop_decisions(app)
        await app.close()
        current.store.close()


@pytest.mark.asyncio
async def test_failed_decisions_poll_restarts_and_renders_later_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.attention_decisions as decisions_module
    import zeta.tui.slash_handlers.decisions_panel as panel_module

    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(_session, tmp_path, project.project_id)
    record = await asyncio.to_thread(
        _request, current, project.project_id, "Current", "This one."
    )
    app = _decisions_app(tmp_path, current)
    real_open = decisions_module.open_decisions
    failed = asyncio.Event()
    recovered = asyncio.Event()
    unavailable = asyncio.Event()
    release_failure = ThreadEvent()
    calls = 0
    loop = asyncio.get_running_loop()

    def flaky_open(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= (panel_module._SCAN_RETRY_LIMIT + 1) ** 2:
            if calls == 1:
                loop.call_soon_threadsafe(failed.set)
                release_failure.wait(timeout=10)
            raise ValueError("bad projection")
        return real_open(*args, **kwargs)

    try:
        await app._decisions_tick()
        assert "1 decision" in _rendered_decisions_status(app)
        app._invalidate_prompt = lambda: (
            unavailable.set()
            if app.decisions_error is not None
            else recovered.set()
        )
        monkeypatch.setattr(decisions_module, "open_decisions", flaky_open)
        # test-contract: seam backoff is shortened; the toolbar render is unchanged
        monkeypatch.setattr(panel_module, "_SCAN_RETRY_BASE", 0, raising=False)
        app.start_decisions_poll()
        await await_or_fail(failed.wait(), what="failing decision poll")
        await asyncio.to_thread(
            AttentionReplies(tmp_path, current.store.session_id).resolve_local,
            record.id,
            "done",
        )
        release_failure.set()
        await await_or_fail(unavailable.wait(), what="persistent decision projection failure")
        assert "decisions unavailable: bad projection" in _rendered_decisions_status(app)
        monkeypatch.setattr(decisions_module, "open_decisions", real_open)
        await app._decisions_tick()
        assert "● " not in _rendered_decisions_status(app)
    finally:
        release_failure.set()
        await _stop_decisions(app)
        await app.close()
        current.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["success", "changed_after_scan", "failure_recovery", "stop_during_scan", "duplicate_refresh"],
)
async def test_decisions_refresh_table_renders_current_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    import threading

    import zeta.attention_decisions as decisions_module
    import zeta.tui.slash_handlers.decisions_panel as panel_module

    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(_session, tmp_path, project.project_id)
    records = [
        await asyncio.to_thread(
            _request, current, project.project_id, f"Choice {index}", "This one."
        )
        for index in range(2)
    ]
    replies = AttentionReplies(tmp_path, current.store.session_id)
    await asyncio.to_thread(replies.stage, records[0].id, "first")
    await asyncio.to_thread(replies.stage, records[1].id, "second")
    app = _decisions_app(tmp_path, current)
    entered = ThreadEvent()
    release = ThreadEvent()
    real_open = decisions_module.open_decisions
    try:
        if case == "changed_after_scan":
            loop = asyncio.get_running_loop()
            work = loop.create_future()
            work.set_result(real_open(tmp_path, current.store.session_id))
            app._decisions_scan_owner._work = (work, 1)
            app.request_decisions_refresh()
            task = app._decisions_scan_task
            assert task is not None
            task.cancel()
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="reap fork publication")
            broken = current.store.session_dir / "attention" / f"{records[0].id}.json"
            broken.write_bytes(b'{"why":"cut off"')
            expected = (1, 1, "● 0 open, 1 staged")
        elif case == "failure_recovery":
            calls = 0

            def flaky_open(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError("projection failed")
                return real_open(*args, **kwargs)

            monkeypatch.setattr(decisions_module, "open_decisions", flaky_open)
            # test-contract: seam backoff is shortened for deterministic retry coverage.
            monkeypatch.setattr(panel_module, "_SCAN_RETRY_BASE", 0, raising=False)
            expected = (2, 2, "● 0 open, 2 staged")
        elif case == "stop_during_scan":
            def blocked_open(*args, **kwargs):
                entered.set()
                release.wait(timeout=10)
                return real_open(*args, **kwargs)

            monkeypatch.setattr(decisions_module, "open_decisions", blocked_open)
            app.start_decisions_poll()
            await await_or_fail(asyncio.to_thread(entered.wait), what="started decision scan")
            await _stop_decisions(app)
            release.set()
            expected = (0, 0, None)
        elif case == "duplicate_refresh":
            app.request_decisions_refresh()
            task = app._decisions_scan_task
            assert task is not None
            app.request_decisions_refresh()
            task.cancel()
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="reap fork publication")
            expected = (2, 2, "● 0 open, 2 staged")
        else:
            loop_thread = threading.current_thread()
            loop_fs_calls = []
            decisions_dir = current.store.session_dir / "attention"
            real_iterdir = Path.iterdir
            real_stat = Path.stat

            def is_decisions_path(path):
                return path == decisions_dir or decisions_dir in path.parents

            def loop_safe_iterdir(path):
                if threading.current_thread() is loop_thread and is_decisions_path(path):
                    loop_fs_calls.append("iterdir")
                return real_iterdir(path)

            def loop_safe_stat(path, *args, **kwargs):
                if threading.current_thread() is loop_thread and is_decisions_path(path):
                    loop_fs_calls.append("stat")
                return real_stat(path, *args, **kwargs)

            monkeypatch.setattr(Path, "iterdir", loop_safe_iterdir)
            monkeypatch.setattr(Path, "stat", loop_safe_stat)
            scan_threads = []
            staged_threads = []
            real_staged = AttentionReplies.staged

            def record_scan_thread(*args, **kwargs):
                scan_threads.append(threading.current_thread())
                return real_open(*args, **kwargs)

            def record_staged_thread(self):
                staged_threads.append(threading.current_thread())
                return real_staged(self)

            monkeypatch.setattr(decisions_module, "open_decisions", record_scan_thread)
            monkeypatch.setattr(AttentionReplies, "staged", record_staged_thread)
            expected = (2, 2, "● 0 open, 2 staged")

        if case != "stop_during_scan":
            if case == "failure_recovery":
                with pytest.raises(RuntimeError, match="projection failed"):
                    await app._decisions_tick()
                monkeypatch.setattr(decisions_module, "open_decisions", real_open)
                await app._decisions_tick()
            else:
                await app._decisions_tick()
        if case == "success":
            # test-contract: this assertion is the loop-filesystem guard.
            assert loop_fs_calls == [], loop_fs_calls
            assert scan_threads and all(thread is not loop_thread for thread in scan_threads)
            assert staged_threads and all(thread is not loop_thread for thread in staged_threads)
        assert (app.decisions_count, app.decisions_staged_count) == expected[:2]
        rendered = _rendered_decisions_status(app)
        assert (expected[2] in rendered) if expected[2] else ("●" not in rendered)
    finally:
        release.set()
        await _stop_decisions(app)
        await app.close()
        current.store.close()


@pytest.mark.asyncio
async def test_hung_decisions_scan_stays_single_flight_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.attention_decisions as decisions_module
    import zeta.tui.slash_handlers.decisions_panel as panel_module

    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(_session, tmp_path, project.project_id)
    await asyncio.to_thread(_request, current, project.project_id, "Current", "This one.")
    app = _decisions_app(tmp_path, current)
    real_open = decisions_module.open_decisions
    entered = asyncio.Event()
    release = ThreadEvent()
    unavailable = asyncio.Event()
    recovered = asyncio.Event()
    calls = 0
    active = 0
    max_active = 0
    counter_lock = ThreadLock()
    loop = asyncio.get_running_loop()

    def hung_open(*args, **kwargs):
        nonlocal calls, active, max_active
        with counter_lock:
            calls += 1
            active += 1
            max_active = max(max_active, active)
        try:
            loop.call_soon_threadsafe(entered.set)
            release.wait(timeout=10)
            return real_open(*args, **kwargs)
        finally:
            with counter_lock:
                active -= 1

    try:
        await app._decisions_tick()
        assert "1 decision" in _rendered_decisions_status(app)
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        app._invalidate_prompt = lambda: (
            unavailable.set() if app.decisions_error is not None else recovered.set()
        )
        monkeypatch.setattr(decisions_module, "open_decisions", hung_open)
        # test-contract: seam timeout is shortened; the toolbar render is unchanged
        real_scan_timeout = panel_module._SCAN_TIMEOUT
        monkeypatch.setattr(panel_module, "_SCAN_TIMEOUT", 0.01, raising=False)
        app.start_decisions_poll()
        await await_or_fail(entered.wait(), what="started decision scan")
        # The poll tick passed the shortened timeout to its read before the scan
        # started, so it alone times out on the hung scan. Restore the seam now: a
        # panel-open read that captured 0.01 s would outlive the release and apply
        # it to every fresh scan it starts, flipping a recovered status back.
        # test-contract: seam restored so every later read uses the real timeout
        monkeypatch.setattr(panel_module, "_SCAN_TIMEOUT", real_scan_timeout)
        for _ in range(50):
            app._handle_tool_event(_resolved_event())
            app.close_decisions_panel()
            app.open_decisions_panel()
        await await_or_fail(unavailable.wait(), what="timed-out decision scan")

        rendered = _rendered_decisions_status(app)
        assert calls == 1
        assert "decisions unavailable: TimeoutError" in rendered and "1 decision" not in rendered

        recovered.clear()
        release.set()
        await await_or_fail(recovered.wait(), what="late decision scan recovery")
        # a panel open that arrives after the shared scan ends may start a new scan;
        # the invariant is that scans never overlap.
        assert max_active == 1
        assert "1 decision" in _rendered_decisions_status(app)
    finally:
        release.set()
        await _stop_decisions(app)
        await app.close()
        current.store.close()


@pytest.mark.asyncio
async def test_stopping_decisions_scan_drains_owner_without_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.attention_decisions as decisions_module

    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(_session, tmp_path, project.project_id)
    app = _decisions_app(tmp_path, current)
    entered = asyncio.Event()
    release = ThreadEvent()
    loop = asyncio.get_running_loop()

    def hung_open(*_args, **_kwargs):
        loop.call_soon_threadsafe(entered.set)
        release.wait(timeout=10)
        return ()

    monkeypatch.setattr(decisions_module, "open_decisions", hung_open)
    try:
        app.start_decisions_poll()
        await await_or_fail(entered.wait(), what="started decision scan")
        await _stop_decisions(app)
        live = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task()
            and not task.done()
            and "decisions" in repr(task.get_coro())
        ]
        rendered = _rendered_decisions_status(app)
        assert not live and "decisions unavailable" not in rendered
    finally:
        release.set()
        await _stop_decisions(app)
        await app.close()
        current.store.close()


def test_stuck_decisions_scan_does_not_block_asyncio_run_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.attention_decisions as decisions_module

    entered = ThreadEvent()
    release = ThreadEvent()
    finished = ThreadEvent()
    errors: list[Exception] = []
    manager = SessionManager(tmp_path)
    project = manager.project_registry.create_project("alpha", "git")
    current = _session(tmp_path, project.project_id)
    app = _decisions_app(tmp_path, current)

    def hung_open(*_args, **_kwargs):
        entered.set()
        assert release.wait(timeout=10), "test did not release held decision scan"
        return ()

    async def run_tui_lifecycle() -> None:
        try:
            app.start_decisions_poll()
            async with asyncio.timeout(10):
                while not entered.is_set():
                    await asyncio.sleep(0)
            await app.stop_decisions_poll()
        finally:
            await app.close()
            current.store.close()

    def run() -> None:
        try:
            asyncio.run(run_tui_lifecycle())
        except Exception as exc:  # noqa: BLE001 - surfaced in the parent assertion
            errors.append(exc)
        finally:
            finished.set()

    monkeypatch.setattr(decisions_module, "open_decisions", hung_open)
    thread = Thread(target=run, name="test-tui-lifecycle")
    thread.start()
    try:
        assert entered.wait(timeout=5), f"decision scan did not start: {errors!r}"
        assert finished.wait(timeout=5), "asyncio.run() waited for the held decision scan"
        assert not release.is_set() and not errors
    finally:
        release.set()
        thread.join(timeout=5)


@pytest.mark.asyncio
async def test_decisions_slash_labels_project_queue_owners(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    current = await asyncio.to_thread(_session, tmp_path, project.project_id)
    other = await asyncio.to_thread(_session, tmp_path, project.project_id)
    await asyncio.to_thread(
        _request, current, project.project_id, "Current", "This one."
    )
    await asyncio.to_thread(
        _request, other, project.project_id, "Other", "Not this one."
    )

    app = _decisions_app(tmp_path, current)
    try:
        output = await app.slash_decisions("")
        assert "Current" in output
        assert "Other" in output
        assert current.store.session_id[:8] in output
        assert other.store.session_id[:8] in output
    finally:
        await app.close()
        await asyncio.to_thread(current.store.close)
        await asyncio.to_thread(other.store.close)


def test_discussion_fork_decisions_use_source_session(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = manager.project_registry.create_project("alpha", "git")
    source = _session(tmp_path, project.project_id)
    other = _session(tmp_path, project.project_id)
    record = _request(source, project.project_id, "Source", "Discuss this.")
    other_record = _request(other, project.project_id, "Other", "Another owner.")
    app = SimpleNamespace(
        _fork_context=SimpleNamespace(source_session_id=source.store.session_id),
        loop=SimpleNamespace(store=SimpleNamespace(session_id="fork")),
    )
    session_id = DecisionsMixin._decisions_session_id.fget(app)
    assert session_id == source.store.session_id
    assert {item.record.title for item in open_decisions(tmp_path, session_id)} == {
        record.title, other_record.title
    }
    source.store.close()
    other.store.close()


# -- popup rendering --------------------------------------------------------


def _item(
    session_id: str, title: str, why: str, options=(), recommendation=None, default=None
) -> DecisionItem:
    from zeta.attention_records import AttentionRecord

    record = AttentionRecord(
        id="a" * 32,
        created_at="2026-01-01T00:00:00Z",
        session_id=session_id,
        project_id="p",
        entry_id=None,
        entry_seq=None,
        lane="orchestrator",
        title=title,
        why=why,
        options=tuple(options),
        recommendation=recommendation,
        status="open",
        default=default,
    )
    return DecisionItem(session_id, "p", "proj", record)


def test_decisions_popup_lists_items_and_offers_options() -> None:
    panel = DecisionsPanel(OverlayTextField("DECISIONS_ANSWER"))
    one = _item("1" * 32, "Pick DB", "Choose a durable store.", ["SQLite", "Postgres"])
    two = _item("2" * 32, "Pick region", "Where to deploy the worker.")
    # Distinct ids so selection is stable.
    two = DecisionItem(two.session_id, "p", "proj", replace(two.record, id="b" * 32))
    panel.set_items([one, two])
    text = _plain(panel.render_lines())
    assert "Pick DB" in text
    assert "Pick region" in text
    assert "1. SQLite" in text
    assert "2. Postgres" in text
    assert panel.pick_option(1) == "SQLite"
    assert panel.pick_option(9) is None


def test_decisions_popup_accepts_fragments_with_mouse_handlers() -> None:
    panel = DecisionsPanel(OverlayTextField("DECISIONS_ANSWER"))
    panel.set_items(
        [
            _item(
                "1" * 32,
                "Pick DB",
                "Choose a durable store.",
                ["SQLite", "Postgres"],
            )
        ]
    )
    lines = panel.render_lines()
    style, text = lines[2][0]
    lines[2][0] = (style, text, lambda mouse_event: None)
    control = OverlayControl()
    control.set_lines(lines)

    assert control.preferred_width(120) > 0
    content = control.create_content(width=72, height=10)
    assert content.line_count == 10


def test_decisions_popup_answer_mode_captures_text() -> None:
    panel = DecisionsPanel(OverlayTextField("DECISIONS_ANSWER"))
    panel.set_items([_item("1" * 32, "Pick DB", "Choose.")])
    assert panel.enter_answer() is True
    assert panel.mode == "answer"
    panel.answer_field.set_text("use sqlite")
    assert "use sqlite" in _plain(panel.render_lines())
    panel.exit_answer()
    assert panel.mode == "list"


# -- quick answer delivery --------------------------------------------------


def test_quick_answer_delivers_to_asking_session_and_closes(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = manager.project_registry.create_project("alpha", "git")
    asker = _session(tmp_path, project.project_id)
    answerer = _session(tmp_path, project.project_id)
    record = _request(asker, project.project_id, "Pick DB", "Choose one.")

    outcome = AttentionReplies(tmp_path, asker.store.session_id).reply(
        record.id, "Use SQLite.", from_session=answerer.store.session_id
    )
    assert not outcome.already_resolved
    assert outcome.items[0].message_id is not None

    inbox = ProjectInbox(manager.project_registry, sessions_root=tmp_path / "sessions")
    new = inbox.new_ids(project.project_id, session_id=asker.store.session_id)
    assert new == (outcome.items[0].message_id,)
    message = inbox.claim(
        project.project_id, outcome.items[0].message_id, asker.store.session_id
    )
    assert "Use SQLite." in message["body"]
    assert AttentionStore(asker.store.session_dir, writer_epoch=5).get(record.id).status == "resolved"

    # A repeat is idempotent and reports the prior delivery.
    again = AttentionReplies(tmp_path, asker.store.session_id).reply(
        record.id, "Use SQLite.", from_session=answerer.store.session_id
    )
    assert again.already_resolved

    asker.store.close()
    answerer.store.close()


# -- discussion fork in the agent view -------------------------------------


def test_fork_context_adds_main_and_relabels_root(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = manager.project_registry.create_project("alpha", "git")
    asker = _session(tmp_path, project.project_id)
    anchor = asker.store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("Need a choice")])
    )
    record = _request(
        asker,
        project.project_id,
        "Pick DB",
        "Choose one.",
        entry_id=anchor.id,
        entry_seq=anchor.seq,
    )
    fork_id = create_discussion_fork(tmp_path, asker.store.session_id, record.id)
    fork = manager.open(fork_id)
    try:
        nav = AgentNavigation(fork.store)
        returned: list[bool] = []
        nav.set_fork_context(
            title=record.title,
            main_path=asker.store.session_dir,
            on_return=lambda: returned.append(True),
        )
        labels = [entry.label for entry in nav.entries]
        assert f"discussion: {record.title}" in labels
        assert "(main)" in labels

        # Selecting (main) returns to the orchestrator; esc-style exit does not.
        main_index = labels.index("(main)")
        nav.selected_index = main_index
        nav.open_selected()
        assert returned == [True]

        nav.exit_navigation()
        assert returned == [True]  # exit/esc never triggers a return
    finally:
        fork.store.close()
        asker.store.close()


def test_return_without_decision_unbinds_so_item_can_be_rediscussed(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    project = manager.project_registry.create_project("alpha", "git")
    asker = _session(tmp_path, project.project_id)
    anchor = asker.store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("Need a choice")])
    )
    record = _request(
        asker,
        project.project_id,
        "Pick DB",
        "Choose one.",
        entry_id=anchor.id,
        entry_seq=anchor.seq,
    )
    fork_id = create_discussion_fork(tmp_path, asker.store.session_id, record.id)
    assert (
        AttentionStore(asker.store.session_dir, writer_epoch=5).get(record.id).fork_session_id
        == fork_id
    )

    source = release_discussion_fork(tmp_path, fork_id)
    assert source == asker.store.session_id
    # Open item: the binding is cleared so a fresh fork starts next time.
    assert (
        AttentionStore(asker.store.session_dir, writer_epoch=5).get(record.id).fork_session_id is None
    )
    new_fork = create_discussion_fork(tmp_path, asker.store.session_id, record.id)
    assert new_fork != fork_id
    asker.store.close()


def test_return_after_decision_keeps_resolved_binding(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = manager.project_registry.create_project("alpha", "git")
    asker = _session(tmp_path, project.project_id)
    anchor = asker.store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("Need a choice")])
    )
    record = _request(
        asker,
        project.project_id,
        "Pick DB",
        "Choose one.",
        entry_id=anchor.id,
        entry_seq=anchor.seq,
    )
    fork_id = create_discussion_fork(tmp_path, asker.store.session_id, record.id)
    AttentionReplies(tmp_path, asker.store.session_id).reply(
        record.id, "Use SQLite.", from_session=fork_id
    )
    source = release_discussion_fork(tmp_path, fork_id)
    assert source == asker.store.session_id
    resolved = AttentionStore(asker.store.session_dir, writer_epoch=5).get(record.id)
    assert resolved.status == "resolved"
    assert resolved.fork_session_id == fork_id  # binding kept for a closed item
    asker.store.close()


# -- removal ----------------------------------------------------------------


def test_zeta_panel_command_is_removed(monkeypatch, tmp_path: Path) -> None:
    from zeta.cli.main import main as cli_main

    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        cli_main(["panel"])
    assert exc.value.code != 0

    import zeta

    assert not (Path(zeta.__file__).parent / "attention_panel.py").exists()
    assert not (Path(zeta.__file__).parent / "cli" / "panel.py").exists()


class _FixedSizeOutput(DummyOutput):
    def __init__(self, width: int, height: int) -> None:
        self._size = Size(rows=height, columns=width)

    def get_size(self) -> Size:
        return self._size


def _screen_text(screen: Screen, width: int, height: int) -> str:
    return "\n".join(
        "".join(screen.data_buffer[y][x].char for x in range(width))
        for y in range(height)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("width", "height"), [(80, 24), (200, 50)])
async def test_decisions_overflow_indicator_uses_real_float_render(
    tmp_path: Path, width: int, height: int
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    try:
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        why = (
            "\n".join(
                f"why paragraph {index} has useful context " + "useful context " * 12
                for index in range(17)
            )
            + "\ntail-marker"
        )
        item = _item(
            "1" * 32,
            "Which deployment should we use?",
            why,
            options=[
                "first option with enough detail to wrap",
                "second option with enough detail to wrap",
                "third option with enough detail to wrap",
            ],
            default=0,
        )
        await app._open_decisions_panel()
        app._decisions_panel.set_items([item])
        app._refresh_decisions_panel()

        async def render() -> tuple[Screen, MouseHandlers]:
            session.app.output = _FixedSizeOutput(width, height)
            screen = Screen()
            handlers = MouseHandlers()
            session.layout.update_parents_relations()
            with set_app(session.app):
                session.layout.container.write_to_screen(
                    screen,
                    handlers,
                    WritePosition(0, 0, width, height),
                    "",
                    False,
                    None,
                )
                screen.draw_all_floats()
            return screen, handlers

        def press(key: str) -> None:
            with set_app(session.app):
                session.app.key_processor.feed(KeyPress(key))
                session.app.key_processor.process_keys()

        first_screen, _ = await render()
        first = _screen_text(first_screen, width, height)
        assert "↓ more · pgdn" in first
        # the ask, options, and default show before the long context
        assert "third option" in first and "Default:" in first
        assert first.index("Default:") < first.index("Why:")
        for _ in range(20):
            press(Keys.PageDown)
        bottom_screen, _ = await render()
        bottom = _screen_text(bottom_screen, width, height)
        assert "tail-marker" in bottom
        assert "↓ more · pgdn" not in bottom
        assert "↑ more · pgup" in bottom

        offset_at_bottom = app._decisions_panel_control.offset
        press(Keys.PageUp)
        assert app._decisions_panel_control.offset < offset_at_bottom
        press(Keys.PageDown)
        assert app._decisions_panel_control.offset == offset_at_bottom

        # The answer input owns focus, but page keys must still scroll the popup.
        press("a")
        assert app._decisions_panel.mode == "answer"
        app._decisions_panel_control.top()
        for _ in range(20):
            press(Keys.PageDown)
        answer_bottom_screen, _ = await render()
        answer_bottom = _screen_text(answer_bottom_screen, width, height)
        assert "tail-marker" in answer_bottom
        assert "↑ more · pgup" in answer_bottom
        answer_offset = app._decisions_panel_control.offset
        press("x")
        assert app._decisions_panel_control.offset == answer_offset

        # The rendered popup installs the wheel handler in MouseHandlers.
        press(Keys.Escape)
        app._decisions_panel_control.top()
        initial_screen, handlers = await render()
        initial = _screen_text(initial_screen, width, height)
        assert "↓ more · pgdn" in initial
        wheel_event = MouseEvent(
            position=Point(0, 0),
            event_type=MouseEventType.SCROLL_DOWN,
            button=MouseButton.NONE,
            modifiers=frozenset(),
        )
        wheel_handler = None
        with set_app(session.app):
            for row in range(height):
                for column in range(width):
                    candidate = handlers.mouse_handlers[row][column]
                    if candidate is None:
                        continue
                    wheel_event.position = Point(column, row)
                    candidate(wheel_event)
                    if app._decisions_panel_control.offset > 0:
                        wheel_handler = candidate
                        break
                if wheel_handler is not None:
                    break
            assert wheel_handler is not None
            for _ in range(30):
                wheel_handler(wheel_event)
        wheel_screen, _ = await render()
        wheel_text = _screen_text(wheel_screen, width, height)
        assert "tail-marker" in wheel_text
        assert "↑ more · pgup" in wheel_text

        press(Keys.PageUp)
        assert (
            app._decisions_panel_control.offset
            < app._decisions_panel_control._max_offset()
        )
        second = _item("2" * 32, "Other decision", "short", ["Keep"])
        app._decisions_panel.set_items([second])
        app._refresh_decisions_panel()
        assert app._decisions_panel_control.offset == 0
    finally:
        await app.close()


def test_decisions_short_detail_has_no_overflow_indicator() -> None:
    panel = DecisionsPanel(OverlayTextField("DECISIONS_ANSWER"))
    panel.set_items([_item("1" * 32, "Short", "Why", ["One"])])
    control = OverlayControl()
    control.set_lines(panel.render_lines())
    content = control.create_content(width=80, height=24)
    text = "\\n".join(
        "".join(fragment[1] for fragment in content.get_line(i))
        for i in range(content.line_count)
    )
    assert "more" not in text


def test_decisions_wraps_wide_unbroken_tokens_by_cells() -> None:
    panel = DecisionsPanel(OverlayTextField("DECISIONS_ANSWER"))
    panel.set_items([_item("1" * 32, "界界界界界界界界", "Why")])
    lines = panel.render_lines()
    question = [line for line in lines if "界" in _plain([line])]
    assert question
    assert all(
        sum(max(0, get_cwidth(c)) for c in _plain([line])) <= 66 for line in question
    )


def test_decisions_detail_keeps_full_text_and_default() -> None:
    panel = DecisionsPanel(OverlayTextField("DECISIONS_ANSWER"))
    panel.set_items(
        [
            _item(
                "1" * 32,
                "A very long decision title that must remain readable in the detail view",
                "A long explanation that should wrap across multiple rows instead of being truncated.",
                ["The first option has enough text to wrap too."],
                recommendation="Prefer the first option because it is safer.",
                default=0,
            )
        ]
    )
    text = _plain(panel.render_lines())
    assert "A very long decision title that must remain readable" in text
    assert "truncated" in text
    assert "Default: 1. The first option" in text
    assert "Recommendation: Prefer the first option" in text, "advice stays advice, never a default"
    assert text.index("Options") < text.index("Default:") < text.index("Recommendation:") < text.index("Why:")


@pytest.mark.platform
@pytest.mark.asyncio
async def test_discussion_fork_retries_the_same_fixed_id_off_loop(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    from zeta import attention_forks
    from zeta.core import session_publication as publication

    manager = await asyncio.to_thread(SessionManager, tmp_path)

    def prepare():
        project = manager.project_registry.create_project("alpha", "git")
        asker = _session(tmp_path, project.project_id)
        try:
            anchor = asker.store.append_message(Message(MessageRole.ASSISTANT, [TextContent("Choose")]))
            record = _request(asker, project.project_id, "Choice", "Pick one", entry_id=anchor.id, entry_seq=anchor.seq)
            return asker.store.session_id, record.id
        finally:
            asker.store.close()

    source_id, attention_id = await asyncio.to_thread(prepare)
    fixed = "23" * 16
    monkeypatch.setattr(attention_forks, "uuid4", lambda: SimpleNamespace(hex=fixed))
    blocked = threading.Event()
    original = publication.try_owned_publication_attempt

    def attempt(*args, **kwargs):
        result = original(*args, **kwargs)
        assert args[2] == fixed and kwargs["stripe_ids"] == (source_id,)
        if result is None:
            blocked.set()
        return result

    owner = await asyncio.to_thread(publication.owned_publication_attempt, tmp_path, manager._storage_lease, fixed)
    monkeypatch.setattr(publication, "try_owned_publication_attempt", attempt)
    task = asyncio.create_task(attention_forks.create_discussion_fork_async(tmp_path, source_id, attention_id))
    try:
        assert await asyncio.to_thread(blocked.wait, hang_guard(10))
        assert not task.done()
        assert not (manager.sessions_dir / fixed).exists()
        owner.close()
        assert await await_or_fail(task, what="publish fixed-id fork") == fixed
        bound = await asyncio.to_thread(AttentionStore(manager.sessions_dir / source_id, writer_epoch=manager.observed_storage_epoch).get, attention_id)
        assert bound.fork_session_id == fixed
    finally:
        owner.close()
        task.cancel()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="reap fork publication")
