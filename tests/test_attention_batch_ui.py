from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout.mouse_handlers import MouseHandlers
from prompt_toolkit.layout.screen import Screen, WritePosition
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, close_owned_app, owned_app
from zeta.attention_decisions import open_decisions
from zeta.attention_records import AttentionStore
from zeta.attention_replies import AttentionReplies
from zeta.core.session import SessionManager
from zeta.project_inbox import ProjectInbox
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp


def _session(home: Path, project_id: str):
    return SessionManager(home).create(
        provider="codex",
        model="fake",
        cwd=home,
        project_id=project_id,
        auto_project=False,
    )


def _install_poll_watcher(app) -> tuple[list[int], asyncio.Event]:
    """Record the supervisor's wake-driven inbox polls on this app's loop.

    The minimal TUI loops here carry no project to scan, so a wake is the
    observable the user sees: the publication reached the owner's poller.
    """
    wakes: list[int] = []
    wake_event = asyncio.Event()

    async def record_poll() -> None:
        wakes.append(1)
        wake_event.set()

    # test-contract: seam count the supervisor's wake-driven inbox poll
    app.loop._poll_project_inbox_once = record_poll
    # a real owner is mid-turn when the publication arrives, so the
    # idle tick is suppressed and only the wake polls; the count then fails if
    # the wake is removed and never flakes from a stray tick.
    app.loop._turn_active = True
    return wakes, wake_event


def _request(opened, project_id: str, title: str, *, kind: str = "decision"):
    return AttentionStore(opened.store.session_dir, writer_epoch=5).request(
        session_id=opened.store.session_id,
        project_id=project_id,
        entry_id=None,
        entry_seq=None,
        title=title,
        why="choose",
        options=("yes",) if kind == "decision" else (),
        kind=kind,
    )


def _records(owner, project_id: str):
    return [_request(owner, project_id, f"Pick {index}") for index in range(3)]


def _wait_for_records(home: Path, session_id: str, record_ids: set[str]) -> None:
    store = AttentionStore(home / "sessions" / session_id, writer_epoch=5)
    deadline = time.monotonic() + 9
    while time.monotonic() < deadline:
        try:
            resolved = all(
                store.get(record_id).status == "resolved" for record_id in record_ids
            )
        except (FileNotFoundError, ValueError):
            # Atomic replacement can unlink the inode after this reader opens it.
            resolved = False
        if resolved:
            return
        threading.Event().wait(0.01)
    raise AssertionError("attention records did not resolve before deadline")


class _FixedOutput(DummyOutput):
    def get_size(self) -> Size:
        return Size(rows=30, columns=100)


async def _make_app(
    home: Path, opened, source_session_id: str, *, open_panel: bool = True, backend: FakeBackend | None = None
) -> TUIApp:
    app = TUIApp(
        AgentLoop(backend or FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="fake",
        console=Console(file=StringIO(), force_terminal=True),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    app._decisions_panel.set_items(await asyncio.to_thread(open_decisions, home, source_session_id))
    await app.loop._activate_project_inbox()
    if app.loop._project_inbox_publication_event is None:
        app.loop._project_inbox_owner_loop = asyncio.get_running_loop()
        app.loop._project_inbox_publication_event = asyncio.Event()
        await app.loop._subscribe_project_inbox_wake()
        watcher = asyncio.create_task(app.loop._project_inbox_supervisor())
        app.loop._tracked_tasks.add(watcher)
        watcher.add_done_callback(app.loop._tracked_tasks.discard)
    if open_panel:
        opening = app.open_decisions_panel()
        if opening is not None:
            await await_or_fail(opening, what="open decisions panel")
    return app


def _press(app: TUIApp, key: str) -> None:
    key_value = Keys.Escape if key == "escape" else key
    with set_app(app._active_session.app):
        app._active_session.app.key_processor.feed(KeyPress(key_value))
        app._active_session.app.key_processor.process_keys()


@pytest.mark.asyncio
async def test_attention_badge_counts_fyi_and_other_project_decisions(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    other = await asyncio.to_thread(manager.project_registry.create_project, "beta", "git")
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    elsewhere = await asyncio.to_thread(_session, tmp_path, other.project_id)
    try:
        decision = await asyncio.to_thread(_request, owner, project.project_id, "Choose a database")
        note = await asyncio.to_thread(_request, owner, project.project_id, "Build completed", kind="answer")
        store = AttentionStore(owner.store.session_dir, writer_epoch=5)
        await asyncio.to_thread(store.replace, replace(note, status="open", resolved_at=None))
        blocked = await asyncio.to_thread(_request, elsewhere, other.project_id, "Install postgres")
        other_note = await asyncio.to_thread(_request, elsewhere, other.project_id, "Beta shipped", kind="answer")
        app = await _make_app(tmp_path, owner, owner.store.session_id)
        async with owned_app(app):
            action = _rendered_text(app)
            assert "● 1 decision · +1 in other projects · 1 FYI" in action, action
            assert decision.title in action and note.title not in action
            assert "other project · beta" in action and blocked.title in action, action
            assert other_note.title not in action
            assert action.index(decision.title) < action.index("other project · beta")
            _press(app, "f")
            fyi = _rendered_text(app)
            assert note.title in fyi and decision.title not in fyi and blocked.title not in fyi
            assert "d dismiss" in fyi and "● 1 decision" in fyi
            assert (await asyncio.to_thread(store.get, note.id)).status == "open"
            _press(app, "d")
            await await_or_fail(
                asyncio.to_thread(_wait_for_records, tmp_path, owner.store.session_id, {note.id}),
                what="dismiss the selected FYI through the TUI",
            )
            await app._decisions_tick()
            assert "No FYI items." in _rendered_text(app)
            _press(app, "f")
            action = _rendered_text(app)
            assert decision.title in action and "● 1 decision · +1 in other projects" in action
            assert "1 FYI" not in action
    finally:
        owner.store.close()
        elsewhere.store.close()


@pytest.mark.asyncio
async def test_tui_lists_auto_acked_fyi_without_counting_it(tmp_path: Path) -> None:
    # The panel reads one shared owner walk; auto-acked FYIs must survive that path.
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(manager.project_registry.create_project, "alpha", "git")
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    try:
        decision = await asyncio.to_thread(_request, owner, project.project_id, "Choose a database")
        note = await asyncio.to_thread(_request, owner, project.project_id, "Build completed", kind="answer")
        assert note.auto_acknowledged and note.status == "resolved"
        app = await _make_app(tmp_path, owner, owner.store.session_id)
        async with owned_app(app):
            action = _rendered_text(app)
            assert "● 1 decision" in action and "1 FYI" not in action, action
            assert decision.title in action and note.title not in action
            assert app._decisions_fyi_count == 0
            _press(app, "f")
            fyi = _rendered_text(app)
            assert note.title in fyi and decision.title not in fyi, fyi
    finally:
        owner.store.close()


@pytest.mark.asyncio
async def test_tui_renders_broken_attention_without_request_body(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    record = await asyncio.to_thread(
        _request, owner, project.project_id, "secret request"
    )
    path = (
        tmp_path
        / "sessions"
        / owner.store.session_id
        / "attention"
        / f"{record.id}.json"
    )
    path.write_bytes(b'{"why":"secret request body"')
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    try:
        rendered = "".join(
            text
            for line in app._decisions_panel.render_lines()
            for _style, text in line
        )
        assert record.id in rendered
        assert "attention/" in rendered
        assert "invalid_json" in rendered
        assert "secret request body" not in rendered
    finally:
        owner.store.close()
        await await_or_fail(close_owned_app(app), what="TUIApp.close")


@pytest.mark.asyncio
async def test_tui_broken_row_refuses_actions(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    broken_id = "f" * 32
    broken_path = owner.store.session_dir / "attention" / f"{broken_id}.json"
    broken_bytes = b'{"why":"do not expose"'
    broken_path.parent.mkdir()
    broken_path.write_bytes(broken_bytes)
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    try:
        expected = (
            f"attention record {broken_id} is broken (invalid_json); "
            f"repair attention/{broken_id}.json before replying"
        )
        results: list[object] = []
        for command in (f"reply {broken_id} yes", f"dismiss {broken_id}"):
            try:
                results.append(await app.slash_decisions(command))
            except AttributeError as exc:  # old behavior is asserted below
                results.append(exc)
        assert results == [expected, expected]

        try:
            _press(app, "1")
            key_error = None
        except AttributeError as exc:  # old behavior is asserted below
            key_error = exc
        assert key_error is None, f"broken-row key action raised {key_error!r}"
        assert broken_path.read_bytes() == broken_bytes
    finally:
        owner.store.close()
        await await_or_fail(close_owned_app(app), what="TUIApp.close")


@pytest.mark.asyncio
async def test_tui_broken_row_does_not_block_good_batch(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    good = await asyncio.to_thread(_request, owner, project.project_id, "good")
    broken_id = "f" * 32
    broken_path = owner.store.session_dir / "attention" / f"{broken_id}.json"
    broken_bytes = b'{"why":"do not expose"'
    broken_path.write_bytes(broken_bytes)
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    try:
        _press(app, "1")
        await asyncio.sleep(0)
        await asyncio.wait_for(
            asyncio.to_thread(
                _wait_for_records, tmp_path, owner.store.session_id, {good.id}
            ),
            10,
        )
        assert broken_path.read_bytes() == broken_bytes
        assert (
            len(
                await asyncio.to_thread(
                    ProjectInbox(
                        manager.project_registry, sessions_root=tmp_path / "sessions"
                    ).new_ids,
                    project.project_id,
                    session_id=owner.store.session_id,
                )
            )
            == 1
        )
    finally:
        owner.store.close()
        await await_or_fail(close_owned_app(app), what="TUIApp.close")


@pytest.mark.asyncio
async def test_tui_escape_sends_good_staged_reply_and_reports_broken_one(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    good = await asyncio.to_thread(_request, owner, project.project_id, "good")
    bad = await asyncio.to_thread(_request, owner, project.project_id, "bad")
    replies = AttentionReplies(tmp_path, owner.store.session_id)
    await asyncio.to_thread(replies.stage, good.id, "yes")
    await asyncio.to_thread(replies.stage, bad.id, "yes")
    bad_path = owner.store.session_dir / "attention" / f"{bad.id}.json"
    bad_path.write_bytes(b"{")
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    printed: list[str] = []
    reported = asyncio.Event()

    def capture(text: str, *args: object, **kwargs: object) -> None:
        printed.append(text)
        reported.set()

    app._print_system = capture
    async with owned_app(app) as owned:
        owned.release_with(owner.store.close)
        _press(app, "escape")
        await await_or_fail(reported.wait(), what="broken outcome report")
        assert AttentionStore(owner.store.session_dir, writer_epoch=5).get(good.id).status == (
            "resolved"
        ), f"broken staged record blocked the batch: {printed}"
        assert printed == [
            (
                f"decision not delivered: attention record {bad.id} is broken "
                f"(invalid_json); repair attention/{bad.id}.json before replying"
            )
        ]
        assert bad_path.read_bytes() == b"{"
        assert (owner.store.session_dir / "attention" / "staged" / bad.id).exists()
        inbox = ProjectInbox(
            manager.project_registry, sessions_root=tmp_path / "sessions"
        )
        assert (
            len(
                await asyncio.to_thread(
                    inbox.new_ids,
                    project.project_id,
                    session_id=owner.store.session_id,
                )
            )
            == 1
        )


@pytest.mark.asyncio
async def test_tui_popup_waits_for_recovery_before_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    records = await await_or_fail(
        asyncio.to_thread(_records, owner, project.project_id),
        what="create attention records",
    )
    app = await _make_app(tmp_path, owner, owner.store.session_id, open_panel=False)
    app.close_decisions_panel()
    assert not app.decisions_panel_active
    gate = threading.Event()
    started = threading.Event()
    real_recover = AttentionReplies.recover

    def gated_recover(replies: AttentionReplies):
        started.set()
        if not gate.wait(10):
            raise AssertionError("recovery gate did not open")
        return real_recover(replies)

    monkeypatch.setattr(AttentionReplies, "recover", gated_recover)
    try:
        opening = app.open_decisions_panel()
        assert opening is not None, "the closed popup did not start a recovery"
        await await_or_fail(
            asyncio.to_thread(started.wait, 10), what="start gated recovery"
        )
        # The popup owns the keys at once, but shows loading and holds them.
        assert app.decisions_panel_active and app.overlay_loading
        before = asyncio.all_tasks()
        _press(app, "1")
        answers = asyncio.all_tasks() - before
        gate.set()
        await await_or_fail(opening, what="popup recovery")
        # Any answer "1" started can write only after recovery; let it finish.
        await await_or_fail(
            asyncio.gather(*answers), what="answer typed during recovery"
        )
        staged = await asyncio.to_thread(
            app._attention_replies(owner.store.session_id).staged
        )
        assert not staged, f"1 typed during recovery answered a decision: {staged}"
        assert all(
            AttentionStore(owner.store.session_dir, writer_epoch=5).get(r.id).status == "open"
            for r in records
        )
        assert [item.record.id for item in app._decisions_panel.items] == [
            r.id for r in records
        ]
    finally:
        gate.set()
        owner.store.close()
        await await_or_fail(close_owned_app(app), what="TUIApp.close")


@pytest.mark.asyncio
async def test_tui_batches_three_answers_only_on_last_enter_and_wakes_the_owner(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    answerer = await asyncio.to_thread(_session, tmp_path, project.project_id)
    records = await await_or_fail(
        asyncio.to_thread(_records, owner, project.project_id),
        what="create attention records",
    )
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    wakes, wake_event = _install_poll_watcher(app)
    try:
        app._active_session.app.output = _FixedOutput()
        screen = Screen()
        handlers = MouseHandlers()
        with set_app(app._active_session.app):
            app._active_session.layout.container.write_to_screen(
                screen, handlers, WritePosition(0, 0, 100, 30), "", False, None
            )
            screen.draw_all_floats()
        assert any(handlers.mouse_handlers)
        _press(app, "1")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert all(
            AttentionStore(owner.store.session_dir, writer_epoch=5).get(r.id).status == "open"
            for r in records
        )
        _press(app, "j")
        await asyncio.sleep(0)
        _press(app, "1")
        await asyncio.sleep(0)
        _press(app, "j")
        await asyncio.sleep(0)
        _press(app, "1")
        await asyncio.sleep(0)
        await asyncio.wait_for(
            asyncio.to_thread(
                _wait_for_records,
                tmp_path,
                owner.store.session_id,
                {r.id for r in records},
            ),
            10,
        )
        inbox = ProjectInbox(
            manager.project_registry, sessions_root=tmp_path / "sessions"
        )
        new_ids = await asyncio.to_thread(
            inbox.new_ids, project.project_id, session_id=owner.store.session_id
        )
        assert len(new_ids) == len(records)  # one message per item
        await await_or_fail(wake_event.wait(), what="same-session wake")
        assert wakes
    finally:
        owner.store.close()
        answerer.store.close()
        await await_or_fail(close_owned_app(app), what="TUIApp.close")


@pytest.mark.asyncio
async def test_tui_escape_flushes_two_answers_and_dismisses_non_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    answerer = await asyncio.to_thread(_session, tmp_path, project.project_id)
    records = await await_or_fail(
        asyncio.to_thread(_records, owner, project.project_id),
        what="create attention records",
    )
    answer = await asyncio.to_thread(
        _request, owner, project.project_id, "Status", kind="answer"
    )
    store = AttentionStore(owner.store.session_dir, writer_epoch=5)
    await asyncio.to_thread(store.replace, replace(answer, status="open", resolved_at=None))
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    wakes, wake_event = _install_poll_watcher(app)

    # Force the real race deterministically: the second decision's stage runs in
    # a worker thread that is descheduled (blocked) until escape is pressed, so
    # the escape flush must wait for it. The gate is set only after escape.
    original_stage = AttentionReplies.stage
    original_flush = AttentionReplies.flush
    escape_pressed = threading.Event()
    flush_done = threading.Event()

    def gated_stage(self, attention_id, *args, **kwargs):
        if attention_id == records[1].id:
            assert escape_pressed.wait(10), "escape gate was not released"
            # Fixed code queues the flush behind the ops lock, so it cannot
            # finish until this gated stage releases: the wait times out and the
            # stage runs first (FIFO). Base code has no lock, so the flush runs
            # ahead and sets flush_done, releasing the gate immediately and
            # resolving records[1] before the deadline -> the test fails on base.
            flush_done.wait(0.5)
        return original_stage(self, attention_id, *args, **kwargs)

    def tracked_flush(self, *args, **kwargs):
        try:
            return original_flush(self, *args, **kwargs)
        finally:
            flush_done.set()

    monkeypatch.setattr(AttentionReplies, "stage", gated_stage)
    monkeypatch.setattr(AttentionReplies, "flush", tracked_flush)
    try:
        # Dismiss before the gated stage so the FIFO lock cannot deadlock.
        _press(app, "f")
        _press(app, "d")
        await asyncio.sleep(0)
        await asyncio.wait_for(
            asyncio.to_thread(
                _wait_for_records, tmp_path, owner.store.session_id, {answer.id}
            ),
            10,
        )
        _press(app, "f")
        _press(app, "1")
        await asyncio.sleep(0)
        _press(app, "j")
        await asyncio.sleep(0)
        _press(app, "1")
        await asyncio.sleep(0)
        _press(app, "escape")
        escape_pressed.set()
        await asyncio.wait_for(
            asyncio.to_thread(
                _wait_for_records,
                tmp_path,
                owner.store.session_id,
                {r.id for r in records[:2]},
            ),
            10,
        )
        assert (
            AttentionStore(owner.store.session_dir, writer_epoch=5).get(records[2].id).status == "open"
        )
        inbox = ProjectInbox(
            manager.project_registry, sessions_root=tmp_path / "sessions"
        )
        new_ids = await asyncio.to_thread(
            inbox.new_ids, project.project_id, session_id=owner.store.session_id
        )
        assert len(new_ids) == 2  # one message per flushed item
        await await_or_fail(wake_event.wait(), what="same-session wake")
        assert wakes
    finally:
        owner.store.close()
        answerer.store.close()
        await await_or_fail(close_owned_app(app), what="TUIApp.close")


@pytest.mark.asyncio
async def test_cancelled_tui_adapter_still_checks_late_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "cancel tui", "test"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    record = await asyncio.to_thread(
        _request, owner, project.project_id, "late publication"
    )
    app = await _make_app(tmp_path, owner, owner.store.session_id, open_panel=False)
    release = threading.Event()
    worker_started = threading.Event()
    worker_done = threading.Event()

    real_send = ProjectInbox.send

    def blocked_send(inbox: ProjectInbox, **kwargs):
        worker_started.set()
        assert release.wait(10), "TUI publication gate was not released"
        try:
            return real_send(inbox, **kwargs)
        finally:
            worker_done.set()

    # test-contract: seam hold the real TUI worker before durable publication
    monkeypatch.setattr(ProjectInbox, "send", blocked_send)
    wakes, wake_event = _install_poll_watcher(app)
    try:
        replies = app._attention_replies(owner.store.session_id)
        task = asyncio.create_task(
            app._run_attention_operation(
                replies.reply, record.id, "yes", owner.store.session_id
            )
        )
        assert await await_or_fail(
            asyncio.to_thread(worker_started.wait, 10), what="TUI worker start"
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        # the publication has not completed, so nothing has woken the supervisor.
        assert wakes == []
        release.set()
        assert await await_or_fail(
            asyncio.to_thread(worker_done.wait, 10), what="TUI worker finish"
        )
        # the late durable publication still wakes the owner's supervisor even
        # though the adapter task was cancelled.
        await await_or_fail(wake_event.wait(), what="cancelled TUI adapter late wake")
        assert len(wakes) == 1
    finally:
        release.set()
        owner.store.close()
        await await_or_fail(close_owned_app(app), what="TUIApp.close")


def _rendered_text(app: TUIApp, width: int = 120, height: int = 30) -> str:
    session = app._active_session
    session.app.output = _FixedOutput()
    # A real redraw bumps this; controls cache their text per render.
    session.app.render_counter += 1
    screen = Screen()
    session.layout.update_parents_relations()
    with set_app(session.app):
        session.layout.container.write_to_screen(
            screen, MouseHandlers(), WritePosition(0, 0, width, height), "", False, None
        )
        screen.draw_all_floats()
    return "\n".join(
        "".join(screen.data_buffer[y][x].char for x in range(width))
        for y in range(height)
    )


def _wait_for_staged(replies: AttentionReplies, count: int) -> None:
    deadline = time.monotonic() + 9
    while time.monotonic() < deadline:
        if len(replies.recover().staged) == count:
            return
        threading.Event().wait(0.01)
    raise AssertionError(f"{count} replies were not staged before deadline")


@pytest.mark.asyncio
async def test_tui_marks_staged_rows_and_counts_them_until_flush(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    records = await await_or_fail(
        asyncio.to_thread(_records, owner, project.project_id),
        what="create attention records",
    )
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    replies = AttentionReplies(tmp_path, owner.store.session_id)
    try:
        async with owned_app(app):
            await app._decisions_tick()
            assert "● 3 decisions" in _rendered_text(app)
            _press(app, "1")
            await await_or_fail(
                asyncio.to_thread(_wait_for_staged, replies, 1), what="stage first"
            )
            _press(app, "j")
            _press(app, "1")
            await await_or_fail(
                asyncio.to_thread(_wait_for_staged, replies, 2), what="stage second"
            )
            await app._decisions_tick()
            text = _rendered_text(app)
            rows = {
                r.title: line
                for r in records
                for line in text.splitlines()
                if f"{r.title}  decision" in line
            }
            assert "staged: yes" in rows["Pick 0"], text
            assert "staged: yes" in rows["Pick 1"], text
            assert "staged:" not in rows["Pick 2"], text
            assert "● 1 open, 2 staged" in text, text

            # A new TUI on the same session reads the staged replies from disk.
            restarted = await _make_app(tmp_path, owner, owner.store.session_id)
            async with owned_app(restarted):
                await restarted._decisions_tick()
                assert "● 1 open, 2 staged" in _rendered_text(restarted)
                restarted.close_decisions_panel()

            _press(app, "escape")
            await asyncio.wait_for(
                asyncio.to_thread(
                    _wait_for_records,
                    tmp_path,
                    owner.store.session_id,
                    {r.id for r in records[:2]},
                ),
                10,
            )
            await app._decisions_tick()
            text = _rendered_text(app)
            assert "staged:" not in text and "open," not in text, text
            assert "● 1 decision" in text, text
    finally:
        owner.store.close()


@pytest.mark.asyncio
async def test_tui_close_from_fyi_tab_flushes_staged_action_replies(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    records = await await_or_fail(
        asyncio.to_thread(_records, owner, project.project_id),
        what="create attention records",
    )
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    replies = AttentionReplies(tmp_path, owner.store.session_id)
    try:
        async with owned_app(app):
            await app._decisions_tick()
            _press(app, "1")
            await await_or_fail(
                asyncio.to_thread(_wait_for_staged, replies, 1), what="stage first"
            )
            _press(app, "f")
            assert app._decisions_panel.fyi
            _press(app, "escape")
            await asyncio.wait_for(
                asyncio.to_thread(
                    _wait_for_records,
                    tmp_path,
                    owner.store.session_id,
                    {records[0].id},
                ),
                10,
            )
            await await_or_fail(
                asyncio.to_thread(_wait_for_staged, replies, 0), what="staged cleared"
            )
    finally:
        owner.store.close()


@pytest.mark.asyncio
async def test_tui_broken_record_with_staged_reply_is_not_counted_as_staged(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    project = await asyncio.to_thread(
        manager.project_registry.create_project, "alpha", "git"
    )
    owner = await asyncio.to_thread(_session, tmp_path, project.project_id)
    records = await await_or_fail(
        asyncio.to_thread(_records, owner, project.project_id),
        what="create attention records",
    )
    app = await _make_app(tmp_path, owner, owner.store.session_id)
    replies = AttentionReplies(tmp_path, owner.store.session_id)
    try:
        async with owned_app(app):
            await app._decisions_tick()
            _press(app, "1")
            await await_or_fail(
                asyncio.to_thread(_wait_for_staged, replies, 1), what="stage first"
            )
            _press(app, "j")
            _press(app, "1")
            await await_or_fail(
                asyncio.to_thread(_wait_for_staged, replies, 2), what="stage second"
            )
            # The first record goes bad after its reply was staged.
            broken = (
                tmp_path
                / "sessions"
                / owner.store.session_id
                / "attention"
                / f"{records[0].id}.json"
            )
            broken.write_bytes(b'{"why":"cut off"')
            await app._decisions_tick()
            text = _rendered_text(app)
            assert "● 1 open, 1 staged" in text, text
            broken_rows = [line for line in text.splitlines() if records[0].id in line]
            assert broken_rows, text
    finally:
        owner.store.close()
