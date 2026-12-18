"""Full-screen TUI proof for metadata-only ``/telemetry`` viewer and race safety."""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput
from rich.cells import cell_len

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.tui_render import render_full_screen
from zeta.core.commands.slash_registry import SlashSurface
from zeta.core.slash import create_slash_registry
from zeta.core.store import ConversationStore
from zeta.runtime.loop import AgentLoop
from zeta.session_incarnation import create_incarnation, current_owner
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.telemetry import facts
from zeta.telemetry.receiver import facts as fact_projection
from zeta.telemetry.receiver import reader, store
from zeta.tui.app import TUIApp
from zeta.tui.cards import telemetry as telemetry_card
from zeta.tui.slash_handlers.telemetry_panel import STALE_RESULT_MESSAGE

OP_1 = "1" * 32
OP_2 = "2" * 32
OP_3 = "3" * 32
OP_4 = "4" * 32
OP_5 = "5" * 32
OP_6 = "6" * 32


def _make_app(tmp_path: Path, *, epoch: int | None = None) -> tuple[TUIApp, Path]:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    if epoch is not None:
        advance(home, expected_epoch=0, target_epoch=epoch)
    sessions = home / "sessions"
    sessions.mkdir()
    store_obj = ConversationStore(sessions)
    if epoch is None:
        create_incarnation(store_obj.session_dir)
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            store_obj,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        zeta_home=home,
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    return app, home


def _init_db(home: Path) -> Path:
    telemetry_dir = home / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    (telemetry_dir / "home-id").write_text("f" * 32 + "\n", encoding="utf-8")
    path = telemetry_dir / "telemetry.sqlite3"
    store.open_database(path)
    return path


def _seed_op(home: Path, path: Path, session_id: str, operation_id: str, *payloads: facts.Scalar) -> None:
    owner = current_owner(home, session_id)
    assert owner is not None
    with closing(store._connect(path)) as db:
        for index, payload in enumerate(payloads):
            batch = facts.Batch(
                owner, operation_id, facts.Anchor("c" * 32, 1, (), 100, 50), 0,
                facts.Record(index, index, payload),
            )
            assert fact_projection.commit(
                db, home, facts.decode(facts.encode(batch)), 0, admits_raw=lambda: True,
            ) == (None, 1)


def _paint_rows(app: TUIApp, width: int = 80, height: int = 40) -> list[str]:
    session = app._active_session
    assert session is not None
    session.app.output = SimpleNamespace(
        get_size=lambda: Size(rows=height, columns=width),
    )
    screen = render_full_screen(session, width, height=height)
    with set_app(session.app):
        screen.draw_all_floats()
    return [
        "".join(screen.data_buffer[row][col].char for col in range(width)).rstrip()
        for row in range(height)
    ]


def _press_key(app: TUIApp, key: str | Keys) -> None:
    session = app._active_session
    assert session is not None
    with set_app(session.app):
        matches = session.app.key_bindings.get_bindings_for_keys((key,))
        handled = False
        for binding in matches:
            if binding.filter():
                binding.call(SimpleNamespace(app=session.app))  # type: ignore[arg-type]
                handled = True
                break
        assert handled, f"no active key binding handled {key!r}"


def _enter_child_view(app: TUIApp, child_name: str = "child-1") -> Path:
    child_dir = app.loop.store.session_dir / "agents" / child_name
    child_dir.mkdir(parents=True, exist_ok=True)
    app._agent_navigation._path_stack.append(child_dir)
    app._agent_navigation._breadcrumb_labels.append(child_name)
    app._agent_navigation.current_path = child_dir
    app._agent_navigation._switch_transcript()
    assert app._agent_navigation.child_view_active
    return child_dir


def _return_to_root(app: TUIApp) -> None:
    app._agent_navigation._path_stack = [app.loop.store.session_dir]
    app._agent_navigation._breadcrumb_labels = ["root"]
    app._agent_navigation.current_path = app.loop.store.session_dir
    app._agent_navigation._switch_transcript()
    assert not app._agent_navigation.child_view_active


@pytest.mark.asyncio
async def test_telemetry_command_grammar_and_tui_only_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_registry = create_slash_registry(
        skill_catalog=SkillCatalog.empty(), surface=SlashSurface.SERVE,
    )
    tui_registry = create_slash_registry(
        skill_catalog=SkillCatalog.empty(), surface=SlashSurface.TUI, include_tui_only=True,
    )
    assert serve_registry.command_for("telemetry") is None
    command = tui_registry.command_for("telemetry")
    assert command is not None and command.serve is None

    app, _home = _make_app(tmp_path)
    reads: list[object] = []
    monkeypatch.setattr(
        reader.TelemetryDetailReader,
        "session_detail",
        lambda self, params, fits: reads.append(params),
    )
    try:
        invalid_commands = (
            "/telemetry --unknown",
            "/telemetry --turn",
            "/telemetry --parent",
            "/telemetry --cursor",
            "/telemetry --limit",
            "/telemetry --limit 0",
            "/telemetry --limit 101",
            "/telemetry --limit true",
            "/telemetry --turn t1 --parent p1",
            f"/telemetry {OP_1} --limit 5",
            f"/telemetry {OP_1} {OP_2}",
            "/telemetry not-a-hex-id",
            "/telemetry --turn bad:id",
            "/telemetry --cursor not-a-cursor",
        )
        for text in invalid_commands:
            result = await await_or_fail(
                app._slash_commands.dispatch_async(app, text), what=text,
            )
            assert result == telemetry_card.TELEMETRY_USAGE, text
            assert not app.telemetry_panel_active
        assert reads == [], "invalid /telemetry forms must never touch storage"
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_telemetry_runs_reader_and_formatting_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, home = _make_app(tmp_path)
    path = _init_db(home)
    _seed_op(
        home, path, app.loop.store.session_id, OP_1,
        facts.Operation(facts.Kind.MODEL, turn_id="t1", turn_number=1),
        facts.DecisionFact(facts.Decision.RETRY),
        facts.OperationOutcome(facts.Kind.MODEL, facts.Result.SUCCESS),
    )

    loop_thread = threading.get_ident()
    observed_threads: dict[str, int] = {}
    real_detail = reader.TelemetryDetailReader.session_detail
    real_render = telemetry_card.render_telemetry_page

    def tracked_detail(self, params, fits):
        observed_threads["reader"] = threading.get_ident()
        return real_detail(self, params, fits)

    def tracked_render(page, scope, *, width):
        observed_threads["render"] = threading.get_ident()
        return real_render(page, scope, width=width)

    monkeypatch.setattr(reader.TelemetryDetailReader, "session_detail", tracked_detail)
    monkeypatch.setattr(telemetry_card, "render_telemetry_page", tracked_render)
    from zeta.tui.slash_handlers import telemetry_panel

    monkeypatch.setattr(telemetry_panel, "render_telemetry_page", tracked_render)

    try:
        output = await await_or_fail(
            app._slash_commands.dispatch_async(app, "/telemetry"), what="/telemetry",
        )
        assert output == ""
        assert app.telemetry_panel_active
        assert observed_threads["reader"] != loop_thread
        assert observed_threads["render"] != loop_thread

        def forbid(*_args, **_kwargs):
            raise AssertionError("DB/JSON work must not run on paint, scroll, or close")

        monkeypatch.setattr(sqlite3, "connect", forbid)
        monkeypatch.setattr(json, "dumps", forbid)
        rows = _paint_rows(app, 80, 24)
        assert any("telemetry · source root" in row for row in rows)
        for key in ("down", "up", "pagedown", "pageup", "end", "home"):
            _press_key(app, key)
            _paint_rows(app, 80, 24)
        _press_key(app, Keys.Escape)
        assert not app.telemetry_panel_active
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_telemetry_full_screen_renders_all_states_and_child_warning(
    tmp_path: Path,
) -> None:
    app, home = _make_app(tmp_path)
    session_id = app.loop.store.session_id
    try:
        # 1. telemetry off (missing DB)
        assert await await_or_fail(app._slash_commands.dispatch_async(app, "/telemetry"), what="off") == ""
        off_screen = "\n".join(_paint_rows(app, 80, 24))
        assert f"telemetry · source root {session_id[:8]}" in off_screen
        assert "telemetry off" in off_screen
        assert "enable telemetry" in off_screen
        _press_key(app, Keys.Escape)

        # 2. schema mismatch
        db_path = _init_db(home)
        with closing(sqlite3.connect(db_path)) as db:
            db.execute("PRAGMA user_version = 1")
            db.commit()
        assert await await_or_fail(app._slash_commands.dispatch_async(app, "/telemetry"), what="mismatch") == ""
        mismatch_screen = "\n".join(_paint_rows(app, 80, 24))
        assert "telemetry schema mismatch" in mismatch_screen
        assert "restart zeta" in mismatch_screen
        _press_key(app, Keys.Escape)

        # 3. recreate v10 DB and seed complete/open/telemetry_loss/process_loss operations
        db_path.unlink()
        db_path = _init_db(home)
        _seed_op(
            home, db_path, session_id, OP_1,
            facts.Operation(facts.Kind.MODEL, parent_id="parent-1", turn_id="turn-1", turn_number=4),
            facts.DecisionFact(facts.Decision.RETRY),
            facts.PhaseFact("dispatch", 0, 2),
            facts.VersionFact(facts.Dimension.MEDIA_TYPE, "application/json"),
            facts.LinkFact("call", "call-1"),
            facts.OperationOutcome(facts.Kind.MODEL, facts.Result.SUCCESS),
        )
        _seed_op(home, db_path, session_id, OP_2, facts.Operation(facts.Kind.TOOL, turn_id="turn-2"))
        _seed_op(home, db_path, session_id, OP_3, facts.Operation(facts.Kind.MODEL, turn_id="turn-2"))
        _seed_op(home, db_path, session_id, OP_4, facts.Operation(facts.Kind.MODEL, turn_id="turn-2"))
        with closing(store._connect(db_path)) as db:
            db.execute("UPDATE fact_operations SET completeness='telemetry_loss' WHERE operation_id=?", (OP_3,))
            db.execute("UPDATE fact_operations SET completeness='process_loss' WHERE operation_id=?", (OP_4,))
            db.commit()

        assert await await_or_fail(app._slash_commands.dispatch_async(app, "/telemetry"), what="live page") == ""
        live_screen = "\n".join(_paint_rows(app, 80, 80))
        assert f"telemetry · source root {session_id[:8]}" in live_screen
        assert telemetry_card.CHILD_SCOPE_WARNING not in live_screen
        assert "4 operations" in live_screen
        for marker in ("complete", "open", "telemetry_loss", "process_loss"):
            assert marker in live_screen
        for heading in ("decisions:", "phases:", "versions:", "links:", "other facts:"):
            assert heading in live_screen
        assert (
            live_screen.index("decisions:")
            < live_screen.index("phases:")
            < live_screen.index("versions:")
            < live_screen.index("links:")
            < live_screen.index("other facts:")
        )
        assert telemetry_card.KEY_HINT in live_screen
        for forbidden in ("td1", "telemetry_content", "activity", "effect", "representation", "availability"):
            assert forbidden not in live_screen.lower()
        _press_key(app, Keys.Escape)

        # 4. child view warning + filtered and direct lookups
        _enter_child_view(app, "child-1")
        assert await await_or_fail(
            app._slash_commands.dispatch_async(app, f"/telemetry {OP_1}"), what="child direct",
        ) == ""
        child_screen = "\n".join(_paint_rows(app, 80, 40))
        assert f"telemetry · source root {session_id[:8]}" in child_screen
        assert telemetry_card.CHILD_SCOPE_WARNING in child_screen
        assert f"logical_call {OP_1[:8]}" in child_screen
        _press_key(app, Keys.Escape)

        # 5. empty page
        assert await await_or_fail(
            app._slash_commands.dispatch_async(app, "/telemetry --turn no-such-turn"), what="empty",
        ) == ""
        empty_screen = "\n".join(_paint_rows(app, 80, 24))
        assert "0 operations" in empty_screen
        assert "no retained operations match this query" in empty_screen
        _press_key(app, Keys.Escape)

        # 6. operation not found
        missing = "9" * 32
        assert await await_or_fail(
            app._slash_commands.dispatch_async(app, f"/telemetry {missing}"), what="not found",
        ) == ""
        not_found_screen = "\n".join(_paint_rows(app, 80, 24))
        assert f"operation not found: {missing[:8]}" in not_found_screen
        assert "run /telemetry" in not_found_screen
        _press_key(app, Keys.Escape)

        # 7. deleted owner
        _return_to_root(app)
        shutil.rmtree(home / "sessions" / session_id)
        assert await await_or_fail(app._slash_commands.dispatch_async(app, "/telemetry"), what="deleted") == ""
        deleted_screen = "\n".join(_paint_rows(app, 80, 24))
        assert "owner: deleted" in deleted_screen
        assert "no longer live" in deleted_screen
        _press_key(app, Keys.Escape)
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_telemetry_below_incarnation_epoch_names_the_advance(tmp_path: Path) -> None:
    app, home = _make_app(tmp_path, epoch=18)
    try:
        _init_db(home)
        assert await await_or_fail(app._slash_commands.dispatch_async(app, "/telemetry"), what="epoch 18") == ""
        screen = " ".join(line.strip() for line in _paint_rows(app, 80, 24))
        assert "telemetry content off: this zeta home is at storage epoch 18" in screen
        assert "--expected-epoch 18 --target-epoch 19" in screen
        assert "owner: deleted" not in screen
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_telemetry_detail_renders_native_activity_link(tmp_path: Path) -> None:
    app, home = _make_app(tmp_path)
    activity = "a" * 32
    try:
        db_path = _init_db(home)
        _seed_op(
            home, db_path, app.loop.store.session_id, OP_5,
            facts.Operation(facts.Kind.TOOL, turn_id="turn-1"),
            facts.LinkFact("tool", "call-1"),
            facts.LinkFact("activity", activity),
        )
        assert await await_or_fail(
            app._slash_commands.dispatch_async(app, f"/telemetry {OP_5}"), what="activity link",
        ) == ""
        # The overlay wraps long facts; join its rows to read each fact whole.
        screen = "".join(row.strip().strip("│").rstrip() for row in _paint_rows(app, 80, 40))
        assert (
            '  links:    #1 tool (+1ns) {"identity":"call-1","kind":"tool"}'
            f'    #2 activity (+2ns) {{"identity":"{activity}","kind":"activity"}}  other facts:'
        ) in screen
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_telemetry_normal_narrow_scroll_and_continuation(tmp_path: Path) -> None:
    app, home = _make_app(tmp_path)
    db_path = _init_db(home)
    session_id = app.loop.store.session_id
    parent = "parent-" + "0123456789" * 8
    for idx, op_id in enumerate((OP_1, OP_2, OP_3, OP_4, OP_5, OP_6), 1):
        _seed_op(
            home, db_path, session_id, op_id,
            facts.Operation(facts.Kind.MODEL, parent_id=parent, turn_id="turn-shared", turn_number=idx),
            facts.DecisionFact(facts.Decision.RETRY),
            facts.PhaseFact("dispatch", 0, 2),
            facts.OperationOutcome(facts.Kind.MODEL, facts.Result.SUCCESS),
        )

    try:
        _paint_rows(app, 44, 16)  # Set the terminal size before opening the overlay.
        assert await await_or_fail(
            app._slash_commands.dispatch_async(app, "/telemetry --turn turn-shared --limit 3"),
            what="first page",
        ) == ""
        assert app.telemetry_panel_active

        rows = _paint_rows(app, 44, 16)
        assert all(cell_len(row) <= 44 for row in rows)
        assert any("┌" in row and "┐" in row for row in rows)
        assert any("└" in row and "┘" in row for row in rows)

        # Scroll through the long overlay with real key bindings
        control = app._telemetry_panel_control
        assert control.offset == 0
        _press_key(app, "down")
        assert control.offset == 1
        _press_key(app, "up")
        assert control.offset == 0
        _press_key(app, "pagedown")
        paged = control.offset
        assert paged > 0
        _press_key(app, "pageup")
        assert control.offset < paged
        _press_key(app, "end")
        end_offset = control.offset
        assert end_offset > 0

        bottom_rows = _paint_rows(app, 44, 32)
        box_lines = [
            row.split("│", 1)[1].rsplit("│", 1)[0].rstrip()
            for row in bottom_rows
            if "│" in row
        ]
        next_index = next(i for i, line in enumerate(box_lines) if line.strip() == "next page:")
        continuation_parts: list[str] = []
        for line in box_lines[next_index + 1 :]:
            if line.startswith("  ") and not line.startswith("─"):
                continuation_parts.append(line[2:])
            else:
                break
        continuation = "".join(continuation_parts).strip()
        page = reader.TelemetryDetailReader(home).session_detail(
            {"session_id": session_id, "turn_id": "turn-shared", "limit": 3}, lambda _: True,
        )
        cursor = page["next_cursor"]
        assert cursor is not None and len(cursor) > 120
        assert continuation == f"/telemetry --turn turn-shared --cursor {cursor} --limit 3"

        _press_key(app, "home")
        assert control.offset == 0
        _press_key(app, Keys.Escape)
        assert not app.telemetry_panel_active
        assert app._active_session is not None
        assert app._active_session.layout.has_focus(app._active_session.default_buffer)

        # Follow the exact continuation command printed on screen
        assert await await_or_fail(
            app._slash_commands.dispatch_async(app, continuation), what="second page",
        ) == ""
        page2_screen = "\n".join(_paint_rows(app, 44, 100))
        assert f"logical_call {OP_4[:8]}" in page2_screen
        assert f"logical_call {OP_6[:8]}" in page2_screen
        assert "next page:" not in page2_screen
        visible_text = "".join(
            row.split("│", 1)[1].rsplit("│", 1)[0].strip()
            for row in page2_screen.splitlines() if "│" in row
        )
        assert f"parent  {parent}" in visible_text
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_telemetry_rejects_stale_result_across_view_change_and_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, home = _make_app(tmp_path)
    db_path = _init_db(home)
    session_id = app.loop.store.session_id
    _seed_op(home, db_path, session_id, OP_1, facts.Operation(facts.Kind.MODEL, turn_id="t1"))
    _seed_op(home, db_path, session_id, OP_2, facts.Operation(facts.Kind.TOOL, turn_id="t2"))

    entered = threading.Event()
    release = threading.Event()
    real_detail = reader.TelemetryDetailReader.session_detail

    def blocking_detail(self, params, fits):
        if params.get("operation_id") == OP_2:
            entered.set()
            assert release.wait(hang_guard(10)), "test did not release blocked telemetry worker"
        return real_detail(self, params, fits)

    monkeypatch.setattr(reader.TelemetryDetailReader, "session_detail", blocking_detail)
    try:
        # Case A: root -> child while blocked; panel stays closed
        task = asyncio.create_task(app._slash_commands.dispatch_async(app, f"/telemetry {OP_2}"))
        assert await asyncio.to_thread(entered.wait, hang_guard(10))
        _enter_child_view(app, "child-a")
        release.set()
        result = await await_or_fail(task, what="stale child switch")
        assert result == STALE_RESULT_MESSAGE
        assert not app.telemetry_panel_active

        # Case B: open OP_1 on root, start blocked OP_2, then root -> child -> root (same path, new generation)
        _return_to_root(app)
        assert await await_or_fail(
            app._slash_commands.dispatch_async(app, f"/telemetry {OP_1}"), what="open op1",
        ) == ""
        assert app.telemetry_panel_active
        before_screen = "\n".join(_paint_rows(app, 80, 30))
        assert f"logical_call {OP_1[:8]}" in before_screen

        entered.clear()
        release.clear()
        gen_before = app._telemetry_view_generation
        task2 = asyncio.create_task(app._slash_commands.dispatch_async(app, f"/telemetry {OP_2}"))
        assert await asyncio.to_thread(entered.wait, hang_guard(10))
        _enter_child_view(app, "child-b")
        _return_to_root(app)
        assert app._viewed_session_path() == app.loop.store.session_dir
        assert app._telemetry_view_generation == gen_before + 2
        release.set()
        result2 = await await_or_fail(task2, what="stale round-trip")
        assert result2 == STALE_RESULT_MESSAGE
        after_screen = "\n".join(_paint_rows(app, 80, 30))
        assert f"logical_call {OP_1[:8]}" in after_screen
        assert f"tool {OP_2[:8]}" not in after_screen
    finally:
        release.set()
        await app.close()


@pytest.mark.asyncio
async def test_status_telemetry_health_coexists_with_distinct_telemetry_panel(
    tmp_path: Path,
) -> None:
    app, home = _make_app(tmp_path)
    db_path = _init_db(home)
    _seed_op(home, db_path, app.loop.store.session_id, OP_1, facts.Operation(facts.Kind.MODEL))

    with create_pipe_input() as pipe:
        session = app._make_session()
        session.app.input = pipe
        session.app.output = DummyOutput()
        app._active_session = session
        app._install_full_screen_layout(session)
        try:
            assert await await_or_fail(app._slash_commands.dispatch_async(app, "/status"), what="/status") == ""
            assert app.status_card_active and not app.telemetry_panel_active
            status_screen = "\n".join(_paint_rows(app, 80, 50))
            assert "Status" in status_screen
            app.close_status_card()
            assert not app.status_card_active

            assert await await_or_fail(app._slash_commands.dispatch_async(app, "/telemetry"), what="/telemetry") == ""
            assert app.telemetry_panel_active and not app.status_card_active
            telemetry_screen = "\n".join(_paint_rows(app, 80, 30))
            assert f"telemetry · source root {app.loop.store.session_id[:8]}" in telemetry_screen
            assert f"logical_call {OP_1[:8]}" in telemetry_screen
        finally:
            await app.close()
