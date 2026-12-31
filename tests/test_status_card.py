import asyncio
import contextlib
import sys
import time
from dataclasses import replace
from io import StringIO

import pytest
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout.mouse_handlers import MouseHandlers
from prompt_toolkit.layout.screen import Screen, WritePosition
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.text import Text

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from tests.support.submissions import await_submission_pipeline
from zeta.attention_records import AttentionStore
from zeta.core.commands.slash_registry import SlashCommand
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.telemetry import ReceiverState, Telemetry, TelemetryStatus
from zeta.tui.app import TUIApp
from zeta.tui.overlay import OverlayControl
from zeta.tui.slash_handlers import decisions_panel as decisions_panel_module


def _lines(texts: list[str]) -> list[list[tuple[str, str]]]:
    return [[("", text)] for text in texts]


def test_status_card_is_focusable_and_scrolls_with_a_bounded_offset() -> None:
    card = OverlayControl()
    card.set_lines(_lines([f"line {index}" for index in range(20)]))

    assert card.is_focusable
    # The box keeps its top and bottom borders fixed, so a 5-row float scrolls
    # the 3 rows between them: the offset tops out at 20 - 3 = 17.
    card.create_content(width=40, height=5)
    card.scroll(3)
    assert card.offset == 3
    card.scroll(100)
    assert card.offset == 17
    card.page(-1)
    assert card.offset == 15
    card.top()
    assert card.offset == 0
    card.bottom()
    assert card.offset == 17


@pytest.mark.asyncio
async def test_status_card_open_close_preserves_composer_and_transcript(
    tmp_path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    app._transcript.append(Text("existing transcript"))
    units = app._transcript.units
    session.default_buffer.set_document(Document("draft text", 5))
    app.open_status_card(app.slash_status())

    assert app.status_card_active
    assert app._transcript.units == units
    assert session.layout.has_focus(app._status_card_window)
    app._status_card.create_content(width=40, height=4)
    app._status_card.bottom()
    assert app._status_card.offset > 0

    app.close_status_card()
    assert not app.status_card_active
    assert session.default_buffer.text == "draft text"
    assert session.default_buffer.cursor_position == 5
    assert session.layout.has_focus(session.default_buffer)
    assert app._transcript.units == units


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "title"),
    [
        ("status", "completion_client_setups"),
        ("mcp", "MCP servers"),
        ("tasks", "Background tasks"),
        ("decisions", "Attention"),
    ],
)
async def test_bare_overlay_commands_dispatch_and_render_through_registry(
    tmp_path, command: str, title: str
) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
        zeta_home=tmp_path / "home",
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    existing_tasks = asyncio.all_tasks()
    dispatched: list[str] = []
    for name in ("help", command):
        original = app._slash_commands._commands.get(name)
        assert original is not None

        async def traced(session, args, *, _command=original):
            dispatched.append(_command.name)
            return await _command.run(session, args, session.slash_lock)

        app._slash_commands._commands[name] = SlashCommand.loop_safe(
            name,
            traced,
            original.description,
            serve=original.serve,
            reason="trace dispatch",
        )
    try:
        app._submit_input("/help")
        await await_submission_pipeline(app)
        rendered_help = "\n".join(app._transcript.lines(100))
        assert "/status — show session status" in rendered_help
        assert "/accounts — list, switch, or label accounts" in rendered_help
        assert dispatched == ["help"]

        # The panel opens from the submit itself, so keys typed after its Enter
        # reach the panel; the registry command serves the other surfaces.
        app._submit_input(f"/{command}")
        active = {
            "status": app.status_card_active,
            "mcp": app.status_card_active and app._mcp_manager_open,
            "tasks": app.tasks_panel_active,
            "decisions": app.decisions_panel_active,
        }
        assert active[command], active
        if app._overlay_load is not None:
            await await_or_fail(app._overlay_load, what=f"/{command} load")
        await await_submission_pipeline(app)
        assert dispatched == ["help"]
        screen = Screen(initial_width=80, initial_height=24)
        with set_app(session.app):
            session.layout.update_parents_relations()
            session.layout.container.write_to_screen(
                screen,
                MouseHandlers(),
                WritePosition(0, 0, 80, 24),
                "",
                False,
                None,
            )
            screen.draw_all_floats()
        screen_text = "\n".join(
            "".join(screen.data_buffer[y][x].char for x in range(80))
            for y in range(24)
        )
        assert title in screen_text
        assert session.default_buffer.text == ""
    finally:
        if command in {"status", "mcp"}:
            app.close_status_card()
        elif command == "tasks":
            app.close_tasks_panel()
        else:
            app.close_decisions_panel()
        await app._submissions.close()
        await app.loop.close()
        spawned = asyncio.all_tasks() - existing_tasks - {asyncio.current_task()}
        for task in spawned:
            task.cancel()
        if spawned:
            await asyncio.wait_for(
                asyncio.gather(*spawned, return_exceptions=True), timeout=30
            )


class _FixedSizeOutput(DummyOutput):
    def __init__(self, width: int, height: int) -> None:
        self._size = Size(rows=height, columns=width)

    def get_size(self) -> Size:
        return self._size


async def _render_status(session, width: int, height: int) -> Screen:
    session.app.output = _FixedSizeOutput(width, height)
    screen = Screen()
    handlers = MouseHandlers()
    session.layout.update_parents_relations()
    with set_app(session.app):
        session.layout.container.write_to_screen(
            screen, handlers, WritePosition(0, 0, width, height), "", False, None
        )
        screen.draw_all_floats()
    return screen


@pytest.mark.asyncio
@pytest.mark.parametrize("with_fact_floor", [False, True])
async def test_status_card_renders_compaction_with_or_without_fact_floor(
    tmp_path, with_fact_floor: bool
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    source = store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("source")])
    )
    aggregate = {
        "fact": {"type": "pr", "pr": 7},
        "first_seq": source.seq,
        "last_seq": source.seq,
        "value_rank": [source.seq, 0],
    }
    store.append_compaction_marker(
        "summary",
        source.seq,
        source.seq,
        kind="evict",
        view=[
            {
                "seq": source.seq,
                "message": Message(
                    MessageRole.ASSISTANT, [TextContent("receipt")]
                ).to_dict(),
            }
        ],
        fact_floor=(
            {"version": 1, "oldest": [aggregate], "newest": [aggregate]}
            if with_fact_floor
            else None
        ),
    )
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
        app.open_status_card(app.slash_status())

        await _render_status(session, 100, 30)
        app._status_card.bottom()
        screen = await _render_status(session, 100, 30)
        text = "\n".join(
            "".join(screen.data_buffer[y][x].char for x in range(100))
            for y in range(30)
        )
        assert "compaction_history:" in text
        assert "turn 1: 1 entries" in text
        assert "retained typed facts" not in text
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_decisions_popup_renders_kinds_and_dismisses_information(
    tmp_path, monkeypatch
) -> None:
    opened = await asyncio.to_thread(
        SessionManager(tmp_path).create,
        provider="codex", model="offline", cwd=tmp_path, auto_project=False,
    )
    store = opened.store
    attention = AttentionStore(store.session_dir, writer_epoch=5)
    decision, deferred, information, decided = [
        attention.request(
            session_id=store.session_id,
            project_id=None,
            entry_id=None,
            entry_seq=None,
            title=title,
            why="with supporting context " * 20,
            kind=kind,
        )
        for kind, title in (
            ("decision", "Choose a value"),
            ("deferred", "Review the proposal"),
            ("answer", "Build completed"),
            ("decided", "Database selected"),
        )
    ]
    # Keep both FYIs historical: this test exercises manual dismissal and scroll retention.
    for note in (information, decided):
        await asyncio.to_thread(attention.replace, replace(note, status="open", resolved_at=None))
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=tmp_path,
        console=Console(file=StringIO(), force_terminal=True),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)

    async def rendered_text() -> str:
        screen = await _render_status(session, 100, 50)
        return "\n".join(
            "".join(screen.data_buffer[y][x].char for x in range(100))
            for y in range(50)
        )

    try:
        await app._open_decisions_panel()
        action = await rendered_text()
        assert f"{decision.title}  decision ·" in action, action
        assert f"{deferred.title}  deferred ·" in action
        assert information.title not in action and decided.title not in action
        decision_badge = next(
            style
            for style, text in app._decisions_panel._list_row(app._decisions_panel.items[0])
            if text.startswith("  decision ·")
        )

        with set_app(session.app):
            session.app.key_processor.feed(KeyPress("f"))
            session.app.key_processor.process_keys()
        fyi = await rendered_text()
        assert f"{information.title}  answer ·" in fyi
        assert f"{decided.title}  decided ·" in fyi
        assert decision.title not in fyi and deferred.title not in fyi
        answer_badge = next(
            style
            for style, text in app._decisions_panel._list_row(app._decisions_panel.items[0])
            if text.startswith("  answer ·")
        )

        def foreground(style: str) -> str:
            return style.split(" on ", 1)[0].split(" bg:", 1)[0]

        assert foreground(decision_badge) != foreground(answer_badge)
        assert "d dismiss" in fyi
        assert app._decisions_panel.selected.record.id == information.id
        await _render_status(session, 100, 24)
        with set_app(session.app):
            for _ in range(20):
                session.app.key_processor.feed(KeyPress(Keys.PageDown))
                session.app.key_processor.process_keys()
        offset_before_dismiss = app._decisions_panel_control.offset
        assert offset_before_dismiss > 0

        await app.stop_decisions_poll()
        tick_done = asyncio.Event()
        dismissal_task: asyncio.Task[None] | None = None
        original_create_task = asyncio.create_task

        def capture_task(coro):
            nonlocal dismissal_task
            dismissal_task = original_create_task(coro)
            return dismissal_task

        monkeypatch.setattr(decisions_panel_module.asyncio, "create_task", capture_task)
        original_tick = app._decisions_tick

        async def wait_for_dismissal() -> None:
            await original_tick()
            tick_done.set()

        app._decisions_tick = wait_for_dismissal
        with set_app(session.app):
            session.app.key_processor.feed(KeyPress("d"))
            session.app.key_processor.process_keys()
        try:
            await asyncio.wait_for(tick_done.wait(), timeout=10)
        except TimeoutError:
            if dismissal_task is not None:
                dismissal_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(dismissal_task, 10)
            raise
        assert information.id not in {item.record.id for item in app._decisions_panel.items}
        dismissed = attention.get(information.id)
        assert dismissed.status == "resolved"
        assert dismissed.decision is None
        assert attention.get(decided.id).status == "open"
        assert app._decisions_panel_control.offset > 0
    finally:
        app.close_decisions_panel()
        await app.close()


@pytest.mark.asyncio
async def test_empty_decisions_popup_renders_and_closes(tmp_path) -> None:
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
        await app._open_decisions_panel()

        screen = await _render_status(session, 80, 24)
        text = "\n".join(
            "".join(screen.data_buffer[y][x].char for x in range(80))
            for y in range(24)
        )
        assert "No open attention items." in text
        assert "esc close" in text

        app.close_decisions_panel()
        # Closed floats are still measured during redraws.
        await _render_status(session, 80, 24)
        assert not app.decisions_panel_active
        assert session.layout.has_focus(session.default_buffer)
    finally:
        await app.close()


def _card_bounds(screen: Screen, width: int, height: int) -> tuple[int, int, int, int]:
    cells = [
        (x, y)
        for y in range(height)
        for x in range(width)
        if "class:overlay" in screen.data_buffer[y][x].style
    ]
    assert cells
    return (
        min(x for x, _ in cells),
        max(x for x, _ in cells),
        min(y for _, y in cells),
        max(y for _, y in cells),
    )


@pytest.mark.asyncio
async def test_status_card_render_is_centered_and_bounded(tmp_path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    for _ in range(40):
        app._transcript.append(Text("#" * 96))
    app._status_card.set_lines(_lines(["status", "──────", "x" * 200]))
    app._status_card_open = True

    screen = await _render_status(session, 100, 30)
    left, right, top, bottom = _card_bounds(screen, 100, 30)
    assert right - left + 1 == 72
    assert bottom - top + 1 < 30
    beside = {
        screen.data_buffer[y][x].char
        for y in range(top - 1, bottom + 2)
        for x in (left - 1, right + 1)
    } | {
        screen.data_buffer[y][x].char
        for y in (top - 1, bottom + 1)
        for x in range(left - 1, right + 2)
    }
    assert beside == {" "}, "transcript text touches the card border"


@pytest.mark.asyncio
async def test_status_card_small_terminal_scrolls_and_clamps(tmp_path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    app._status_card.set_lines(_lines([f"line {index}" for index in range(20)]))
    app._status_card_open = True

    screen = await _render_status(session, 24, 7)
    left, right, top, bottom = _card_bounds(screen, 24, 7)
    assert right - left + 1 == 20
    assert bottom - top + 1 == 3

    app._status_card.bottom()
    assert app._status_card.offset == 19
    app._status_card.scroll(100)
    assert app._status_card.offset == 19
    app._status_card.top()
    assert app._status_card.offset == 0


def test_status_card_content_is_width_bounded() -> None:
    card = OverlayControl()
    card.set_lines(_lines(["x" * 100]))
    content = card.create_content(width=12, height=3)

    rendered = "".join(text for _, text in content.get_line(1))
    assert len(rendered) == 12
    assert rendered.startswith("│")
    assert rendered.endswith("│")


class _FixedReceiver:
    def __init__(self, state: ReceiverState) -> None:
        self._state = state

    def snapshot(self) -> ReceiverState:
        return self._state

    def stop(self) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(("lost", "suffix"), [(None, ""), (0, ""), (3, " · up to 3 captures lost at receiver restart")])
async def test_status_card_renders_the_receiver_line(tmp_path, lost, suffix) -> None:
    exported = TelemetryStatus(True, "healthy", None, time.time_ns() - 5 * 10**9)
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
        telemetry=Telemetry(_StatusOnlyTelemetry(exported), _FixedReceiver(
            ReceiverState("ready", capture={"receiver_down_unrecorded_attempts": lost}),
        )),
        otel_endpoint="http://127.0.0.1:4323/v1/traces",
    )
    try:
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        app.open_status_card(app.slash_status())

        screen = await _render_status(session, 160, 30)
        rows = [
            "".join(screen.data_buffer[y][x].char for x in range(160)) for y in range(30)
        ]
        receiver_rows = [index for index, row in enumerate(rows) if "otel receiver:" in row]
        assert len(receiver_rows) == 1, rows
        assert "otel receiver: http://127.0.0.1:4323/v1/traces ready, last export ok" in rows[receiver_rows[0]]
        # The card wraps a long value onto the rows below it.
        card = " ".join(row.strip(" │") for row in rows[receiver_rows[0]:])
        assert ("captures lost" in card) == bool(suffix), rows
        assert " ".join(suffix.split()) in " ".join(card.split()), rows
    finally:
        await app.close()


def _version(state: str, action: str | None, *, relaunched: bool = False, stale: int = 0) -> dict:
    return {
        "state": state, "producer_protocol": 1, "receiver_protocol": 0 if action == "stop_receiver" else 2,
        "action": action, "relaunched": relaunched,
        "stale_producers": [
            {"pid": 4000 + index, "kind": "subscription_proxy", "producer_protocol": 0, "first_seen_ns": index,
             "unsent": 3}
            for index in range(stale)
        ],
        "stale_producers_omitted": 0,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("receiver", "expected"), [
    (ReceiverState("error", "receiver_version_mismatch", version=_version("receiver_version_mismatch", "stop_receiver")),
     ("error (receiver_version_mismatch: receiver protocol 0, this build 1), last export ok",
      "· captures are not recorded; stop `zeta otel receiver` and a zeta session restarts it from the installed build")),
    (ReceiverState("error", "receiver_version_mismatch", version=_version("receiver_version_mismatch", "wait_idle")),
     ("· captures are not recorded; replaces it when older sessions are idle",)),
    (ReceiverState("error", "receiver_version_mismatch", version=_version("receiver_version_mismatch", "restart_session")),
     ("· captures from this session are not recorded; restart this session",)),
    (ReceiverState("error", "receiver_version_mismatch",
                   version=_version("receiver_version_mismatch", "restart_session", relaunched=True)),
     (f"· the receiver this process launched ({sys.executable}) still speaks protocol 2; restart this session",)),
    (ReceiverState("starting", version=_version("replacing", None)), ("starting (replacing receiver protocol 2), last export",)),
    (ReceiverState("starting", "for 42s, last progress 3s ago"), ("starting (for 42s, last progress 3s ago), last export",)),
    (ReceiverState("ready", version=_version("compatible", None, stale=1)),
     ("ready, last export ok", "· at least 3 captures not recorded by subscription_proxy pid 4000 (protocol 0); restart it")),
])
async def test_status_card_renders_the_receiver_version(tmp_path, receiver, expected) -> None:
    exported = TelemetryStatus(True, "healthy", None, time.time_ns() - 5 * 10**9)
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
        telemetry=Telemetry(_StatusOnlyTelemetry(exported), _FixedReceiver(receiver)),
        otel_endpoint="http://127.0.0.1:4323/v1/traces",
    )
    try:
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        app.open_status_card(app.slash_status())

        screen = await _render_status(session, 160, 40)
        rows = [
            "".join(screen.data_buffer[y][x].char for x in range(160)) for y in range(40)
        ]
        start = next(index for index, row in enumerate(rows) if "otel receiver:" in row)
        # The card wraps a long value (and the interpreter path) anywhere: compare without whitespace.
        card = "".join("".join(row.strip(" │") for row in rows[start:]).split())
        for fragment in expected:
            assert "".join(fragment.split()) in card, rows
    finally:
        await app.close()


class _StatusOnlyTelemetry:
    """A telemetry implementation that reports a fixed exporter state."""

    def __init__(self, status: TelemetryStatus) -> None:
        self._status = status

    def status(self) -> TelemetryStatus:
        return self._status

    def exporter_health(self) -> None:
        return None

    def shutdown(self) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (None, "otel: off"),
        (TelemetryStatus(True, "healthy"), "otel: healthy (127.0.0.1:4318)"),
        (
            TelemetryStatus(True, "degraded", "export_unavailable"),
            "otel: degraded (export unavailable)",
        ),
    ],
    ids=["off", "healthy", "degraded"],
)
async def test_status_card_renders_otel_state(
    tmp_path, status: TelemetryStatus | None, expected: str
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
        telemetry=None if status is None else Telemetry(_StatusOnlyTelemetry(status)),
        otel_endpoint=None if status is None else "http://127.0.0.1:4318/v1/traces",
    )
    try:
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        app.open_status_card(app.slash_status())

        screen = await _render_status(session, 100, 30)
        rows = [
            "".join(screen.data_buffer[y][x].char for x in range(100)) for y in range(30)
        ]
        otel_rows = [row for row in rows if "otel:" in row]
        assert [expected in row for row in otel_rows] == [True], otel_rows
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_relay_authority_command_reaches_viewed_tui_status_card(tmp_path, monkeypatch):
    home = tmp_path / "home"
    registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    manager = SessionManager(home)
    try:
        project = await asyncio.to_thread(registry.create_project, "test", "relay authority", tmp_path)
        opened = await asyncio.to_thread(
            manager.create, provider="codex", model="offline", cwd=tmp_path, project_id=project.project_id,
        )
        loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty(), project_registry=registry)
        loop.tool_registry.project_registry = registry
        loop.configure_relay(manager, opened.metadata, durable=False)
        app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), force_terminal=True))
        session = app._make_session()
        app._active_session = session
        app._install_full_screen_layout(session)
        try:
            app._submit_input("/relay-authority set remote/Project/b remote/Project/A")
            await await_submission_pipeline(app)
            assert "relay assignment senders: remote/Project/A, remote/Project/b" in "\n".join(app._transcript.lines(100))
            for viewed in (opened.store.session_dir, opened.store.session_dir / "children" / ("a" * 32)):
                # test-contract: seam select a child while retaining the live parent loop.
                monkeypatch.setattr(app, "_viewed_session_path", lambda path=viewed: path)
                app._submit_input("/status")
                await await_or_fail(app._overlay_load, what="relay authority status card")
                # test-contract: seam render the content of the live status control.
                card = app._status_card.create_content(width=120, height=app._status_card.line_count + 2)
                rendered = "\n".join(
                    "".join(text for _, text in card.get_line(i)) for i in range(card.line_count)
                )
                senders = "remote/Project/A, remote/Project/b" if viewed == opened.store.session_dir else "none"
                assert f"relay_assignment_senders: {senders}" in rendered
                app.close_status_card()
            assert await app.slash_relay_authority("") == "relay assignment senders: none"
            assert "top-level project session" in await app.slash_relay_authority("clear")
            assert opened.metadata.relay_assignment_senders == ("remote/Project/A", "remote/Project/b")
            # test-contract: seam return to the root view before clearing its policy.
            monkeypatch.setattr(app, "_viewed_session_path", lambda: opened.store.session_dir)
            for arg in ("on", "off"):
                assert await app.slash_relay_authority(arg) == "usage: /relay-authority [set <address>...|clear]"
            assert await app.slash_relay_authority("clear") == "relay assignment senders: none"
            assert opened.metadata.relay_assignment_senders == ()
        finally:
            await app.close()
    finally:
        registry._storage_lease.close()


@pytest.mark.asyncio
async def test_resident_budget_command_reaches_viewed_tui_status_card_and_bar(tmp_path, monkeypatch):
    from zeta.core.session_tree_budget import BudgetWindowSnapshot
    from zeta.storage_format import advance, writer_epoch
    from zeta.tui.layout import viewed_session_status
    from zeta.tui.render import format_status

    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=writer_epoch())
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path,
    )
    loop = AgentLoop(
        FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty(), budget_home=home,
    )
    app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), force_terminal=True))
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    try:
        assert await app.slash_resident_budget("") == "resident budget: not enabled"
        assert await app.slash_resident_budget("enable 200") == "usage: /resident-budget [enable [no-assignment-ceiling] [no-token-ceiling]]"
        app._submit_input("/resident-budget enable")
        await await_submission_pipeline(app)
        transcript_text = "\n".join(app._transcript.lines(100))
        assert "resident budget: enabled" in transcript_text
        assert "assignments: 0/200 (remaining 200)" in transcript_text
        assert isinstance(loop.session_tree_budget_snapshot, BudgetWindowSnapshot)
        assert loop.session_tree_budget_snapshot.assignments is not None
        assert "assignments 0/200" in format_status(**viewed_session_status(app)).plain

        # Admit one assignment and verify /resident-budget and /status render the same viewed object.
        owner = await loop.prepare_session_tree_budget()
        assert owner is not None
        await owner.admit_assignments(["1" * 32])
        assert "assignments: 1/200 (remaining 199)" in await app.slash_resident_budget("")
        assert "reconciling: 1" in await app.slash_resident_budget("")
        assert "assignments 1/200" in format_status(**viewed_session_status(app)).plain

        # A repeated enable on a resident root writes no receipt; a real change writes one.
        operations = opened.store.session_dir / "session_tree_budget_operations"
        await app.slash_resident_budget("enable")
        assert not operations.exists() or not list(operations.iterdir())
        assert "assignments: 1 (no ceiling)" in await app.slash_resident_budget("enable no-assignment-ceiling")
        assert len(list(operations.iterdir())) == 1
        await app.slash_resident_budget("enable no-assignment-ceiling")
        assert len(list(operations.iterdir())) == 1
        assert "assignments 1 (no ceiling)" in format_status(**viewed_session_status(app)).plain

        child_dir = opened.store.session_dir / "children" / ("a" * 32)
        for viewed in (opened.store.session_dir, child_dir):
            # test-contract: seam select a child view while retaining the live parent loop.
            monkeypatch.setattr(app, "_viewed_session_path", lambda path=viewed: path)
            app._submit_input("/status")
            await await_or_fail(app._overlay_load, what="resident budget status card")
            card = app._status_card.create_content(width=120, height=app._status_card.line_count + 2)
            rendered = "\n".join(
                "".join(text for _, text in card.get_line(i)) for i in range(card.line_count)
            )
            if viewed == opened.store.session_dir:
                assert "assignments: 1 (no ceiling)" in rendered
                assert "reconciling: 1" in rendered
            else:
                assert "assignments: 1" not in rendered
                assert "reconciling: 1" not in rendered
            app.close_status_card()

        # test-contract: seam select the child view for /resident-budget without changing the live root loop.
        monkeypatch.setattr(app, "_viewed_session_path", lambda: child_dir)
        monkeypatch.setattr(
            app._agent_navigation, "child_metadata",
            lambda: {"handle": f"{opened.metadata.session_id}:{'a' * 32}", "state": "waiting", "model": "offline"},
        )
        assert await app.slash_resident_budget("") == "resident budget: not enabled"
        assert "idle top-level root session" in await app.slash_resident_budget("enable")
        child_bar = format_status(**viewed_session_status(app)).plain
        assert "root budget today" in child_bar
        assert "assignments" not in child_bar
    finally:
        await app.close()
