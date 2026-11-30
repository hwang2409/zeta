from __future__ import annotations

from io import StringIO
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.application.current import set_app
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.layout.screen import Screen
from rich.console import Console
from rich.text import Text

from tests.support.fake_backend import FakeBackend
from tests.support.owned import owned_app
from tests.support.tui_render import render_full_screen
from zeta.accounts.availability import AccountDisplay
from zeta.accounts.registry import AccountId
from zeta.accounts.session import AccountListSnapshot
from zeta.core.store import ConversationStore
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.app import FullScreenPromptSession, TUIApp
from zeta.tui.layout import COMPOSER_CONTENT_PADDING, COMPOSER_PAD_Y
from zeta.tui.word_wrap import WordWrapWindow


def _app(
    tmp_path: Path, *, cwd: Path | None = None
) -> tuple[TUIApp, FullScreenPromptSession]:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions", cwd=cwd),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(
            file=StringIO(),
            force_terminal=True,
            color_system="truecolor",
        ),
    )
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    return app, session


def _composer_rows(screen: Screen, width: int) -> list[int]:
    return [
        y
        for y in range(len(screen.data_buffer))
        if any(
            "class:text-area" in screen.data_buffer[y][x].style for x in range(width)
        )
    ]


def _layout_metrics(
    session: FullScreenPromptSession, width: int
) -> tuple[int, int, int, int, bool]:
    screen = render_full_screen(session, width)
    content = session.layout.container.children[0].content
    bottom = content.children[1]
    footer_on_bottom = any(
        "status-bar" in screen.data_buffer[23][x].style for x in range(width)
    )
    content_height = bottom.preferred_height(width, 24).preferred
    return (
        len(_composer_rows(screen, width)),
        24 - bottom.height,
        bottom.height,
        content_height,
        footer_on_bottom,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("input_text", ["@./", "/"])
@pytest.mark.parametrize("bottom_rows", ["none", "todo", "queued"])
async def test_completion_menu_touches_composer_with_other_bottom_rows_visible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_text: str,
    bottom_rows: str,
) -> None:
    completion_dir = tmp_path / "completion-candidates"
    completion_dir.mkdir()
    for index in range(4):
        (completion_dir / f"candidate-{index}").touch()

    app, session = _app(tmp_path, cwd=completion_dir)
    session.app.output = SimpleNamespace(
        get_size=lambda: Size(rows=24, columns=80),
    )
    if bottom_rows == "todo":
        app.loop.store.set_todo_items(
            [{"content": "visible milestone", "status": "in_progress"}]
        )
    elif bottom_rows == "queued":
        monkeypatch.setattr(
            TUIApp, "queued_messages", property(lambda _self: ("queued follow-up",))
        )

    session.default_buffer.set_document(Document(input_text))
    with set_app(session.app):
        session.app.layout.focus(session.default_buffer)
        await session.default_buffer._async_completer(
            select_first=False,
            select_last=False,
            insert_common_part=False,
            complete_event=CompleteEvent(completion_requested=True),
        )
    screen = render_full_screen(session, 80, 24)
    with set_app(session.app):
        screen.draw_all_floats()

    completion_rows = [
        row
        for row in range(24)
        if any(
            "completion-menu.completion" in screen.data_buffer[row][column].style
            for column in range(80)
        )
    ]
    composer_top = min(_composer_rows(screen, 80))

    assert completion_rows
    assert completion_rows[-1] + 1 == composer_top
    assert session.default_buffer.text == input_text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("width", "expected_rows"),
    [
        (40, 4 + 2 * COMPOSER_PAD_Y),
        (80, 2 + 2 * COMPOSER_PAD_Y),
        (120, 2 + 2 * COMPOSER_PAD_Y),
    ],
)
async def test_composer_height_tracks_word_wrap(
    tmp_path: Path, width: int, expected_rows: int
) -> None:
    _, session = _app(tmp_path)
    session.default_buffer.set_document(Document("x" * 140))

    rows = _composer_rows(render_full_screen(session, width), width)

    assert len(rows) == expected_rows


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_width", [80, 120])
@pytest.mark.parametrize(
    ("input_text", "expected_rows"),
    [
        pytest.param("short", 1 + 2 * COMPOSER_PAD_Y, id="one-line"),
        pytest.param("wrapped input " * 9, 2 + 2 * COMPOSER_PAD_Y, id="grown"),
    ],
)
async def test_composer_fill_and_footer_share_terminal_edges(
    tmp_path: Path, terminal_width: int, input_text: str, expected_rows: int
) -> None:
    _, session = _app(tmp_path)
    session.app.output = SimpleNamespace(
        get_size=lambda: Size(rows=24, columns=terminal_width),
    )
    with set_app(session.app):
        session.default_buffer.set_document(Document(input_text))
    screen = render_full_screen(session, terminal_width)

    composer_rows = _composer_rows(screen, terminal_width)
    assert len(composer_rows) == expected_rows
    assert all(
        all(
            "class:text-area" in screen.data_buffer[row][column].style
            for column in range(terminal_width)
        )
        for row in composer_rows
    )

    footer_row = next(
        row
        for row in range(len(screen.data_buffer))
        if any(
            "status-bar" in screen.data_buffer[row][column].style
            for column in range(terminal_width)
        )
    )
    footer_text = [
        screen.data_buffer[footer_row][column].char for column in range(terminal_width)
    ]
    first_footer_character = next(
        column for column in range(terminal_width) if footer_text[column] != " "
    )
    prompt_column = next(
        column
        for row in composer_rows
        for column in range(terminal_width)
        if screen.data_buffer[row][column].char == "›"
    )
    prompt_row = next(
        row
        for row in composer_rows
        if screen.data_buffer[row][prompt_column].char == "›"
    )
    if input_text == "short":
        assert composer_rows == list(range(prompt_row - 1, prompt_row + 2))
        assert all(
            not any(
                screen.data_buffer[row][column].char.strip()
                for column in range(terminal_width)
            )
            for row in (composer_rows[0], composer_rows[-1])
        )
    assert first_footer_character == prompt_column == COMPOSER_CONTENT_PADDING
    last_footer_character = next(
        column
        for column in range(terminal_width - 1, -1, -1)
        if footer_text[column] != " "
    )
    assert last_footer_character == terminal_width - COMPOSER_CONTENT_PADDING - 1


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_width", [60, 80, 120])
async def test_wide_cwd_footer_marker_reaches_composer_edge(
    tmp_path: Path, terminal_width: int
) -> None:
    cwd = tmp_path / "项目"
    cwd.mkdir()
    _, session = _app(tmp_path, cwd=cwd)
    screen = render_full_screen(session, terminal_width)
    footer_row = max(
        row
        for row in range(len(screen.data_buffer))
        if any(
            "status-bar" in screen.data_buffer[row][column].style
            for column in range(terminal_width)
        )
    )
    footer_text = [
        screen.data_buffer[footer_row][column].char for column in range(terminal_width)
    ]
    last_footer_character = next(
        column
        for column in range(terminal_width - 1, -1, -1)
        if footer_text[column] != " "
    )
    assert last_footer_character <= terminal_width - COMPOSER_CONTENT_PADDING - 1


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_width", [30])
async def test_wide_status_does_not_overflow_footer(
    tmp_path: Path, terminal_width: int
) -> None:
    cwd = tmp_path / "项目"
    cwd.mkdir()
    app, session = _app(tmp_path, cwd=cwd)
    app.model = "😀" * 30
    screen = render_full_screen(session, terminal_width)
    footer_row = next(
        row
        for row in range(len(screen.data_buffer))
        if any(
            "status-bar" in screen.data_buffer[row][column].style
            for column in range(terminal_width)
        )
    )
    assert all(
        screen.data_buffer[footer_row][column].char != "·"
        for column in range(terminal_width - COMPOSER_CONTENT_PADDING, terminal_width)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected_rows"),
    [
        ("", 1 + 2 * COMPOSER_PAD_Y),
        ("short", 1 + 2 * COMPOSER_PAD_Y),
        ("first line\nsecond line", 2 + 2 * COMPOSER_PAD_Y),
    ],
)
async def test_composer_height_shrinks_with_deleted_content(
    tmp_path: Path, text: str, expected_rows: int
) -> None:
    _, session = _app(tmp_path)
    session.default_buffer.set_document(Document(text))

    rows = _composer_rows(render_full_screen(session, 80), 80)

    assert len(rows) == expected_rows


@pytest.mark.asyncio
async def test_composer_height_caps_and_keeps_cursor_visible(tmp_path: Path) -> None:
    _, session = _app(tmp_path)
    text = " ".join(f"word{index}" for index in range(100))
    session.default_buffer.set_document(Document(text, cursor_position=len(text)))

    screen = render_full_screen(session, 80)
    rows = _composer_rows(screen, 80)
    composer_window = next(
        window
        for window in session.layout.find_all_windows()
        if getattr(window.content, "buffer", None) is session.default_buffer
    )
    cursor = screen.get_cursor_position(composer_window)

    assert len(rows) == WordWrapWindow.MAX_COMPOSER_ROWS + 2 * COMPOSER_PAD_Y
    assert cursor.y in rows

    session.default_buffer.set_document(Document())
    assert len(_composer_rows(render_full_screen(session, 80), 80)) == 1 + 2 * COMPOSER_PAD_Y


@pytest.mark.asyncio
async def test_accounts_picker_keeps_composer_height(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, session = _app(tmp_path)
    async with owned_app(app):
        width, height = 80, 10
        session.app.output = SimpleNamespace(
            get_size=lambda: Size(rows=height, columns=width),
        )
        app._transcript.append(Text("\n".join(f"transcript row {i}" for i in range(20))))
        accounts = tuple(AccountId("codex", f"account-{i}") for i in range(6))

        async def list_snapshot() -> AccountListSnapshot:
            return AccountListSnapshot(
                tuple(AccountDisplay(account, account.name) for account in accounts),
                {"codex": accounts[0]},
                {"codex": accounts[0]},
            )

        monkeypatch.setattr(
            app.loop, "account_context",
            SimpleNamespace(list_snapshot=list_snapshot, switching_unavailable=None),
            raising=False,
        )

        def paint() -> Screen:
            session.app.render_counter += 1
            return render_full_screen(session, width, height)

        before = len(_composer_rows(paint(), width))
        assert before == 1 + 2 * COMPOSER_PAD_Y

        def picker_drawn(screen: Screen) -> bool:
            return any(
                "select an account" in "".join(screen.data_buffer[y][x].char for x in range(width))
                for y in range(height)
            )

        await app.slash_accounts("")
        opened = paint()
        assert picker_drawn(opened)
        assert len(_composer_rows(opened, width)) == before, "the picker shrank the composer"

        app._picker_cancel()
        closed = paint()
        assert not picker_drawn(closed)
        assert len(_composer_rows(closed, width)) == before


@pytest.mark.asyncio
async def test_short_terminal_shrinks_multiline_composer(tmp_path: Path) -> None:
    app, session = _app(tmp_path)
    app._transcript.append(Text("transcript row"))
    text = "\n".join(f"line {index}" for index in range(9))
    session.default_buffer.set_document(Document(text, cursor_position=len(text)))

    screen = render_full_screen(session, 80, height=10)
    composer_rows = _composer_rows(screen, 80)
    composer_window = next(
        window
        for window in session.layout.find_all_windows()
        if getattr(window.content, "buffer", None) is session.default_buffer
    )
    cursor = screen.get_cursor_position(composer_window)
    output = "\n".join(
        "".join(screen.data_buffer[y][x].char for x in range(80)) for y in range(10)
    )

    assert 1 <= len(composer_rows) < WordWrapWindow.MAX_COMPOSER_ROWS
    assert cursor.y in composer_rows
    assert all(
        not any(screen.data_buffer[row][column].char.strip() for column in range(80))
        for row in (composer_rows[0], composer_rows[-1])
    )
    assert "transcript row" in output
    assert "status-bar" in "".join(screen.data_buffer[9][x].style for x in range(80))
    assert "Window too small" not in output


@pytest.mark.asyncio
async def test_composer_reclaims_transcript_rows_through_submit(tmp_path: Path) -> None:
    app, session = _app(tmp_path)

    states = [
        (80, Document()),
        (80, Document("x" * 140)),
        (40, Document("x" * 140)),
        (40, Document("short")),
    ]
    metrics = []
    for width, document in states:
        session.default_buffer.set_document(document)
        metrics.append(_layout_metrics(session, width))

    app._submit_input(session.default_buffer.text)
    session.default_buffer.reset()
    metrics.append(_layout_metrics(session, 40))

    for _, _, chrome, content_height, footer_on_bottom in metrics:
        assert chrome == content_height
        assert footer_on_bottom

    for previous, current in pairwise(metrics):
        previous_composer, previous_transcript = previous[:2]
        current_composer, current_transcript = current[:2]
        assert current_transcript == previous_transcript - (
            current_composer - previous_composer
        )
