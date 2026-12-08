"""A long URL stays one clickable OSC 8 link when the full-screen TUI wraps it.

These run the real TUI paint path: stored rows replayed into the transcript and
the /decisions popup, rendered by prompt-toolkit to raw terminal bytes.
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit.application import create_app_session, set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console

from tests.support.fake_backend import FakeBackend
from tests.support.owned import owned_app
from tests.support.terminal_links import written_links
from zeta.attention_decisions import DecisionItem
from zeta.attention_records import AttentionRecord
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

URL = "https://github.com/hwang2409/zeta/pull/2178/files#diff-" + "0123456789abcdef" * 8


def _frame(session) -> str:
    output = session.app.output
    output.stdout.seek(0)
    output.stdout.truncate()
    with set_app(session.app):
        session.app.renderer.reset()
        session.app.renderer.render(session.app, session.app.layout)
        output.flush()
    return output.stdout.getvalue()


def _decision(why: str) -> DecisionItem:
    record = AttentionRecord(
        id="a" * 32,
        created_at="2026-01-01T00:00:00Z",
        session_id="1" * 32,
        project_id="p",
        entry_id=None,
        entry_seq=None,
        lane="orchestrator",
        title="Review the PR",
        why=why,
        options=(f"open {URL}", "skip"),
        recommendation=None,
        status="open",
    )
    return DecisionItem("1" * 32, "p", "proj", record)


def _app(store: ConversationStore) -> TUIApp:
    return TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True),
    )


def _output() -> Vt100_Output:
    return Vt100_Output(StringIO(), lambda: Size(rows=30, columns=100), enable_cpr=False)


@pytest.mark.asyncio
async def test_long_url_is_one_link_after_transcript_replay_and_rebuild(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent(f"Opened the PR: {URL}.")])
    )
    app = _app(store)
    try:
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=_output()):
            async with owned_app(app):
                session = app._make_session()
                app._active_session = session
                app._install_full_screen_layout(session)
                # The transcript is rebuilt from the store, as on resume.
                await app._rebuild_transcript_async()
                assert written_links(_frame(session)) == {URL: URL}, (
                    "the wrapped URL is not one OSC 8 link on every row"
                )
                # A later rebuild of the same rows links the same target.
                await app._rebuild_transcript_async()
                assert written_links(_frame(session)) == {URL: URL}
                # Search and copy read fragment text: it holds no escape bytes.
                rows = app._transcript._parsed_lines(96)
                assert not any("\x1b" in text for row in rows for _, text, *_ in row)
                texts = ["".join(fragment[1] for fragment in row).strip() for row in rows]
                assert texts[0] == "Opened the PR:"
                assert "".join(texts[1:]) == URL + "."
    finally:
        store.close()


@pytest.mark.asyncio
async def test_long_url_is_one_link_in_the_decisions_popup(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    app = _app(store)
    try:
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=_output()):
            async with owned_app(app):
                session = app._make_session()
                app._active_session = session
                app._install_full_screen_layout(session)
                assert app._show_decisions_panel()
                app._decisions_panel.set_items([_decision(f"see {URL} first")])
                app._decisions_panel_control.set_lines(
                    app._decisions_panel.render_lines(), overflow_hint=True
                )
                # The context and the first option each wrap over rows of the
                # 68-column popup; every row of both links to the whole URL.
                assert written_links(_frame(session)) == {URL: URL + URL}, (
                    "the wrapped URL is not one OSC 8 link on every popup row"
                )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_user_band_margins_never_extend_a_link(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    # The URL ends exactly at the band's right edge, which the margins copy.
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent(f"see {URL} now")]),
            MessageOrigin.USER,
        )
    )
    app = _app(store)
    try:
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=_output()):
            async with owned_app(app):
                session = app._make_session()
                app._active_session = session
                app._install_full_screen_layout(session)
                await app._rebuild_transcript_async()
                assert written_links(_frame(session)) == {URL: URL}, (
                    "the user band's margin cells were written inside the link"
                )
    finally:
        store.close()
