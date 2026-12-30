"""First-screen resume rows: which sessions qualify, the keys, and the real resume route."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import pytest
from prompt_toolkit.application.current import create_app_session
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.formatted_text import fragment_list_to_text, to_formatted_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output import DummyOutput
from rich.console import Console

import zeta.cli.main as cli_main_module
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from zeta.core.resume_candidates import ResumeCandidate, resume_candidates
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.protocol.types import ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp
from zeta.tui.bootstrap import create_app
from zeta.tui.runtime.resume_choices import ResumeChoices


def _resume(cwd: str, description: str) -> dict[str, object]:
    return {
        "account_pins": "pending", "background": True, "cwd": cwd, "depth": 1,
        "description": description, "effective_max_turns": None, "explicit_finish": False,
        "follow_up": False, "model": "gpt-5.6-sol",
        "preset": {
            "accepts_follow_ups": False, "allow_delegation": False, "explicit_finish": False,
            "max_child_depth": None, "max_turns": None, "name": "general", "preamble": "",
            "prompt_suffix": "", "source": "builtin", "tool_names": None,
        },
        "provider": "codex", "requested_max_turns": None, "requested_model": None,
        "selected_accounts": {},
    }


def _running_child(store: ConversationStore, description: str, *, recoverable: bool = True) -> None:
    index = store.allocate_agent_index()
    store.register_agent_child(
        ToolCall(f"call-{index}", "agent", {"prompt": description}),
        child_session_path=f"agents/{index}",
        description=description,
        background=recoverable,
        child_instance_id=f"{store.session_id}:{index}",
        resume=_resume(str(store.cwd), description) if recoverable else None,
    )


def _session(manager: SessionManager, cwd: Path, *children: str, name: str = "") -> str:
    opened = manager.create(provider="codex", model="offline", cwd=cwd, name=name)
    try:
        for description in children:
            _running_child(opened.store, description)
    finally:
        opened.store.close()
    return opened.metadata.session_id


def test_candidates_are_newest_idle_sessions_here_with_recoverable_children(tmp_path: Path) -> None:
    here, elsewhere = tmp_path / "here", tmp_path / "elsewhere"
    here.mkdir()
    elsewhere.mkdir()
    manager = SessionManager(tmp_path / "home")
    oldest = _session(manager, here, "old lead")
    no_children = _session(manager, here)
    foreground_only = manager.create(provider="codex", model="offline", cwd=here)
    _running_child(foreground_only.store, "blocking child", recoverable=False)
    foreground_only.store.close()
    other_dir = _session(manager, elsewhere, "other lead")
    newer = [_session(manager, here, f"lead {index}", "worker", name=f"orch {index}") for index in range(3)]
    in_use = manager.open(_session(manager, here, "busy lead"))
    current = _session(manager, here, "current lead")
    # A transcript is never read: a broken one does not change the result.
    for session_id in (*newer, oldest):
        (manager.sessions_dir / session_id / "conversation.jsonl").write_bytes(b"\x00not json")
    try:
        found = resume_candidates(manager, project_id=None, cwd=str(here.resolve()), exclude=current)
    finally:
        in_use.store.close()

    assert [item.session_id for item in found] == newer[::-1]
    assert [(item.name, item.running_children, item.latest_child) for item in found] == [
        ("orch 2", 2, "worker"), ("orch 1", 2, "worker"), ("orch 0", 2, "worker"),
    ]
    assert {oldest, no_children, foreground_only.metadata.session_id, other_dir}.isdisjoint(
        item.session_id for item in found
    )


def _candidate(session_id: str) -> ResumeCandidate:
    return ResumeCandidate(session_id, "", "2026-12-30T00:00:00+00:00", 1, f"lead {session_id}")


def _rows_text(session: object) -> str:
    for window in session.layout.find_all_windows():
        content = window.content
        if isinstance(content, FormattedTextControl):
            text = fragment_list_to_text(to_formatted_text(content.text))
            if "resume a session" in text:
                return text
    return ""


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [EditingMode.EMACS, EditingMode.VI])
async def test_ctrl_x_digit_resumes_the_row_and_digits_still_type(tmp_path: Path, mode: EditingMode) -> None:
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "home",
        console=Console(file=io.StringIO(), force_terminal=False, width=120),
    )
    app.vim_mode = mode is EditingMode.VI
    changed = asyncio.Event()
    app.resume_choices = ResumeChoices(lambda: (_candidate("aaaa1111"), _candidate("bbbb2222")))
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        session = app._make_session()
        app._invalidate_prompt = changed.set  # type: ignore[method-assign]
        running = asyncio.create_task(app.run(session))
        try:
            buffer = session.default_buffer
            while app.resume_choices.count(True) != 2:
                changed.clear()
                await await_or_fail(changed.wait(), what="resume rows loaded")
            rows = _rows_text(session)
            assert "ctrl+x 1" in rows and "lead aaaa1111" in rows and "ctrl+x 2" in rows

            buffer.on_text_changed += lambda _buffer: changed.set()
            changed.clear()
            pipe.send_text("1")
            await await_or_fail(changed.wait(), what="digit typed")
            assert buffer.text == "1"  # a bare digit is typing, never a pick
            assert app.resume_choices.count(app.composer_empty) == 0  # rows hide while typing
            pipe.send_text("\x182")
            changed.clear()
            await await_or_fail(changed.wait(), what="chord typed")
            assert app.resume_choices.requested is None  # no pick over a draft
            buffer.reset()

            pipe.send_text("\x182")  # ctrl+x 2
            await await_or_fail(running, what="resume pick exits the runtime")
            assert app.resume_choices.requested == "bbbb2222"
        finally:
            app.request_exit()
            await await_or_fail(asyncio.gather(running, return_exceptions=True), what="tui shutdown")
            await app.close()


def test_picked_row_reopens_through_the_resume_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "zeta-home"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(project)
    parse = cli_main_module.build_parser().parse_args
    earlier = create_app(parse(["--provider", "codex"]))
    earlier_id = earlier.loop.store.session_id
    _running_child(earlier.loop.store, "image lead")
    asyncio.run(earlier.close())

    opened: list[tuple[str, object]] = []

    def create(args: object) -> object:
        opened.append((args.resume, args.continue_session))
        return create_app(args)

    async def run_tui(app: TUIApp, _args: object) -> tuple[bool, bool]:
        if len(opened) == 1:
            await await_or_fail(app.resume_choices.start(lambda: None), what="candidates")
            app.resume_choices.choose(0, app.request_exit)
        else:
            assert app.loop.store.session_id == earlier_id
            assert app.resume_choices.start(lambda: None) is None  # a resumed session offers none
        await app.close()
        return False, False

    # test-contract: seam run the real bootstrap without the terminal gate of the CLI entry.
    monkeypatch.setattr(cli_main_module, "_create_tui_app", create)
    # test-contract: seam run the real TUI entry without opening a terminal.
    monkeypatch.setattr(cli_main_module, "_run_tui", run_tui)
    assert cli_main_module.main(["--provider", "codex"]) == 0
    assert opened == [(None, False), (earlier_id, False)]
