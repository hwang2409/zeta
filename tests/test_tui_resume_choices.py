"""First-screen resume rows: which sessions qualify, the keys, and the resume route."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.application.current import create_app_session
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.formatted_text import fragment_list_to_text, to_formatted_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output import DummyOutput
from rich.console import Console

import zeta.cli.main as cli_main_module
import zeta.core.resume_candidates as candidates_module
import zeta.server.handlers.resources.resume_candidates as serve_candidates
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.test_server_session_list_scope import connect
from tests.test_server_session_read import Harness
from zeta.core.resume_candidates import (
    ResumeScan,
    ScanCancelled,
    project_filter,
    resume_candidates,
)
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.project_registry import ProjectRegistry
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


def _child(parent: ConversationStore, description: str, state: str = "running", *, recoverable: bool = True):
    """Register a child marker on ``parent`` and give the child the named lifecycle state;
    return the open child store, or None for a child that never started."""
    index = parent.allocate_agent_index()
    handle = f"{parent.session_id}:{index}"
    call = ToolCall(f"call-{index}", "agent", {"prompt": description})
    child_dir = parent.session_dir / "agents" / str(index)
    parent.register_agent_child(
        call, child_session_path=str(child_dir), description=description, background=recoverable,
        child_instance_id=handle, resume=_resume(str(parent.cwd), description) if recoverable else None,
    )
    if state == "unstarted":
        return None
    child = ConversationStore(parent.session_dir / "agents", session_id=str(index), cwd=parent.cwd)
    child.mark_agent_parent(call.id)
    child.start_agent_lifecycle(
        model="offline", handle=handle, started_at="2026-12-30T00:00:00+00:00", depth=1,
        agent_type="general", description=description,
    )
    if state == "finishing":
        child.persist_child_activity(state="finishing", turns=None, current_step="finishing")
    elif state == "completed":
        child.finish_agent_lifecycle("completed", final_result="done")
    return child


def _session(manager: SessionManager, cwd: Path, name: str, *children: tuple[str, str], **create) -> str:
    opened = manager.create(provider="codex", model="offline", cwd=cwd, name=name, **create)
    try:
        for description, state in children:
            child = _child(opened.store, description, state)
            if child is not None:
                child.close()
    finally:
        opened.store.close()
    return opened.metadata.session_id


async def _offered(app: TUIApp) -> str:
    """The rows the real bootstrap loader paints, as text."""
    await await_or_fail(app.resume_choices.start(lambda: None), what="resume candidates")
    return fragment_list_to_text(app.resume_choices.lines(200))


def _bootstrap(home: Path, cwd: Path, monkeypatch: pytest.MonkeyPatch) -> TUIApp:
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(cwd)
    return create_app(cli_main_module.build_parser().parse_args(["--provider", "codex"]))


@pytest.mark.asyncio
@pytest.mark.parametrize("newer_plain_sessions", [0, 25])
async def test_rows_follow_the_recovery_rule_at_any_depth_past_many_newer_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, newer_plain_sessions: int,
) -> None:
    home, here = tmp_path / "home", tmp_path / "here"
    here.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))

    def seed() -> None:
        manager = SessionManager(home)
        deep = manager.create(provider="codex", model="offline", cwd=here, name="deep-root")
        settled = _child(deep.store, "blocking parent", recoverable=False)
        _child(settled, "grandchild lead").close()  # recovery re-homes it under the root
        settled.close()
        deep.store.close()
        _session(manager, here, "unstarted-root", ("queued lead", "unstarted"))
        _session(manager, here, "stale-root", ("ended lead", "completed"))
        _session(manager, here, "finishing-root", ("reporting lead", "finishing"))
        for index in range(newer_plain_sessions):  # newer sessions with nothing to resume
            _session(manager, here, f"plain-{index}")
        # a transcript is never read: garbage in every one changes nothing
        for path in (home / "sessions").glob("*/conversation.jsonl"):
            path.write_bytes(b"\x00not json")

    await asyncio.to_thread(seed)

    app = await asyncio.to_thread(_bootstrap, home, here, monkeypatch)
    try:
        rows = await _offered(app)
    finally:
        await app.close()
    assert "unstarted-root" in rows and "deep-root · grandchild lead" in rows
    assert "stale-root" not in rows and "finishing-root" not in rows
    assert rows.index("unstarted-root") < rows.index("deep-root")


@pytest.mark.asyncio
async def test_rows_count_sessions_whose_cwd_lies_in_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, root = tmp_path / "home", tmp_path / "repo"
    (root / "worktree").mkdir(parents=True)
    monkeypatch.setenv("ZETA_HOME", str(home))

    def seed() -> str:
        registry = ProjectRegistry(home / "projects")
        project = registry.create_project("alpha", "repo", str(root.resolve())).project_id
        other = registry.create_project("beta", "repo").project_id
        manager = SessionManager(home)
        _session(manager, root / "worktree", "untagged-root", ("lead", "running"), project_id=None, auto_project=False)
        _session(manager, root, "other-root", ("lead", "running"), project_id=other, auto_project=False)
        return project

    project = await asyncio.to_thread(seed)

    app = await asyncio.to_thread(_bootstrap, home, root, monkeypatch)
    try:
        metadata = await asyncio.to_thread(SessionManager(home).read_metadata, app.loop.store.session_id)
        assert metadata.project_id == project
        rows = await _offered(app)
    finally:
        await app.close()
    assert "untagged-root" in rows
    assert "other-root" not in rows


# Holds one session's execution lease in another process until stdin closes.
_HOLD = (
    "import sys; from zeta.core.session import SessionManager; "
    "opened = SessionManager(sys.argv[1]).open(sys.argv[2]); print('held', flush=True); "
    "sys.stdin.read(); opened.store.close()"
)


def _rows_text(session: object) -> str:
    for window in session.layout.find_all_windows():
        content = window.content
        if isinstance(content, FormattedTextControl):
            text = fragment_list_to_text(to_formatted_text(content.text))
            if "resume a session" in text:
                return text
    return ""


async def _until(changed: asyncio.Event, predicate, what: str) -> None:
    while not predicate():
        changed.clear()
        await await_or_fail(changed.wait(), what=what)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [EditingMode.EMACS, EditingMode.VI])
@pytest.mark.parametrize("race", ["claimed", "removed", "none"])
async def test_ctrl_x_digit_opens_the_row_first_and_keeps_this_session_when_it_cannot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: EditingMode, race: str,
) -> None:
    home, here = tmp_path / "home", tmp_path / "here"
    here.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    target = await asyncio.to_thread(_session, SessionManager(home), here, "target-root", ("lead", "running"))
    args = cli_main_module.build_parser().parse_args(["--provider", "codex"])
    app = await asyncio.to_thread(_bootstrap, home, here, monkeypatch)
    app.vim_mode = mode is EditingMode.VI
    app.resume_choices.opener = getattr(cli_main_module, "_resume_opener", lambda _args: None)(args)
    changed = asyncio.Event()
    notices: list[str] = []
    app._handle_background_notice = lambda text: (notices.append(text), changed.set())  # type: ignore[method-assign]
    claim = None
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        session = app._make_session()
        app._invalidate_prompt = changed.set  # type: ignore[method-assign]
        running = asyncio.create_task(app.run(session))
        running.add_done_callback(lambda _task: changed.set())
        try:
            buffer = session.default_buffer
            await _until(changed, lambda: app.resume_choices.count(True) == 1, "resume rows loaded")
            assert "ctrl+x 1" in _rows_text(session) and "target-root" in _rows_text(session)
            buffer.on_text_changed += lambda _buffer: changed.set()
            pipe.send_text("1")
            await _until(changed, lambda: buffer.text == "1", "digit typed")  # a bare digit types
            assert app.resume_choices.count(app.composer_empty) == 0
            buffer.reset()

            if race == "claimed":  # another process opened it after the rows were painted
                claim = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", _HOLD, str(home), target,
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                )
                assert await await_or_fail(claim.stdout.readline(), what="claim held") == b"held\n"
            elif race == "removed":
                await asyncio.to_thread(shutil.rmtree, home / "sessions" / target)
            pipe.send_text("\x181")  # ctrl+x 1
            if race == "none":
                await await_or_fail(running, what="the pick exits this runtime")
                opened = app.resume_choices.take_opened()
                assert opened is not None and opened.loop.store.session_id == target
                await opened.close()
                return
            await _until(changed, lambda: bool(notices) or running.done(), "resume failure notice")
            assert not running.done(), "a failed pick closed the session it came from"
            assert notices[0].startswith(f"resume {target[:8]} failed")
            assert app.resume_choices.take_opened() is None
            await _until(changed, lambda: app.resume_choices.count(True) == 0, "rows refreshed")
        finally:
            app.request_exit()
            await await_or_fail(asyncio.gather(running, return_exceptions=True), what="tui shutdown")
            await app.close()
            if claim is not None:
                claim.stdin.close()
                await await_or_fail(claim.wait(), what="claim released")


@pytest.mark.asyncio
async def test_a_scan_that_stops_before_any_row_paints_the_fallback_without_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, here = tmp_path / "home", tmp_path / "here"
    here.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    leads = [(f"lead {index}", "running") for index in range(6)]
    target = await asyncio.to_thread(_session, SessionManager(home), here, "big-root", *leads)
    app = await asyncio.to_thread(_bootstrap, home, here, monkeypatch)
    sessions = home / "sessions"
    limit = max(path.stat().st_size for path in sessions.glob("*/meta.json")) + 1
    assert (sessions / target / "session_state.json").stat().st_size > limit
    # every meta.json fits the per-file limit; the root's child state does not
    monkeypatch.setattr(candidates_module, "FILE_LIMIT", limit)
    changed = asyncio.Event()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        session = app._make_session()
        session.app.after_render += lambda _app: changed.set()
        running = asyncio.create_task(app.run(session))
        running.add_done_callback(lambda _task: changed.set())
        try:
            await _until(changed, lambda: "zeta --resume" in _painted(session) or running.done(), "fallback painted")
            assert "ctrl+x" not in _painted(session)
            assert app.resume_choices.count(True) == 0  # no pick key without a row
            pipe.send_text("\x181")  # ctrl+x 1 picks nothing
            pipe.send_text("y")
            await _until(changed, lambda: session.default_buffer.text.endswith("y"), "typing still works")
            assert app.resume_choices.opening is None
            assert not running.done()
            assert "zeta --resume" not in _painted(session)  # a draft hides it
        finally:
            app.request_exit()
            await await_or_fail(asyncio.gather(running, return_exceptions=True), what="tui shutdown")
            await app.close()


def _painted(session: object) -> str:
    """The text of every window the last render drew."""
    texts = []
    for window in session.app.layout.visible_windows:
        if isinstance(window.content, FormattedTextControl):
            texts.append(fragment_list_to_text(to_formatted_text(window.content.text)))
    return "\n".join(texts)


@pytest.mark.asyncio
async def test_an_accepted_submission_retires_the_keys_during_startup(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex", model="offline", zeta_home=tmp_path / "home",
        console=Console(file=io.StringIO(), force_terminal=False, width=120),
    )
    try:
        app.resume_choices = ResumeChoices(lambda *_: ResumeScan((), True))
        app.resume_choices._candidates = (object(),)  # one painted row
        app._startup_replay_active = True
        app._input_loop_active = True
        assert app._submit_input("first prompt") is True  # queued behind startup replay
        assert app.resume_choices.count(True) == 0, "a queued prompt left the resume keys live"
    finally:
        app._startup_replay_active = False
        await app.close()


def test_picked_row_reopens_through_the_resume_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, here = tmp_path / "home", tmp_path / "here"
    here.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(here)
    earlier = _session(SessionManager(home), here, "earlier", ("image lead", "running"))
    opened: list[tuple[object, object]] = []
    runs: list[str] = []

    def create(args: object) -> object:
        opened.append((args.resume, args.continue_session))
        return create_app(args)

    async def run_tui(app: TUIApp, args: object) -> tuple[bool, bool]:
        runs.append(app.loop.store.session_id)
        if len(runs) == 1:
            exited = asyncio.Event()
            app.resume_choices.opener = cli_main_module._resume_opener(args)
            await await_or_fail(app.resume_choices.start(lambda: None), what="candidates")
            app.resume_choices.choose(0, request_exit=exited.set, notice=print, invalidate=lambda: None)
            await await_or_fail(exited.wait(), what="target opened")
        else:
            assert app.loop.store.session_id == earlier
            assert app.resume_choices.start(lambda: None) is None  # a resumed session offers none
        await app.close()
        return False, False

    # test-contract: seam run the real bootstrap without the terminal gate of the CLI entry.
    monkeypatch.setattr(cli_main_module, "_create_tui_app", create)
    # test-contract: seam run the real TUI entry without opening a terminal.
    monkeypatch.setattr(cli_main_module, "_run_tui", run_tui)
    assert cli_main_module.main(["--provider", "codex"]) == 0
    assert opened == [(None, False)]  # the second app was opened by the pick, not created again
    assert runs[1:] == [earlier]


@pytest.mark.asyncio
async def test_serve_returns_the_rows_the_tui_paints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    launch = harness.server.controllers.attached().runtime.cwd

    def seed() -> None:
        manager = SessionManager(harness.server.home)
        _session(manager, launch / "sub", "untagged-root", ("lead", "running"), project_id=None, auto_project=False)
        _session(manager, launch, "tagged-root", ("worker", "running"), project_id=harness.project, auto_project=False)
        _session(manager, launch, "other-root", ("lead", "running"), project_id=harness.other_project, auto_project=False)

    await asyncio.to_thread((launch / "sub").mkdir)
    await asyncio.to_thread(seed)
    monkeypatch.setenv("ZETA_HOME", str(harness.server.home))
    try:
        await harness.server.start()
        client = await connect(harness, ["resume_candidates_v1"])
        reply = await client.request("candidates", "resume_candidates", {})
        assert "result" in reply, reply
        served = [(row["name"], row["unfinished_children"], row["latest_child"]) for row in reply["result"]["sessions"]]
        assert served == [("tagged-root", 1, "worker"), ("untagged-root", 1, "lead")]
        assert reply["result"]["complete"] is True
        refused = await client.request("extra", "resume_candidates", {"limit": 3})
        assert refused["error"]["code"] == -32602
        tui = await asyncio.to_thread(_bootstrap, harness.server.home, launch, monkeypatch)
        try:
            rows = await _offered(tui)
        finally:
            await tui.close()
        assert rows.index("tagged-root") < rows.index("untagged-root") and "other-root" not in rows
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_project_less_serve_lists_only_rows_its_scope_may_read(tmp_path: Path) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=False)
    launch = harness.server.controllers.attached().runtime.cwd
    elsewhere = tmp_path / "elsewhere"

    def seed() -> None:
        elsewhere.mkdir()
        manager = SessionManager(harness.server.home)
        _session(manager, launch, "here-root", ("lead", "running"), project_id=None, auto_project=False)
        # stored at the launch directory, but linked to a registered project: out of scope
        _session(manager, launch, "linked-root", ("secret lead", "running"), project_id=harness.other_project, auto_project=False)
        _session(manager, elsewhere, "elsewhere-root", ("lead", "running"), project_id=None, auto_project=False)

    await asyncio.to_thread(seed)
    try:
        await harness.server.start()
        client = await connect(harness, ["resume_candidates_v1"])
        reply = await client.request("candidates", "resume_candidates", {})
        assert "result" in reply, reply
        assert [row["name"] for row in reply["result"]["sessions"]] == ["here-root"]
        assert "secret lead" not in str(reply)
    finally:
        await close_serve(harness.server, *harness.writers)


def _visible_here(tmp_path: Path):
    return project_filter((), None, str(tmp_path))


@pytest.mark.parametrize("damage", ["broken lifecycle", "unreadable state"])
def test_a_subtree_recovery_leaves_as_it_is_counts_nothing(tmp_path: Path, damage: str) -> None:
    manager = SessionManager(tmp_path / "home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path, name="root", auto_project=False)
    try:
        _child(opened.store, "older free lead").close()
        blocked = _child(opened.store, "blocked lead")
        broken = _child(blocked, "broken grandchild")
        broken_dir = broken.agent_lifecycle_path.parent
        broken.close()
        blocked.close()
        _child(opened.store, "free lead").close()
    finally:
        opened.store.close()
    if damage == "broken lifecycle":
        (broken_dir / "agent_lifecycle.json").write_text("{not json")
    else:  # reading the child's state fails with an OSError
        (broken_dir / "session_state.json").chmod(0)
    scan = resume_candidates(manager, visible=_visible_here(tmp_path))
    # only the blocked lead's subtree drops; its siblings, before and after it, still count
    assert [row.unfinished_children for row in scan.sessions] == [2]
    assert scan.complete


def test_a_scan_bound_returns_whole_rows_and_says_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = SessionManager(tmp_path / "home")
    _session(manager, tmp_path, "older", ("a", "running"), ("b", "running"), auto_project=False)
    _session(manager, tmp_path, "newer", ("c", "running"), auto_project=False)
    full = resume_candidates(manager, visible=_visible_here(tmp_path))
    assert [row.name for row in full.sessions] == ["newer", "older"] and full.complete
    # one unit per root metadata read (2), then one per child: the newer row fits, the older does not
    monkeypatch.setattr(candidates_module, "SCAN_WORK_BUDGET", 4)
    bounded = resume_candidates(manager, visible=_visible_here(tmp_path))
    assert [(row.name, row.unfinished_children) for row in bounded.sessions] == [("newer", 1)]
    assert bounded.complete is False
    # out of work while reading root metadata: no row can be known newest
    monkeypatch.setattr(candidates_module, "SCAN_WORK_BUDGET", 1)
    assert resume_candidates(manager, visible=_visible_here(tmp_path)) == ResumeScan((), False)


def test_rows_come_back_past_two_thousand_older_roots_over_the_byte_budget(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "home")
    sessions = manager.sessions_dir
    template = json.loads((sessions / _session(manager, tmp_path, "template", auto_project=False) / "meta.json").read_text())
    shutil.rmtree(sessions / template["session_id"])
    # 2,000 older roots of 61 KB metadata: reading them all spends the 64 MiB byte budget
    week_ago = datetime.now(UTC) - timedelta(days=7)
    for index in range(2000):
        updated = week_ago - timedelta(minutes=index)
        directory = sessions / f"old{index:04d}"
        directory.mkdir()
        value = dict(template, session_id=directory.name, updated_at=updated.isoformat(), system_prompt="p" * 61_000)
        (directory / "meta.json").write_text(json.dumps(value))
        os.utime(directory / "meta.json", (updated.timestamp(), updated.timestamp()))
    assert 2000 * 61_000 > candidates_module.SCAN_BYTE_BUDGET
    for name in ("first", "second", "third"):
        _session(manager, tmp_path, name, (f"{name} lead", "running"), auto_project=False)
    scan = resume_candidates(manager, visible=_visible_here(tmp_path))
    assert [row.name for row in scan.sessions] == ["third", "second", "first"], scan
    assert scan.complete


def test_every_scanner_read_is_byte_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = SessionManager(tmp_path / "home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path, name="root", auto_project=False)
    try:
        child = _child(opened.store, "lead")
        lifecycle = child.agent_lifecycle_path
        child.close()
    finally:
        opened.store.close()
    reads: list[tuple[str, int | None]] = []
    real = candidates_module.read_session_file

    def recorded(directory_fd, name, *, limit=None, **kwargs):
        reads.append((name, limit))
        return real(directory_fd, name, limit=limit, **kwargs)

    # test-contract: seam observe the limit every scanner read passes.
    monkeypatch.setattr(candidates_module, "read_session_file", recorded)
    assert resume_candidates(manager, visible=_visible_here(tmp_path)).complete
    assert {name for name, _ in reads} == {"meta.json", "session_state.json", "agent_lifecycle.json"}
    assert all(limit is not None and limit <= candidates_module.FILE_LIMIT for _, limit in reads)
    # a padded lifecycle over the per-file limit stops the scan instead of reading it
    lifecycle.write_text(lifecycle.read_text() + " " * 4096)
    monkeypatch.setattr(candidates_module, "FILE_LIMIT", 4096)
    assert resume_candidates(manager, visible=_visible_here(tmp_path)) == ResumeScan((), False)


def test_cancellation_stops_the_scan_at_every_file_read(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "home")
    for name in ("one", "two"):
        root = manager.create(provider="codex", model="offline", cwd=tmp_path, name=name, auto_project=False)
        try:
            child = _child(root.store, f"{name} lead")
            _child(child, f"{name} grandchild").close()
            child.close()
        finally:
            root.store.close()
    checks = 0

    def count() -> bool:
        nonlocal checks
        checks += 1
        return False

    assert len(resume_candidates(manager, visible=_visible_here(tmp_path), cancelled=count).sessions) == 2
    assert checks > 8  # metadata listing and every tree node check it
    for stop_at in range(1, checks + 1):
        seen = 0

        def cancelled(stop_at: int = stop_at) -> bool:
            nonlocal seen
            seen += 1
            return seen >= stop_at

        with pytest.raises(ScanCancelled):
            resume_candidates(manager, visible=_visible_here(tmp_path), cancelled=cancelled)
        assert seen == stop_at  # nothing more was read after the stop


@pytest.mark.asyncio
async def test_serve_shares_one_scan_off_the_read_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    launch = harness.server.controllers.attached().runtime.cwd
    await asyncio.to_thread(
        _session, SessionManager(harness.server.home), launch, "root", ("lead", "running"), project_id=harness.project,
    )
    release, calls = threading.Event(), []
    real = serve_candidates.read_candidates

    def gated(*args, **kwargs):
        calls.append(1)
        assert release.wait(hang_guard())
        return real(*args, **kwargs)

    # test-contract: seam hold the shared scan open while other reads run.
    monkeypatch.setattr(serve_candidates, "read_candidates", gated)
    try:
        await harness.server.start()
        first = await connect(harness, ["resume_candidates_v1"])
        second = await connect(harness, ["serve_observers", "resume_candidates_v1"], role="observer")
        reader = await connect(harness, role="observer")
        waiting = [
            asyncio.create_task(first.request("a", "resume_candidates", {})),
            asyncio.create_task(second.request("b", "resume_candidates", {})),
        ]
        for index in range(3):  # more reads than serve has read workers
            listed = await await_or_fail(reader.request(f"l{index}", "list_sessions", {}), what="list while scanning")
            assert "result" in listed, listed
        release.set()
        replies = await await_or_fail(asyncio.gather(*waiting), what="shared scan")
        assert [[row["name"] for row in reply["result"]["sessions"]] for reply in replies] == [["root"], ["root"]]
        assert len(calls) == 1
    finally:
        release.set()
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_a_peer_close_stops_the_scan_only_when_no_other_request_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    launch = harness.server.controllers.attached().runtime.cwd
    await asyncio.to_thread(
        _session, SessionManager(harness.server.home), launch, "root", ("lead", "running"), project_id=harness.project,
    )
    release, started, stops = threading.Event(), threading.Event(), []
    real = serve_candidates.read_candidates

    def gated(*args, cancelled, **kwargs):
        stops.append(cancelled.__self__)  # the shared scan's stop flag
        started.set()
        assert release.wait(hang_guard())
        return real(*args, cancelled=cancelled, **kwargs)

    # test-contract: seam hold the shared scan open across client closes.
    monkeypatch.setattr(serve_candidates, "read_candidates", gated)
    observer = ["serve_observers", "resume_candidates_v1"]
    try:
        await harness.server.start()
        leaving = await connect(harness, ["resume_candidates_v1"])
        staying = await connect(harness, observer, role="observer")
        reader = await connect(harness, role="observer")
        left = asyncio.create_task(leaving.request("gone", "resume_candidates", {}))
        assert await await_or_fail(asyncio.to_thread(started.wait, hang_guard()), what="scan started")
        kept = asyncio.create_task(staying.request("kept", "resume_candidates", {}))
        leaving._writer.close()  # a normal close while the scan runs
        await await_or_fail(asyncio.gather(left, return_exceptions=True), what="closed client")
        for index in range(3):  # more reads than serve has read workers
            listed = await await_or_fail(reader.request(f"l{index}", "list_sessions", {}), what="list while scanning")
            assert "result" in listed, listed
        assert not stops[0].is_set(), "a close stopped a scan another request still waits for"
        release.set()
        reply = await await_or_fail(kept, what="the waiting request")
        assert [row["name"] for row in reply["result"]["sessions"]] == ["root"]

        release.clear()
        started.clear()
        alone = await connect(harness, observer, role="observer")
        abandoned = asyncio.create_task(alone.request("alone", "resume_candidates", {}))
        assert await await_or_fail(asyncio.to_thread(started.wait, hang_guard()), what="second scan started")
        alone._writer.close()
        await await_or_fail(asyncio.gather(abandoned, return_exceptions=True), what="closed client")
        assert len(stops) == 2
        assert await await_or_fail(asyncio.to_thread(stops[1].wait, hang_guard()), what="abandoned scan stopped")
    finally:
        release.set()
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_serve_stops_the_scan_when_no_request_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zeta.server.session_visibility import ReadScope

    started, stopped = threading.Event(), threading.Event()

    def scan(manager, *, visible, cancelled):
        started.set()
        # ``cancelled`` is the shared scan's stop flag (a bound ``Event.is_set``)
        if cancelled.__self__.wait(hang_guard()):
            stopped.set()
        raise ScanCancelled

    # test-contract: seam observe the stop flag the scan reads between file reads.
    monkeypatch.setattr(serve_candidates, "read_candidates", scan)
    server = SimpleNamespace(
        read_scope=lambda: ReadScope(None, launch_cwd=str(tmp_path)),
        manager=SimpleNamespace(project_registry=ProjectRegistry(tmp_path / "projects")),
    )
    client = SimpleNamespace(server=server, connections=SimpleNamespace(peer_gone=lambda _client: asyncio.sleep(hang_guard())))
    request = asyncio.create_task(serve_candidates.resume_candidates(client, 1, {}, None))
    assert await await_or_fail(asyncio.to_thread(started.wait, hang_guard()), what="scan started")
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(request, what="cancelled request")
    assert await await_or_fail(asyncio.to_thread(stopped.wait, hang_guard()), what="scan stopped")
