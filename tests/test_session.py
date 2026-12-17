from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import hashlib
import inspect
import json
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

import zeta.tui.app as tui_app
from tests.support.branch_reads import branch_entries, branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, owned_app
from zeta.cli.main import build_parser, main
from zeta.core.abort import AbortGenerationRegistry
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.commands.slash_registry import SlashLock
from zeta.core.context import ContextAssembler
from zeta.core.project_context import project_instructions_editor_command
from zeta.core.session import (
    SessionError,
    SessionManager,
    SessionMetadata,
    persist_metadata_change,
)
from zeta.core.slash import create_slash_registry
from zeta.core.store import ConversationStore
from zeta.project_registry import ProjectRegistry
from zeta.prompts import load_runtime_guidance
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.server.runtime import ServerRuntime
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools.agent import ChildApprovalPolicy
from zeta.tui.app import TUIApp, create_app
from zeta.tui.cards.base import Fold
from zeta.tui.first_run import guide
from zeta.tui.layout import CONTENT_MARGIN, content_width
from zeta.tui.render import render_event


def _args(*values: str):
    return build_parser().parse_args([*values, "--provider", "codex"])


def _with_runtime_guidance(prompt: str) -> str:
    return f"{prompt}\n\n{load_runtime_guidance().rstrip()}"


def _private_project(home: Path, root: Path, marker: str) -> tuple[str, Path]:
    project = ProjectRegistry(home / "projects").create_project(root.name, "test", root)
    path = home / "projects" / project.project_id / "AGENTS.md"
    path.write_text(marker, encoding="utf-8")
    return project.project_id, path


def _hold_registry_lock(
    path: Path,
) -> tuple[threading.Event, threading.Event, threading.Thread]:
    acquired = threading.Event()
    release = threading.Event()

    def hold() -> None:
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            acquired.set()
            release.wait(2)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    thread = threading.Thread(target=hold)
    thread.start()
    assert acquired.wait(2)
    return acquired, release, thread


def _system_prompt(app: TUIApp) -> str:
    return app.loop.context_assembler.system_prompt.content[0].text


def _ignore_repo_agents(home: Path, project_id: str) -> None:
    path = home / "projects" / project_id / "project.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["repo_agents"] = "ignore"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


async def wait_until(check: Callable[[], bool]) -> None:
    for _ in range(100):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition did not become true")


def _append_tool_result_while_holding_lock(
    writer: object,
    tool_call_id: str,
    ready: object,
    duration: float,
) -> None:
    result = ToolResult(tool_call_id, "already completed")
    with writer._append_lock():
        writer._load()
        writer._append_row_unlocked(
            "message",
            {
                "message": Message(
                    MessageRole.TOOL_RESULT,
                    [TextContent(result.content)],
                    tool_result=result,
                ).to_dict()
            },
        )
        ready.set()  # type: ignore[attr-defined]
        time.sleep(duration)


def _allow_approval_while_holding_lock(
    writer: object,
    request_id: str,
    ready: object,
    duration: float,
) -> None:
    with writer._append_lock():
        writer._load()
        assert writer._resolve_approval_unlocked(request_id, "allow") is not None
        ready.set()  # type: ignore[attr-defined]
        time.sleep(duration)


def test_fresh_cli_session_writes_versioned_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta-home"))
    monkeypatch.chdir(tmp_path)

    app = create_app(_args())
    session_dir = app.loop.store.session_dir

    assert session_dir.parent == tmp_path / "zeta-home" / "sessions"
    assert (session_dir / "conversation.jsonl").exists()
    metadata = json.loads((session_dir / "meta.json").read_text())
    assert metadata["version"] == 1
    assert metadata["session_id"] == app.loop.store.session_id
    assert metadata["provider"] == "codex"
    assert metadata["cwd"] == str(tmp_path)


def test_fresh_session_injects_context_and_lists_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    (tmp_path / "AGENTS.md").write_text("repo rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    app = create_app(_args())
    system_prompt = app.loop.context_assembler.system_prompt.content[0].text

    assert "You are zeta" in system_prompt
    assert "repo rules" in system_prompt
    assert str((tmp_path / "AGENTS.md").resolve()) in app.slash_status().context_files


def test_private_instructions_wrong_project_id_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()
    _private_project(home, project_a, "PROJECT-A-PRIVATE")
    project_b_id, _ = _private_project(home, project_b, "PROJECT-B-PRIVATE")
    opened = SessionManager(home).create(
        provider="codex",
        model="offline",
        cwd=project_a,
        project_id=project_b_id,
        prompt_recipe="default",
        auto_project=False,
    )
    session_id = opened.store.session_id
    opened.store.close()
    monkeypatch.setenv("ZETA_HOME", str(home))

    app = create_app(_args("--resume", session_id))

    assert "PROJECT-B-PRIVATE" not in _system_prompt(app)


def test_private_instructions_load_in_real_git_linked_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "repo"
    worktree = tmp_path / "linked"
    root.mkdir()
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=root, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    (root / "tracked").write_text("initial", encoding="utf-8")
    subprocess.run(["git", "add", "tracked"], cwd=root, check=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"], cwd=root, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "worktree", "add", "-b", "feature", str(worktree)],
        cwd=root,
        check=True,
        capture_output=True,
    )
    _private_project(home, root, "LINKED-WORKTREE-PRIVATE")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(worktree)

    app = create_app(_args())

    assert "LINKED-WORKTREE-PRIVATE" in _system_prompt(app)


@pytest.mark.parametrize("layout", ["no-git", "nested-git", "symlinked"])
def test_private_instructions_no_git_nested_and_symlinked_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    project_id, private = _private_project(home, root, "OUTER-PROJECT-PRIVATE")
    cwd = root
    should_load = True
    session_association = True
    if layout == "nested-git":
        cwd = root / "inner"
        cwd.mkdir()
        subprocess.run(["git", "init"], cwd=cwd, check=True, capture_output=True)
        # A repository inside a project belongs to it: association and private instructions agree.
        session_association = True
    elif layout == "symlinked":
        cwd = tmp_path / "project-link"
        cwd.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(cwd)

    app = create_app(_args())

    assert (app.loop.session_metadata.project_id == project_id) is session_association
    assert (str(private.resolve()) in app.slash_status().context_files) is should_load
    assert ("OUTER-PROJECT-PRIVATE" in _system_prompt(app)) is should_load


def test_submodule_loads_containing_project_private_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    outer = tmp_path / "outer"
    inner_source = tmp_path / "inner-source"
    outer.mkdir()
    inner_source.mkdir()
    subprocess.run(["git", "init"], cwd=outer, check=True, capture_output=True)
    subprocess.run(["git", "init"], cwd=inner_source, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=inner_source,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=inner_source, check=True)
    (inner_source / "tracked").write_text("initial", encoding="utf-8")
    subprocess.run(["git", "add", "tracked"], cwd=inner_source, check=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=inner_source,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            str(inner_source),
            "nested",
        ],
        cwd=outer,
        check=True,
        capture_output=True,
    )
    project_id, _ = _private_project(home, outer, "OUTER-PRIVATE-MARKER")
    _ignore_repo_agents(home, project_id)
    nested = outer / "nested"
    (nested / "AGENTS.md").write_text("NESTED-REPO-MARKER", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(nested)

    app = create_app(_args())
    try:
        assert app.loop.session_metadata.project_id == project_id
        # the project the session joins is the one whose private instructions load
        assert "OUTER-PRIVATE-MARKER" in _system_prompt(app)
        assert "NESTED-REPO-MARKER" in _system_prompt(app)
        assert not any("repository AGENTS.md" in notice for notice in app._startup_notices)
    finally:
        asyncio.run(app.close())


def test_nested_linked_worktree_loads_containing_project_private_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    outer = tmp_path / "outer"
    source = tmp_path / "source"
    outer.mkdir()
    source.mkdir()
    subprocess.run(["git", "init"], cwd=source, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=source, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=source, check=True)
    (source / "tracked").write_text("initial", encoding="utf-8")
    subprocess.run(["git", "add", "tracked"], cwd=source, check=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"], cwd=source, check=True, capture_output=True
    )
    nested = outer / "nested-worktree"
    subprocess.run(
        ["git", "worktree", "add", "-b", "nested", str(nested)],
        cwd=source,
        check=True,
        capture_output=True,
    )
    project_id, _ = _private_project(home, outer, "OUTER-PRIVATE-MARKER")
    _ignore_repo_agents(home, project_id)
    (nested / "AGENTS.md").write_text("NESTED-WORKTREE-MARKER", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(nested)

    app = create_app(_args())
    try:
        assert app.loop.session_metadata.project_id == project_id
        # the project the session joins is the one whose private instructions load
        assert "OUTER-PRIVATE-MARKER" in _system_prompt(app)
        assert "NESTED-WORKTREE-MARKER" in _system_prompt(app)
        assert not any("repository AGENTS.md" in notice for notice in app._startup_notices)
    finally:
        asyncio.run(app.close())


def _change_session_project(home: Path, session_id: str, project_id: str) -> None:
    path = home / "sessions" / session_id / "meta.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["project_id"] = project_id
    path.write_text(json.dumps(metadata) + "\n", encoding="utf-8")


def test_resume_notices_private_file_change_when_session_and_cwd_projects_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()
    _, private = _private_project(home, project_a, "PRIVATE-BEFORE")
    project_b_id, _ = _private_project(home, project_b, "PROJECT-B")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(project_a)
    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()
    _change_session_project(home, session_id, project_b_id)
    private.write_text("PRIVATE-AFTER", encoding="utf-8")

    resumed = create_app(_args("--resume", session_id))

    assert "PRIVATE-AFTER" in _system_prompt(resumed)
    assert any(
        "project instructions changed" in notice for notice in resumed._startup_notices
    )


def test_resume_warns_repo_agents_ignore_when_session_and_cwd_projects_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()
    project_a_id, _ = _private_project(home, project_a, "PROJECT-A")
    project_b_id, _ = _private_project(home, project_b, "PROJECT-B")
    _ignore_repo_agents(home, project_a_id)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(project_a)
    first = create_app(_args("--system-prompt", "CUSTOM-SYSTEM"))
    session_id = first.loop.store.session_id
    first.loop.store.close()
    _change_session_project(home, session_id, project_b_id)

    resumed = create_app(_args("--resume", session_id))

    assert any("repository AGENTS.md" in notice for notice in resumed._startup_notices)


def test_resume_with_changed_private_instructions_rebuilds_and_notifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _, private = _private_project(home, root, "PRIVATE-BEFORE")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()
    private.write_text("PRIVATE-AFTER", encoding="utf-8")

    resumed = create_app(_args("--resume", session_id))

    assert "PRIVATE-BEFORE" not in _system_prompt(resumed)
    assert "PRIVATE-AFTER" in _system_prompt(resumed)
    assert any(
        "project instructions changed" in notice for notice in resumed._startup_notices
    )


def test_resume_with_unchanged_private_instructions_keeps_prefix_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _private_project(home, root, "UNCHANGED-PRIVATE")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    first = create_app(_args())
    session_id = first.loop.store.session_id
    prefix = _system_prompt(first)
    first.loop.store.close()

    resumed = create_app(_args("--resume", session_id))

    assert _system_prompt(resumed) == prefix
    assert not any(
        "project instructions" in notice for notice in resumed._startup_notices
    )


def test_resume_with_removed_private_instructions_notifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _, private = _private_project(home, root, "REMOVED-PRIVATE")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()
    private.unlink()

    resumed = create_app(_args("--resume", session_id))

    assert "REMOVED-PRIVATE" not in _system_prompt(resumed)
    assert any(
        "project instructions removed" in notice for notice in resumed._startup_notices
    )


def test_repo_agents_ignore_warns_with_custom_system_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    project_id, _ = _private_project(home, root, "PRIVATE")
    _ignore_repo_agents(home, project_id)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)

    app = create_app(_args("--system-prompt", "CUSTOM-SYSTEM"))

    assert any("repository AGENTS.md" in notice for notice in app._startup_notices)


def test_repo_agents_ignore_warns_with_custom_system_prompt_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    project_id, _ = _private_project(home, root, "PRIVATE")
    _ignore_repo_agents(home, project_id)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    first = create_app(_args("--system-prompt", "CUSTOM-SYSTEM"))
    session_id = first.loop.store.session_id
    first.loop.store.close()

    resumed = create_app(_args("--resume", session_id))

    assert any("repository AGENTS.md" in notice for notice in resumed._startup_notices)


@pytest.mark.asyncio
async def test_project_instructions_does_not_block_status_on_registry_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    await asyncio.to_thread(_private_project, home, root, "")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    app = await asyncio.to_thread(create_app, _args())
    app.open_project_instructions_editor = lambda path: f"opened {path}"  # type: ignore[attr-defined]
    release = None
    holder = None
    try:
        _acquired, release, holder = _hold_registry_lock(home / "projects" / ".lock")
        operation = asyncio.create_task(
            app._slash_commands.dispatch_async(app, "/project-instructions")
        )
        status = await app._slash_commands.dispatch_async(app, "/status")
        assert status
        progress = asyncio.create_task(asyncio.sleep(0))
        await asyncio.wait_for(progress, 10)
        assert not operation.done()
        release.set()
        holder.join(2)
        result = await asyncio.wait_for(operation, 10)
        assert result.startswith(f"opened {home / 'projects'}")
        assert result.endswith("/AGENTS.md")
    finally:
        if release is not None:
            release.set()
        if holder is not None:
            holder.join(2)
        app.loop.store.close()


@pytest.mark.asyncio
async def test_project_instructions_opens_editor_once_in_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _, private = await asyncio.to_thread(_private_project, home, root, "")
    editor = tmp_path / "editor"
    invocation = tmp_path / "invocation"
    editor.write_text(f'#!/bin/sh\nprintf "%s" "$1" > {invocation}\n')
    editor.chmod(0o755)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("EDITOR", str(editor))
    monkeypatch.chdir(root)
    app = await asyncio.to_thread(create_app, _args())
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    calls = 0

    async def run_in_terminal(func, **_kwargs):
        nonlocal calls
        calls += 1
        return func()

    monkeypatch.setattr(tui_app, "run_in_terminal", run_in_terminal)
    result = await app._slash_commands.dispatch_async(app, "/project-instructions")

    assert calls == 1
    assert invocation.read_text() == str(private)
    assert (
        result
        == f"project instructions: {private} (applies to new and resumed sessions)"
    )
    assert await app._slash_commands.dispatch_async(app, "/help")
    assert await app._slash_commands.dispatch_async(app, "/status") == ""
    assert app.status_card_active
    app.loop.store.close()


@pytest.mark.parametrize("editor", ["missing-editor", "nonzero-editor"])
@pytest.mark.asyncio
async def test_project_instructions_editor_failure_prints_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, editor: str
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _, private = await asyncio.to_thread(_private_project, home, root, "")
    if editor == "nonzero-editor":
        editor_path = tmp_path / editor
        editor_path.write_text("#!/bin/sh\nexit 9\n")
        editor_path.chmod(0o755)
        monkeypatch.setenv("EDITOR", str(editor_path))
    else:
        monkeypatch.setenv("EDITOR", editor)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    app = await asyncio.to_thread(create_app, _args())
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)

    async def run_in_terminal(func, **_kwargs):
        return func()

    monkeypatch.setattr(tui_app, "run_in_terminal", run_in_terminal)
    result = await app._slash_commands.dispatch_async(app, "/project-instructions")

    assert result is not None
    assert "project instructions editor error" in result
    assert str(private) in result
    assert await app._slash_commands.dispatch_async(app, "/help")
    app.loop.store.close()


@pytest.mark.asyncio
async def test_project_instructions_editor_uses_terminal_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _, private = await asyncio.to_thread(_private_project, home, root, "")
    monkeypatch.setenv("EDITOR", "editor")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    app = await asyncio.to_thread(create_app, _args())
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    calls = []

    def call(*args, **kwargs):
        calls.append((args, kwargs))
        return 0

    async def run_in_terminal(func, **_kwargs):
        return func()

    monkeypatch.setattr(tui_app.subprocess, "call", call)
    monkeypatch.setattr(tui_app, "run_in_terminal", run_in_terminal)
    result = await app._slash_commands.dispatch_async(app, "/project-instructions")

    assert result is not None
    assert str(private) in result
    assert calls and calls[0][1]["stderr"] is subprocess.STDOUT
    await app.close()


@pytest.mark.asyncio
async def test_project_instructions_serve_does_not_start_editor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _, private = await asyncio.to_thread(_private_project, home, root, "")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    registry = create_slash_registry(
        zeta_home=home, project_dir=root, skill_catalog=SkillCatalog.empty()
    )
    calls = 0

    async def run_in_terminal(func, **_kwargs):
        nonlocal calls
        calls += 1
        return func()

    monkeypatch.setattr(tui_app, "run_in_terminal", run_in_terminal)
    result = await registry.dispatch_async(SimpleNamespace(slash_lock=SlashLock()), "/project-instructions")

    assert result == f"project instructions: {private}"
    assert private.is_file()
    assert calls == 0


def test_project_instructions_slash_command_creates_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    project_id, private = _private_project(home, root, "")
    private.unlink()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    app = create_app(_args())

    result = app._slash_commands.dispatch(app, "/project-instructions")

    assert (
        result
        == f"project instructions: {home / 'projects' / project_id / 'AGENTS.md'}"
    )
    assert private.is_file()


def test_project_instructions_outside_git_project_explains_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    app = create_app(_args())

    result = app._slash_commands.dispatch(app, "/project-instructions")

    assert result == (
        "project instructions: this folder is not a zeta project. run `git init` "
        "here and restart zeta, or start zeta inside a registered project."
    )
    app.loop.store.close()


def test_project_instructions_reports_registry_error_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _private_project(home, root, "")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)

    app = create_app(_args())

    project_json = next((home / "projects").glob("*/project.json"))
    record = json.loads(project_json.read_text(encoding="utf-8"))
    del record["name"]
    project_json.write_text(json.dumps(record) + "\n", encoding="utf-8")

    result = app._slash_commands.dispatch(app, "/project-instructions")

    assert result.startswith("project instructions error:")
    app.loop.store.close()


def test_slash_registry_builds_with_no_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    app = create_app(_args())

    result = app._slash_commands.dispatch(app, "/project-instructions")

    assert result == (
        "project instructions: this folder is not a zeta project. run `git init` "
        "here and restart zeta, or start zeta inside a registered project."
    )
    app.loop.store.close()


def test_init_unchanged_for_registered_non_git_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _private_project(home, root, "")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)

    app = create_app(_args())

    assert (
        app._slash_commands.dispatch(app, "/init") == "init error: not inside a project"
    )
    app.loop.store.close()


def test_project_instructions_unregistered_git_repo_suggests_project_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text("auto_project = false\n")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)

    app = create_app(_args())

    assert app._slash_commands.dispatch(app, "/project-instructions") == (
        "project instructions: this git project is not registered. "
        "run `/project init` to associate this directory."
    )
    app.loop.store.close()


def test_project_instructions_editor_command_prefers_visual_and_splits_args(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VISUAL", "")
    monkeypatch.setenv("EDITOR", "code -w")
    assert project_instructions_editor_command(tmp_path / "AGENTS.md") == (
        "code",
        "-w",
        str(tmp_path / "AGENTS.md"),
    )
    monkeypatch.setenv("VISUAL", "vim --clean")
    assert project_instructions_editor_command(tmp_path / "AGENTS.md") == (
        "vim",
        "--clean",
        str(tmp_path / "AGENTS.md"),
    )


def test_status_lists_private_instructions_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    root = tmp_path / "project"
    root.mkdir()
    _, private = _private_project(home, root, "STATUS-PRIVATE")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(root)
    app = create_app(_args())

    output = app._slash_commands.dispatch(app, "/status")

    assert output is not None
    assert f"context_files: {private.resolve()}" in output


def _opened_cards(store: ConversationStore) -> str:
    """The stored tool results as their opened cards: a finished card folds to one line."""

    messages = branch_messages(store)
    calls = {
        block.tool_call.id: block.tool_call
        for message in messages
        for block in message.content
        if isinstance(block, ToolUseContent)
    }
    output = StringIO()
    console = Console(file=output, width=80, force_terminal=False)
    for message in messages:
        if message.tool_result is not None:
            card = render_event(StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=calls.get(message.tool_result.tool_call_id),
                tool_result=message.tool_result,
            ))
            console.print(card.full if isinstance(card, Fold) else card)
    return output.getvalue()


def test_resume_renders_removed_automation_session_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Removed tools and receipt metadata remain readable after retirement."""

    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    opened = create_app(_args())
    session_id = opened.loop.store.session_id
    transcript_path = opened.loop.store.path
    opened.loop.store.close()
    fixture = Path(__file__).parent / "fixtures" / "automation-session-compat.jsonl"
    with transcript_path.open("ab") as transcript:
        transcript.write(fixture.read_bytes())

    resumed = create_app(_args("--resume", session_id))
    capsys.readouterr()
    resumed._rebuild_transcript()
    rendered = Text.from_ansi(capsys.readouterr().out).plain

    assert "automation" in rendered
    assert "action=list" in rendered
    assert "No automations found." in _opened_cards(resumed.loop.store)
    assert "Automation interrupted; not automatically replayed." in rendered
    assert "saved automation prompt" in rendered
    messages = branch_messages(resumed.loop.store)
    assert any(
        message.metadata.get("response_state") == "synthetic" for message in messages
    )
    assert "automation" not in resumed.loop.tool_registry.registered_names
    assert MessageOrigin("automation_prompt") is MessageOrigin.AUTOMATION_PROMPT
    assert MessageOrigin("automation_receipt") is MessageOrigin.AUTOMATION_RECEIPT


def test_resume_rebuilds_default_context_from_stored_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    original = tmp_path / "original"
    other = tmp_path / "other"
    original.mkdir()
    other.mkdir()
    original_context = original / "AGENTS.md"
    original_context.write_text("original rules", encoding="utf-8")
    (other / "AGENTS.md").write_text("new directory rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(original)

    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()
    original_context.write_text("changed rules", encoding="utf-8")
    monkeypatch.chdir(other)

    resumed = create_app(
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"])
    )
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text

    assert "original rules" not in prompt
    assert "changed rules" in prompt
    assert "new directory rules" not in prompt
    assert resumed.slash_status().context_files == (str(original_context.resolve()),)


def test_legacy_empty_prompt_resume_builds_default_from_stored_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    context_file = tmp_path / "AGENTS.md"
    context_file.write_text("legacy rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    opened = SessionManager(home).create(
        provider="codex", model="offline", cwd=tmp_path
    )
    metadata_path = home / "sessions" / opened.store.session_id / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop("system_prompt")
    metadata.pop("context_files")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    opened.store.close()

    resumed = create_app(
        build_parser().parse_args(
            ["--resume", opened.store.session_id, "--provider", "codex"]
        )
    )
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))

    prompt = resumed.loop.context_assembler.system_prompt.content[0].text
    assert "legacy rules" in prompt
    assert saved["system_prompt"] == prompt
    assert saved["prompt_recipe"] == "default"
    assert saved["context_files"] == [str(context_file.resolve())]


def test_legacy_resume_hydrates_without_bumping_updated_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conservative legacy adoption must not reorder the sidebar.

    A recipe-less empty prompt adopts the default recipe without user activity.
    An explicit --system-prompt override is user activity, so it replaces that
    snapshot and bumps updated_at.
    """

    home = tmp_path / "zeta-home"
    (tmp_path / "AGENTS.md").write_text("legacy rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    opened = SessionManager(home).create(
        provider="codex", model="offline", cwd=tmp_path
    )
    session_id = opened.store.session_id
    metadata_path = home / "sessions" / session_id / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop("system_prompt")
    metadata.pop("context_files")
    pinned = "2020-01-01T00:00:00+00:00"
    metadata["updated_at"] = pinned
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    opened.store.close()

    hydrated_app = create_app(
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"])
    )
    hydrated_app.loop.store.close()
    hydrated = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert "legacy rules" in hydrated["system_prompt"]
    assert hydrated["prompt_recipe"] == "default"
    assert hydrated["updated_at"] == pinned, (
        "automatic legacy hydration must not bump updated_at"
    )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["updated_at"] = pinned
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    create_app(
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "codex",
                "--system-prompt",
                "operator override",
            ]
        )
    )
    overridden = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert overridden["system_prompt"] == _with_runtime_guidance("operator override")
    assert overridden["updated_at"] != pinned, (
        "explicit --system-prompt override must bump updated_at"
    )


def test_first_legacy_resume_with_explicit_prompt_bumps_updated_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FIRST legacy resume with --system-prompt must bump updated_at.

    An explicit prompt on the very first resume of a legacy session (no
    snapshot yet) is user activity, so it must reorder the sidebar. A
    previous gate required an existing snapshot before honoring the
    override, so the first-resume path silently persisted without bumping.
    """

    home = tmp_path / "zeta-home"
    (tmp_path / "AGENTS.md").write_text("legacy rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    opened = SessionManager(home).create(
        provider="codex", model="offline", cwd=tmp_path
    )
    session_id = opened.store.session_id
    metadata_path = home / "sessions" / session_id / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop("system_prompt")
    metadata.pop("context_files")
    pinned = "2020-01-01T00:00:00+00:00"
    metadata["updated_at"] = pinned
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    opened.store.close()

    create_app(
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "codex",
                "--system-prompt",
                "operator override",
            ]
        )
    )
    overridden = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert overridden["system_prompt"] == _with_runtime_guidance("operator override")
    assert overridden["updated_at"] != pinned, (
        "first legacy resume with --system-prompt must bump updated_at"
    )


def test_legacy_resume_does_not_marker_scan_skill_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    skill_path = home / "skills" / "legacy.md"
    home.mkdir(mode=0o700)
    skill_path.parent.mkdir()
    skill_path.write_text(
        "---\nname: legacy\ndescription: legacy skill\n---\n\nlegacy body\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    legacy_prompt = (
        "legacy prompt\n\n<zeta-skills>\nAvailable skills:\n- old: old skill\n"
        "</zeta-skills>\n\nlegacy tail"
    )
    opened = SessionManager(home).create(
        provider="codex",
        model="offline",
        cwd=tmp_path,
        system_prompt=legacy_prompt,
    )
    opened.store.close()

    resumed = create_app(
        build_parser().parse_args(
            ["--resume", opened.store.session_id, "--provider", "codex"]
        )
    )
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text

    assert prompt == legacy_prompt
    assert (
        SessionManager(home).read_metadata(opened.store.session_id).skill_catalog
        is not None
    )


def test_legacy_resume_preserves_unterminated_skill_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    opened = SessionManager(home).create(
        provider="codex",
        model="offline",
        cwd=tmp_path,
        system_prompt="legacy\n<zeta-skills>\nAvailable skills:\n- old: old",
    )
    opened.store.close()
    resumed = create_app(
        build_parser().parse_args(
            ["--resume", opened.store.session_id, "--provider", "codex"]
        )
    )

    assert resumed.loop.context_assembler.system_prompt.content[0].text == (
        "legacy\n<zeta-skills>\nAvailable skills:\n- old: old"
    )


def test_catalog_boundaries_require_explicit_catalog() -> None:
    from zeta.core.project_context import load_project_context
    from zeta.prompts import load_identity, load_skill
    from zeta.runtime.composition import compose_runtime
    from zeta.tools import ToolRegistry

    for callable_, parameter in (
        (AgentLoop, "skill_catalog"),
        (ToolRegistry, "skill_catalog"),
        (create_slash_registry, "skill_catalog"),
        (load_identity, "catalog"),
        (load_skill, "catalog"),
        (load_project_context, "catalog"),
        (compose_runtime, "skill_catalog"),
    ):
        assert (
            inspect.signature(callable_).parameters[parameter].default
            is inspect.Parameter.empty
        )


def test_legacy_empty_prompt_adopts_live_default_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    context_file = tmp_path / "AGENTS.md"
    context_file.write_text("first rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    opened = SessionManager(home).create(
        provider="codex", model="offline", cwd=tmp_path
    )
    metadata_path = home / "sessions" / opened.store.session_id / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop("system_prompt")
    metadata.pop("context_files")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    opened.store.close()
    first_resume = create_app(
        build_parser().parse_args(
            ["--resume", opened.store.session_id, "--provider", "codex"]
        )
    )
    first_resume.loop.store.close()
    context_file.write_text("second rules", encoding="utf-8")

    resumed = create_app(
        build_parser().parse_args(
            ["--resume", opened.store.session_id, "--provider", "codex"]
        )
    )
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text

    assert "first rules" not in prompt
    assert "second rules" in prompt
    assert (
        SessionManager(home).read_metadata(opened.store.session_id).prompt_recipe
        == "default"
    )


def test_partial_context_metadata_preserves_recorded_prompt_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    context_file = tmp_path / "AGENTS.md"
    context_file.write_text("first rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    first = create_app(_args())
    session_id = first.loop.store.session_id
    metadata_path = home / "sessions" / session_id / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    first.loop.store.close()
    metadata.pop("context_files")
    context_file.write_text("replacement rules", encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    resumed = create_app(
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"])
    )
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text

    assert "first rules" in prompt
    assert "replacement rules" not in prompt
    assert saved["context_files"] == []
    assert saved["prompt_recipe"] is None


def test_resume_system_prompt_flag_wins_over_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    (tmp_path / "AGENTS.md").write_text("original rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    first = create_app(_args())
    session_id = first.loop.store.session_id
    metadata_path = home / "sessions" / session_id / "meta.json"
    original_snapshot = json.loads(metadata_path.read_text(encoding="utf-8"))[
        "system_prompt"
    ]
    assert "original rules" in original_snapshot
    first.loop.store.close()

    resumed = create_app(
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "codex",
                "--system-prompt",
                "operator override",
            ]
        )
    )
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert prompt == _with_runtime_guidance("operator override")
    assert saved["system_prompt"] == _with_runtime_guidance("operator override")
    assert saved["context_files"] == []
    assert any("system prompt overridden" in alert for alert in resumed._startup_alerts)


def test_resume_append_flag_composes_over_snapshot_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    (tmp_path / "AGENTS.md").write_text("repo rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()

    resumed = create_app(
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "codex",
                "--append-system-prompt",
                "TAIL EXTENSION",
            ]
        )
    )
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text

    # Append composes over the freshly rebuilt base — identity + walked
    # instructions come back, and the tail lands last.
    assert "You are zeta" in prompt
    assert "repo rules" in prompt
    assert prompt.endswith("TAIL EXTENSION")
    assert any("system prompt overridden" in alert for alert in resumed._startup_alerts)


def test_resume_without_flags_recomposes_default_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    (tmp_path / "AGENTS.md").write_text("original rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    first = create_app(_args())
    session_id = first.loop.store.session_id
    metadata_path = home / "sessions" / session_id / "meta.json"
    original = json.loads(metadata_path.read_text(encoding="utf-8"))
    first.loop.store.close()

    # A new run rebuilds the default recipe from the session's stored CWD.
    (tmp_path / "AGENTS.md").write_text("mutated rules", encoding="utf-8")

    resumed = create_app(
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"])
    )
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert prompt != original["system_prompt"]
    assert "mutated rules" in prompt
    assert saved["system_prompt"] == prompt
    assert saved["context_files"] == original["context_files"]
    assert resumed._startup_alerts == ()


@pytest.mark.asyncio
async def test_resume_rebuilds_current_skill_catalog_for_prompt_and_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    skills_dir = home / "skills"
    home.mkdir(mode=0o700)
    skills_dir.mkdir()
    (skills_dir / "first.md").write_text(
        "---\nname: first\ndescription: first skill\n---\n\nfirst body\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    first = await asyncio.to_thread(create_app, _args())
    session_id = first.loop.store.session_id
    (skills_dir / "second.md").write_text(
        "---\nname: second\ndescription: second skill\n---\n\nsecond body\n",
        encoding="utf-8",
    )
    first.loop.store.close()

    resumed = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"]),
    )
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text
    loaded = await resumed.loop.tool_registry.execute(
        ToolCall("skill", "skill", {"name": "first"}), _skip_approval=True
    )
    newly_loaded = await resumed.loop.tool_registry.execute(
        ToolCall("skill-missing", "skill", {"name": "second"}),
        _skip_approval=True,
    )

    assert "first: first skill" in prompt
    assert "second: second skill" in prompt
    assert loaded["isError"] is False
    assert loaded["content"][0]["text"] == "first body"
    assert newly_loaded["isError"] is False
    assert newly_loaded["content"][0]["text"] == "second body"


def test_tui_resume_shows_skill_parse_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    manager = SessionManager(home)
    opened = manager.create(
        provider="codex",
        model="offline",
        cwd=tmp_path,
        system_prompt="preserved prompt",
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        prompt_recipe=None,
        auto_project=False,
    )
    session_id = opened.metadata.session_id
    opened.store.close()
    malformed = home / "skills" / "broken" / "SKILL.md"
    malformed.parent.mkdir(parents=True)
    malformed.write_text("not frontmatter", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    resumed = create_app(
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"])
    )
    try:
        assert any(
            str(malformed) in notice and "missing YAML frontmatter" in notice
            for notice in resumed._slash_commands.notices
        )
    finally:
        resumed.loop.store.close()


def test_second_resume_after_override_sees_overridden_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    (tmp_path / "AGENTS.md").write_text("original rules", encoding="utf-8")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()

    overridden = create_app(
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "codex",
                "--system-prompt",
                "explicit override",
            ]
        )
    )
    overridden.loop.store.close()

    resumed = create_app(
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"])
    )
    prompt = resumed.loop.context_assembler.system_prompt.content[0].text

    assert prompt == _with_runtime_guidance("explicit override")
    assert resumed._startup_alerts == ()


def test_session_bash_cwd_round_trips_through_store_state(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)

    opened.store.set_bash_cwd("/tmp")
    session_id = opened.store.session_id
    opened.store.close()
    resumed = manager.open(session_id)

    assert resumed.store.bash_cwd == "/tmp"
    assert json.loads(resumed.store.state_path.read_text(encoding="utf-8")) == {
        "bash_cwd": "/tmp"
    }


def test_continue_requires_a_prior_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta-home"))
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SessionError, match="no prior zeta session"):
        create_app(build_parser().parse_args(["--continue"]))


def test_session_metadata_dict_fields_can_shrink(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    try:
        metadata = opened.metadata
        metadata.selected_accounts = {"anthropic": "anthropic:work", "codex": "codex:old"}
        metadata.account_switch_sequences = {"anthropic": 1, "codex": 2}
        metadata.native_context_boundaries = {"codex": 5}
        manager._write(metadata)

        del metadata.selected_accounts["codex"]
        del metadata.account_switch_sequences["codex"]
        metadata.native_context_boundaries.clear()
        manager._write(metadata)

        stored = manager.read_metadata(metadata.session_id)
        assert (
            stored.selected_accounts,
            stored.account_switch_sequences,
            stored.native_context_boundaries,
        ) == ({"anthropic": "anthropic:work"}, {"anthropic": 1}, {})
    finally:
        opened.store.close()


def test_continue_reopens_the_most_recent_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    manager = SessionManager(home)
    older = manager.create(provider="codex", model="offline", cwd=tmp_path)
    newer = manager.create(provider="codex", model="offline", cwd=tmp_path)
    older.metadata.updated_at = "2020-01-01T00:00:00+00:00"
    manager._write(older.metadata)
    newer.metadata.updated_at = "2030-01-01T00:00:00+00:00"
    manager._write(newer.metadata)
    older.store.close()
    newer.store.close()

    app = create_app(build_parser().parse_args(["--continue"]))

    assert app.loop.store.session_id == newer.store.session_id


@pytest.mark.asyncio
async def test_completed_turn_refreshes_recency_off_loop_and_flushes_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    first = await asyncio.to_thread(create_app, _args())
    session_id = first.loop.store.session_id
    first.loop.store.close()
    manager = SessionManager(home)
    first_metadata = manager.read_metadata(session_id)
    first_metadata.updated_at = "2020-01-01T00:00:00+00:00"
    await asyncio.to_thread(manager._write, first_metadata)
    other = await asyncio.to_thread(
        manager.create,
        provider=first_metadata.provider,
        model=first_metadata.model,
        cwd=tmp_path,
    )
    other.metadata.updated_at = "2021-01-01T00:00:00+00:00"
    await asyncio.to_thread(manager._write, other.metadata)
    other.store.close()
    backend = FakeBackend([ScriptedTurn(content=[TextContent("ok")])])

    def build_backend(*args: object, **kwargs: object) -> tuple[FakeBackend, str]:
        del args, kwargs
        return backend, first_metadata.model

    write_threads: list[int] = []
    original_refresh = SessionManager.refresh_recency

    def record_refresh(
        self: SessionManager,
        target_session_id: str,
        execution_lease: object | None = None,
    ) -> bool:
        write_threads.append(threading.get_ident())
        return original_refresh(self, target_session_id, execution_lease)

    monkeypatch.setattr("zeta.tui.app.build_backend", build_backend)
    monkeypatch.setattr(SessionManager, "refresh_recency", record_refresh)
    event_loop_thread = threading.get_ident()
    app = await asyncio.to_thread(create_app, _args("--resume", session_id))
    app._invalidate_prompt = lambda: None
    write_threads.clear()

    await app._consume_turn("hello")
    await app.close()

    refreshed = manager.read_metadata(session_id)
    assert refreshed.updated_at > "2021-01-01T00:00:00+00:00"
    assert manager.find_most_recent(cwd=tmp_path).session_id == session_id
    assert write_threads
    assert all(thread_id != event_loop_thread for thread_id in write_threads)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancels", [1, 2])
async def test_persist_metadata_change_converges_when_cancelled(
    tmp_path: Path, cancels: int
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    started = threading.Event()
    release = threading.Event()

    def change(candidate: SessionMetadata) -> None:
        started.set()
        release.wait(timeout=1)
        manager.record_name(candidate, name="persisted")

    task = asyncio.create_task(
        persist_metadata_change(manager, opened.metadata, change)
    )
    assert await asyncio.to_thread(started.wait, 1)
    for _ in range(cancels):
        # a second cancel while the change still runs must not skip its result
        task.cancel()
        await await_or_fail(asyncio.sleep(0), what="cancel delivery")
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="cancelled metadata change")

    assert opened.metadata.name == "persisted"
    persisted = await asyncio.to_thread(
        manager.read_metadata, opened.metadata.session_id
    )
    assert persisted.name == "persisted"
    opened.store.close()


@pytest.mark.asyncio
async def test_metadata_lock_rejects_event_loop_thread(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    try:
        with (
            pytest.raises(SessionError, match="event-loop thread"),
            manager._metadata_lock(opened.metadata.session_id),
        ):
            pass
    finally:
        opened.store.close()


def test_shared_atomic_write_syncs_containing_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stat

    from zeta.core.session_files import session_root, write_session_file

    directory_syncs: list[int] = []
    original_fsync = os.fsync

    def record_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            directory_syncs.append(fd)
        original_fsync(fd)

    monkeypatch.setattr("zeta.core.session_files.os.fsync", record_fsync)
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    with session_root(sessions) as directory_fd:
        write_session_file(directory_fd, "state", b"state")

    assert directory_syncs


def test_create_syncs_session_directory_and_sessions_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stat

    directory_syncs: list[int] = []
    original_fsync = os.fsync

    def record_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            directory_syncs.append(fd)
        original_fsync(fd)

    monkeypatch.setattr("zeta.core.session_files.os.fsync", record_fsync)
    SessionManager(tmp_path / "zeta-home").create(
        provider="codex", model="offline", cwd=tmp_path
    )

    assert len(directory_syncs) >= 2


def test_recency_refresh_skips_busy_lock_and_later_succeeds(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    session_id = opened.metadata.session_id
    opened.store.close()
    original_updated_at = manager.read_metadata(session_id).updated_at
    completed = threading.Event()

    with manager._metadata_lock(session_id):
        worker = threading.Thread(
            target=lambda: (
                manager.refresh_recency(session_id),
                completed.set(),
            )
        )
        worker.start()
        returned_promptly = completed.wait(timeout=0.2)

    worker.join(timeout=1)
    assert returned_promptly
    assert manager.read_metadata(session_id).updated_at == original_updated_at
    assert manager.refresh_recency(session_id)
    assert manager.read_metadata(session_id).updated_at > original_updated_at


def test_recency_refresh_does_not_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    session_id = opened.metadata.session_id
    opened.store.close()

    def fail_fsync(fd: int) -> None:
        del fd
        raise AssertionError("recency refresh must not fsync")

    monkeypatch.setattr("zeta.core.session_files.os.fsync", fail_fsync)

    assert manager.refresh_recency(session_id)


@pytest.mark.asyncio
async def test_close_does_not_wait_for_busy_recency_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    first = await asyncio.to_thread(create_app, _args())
    session_id = first.loop.store.session_id
    model = first.model
    first.loop.store.close()
    backend = FakeBackend([ScriptedTurn(content=[TextContent("ok")])])

    def build_backend(*args: object, **kwargs: object) -> tuple[FakeBackend, str]:
        del args, kwargs
        return backend, model

    monkeypatch.setattr("zeta.tui.app.build_backend", build_backend)
    app = await asyncio.to_thread(create_app, _args("--resume", session_id))
    app._invalidate_prompt = lambda: None
    manager = SessionManager(home)
    timed_out = False
    lock_held = threading.Event()
    release_lock = threading.Event()

    def hold_lock() -> None:
        with manager._metadata_lock(session_id):
            lock_held.set()
            release_lock.wait(timeout=2)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert await asyncio.to_thread(lock_held.wait, 1)
    try:
        await app._consume_turn("hello")
        try:
            await asyncio.wait_for(app.close(), timeout=0.5)
        except TimeoutError:
            timed_out = True
    finally:
        release_lock.set()
        holder.join(timeout=1)

    await app.close()
    assert not timed_out
    assert app._closed


@pytest.mark.asyncio
async def test_recency_refresh_does_not_overwrite_newer_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    first = await asyncio.to_thread(create_app, _args())
    session_id = first.loop.store.session_id
    model = first.model
    first.loop.store.close()
    backend = FakeBackend([ScriptedTurn(content=[TextContent("ok")])])

    def build_backend(*args: object, **kwargs: object) -> tuple[FakeBackend, str]:
        del args, kwargs
        return backend, model

    monkeypatch.setattr("zeta.tui.app.build_backend", build_backend)
    app = await asyncio.to_thread(create_app, _args("--resume", session_id))
    app._invalidate_prompt = lambda: None

    await app._consume_turn("hello")
    manager = SessionManager(home)
    latest = manager.read_metadata(session_id)
    latest._execution_lease = app.loop.store.execution_lease
    await asyncio.to_thread(
        manager.record_override, latest, provider=None, model="newer-model"
    )
    await app.close()

    assert manager.read_metadata(session_id).model == "newer-model"


def test_resume_reopens_an_explicit_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()

    resumed = create_app(
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"])
    )

    assert resumed.loop.store.session_id == session_id


@pytest.mark.asyncio
async def test_removed_browser_tool_session_loads_renders_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_BROWSER", "1")
    monkeypatch.setenv("ZETA_STALL_TRACE", "1")
    monkeypatch.setenv("ZETA_CACHE_TRACE", "1")
    first = await asyncio.to_thread(create_app, _args())
    session_id = first.loop.store.session_id
    transcript_path = first.loop.store.path
    await first.close()
    fixture = Path(__file__).parent / "fixtures" / "legacy_browser_transcript.jsonl"
    with transcript_path.open("ab") as transcript:
        transcript.write(fixture.read_bytes())

    resumed = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"]),
    )
    try:
        assert "browser" not in {
            schema["name"] for schema in resumed.loop.tool_registry.schemas
        }
        messages = branch_messages(resumed.loop.store)
        browser_call = next(
            block.tool_call
            for message in messages
            for block in message.content
            if isinstance(block, ToolUseContent)
        )
        assert browser_call.name == "browser"

        assert await resumed._rebuild_transcript_async()
        rendered = capsys.readouterr().out
        assert "browser" in rendered
        assert "Example Domain" in _opened_cards(resumed.loop.store)
        assert "The page loaded." in rendered
    finally:
        await resumed.close()


@pytest.mark.asyncio
async def test_model_swap_persists_and_restores_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = await asyncio.to_thread(create_app, _args())

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(first, "/model gpt-5.6-sol")
    assert output.startswith("model: gpt-5.6-sol")
    assert first.model == "gpt-5.6-sol"
    session_id = first.loop.store.session_id
    assert SessionManager(home).read_metadata(session_id).model == "gpt-5.6-sol"
    first.loop.store.close()

    resumed = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"]),
    )
    assert resumed.model == "gpt-5.6-sol"


@pytest.mark.asyncio
async def test_vim_mode_defaults_on_and_persists_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = await asyncio.to_thread(create_app, _args())

    assert first.vim_mode is True
    assert (
        await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(
            first, "/vim off"
        )
        == "vim mode: off"
    )
    assert first.vim_mode is False
    session_id = first.loop.store.session_id
    assert SessionManager(home).read_metadata(session_id).vim_mode is False
    first.loop.store.close()

    resumed = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(["--resume", session_id, "--provider", "codex"]),
    )
    assert resumed.vim_mode is False


def test_legacy_session_metadata_defaults_vim_mode_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = create_app(_args())
    metadata_path = home / "sessions" / first.loop.store.session_id / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    first.loop.store.close()
    metadata.pop("vim_mode")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    resumed = create_app(
        build_parser().parse_args(
            ["--resume", first.loop.store.session_id, "--provider", "codex"]
        )
    )
    assert resumed.vim_mode is True


async def _accept_model_change(model: str) -> SimpleNamespace:
    return SimpleNamespace(model=model)


@pytest.mark.asyncio
async def test_unknown_model_swap_warns_and_changes_the_model(tmp_path: Path) -> None:
    backend = FakeBackend([])
    app = TUIApp(
        AgentLoop(
            backend,
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-sonnet-4-6",
        on_model_change=_accept_model_change,
        model_catalog_loader=lambda provider: frozenset({"claude-sonnet-4-6"}),
    )

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model offline")
    await await_or_fail(app._model_catalog_load_finished.wait(), what="model catalog load")

    assert (
        output == "model: offline (model catalog unavailable for claude — using anyway)"
    )
    assert app.model == "offline"


@pytest.mark.asyncio
async def test_unknown_model_with_provider_prefix_warns_before_state_change(
    tmp_path: Path,
) -> None:
    home = tmp_path / "zeta-home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="claude", model="claude-sonnet-4-6", cwd=tmp_path
    )
    app = TUIApp(
        AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty()),
        provider="claude",
        model="claude-sonnet-4-6",
        on_model_change=_accept_model_change,
        model_catalog_loader=lambda provider: frozenset({"claude-sonnet-4-6"}),
    )

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-definitely-not-real")
    await await_or_fail(app._model_catalog_load_finished.wait(), what="model catalog load")

    assert output == (
        "model: claude-definitely-not-real "
        "(model catalog unavailable for claude — using anyway)"
    )
    assert app.model == "claude-definitely-not-real"
    assert manager.read_metadata(opened.store.session_id).model == "claude-sonnet-4-6"


@pytest.mark.asyncio
async def test_model_catalog_hit_has_no_warning(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-sonnet-4-6",
        on_model_change=_accept_model_change,
        model_catalog_loader=lambda provider: frozenset({"claude-opus-4-7"}),
    )

    first = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-opus-4-7")
    await await_or_fail(app._model_catalog_load_finished.wait(), what="model catalog load")
    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-opus-4-7")

    assert first == (
        "model: claude-opus-4-7 (model catalog unavailable for claude — using anyway)"
    )
    assert output == "model: claude-opus-4-7"


@pytest.mark.asyncio
async def test_model_catalog_refreshes_after_a_previous_load(tmp_path: Path) -> None:
    calls: list[str] = []
    started = [asyncio.Event() for _ in range(3)]
    completed = [threading.Event() for _ in range(3)]
    release_second = threading.Event()
    loop = asyncio.get_running_loop()

    def load_catalog(provider: str) -> frozenset[str] | None:
        calls.append(provider)
        loop.call_soon_threadsafe(started[len(calls) - 1].set)
        if len(calls) == 2:
            assert release_second.wait(10)
        completed[len(calls) - 1].set()
        return (
            frozenset({"claude-opus-4-7"})
            if len(calls) == 1
            else None
            if len(calls) == 2
            else frozenset({"claude-new"})
        )

    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-sonnet-4-6",
        on_model_change=_accept_model_change,
        model_catalog_loader=load_catalog,
    )

    first = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-new")
    await await_or_fail(
        asyncio.to_thread(completed[0].wait), what="first model catalog load"
    )
    second = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-other")
    await await_or_fail(started[1].wait(), what="second model catalog load start")
    third = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-new")
    release_second.set()
    await await_or_fail(started[2].wait(), what="third model catalog load start")
    await await_or_fail(
        asyncio.to_thread(completed[2].wait), what="third model catalog load"
    )
    fourth = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-new")

    assert first == (
        "model: claude-new (model catalog unavailable for claude — using anyway)"
    )
    assert second == (
        "model: claude-other (model not found in claude catalog — using anyway)"
    )
    assert third == (
        "model: claude-new (model not found in claude catalog — using anyway)"
    )
    assert fourth == "model: claude-new"
    assert calls == ["claude", "claude", "claude"]
    await app.close()


@pytest.mark.asyncio
async def test_model_catalog_load_does_not_block_input(tmp_path: Path) -> None:
    input_thread = threading.get_ident()
    loader_threads: list[int] = []

    def load_catalog(provider: str) -> frozenset[str]:
        del provider
        loader_threads.append(threading.get_ident())
        return frozenset({"claude-opus-4-7"})

    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-sonnet-4-6",
        on_model_change=_accept_model_change,
        model_catalog_loader=load_catalog,
    )

    first = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-opus-4-7")

    assert first == (
        "model: claude-opus-4-7 (model catalog unavailable for claude — using anyway)"
    )
    await await_or_fail(app._model_catalog_load_finished.wait(), what="model catalog load")
    assert loader_threads
    assert input_thread not in loader_threads
    assert await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-opus-4-7") == ("model: claude-opus-4-7")


@pytest.mark.asyncio
async def test_unavailable_model_catalog_warns(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="gpt-5.4",
        on_model_change=_accept_model_change,
        model_catalog_loader=lambda provider, **kwargs: None,
    )

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model gpt-5.6-sol")
    await await_or_fail(app._model_catalog_load_finished.wait(), what="model catalog load")

    assert (
        output
        == "model: gpt-5.6-sol (model catalog unavailable for codex — using anyway)"
    )


@pytest.mark.asyncio
async def test_wrong_provider_model_prefix_is_rejected(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-sonnet-4-6",
        model_catalog_loader=lambda provider: frozenset(),
    )

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model gpt-5.6-sol")

    assert (
        output
        == "model unchanged: model 'gpt-5.6-sol' has a wrong-provider prefix for claude"
    )


@pytest.mark.asyncio
async def test_model_swap_is_rejected_during_active_turn(tmp_path: Path) -> None:
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )
    app._active_task = asyncio.create_task(asyncio.sleep(1))

    try:
        output = await create_slash_registry(
            skill_catalog=SkillCatalog.empty()
        ).dispatch_async(app, "/model faster")
    finally:
        app._active_task.cancel()
        await asyncio.wait_for(
            asyncio.gather(app._active_task, return_exceptions=True), timeout=10
        )

    assert (
        output
        == "model unchanged: cannot change model while a turn or approval is active"
    )
    assert app.model == "offline"


@pytest.mark.asyncio
async def test_model_swap_is_rejected_with_pending_approval(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(store=store)
    call = ToolCall("pending-model-swap", "echo", {})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            store,
            approval_policy=policy,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
    )

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model faster")

    assert (
        output
        == "model unchanged: cannot change model while a turn or approval is active"
    )
    assert app.model == "offline"


@pytest.mark.asyncio
async def test_compact_command_forces_the_existing_compaction_path(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("summary")])])
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("first")]), MessageOrigin.USER
        )
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("answer")]))
    assembler = ContextAssembler(
        store,
        backend=backend,
        token_budget=1000,
        retained_tail=1,
        system_prompt="stable identity",
        token_counter=lambda message: (
            1 if message.metadata.get("context_evicted") else 10
        ),
    )
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            context_assembler=assembler,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
    )

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/compact")

    assert output is not None
    assert output.startswith("compacted entries ")
    assert store.compaction_marker_count() == 1
    assert backend.calls == []
    marker = next(entry for entry in branch_entries(store) if entry.type == "compaction")
    assert marker.data["kind"] == "evict"


def test_session_previews_are_ordered_and_ansi_safe(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    older = manager.create(provider="codex", model="offline", cwd=tmp_path)
    newer = manager.create(provider="codex", model="offline", cwd=tmp_path)
    older.store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("older message")]),
            MessageOrigin.USER,
        )
    )
    newer.store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [TextContent("\x1b[31mnew\x1b[0m\nmessage with controls")],
            ),
            MessageOrigin.USER,
        )
    )
    older.metadata.updated_at = "2020-01-01T00:00:00+00:00"
    newer.metadata.updated_at = "2030-01-01T00:00:00+00:00"
    manager._write(older.metadata)
    manager._write(newer.metadata)

    previews = manager.list_session_previews()

    assert [item.session_id for item in previews] == [
        newer.store.session_id,
        older.store.session_id,
    ]
    assert previews[0].preview == "new message with controls"
    assert "\x1b" not in previews[0].preview


def test_session_preview_strips_c1_controls_and_truncates_by_cell_width(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    opened.store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [TextContent("wide \u009b31m" + "界" * 40 + "\u009b0m tail")],
            ),
            MessageOrigin.USER,
        )
    )

    preview = manager.list_session_previews()[0].preview

    assert "\u009b" not in preview
    assert cell_len(preview) <= 80
    assert preview.endswith("...")


def test_session_preview_strips_zero_width_and_bidi_controls_before_capping(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    opened.store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [
                    TextContent(
                        "start" + "\u0301" * 100_000 + "\u200d" * 100_000 + "\u202e end"
                    )
                ],
            ),
            MessageOrigin.USER,
        )
    )

    preview = manager.list_session_previews()[0].preview

    assert "\u200d" not in preview
    assert "\u202e" not in preview
    assert len(preview) <= 512


def test_session_preview_keeps_combining_and_emoji_text_safe(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    opened.store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [TextContent("cafe\u0301 family 👩\u200d💻 \u2066safe\u2069")],
            ),
            MessageOrigin.USER,
        )
    )

    preview = manager.list_session_previews()[0].preview

    assert "cafe\u0301" in preview
    assert "👩💻" in preview
    assert "\u2066" not in preview
    assert "\u2069" not in preview


def test_session_preview_with_no_user_message_returns_empty_string(
    tmp_path: Path,
) -> None:
    """ZETA-134 A4: server emits an empty preview, not a literal placeholder,
    so every client's own empty-state label (New conversation / (no user
    message)) can take over without string-matching the server text."""

    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    opened.store.close()

    previews = manager.list_session_previews()

    assert len(previews) == 1
    assert previews[0].preview == ""
    assert previews[0].session_id == opened.store.session_id


def test_session_preview_picker_limits_recent_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    sessions = []
    for _ in range(21):
        app = create_app(_args())
        sessions.append(app.loop.store.session_id)
        app.loop.store.close()
    manager = SessionManager(home)
    for index, session_id in enumerate(sessions):
        metadata = manager.read_metadata(session_id)
        metadata.updated_at = f"2030-01-01T00:00:{index:02d}+00:00"
        manager._write(metadata)

    previews = manager.list_session_previews()

    assert len(previews) == 20
    assert previews[0].session_id == sessions[-1]


def test_resume_picker_render_shows_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    original = create_app(_args())
    resumed = None
    try:
        original.loop.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("visible picker preview")]),
                MessageOrigin.USER,
            )
        )
        original_store = ConversationStore

        def reject_read_only_store(*args, **kwargs):
            if kwargs.get("_read_only"):
                raise AssertionError("resume preview opened a conversation store")
            return original_store(*args, **kwargs)

        monkeypatch.setattr(
            "zeta.core.session.ConversationStore", reject_read_only_store
        )
        monkeypatch.setattr("builtins.input", lambda prompt: "1")
        original.loop.store.close()
        resumed = create_app(
            build_parser().parse_args(["--resume", "--provider", "codex"]), guide=guide
        )

        assert "visible picker preview" in capsys.readouterr().out
    finally:

        async def close_apps() -> None:
            for app in (resumed, original):
                if app is not None:
                    await app.close()

        asyncio.run(close_apps())


def test_resume_picker_rejects_zero_and_negative_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    create_app(_args())

    for choice in ("0", "-1"):
        monkeypatch.setattr("builtins.input", lambda prompt, choice=choice: choice)
        with pytest.raises(SessionError, match="invalid resume session selection"):
            create_app(build_parser().parse_args(["--resume", "--provider", "codex"]), guide=guide)


def test_resume_picker_matches_direct_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    first = create_app(_args())
    second = create_app(_args())
    picked = direct = None
    try:
        first.loop.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("first session")]),
                MessageOrigin.USER,
            )
        )
        second.loop.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("second session")]),
                MessageOrigin.USER,
            )
        )
        manager = SessionManager(home)
        first_session_id = first.loop.store.session_id
        second_session_id = second.loop.store.session_id
        first_metadata = manager.read_metadata(first_session_id)
        second_metadata = manager.read_metadata(second_session_id)
        first_metadata.updated_at = "2020-01-01T00:00:00+00:00"
        second_metadata.updated_at = "2030-01-01T00:00:00+00:00"
        manager._write(first_metadata)
        manager._write(second_metadata)
        first.loop.store.close()
        second.loop.store.close()
        monkeypatch.setattr("builtins.input", lambda prompt: "2")

        picked = create_app(
            build_parser().parse_args(["--resume", "--provider", "codex"]), guide=guide
        )
        picked_session_id = picked.loop.store.session_id
        picked.loop.store.close()
        direct = create_app(
            build_parser().parse_args(
                ["--resume", first_session_id, "--provider", "codex"]
            )
        )

        assert picked_session_id == direct.loop.store.session_id
    finally:

        async def close_apps() -> None:
            for app in (direct, picked, second, first):
                if app is not None:
                    await app.close()

        asyncio.run(close_apps())


@pytest.mark.parametrize("terminal_width", [200, 120, 80, 40])
def test_resume_picker_stays_within_shared_content_width(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    terminal_width: int,
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    session = create_app(_args())
    session.loop.store.append_message(
        with_message_origin(
            Message(
                MessageRole.USER,
                [TextContent("a very long session preview " * 12)],
            ),
            MessageOrigin.USER,
        )
    )
    session.loop.store.close()
    monkeypatch.setattr(
        "zeta.tui.bootstrap.get_terminal_size",
        lambda fallback: SimpleNamespace(columns=terminal_width, lines=24),
    )
    prompts: list[str] = []
    monkeypatch.setattr(
        "builtins.input",
        lambda prompt: prompts.append(prompt) or "1",
    )

    create_app(build_parser().parse_args(["--resume", "--provider", "codex"]), guide=guide)

    output = capsys.readouterr().out.splitlines()
    assert output
    assert len(prompts) == 1
    assert output[0].startswith(" " * CONTENT_MARGIN)
    assert prompts[0].startswith(" " * CONTENT_MARGIN)
    assert prompts[0].endswith(" ")
    assert all(cell_len(line) <= terminal_width for line in output)
    assert cell_len(prompts[0]) <= terminal_width
    assert all(
        cell_len(line[CONTENT_MARGIN:]) <= content_width(terminal_width)
        for line in output
    )
    assert cell_len(prompts[0][CONTENT_MARGIN:]) <= content_width(terminal_width)


def test_main_resume_renders_bounded_corrupt_transcript_diagnosis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = create_app(_args())
    session_id = first.loop.store.session_id
    path = first.loop.store.path
    first.loop.store.close()
    with path.open("ab") as stream:
        stream.write(b'{"private":"must-not-leak"\n')

    monkeypatch.setattr("zeta.tui.stderr_capture.sys_isatty", lambda: True)
    monkeypatch.setattr("zeta.tui.stderr_capture.start_capture", lambda home: None)
    assert main(["--resume", session_id]) == 1

    rendered = capsys.readouterr()
    assert (
        f"transcript terminated invalid conversation row at row 2 (session {session_id})"
        in rendered.err
    )
    assert "must-not-leak" not in rendered.err
    assert str(path) not in rendered.err
    assert "Traceback" not in rendered.err


def test_resume_rejects_an_unknown_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta-home"))

    with pytest.raises(SessionError, match="was not found"):
        create_app(build_parser().parse_args(["--resume", "missing"]))


def test_resume_flags_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--continue", "--resume", "session"])


def test_resume_provider_override_requires_force_and_records_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()

    with pytest.raises(SessionError, match="override rejected"):
        create_app(
            build_parser().parse_args(["--resume", session_id, "--provider", "claude"])
        )


def test_resume_honors_provider_from_settings_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    first = create_app(_args())
    session_id = first.loop.store.session_id
    first.loop.store.close()

    project = tmp_path / "project"
    dot_zeta = project / ".zeta"
    dot_zeta.mkdir(parents=True)
    (dot_zeta / "settings.toml").write_text('provider = "claude"\n', encoding="utf-8")
    monkeypatch.chdir(project)
    # No CLI --provider; settings.provider alone must trigger the mismatch banner.
    with pytest.raises(SessionError, match="override rejected") as rejected:
        create_app(build_parser().parse_args(["--resume", session_id]))
    assert "'claude' (from settings.toml)" in str(rejected.value)
    hint = "pass --provider codex --model gpt-5.6-luna"
    assert hint in str(rejected.value)

    async def resume_as_hinted() -> None:
        args = build_parser().parse_args(["--resume", session_id, *hint.split()[1:]])
        async with owned_app(await asyncio.to_thread(create_app, args)):
            pass

    asyncio.run(resume_as_hinted())

    create_app(
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "claude",
                "--model",
                "claude-sonnet-4-6",
                "--force-provider",
            ]
        )
    )
    metadata = json.loads((home / "sessions" / session_id / "meta.json").read_text())
    assert metadata["provider"] == "codex"
    assert metadata["model"] == "gpt-5.6-luna"
    assert metadata["override_audit"] == []


@pytest.mark.asyncio
async def test_forced_override_commits_after_first_successful_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    # test-contract: seam avoid external model discovery while testing the real CLI flow
    monkeypatch.setattr(
        "zeta.tui.app._load_model_catalog", lambda provider, **kwargs: None
    )
    first = await asyncio.to_thread(create_app, _args())
    session_id = first.loop.store.session_id
    backend = FakeBackend([ScriptedTurn(content=[TextContent("ok")])])

    def build_backend(*args: object, **kwargs: object) -> tuple[FakeBackend, str]:
        del args, kwargs
        return backend, "claude-sonnet-4-6"

    monkeypatch.setattr("zeta.tui.app.build_backend", build_backend)
    first.loop.store.close()
    app = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "claude",
                "--model",
                "claude-sonnet-4-6",
                "--force-provider",
            ]
        ),
    )
    assert (
        json.loads((home / "sessions" / session_id / "meta.json").read_text())["model"]
        == "gpt-5.6-luna"
    )
    app._invalidate_prompt = lambda: None
    await app._consume_turn("hello")

    metadata = json.loads((home / "sessions" / session_id / "meta.json").read_text())
    assert metadata["provider"] == "claude"
    assert metadata["model"] == "claude-sonnet-4-6"
    assert metadata["override_audit"]


@pytest.mark.asyncio
async def test_invalid_model_keeps_forced_override_uncommitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = await asyncio.to_thread(create_app, _args())
    session_id = first.loop.store.session_id
    metadata_path = home / "sessions" / session_id / "meta.json"
    backend = FakeBackend([])

    def build_backend(*args: object, **kwargs: object) -> tuple[FakeBackend, str]:
        del args, kwargs
        return backend, "definitely-not-a-claude-model"

    monkeypatch.setattr("zeta.tui.app.build_backend", build_backend)
    first.loop.store.close()
    app = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "claude",
                "--model",
                "definitely-not-a-claude-model",
                "--force-provider",
            ]
        ),
    )
    app._invalidate_prompt = lambda: None
    await app._consume_turn("hello")

    metadata = json.loads(metadata_path.read_text())
    assert metadata["provider"] == "codex"
    assert metadata["model"] == "gpt-5.6-luna"
    assert metadata["override_audit"] == []


def test_force_provider_requires_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta-home"))
    first = create_app(_args())
    first.loop.store.close()

    with pytest.raises(SessionError, match="requires --model"):
        create_app(
            build_parser().parse_args(
                [
                    "--resume",
                    first.loop.store.session_id,
                    "--provider",
                    "claude",
                    "--force-provider",
                ]
            )
        )


def test_main_rejects_force_provider_without_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--resume", "session", "--provider", "claude", "--force-provider"])

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "usage:" in captured.err
    assert "--force-provider requires --model" in captured.err
    assert "Traceback" not in captured.err


def test_forced_backend_failure_leaves_metadata_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = create_app(_args())
    session_id = first.loop.store.session_id
    metadata_path = home / "sessions" / session_id / "meta.json"
    before = metadata_path.read_text()
    first.loop.store.close()

    def fail_backend(*args: object, **kwargs: object) -> object:
        raise RuntimeError("backend construction failed")

    monkeypatch.setattr("zeta.tui.app.build_backend", fail_backend)
    with pytest.raises(RuntimeError, match="backend construction failed"):
        create_app(
            build_parser().parse_args(
                [
                    "--resume",
                    session_id,
                    "--provider",
                    "claude",
                    "--model",
                    "claude-sonnet-4-6",
                    "--force-provider",
                ]
            )
        )

    assert metadata_path.read_text() == before


@pytest.mark.asyncio
async def test_resumed_pending_approval_is_presented_and_resolvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    opened = await asyncio.to_thread(
        SessionManager(home).create, provider="codex", model="offline", cwd=tmp_path
    )
    call = ToolCall("approval-resume", "bash", {"command": "danger"})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    opened.store.close()

    app = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(
            ["--resume", opened.store.session_id, "--provider", "codex"]
        ),
    )
    app.console = Console(file=StringIO(), force_terminal=False)
    app._present_pending_approvals()

    assert call.name in app.console.file.getvalue()  # card shows the tool name
    await app._handle_prompt_value(f"/approve {call.id}")
    assert (await app.loop.store.pending_approval_page()).items == ()


@pytest.mark.asyncio
async def test_slash_approve_and_deny_answer_pending_by_key(
    tmp_path: Path,
) -> None:
    parent_store = ConversationStore(tmp_path / "sessions", session_id="parent")
    policy = ApprovalPolicy(store=parent_store)
    loop = AgentLoop(
        FakeBackend([]),
        parent_store,
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        approval_policy=policy,
    )
    app.console = Console(file=StringIO(), force_terminal=False)
    child_a = ConversationStore(tmp_path / "children", session_id="a")
    child_b = ConversationStore(tmp_path / "children", session_id="b")
    policy_a = ChildApprovalPolicy(policy, child_a, "child a", "child-a")
    policy_b = ChildApprovalPolicy(policy, child_b, "child b", "child-b")
    call_a = ToolCall("same-request", "bash", {"cmd": "a"})
    call_b = ToolCall("same-request", "bash", {"cmd": "b"})
    signal_a = AbortGenerationRegistry().new_generation()
    signal_b = AbortGenerationRegistry().new_generation()
    task_a = asyncio.create_task(
        policy_a.authorize(
            call_a,
            signal_a,
            capability=loop.tool_registry.resolve_call(call_a.name, call_a.arguments),
        )
    )
    task_b = asyncio.create_task(
        policy_b.authorize(
            call_b,
            signal_b,
            capability=loop.tool_registry.resolve_call(call_b.name, call_b.arguments),
        )
    )

    tasks = {("child-a", "same-request"): task_a, ("child-b", "same-request"): task_b}
    try:
        await wait_until(lambda: len(app.pending_approvals) == 2)
        first, second = app.pending_approvals
        app._present_pending_approvals()
        rendered = app.console.file.getvalue()
        assert "child a: bash" in rendered
        assert "child b: bash" in rendered
        # Concurrent requests can register in either order. Only the first gets y/n.
        assert app.first_pending_approval_key == str(first.key)
        assert "y approve · n deny" in rendered
        assert f"/approve {second.key}" in rendered

        assert "approve" not in app.loop.tool_registry.registered_names
        assert "deny" not in app.loop.tool_registry.registered_names
        await app._handle_prompt_value(f"/deny {second.key}")
        assert [request.key for request in app.pending_approvals] == [first.key]
        await app._handle_prompt_value(f"/approve {first.key}")
        assert await asyncio.wait_for(tasks[first.key], timeout=10) == ApprovalDecision.ALLOW
        assert await asyncio.wait_for(tasks[second.key], timeout=10) == ApprovalDecision.DENY
    finally:
        signal_a.abort()
        signal_b.abort()
        await asyncio.wait_for(asyncio.gather(task_a, task_b, return_exceptions=True), timeout=10)
        child_a.close()
        child_b.close()
        parent_store.close()


@pytest.mark.asyncio
async def test_cancel_then_approve_does_not_resume_tool(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    policy = ApprovalPolicy(store=opened.store)
    executed: list[str] = []

    async def echo(arguments: dict[str, str]) -> str:
        executed.append(arguments["value"])
        return arguments["value"]

    call = ToolCall("approval-cancel-then-approve", "echo", {"value": "no"})
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(tool_calls=[call])]),
            opened.store,
            tools={"echo": echo},
            approval_policy=policy,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
    )
    turn = asyncio.create_task(app._consume_turn("start"))
    app._active_task = turn
    await wait_until(lambda: bool(app.pending_approvals))

    app.abort_active()
    await asyncio.wait_for(asyncio.gather(turn, return_exceptions=True), timeout=10)

    assert app.pending_approvals == ()
    assert branch_messages(opened.store)[-1].tool_result is not None
    assert branch_messages(opened.store)[-1].tool_result.content == "tool execution canceled"
    await app._handle_prompt_value(f"/approve {call.id}")
    assert executed == []
    assert (
        len(
            [
                message
                for message in branch_messages(opened.store)
                if message.tool_result is not None
            ]
        )
        == 1
    )


@pytest.mark.asyncio
async def test_cancel_honors_approval_won_by_other_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = await asyncio.to_thread(
        SessionManager(tmp_path / "zeta-home").create,
        provider="codex",
        model="offline",
        cwd=tmp_path,
    )
    policy = ApprovalPolicy(store=opened.store)
    call = ToolCall("approval-concurrent-cancel", "echo", {"value": "approved"})
    app = TUIApp(
        AgentLoop(
            FakeBackend([ScriptedTurn(tool_calls=[call])]),
            opened.store,
            tools={"echo": lambda arguments: arguments["value"]},
            approval_policy=policy,
            max_turns=1,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        approval_policy=policy,
    )
    finalized: list[str] = []
    finalize_canceled = app.loop.finalize_canceled

    def record_finalize_canceled(tool_call: ToolCall) -> ToolResult | None:
        finalized.append(tool_call.id)
        return finalize_canceled(tool_call)

    monkeypatch.setattr(app.loop, "finalize_canceled", record_finalize_canceled)
    submission = app._submissions.submit("start")
    await wait_until(
        lambda: app._submissions.approval_owners.get(call.id) == submission.id
    )

    writer = opened.store._new_persistent_durable_writer()
    ready = threading.Event()
    process = threading.Thread(
        target=_allow_approval_while_holding_lock,
        args=(writer, call.id, ready, 0.25),
    )
    process.start()
    assert ready.wait(timeout=2)

    app.abort_active(submission.id)
    await asyncio.sleep(0)
    process.join(timeout=2)
    writer.close()
    await wait_until(lambda: app._submissions.active_submission_id is None)
    decision = (await opened.store.approval_state(call.id))[1]
    await app._submissions.close()

    assert not process.is_alive()
    assert decision == "allow"
    assert finalized == []


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["allow", "deny"])
async def test_resume_pending_tool_executes_and_persists_result(
    tmp_path: Path, decision: str
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    policy = ApprovalPolicy(store=opened.store)
    executed: list[str] = []

    async def echo(arguments: dict[str, str]) -> str:
        executed.append(arguments["value"])
        return arguments["value"]

    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        tools={"echo": echo},
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    call = ToolCall("approval-tool", "echo", {"value": "done"})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    if decision == "allow":
        assert policy.approve(call.id)
    else:
        assert policy.deny(call.id)

    events = []
    result = await loop.resume_pending_tool(
        loop.prepare_resume_pending_tool(call), event_sink=events.append
    )

    assert result is not None
    assert branch_messages(opened.store)[-1].tool_result == result
    assert executed == (["done"] if decision == "allow" else [])
    assert [event.type for event in events] == (
        [StreamEventType.TOOL_EXECUTION_START, StreamEventType.TOOL_EXECUTION_END]
        if decision == "allow"
        else [StreamEventType.TOOL_EXECUTION_END]
    )


@pytest.mark.asyncio
async def test_resumed_tool_abort_active_persists_canceled_result(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    policy = ApprovalPolicy(store=opened.store)
    started = asyncio.Event()

    async def block(arguments: dict[str, str], abort_signal: object) -> str:
        del arguments
        started.set()
        await asyncio.wait_for(abort_signal.wait(), timeout=10)  # type: ignore[attr-defined]
        return "unreachable"

    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        tools={"block": block},
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    call = ToolCall("approval-abort", "block", {})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        approval_policy=policy,
    )
    approval_task = asyncio.create_task(app._handle_prompt_value(f"/approve {call.id}"))
    await asyncio.wait_for(started.wait(), timeout=1)
    app.abort_active()
    await asyncio.wait_for(approval_task, timeout=10)
    await wait_until(lambda: branch_messages(opened.store)[-1].tool_result is not None)

    assert branch_messages(opened.store)[-1].tool_result is not None
    assert branch_messages(opened.store)[-1].tool_result.content == "tool execution canceled"


@pytest.mark.asyncio
async def test_resumed_tool_direct_cancel_persists_canceled_result(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    policy = ApprovalPolicy(store=opened.store)
    started = asyncio.Event()

    async def block(arguments: dict[str, str]) -> str:
        del arguments
        started.set()
        await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
        return "unreachable"

    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        tools={"block": block},
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    call = ToolCall("approval-cancel", "block", {})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy.approve(call.id)
    events: list[StreamEvent] = []
    task = asyncio.create_task(
        loop.resume_pending_tool(
            loop.prepare_resume_pending_tool(call), event_sink=events.append
        )
    )
    await asyncio.wait_for(started.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)

    assert branch_messages(opened.store)[-1].tool_result is not None
    assert branch_messages(opened.store)[-1].tool_result.content == "tool execution canceled"
    assert [event.type for event in events] == [
        StreamEventType.TOOL_EXECUTION_START,
        StreamEventType.TOOL_EXECUTION_END,
    ]


@pytest.mark.asyncio
async def test_resumed_tool_immediate_abort_persists_canceled_result(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    policy = ApprovalPolicy(store=opened.store)

    async def never_runs(arguments: dict[str, str]) -> str:
        del arguments
        raise AssertionError("the handler must not run")

    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        tools={"never": never_runs},
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    call = ToolCall("approval-immediate-abort", "never", {})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    policy.approve(call.id)

    batch = loop.prepare_resume_pending_tool(call)
    assert batch is not None
    loop.abort()
    result = await loop.resume_pending_tool(batch)

    assert result is not None
    assert result.content == "tool execution canceled"
    assert branch_messages(opened.store)[-1].tool_result == result


def test_finalize_canceled_is_idempotent(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    call = ToolCall("approval-idempotent-cancel", "never", {})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )

    first = loop.finalize_canceled(call)
    second = loop.finalize_canceled(call)

    results = [
        message.tool_result
        for message in branch_messages(opened.store)
        if message.tool_result is not None
    ]
    assert first is not None
    assert second == first
    assert results == [first]


def test_completion_edge_idempotence_preserves_success(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    call = ToolCall("approval-completion-edge", "never", {})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    success = ToolResult(call.id, "completed")
    opened.store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent(success.content)],
            tool_result=success,
        )
    )

    result = loop.finalize_canceled(call)
    results = [
        message.tool_result
        for message in branch_messages(opened.store)
        if message.tool_result is not None
    ]

    assert result == success
    assert results == [success]


@pytest.mark.asyncio
async def test_resume_does_not_act_on_stale_state_while_writer_holds_lock(
    tmp_path: Path,
) -> None:
    root = tmp_path / "zeta-home" / "sessions"
    store = ConversationStore(root, session_id="shared", cwd=tmp_path)
    policy = ApprovalPolicy(store=store)
    executed: list[str] = []

    async def echo(arguments: dict[str, str]) -> str:
        executed.append(arguments["value"])
        return arguments["value"]

    loop = AgentLoop(
        FakeBackend([]),
        store,
        tools={"echo": echo},
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    call = ToolCall("approval-concurrent-result", "echo", {"value": "duplicate"})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    assert policy.approve(call.id)
    batch = loop.prepare_resume_pending_tool(call)
    writer = store._new_persistent_durable_writer()
    ready = threading.Event()
    process = threading.Thread(
        target=_append_tool_result_while_holding_lock,
        args=(writer, call.id, ready, 0.25),
    )
    process.start()
    assert ready.wait(timeout=2)

    result = await loop.resume_pending_tool(batch)

    process.join(timeout=2)
    writer.close()
    assert not process.is_alive()
    assert result == ToolResult(call.id, "already completed")
    assert executed == []


@pytest.mark.asyncio
async def test_resume_pending_tool_rejects_existing_result(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    policy = ApprovalPolicy(store=opened.store)
    executed: list[str] = []

    async def echo(arguments: dict[str, str]) -> str:
        executed.append(arguments["value"])
        return arguments["value"]

    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        tools={"echo": echo},
        approval_policy=policy,
        skill_catalog=SkillCatalog.empty(),
    )
    call = ToolCall("approval-existing-result", "echo", {"value": "done"})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    assert policy.approve(call.id)
    success = ToolResult(call.id, "already completed")
    opened.store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent(success.content)],
            tool_result=success,
        )
    )

    assert loop.prepare_resume_pending_tool(call) is None
    assert executed == []


@pytest.mark.asyncio
async def test_summary_success_commits_override_before_main_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create,
        provider="codex",
        model="offline",
        cwd=tmp_path,
        retained_tail=35,
        compaction_budget=600,
    )
    for index in range(50):
        opened.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(f"message {index}")]),
                MessageOrigin.USER,
            )
        )
    session_id = opened.store.session_id
    opened.store.close()
    backend = FakeBackend([ScriptedTurn(content=[TextContent("summary")])])

    def build_backend(*args: object, **kwargs: object) -> tuple[FakeBackend, str]:
        del args, kwargs
        return backend, "claude-sonnet-4-6"

    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setattr("zeta.tui.app.build_backend", build_backend)
    app = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--provider",
                "claude",
                "--model",
                "claude-sonnet-4-6",
                "--force-provider",
            ]
        ),
    )
    app._invalidate_prompt = lambda: None
    await app._consume_turn("new message")

    metadata = manager.read_metadata(session_id)
    assert metadata.provider == "claude"
    assert metadata.model == "claude-sonnet-4-6"
    assert metadata.override_audit


def test_concurrent_overrides_are_first_writer_wins(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    session_id = opened.store.session_id
    managers = [SessionManager(manager.home), SessionManager(manager.home)]
    metadata = [item.read_metadata(session_id) for item in managers]
    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def override(index: int) -> None:
        try:
            barrier.wait(timeout=10)
            managers[index].record_override(
                metadata[index],
                provider=f"provider-{index}",
                model=f"model-{index}",
            )
        except Exception as exc:
            errors.append(exc)

    first = threading.Thread(target=override, args=(0,))
    second = threading.Thread(target=override, args=(1,))
    first.start()
    second.start()
    first.join(timeout=10)
    second.join(timeout=10)
    assert not first.is_alive()
    assert not second.is_alive()

    current = manager.read_metadata(session_id)
    assert len(errors) == 1
    assert isinstance(errors[0], SessionError)
    assert len(current.override_audit) == 1
    assert current.provider in {"provider-0", "provider-1"}


def test_sequential_overrides_use_latest_snapshot(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)

    manager.record_override(
        opened.metadata,
        provider="claude",
        model="claude-sonnet-4-6",
    )
    latest = SessionManager(home).read_metadata(opened.store.session_id)
    manager.record_override(
        latest,
        provider="codex",
        model="gpt-5.4",
    )

    current = manager.read_metadata(opened.store.session_id)
    assert current.provider == "codex"
    assert current.model == "gpt-5.4"
    assert [item["provider"] for item in current.override_audit] == [
        {"from": "codex", "to": "claude"},
        {"from": "claude", "to": "codex"},
    ]


def test_metadata_override_and_touch_are_serialized(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    session_id = opened.store.session_id
    override_manager = SessionManager(home)
    touch_manager = SessionManager(home)
    override_metadata = override_manager.read_metadata(session_id)
    touch_metadata = touch_manager.read_metadata(session_id)
    barrier = threading.Barrier(2)

    def override() -> None:
        barrier.wait(timeout=10)
        override_manager.record_override(
            override_metadata,
            provider="claude",
            model="claude-sonnet-4-6",
        )

    def touch() -> None:
        barrier.wait(timeout=10)
        touch_manager.touch(touch_metadata)

    first = threading.Thread(target=override)
    second = threading.Thread(target=touch)
    first.start()
    second.start()
    first.join(timeout=10)
    second.join(timeout=10)
    assert not first.is_alive()
    assert not second.is_alive()

    current = manager.read_metadata(session_id)
    assert current.provider == "claude"
    assert current.model == "claude-sonnet-4-6"
    assert len(current.override_audit) == 1


def test_session_id_collision_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    collision = uuid.UUID("00000000000000000000000000000001")
    unique = uuid.UUID("00000000000000000000000000000002")
    from types import SimpleNamespace

    calls = iter([collision, collision, unique])
    monkeypatch.setattr(
        "zeta.core.session.uuid", SimpleNamespace(uuid4=lambda: next(calls))
    )
    manager.create(provider="codex", model="offline", cwd=tmp_path)
    created = manager.create(provider="codex", model="offline", cwd=tmp_path)

    assert created.store.session_id == unique.hex


def test_session_cwd_is_normalized_for_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=Path("."))

    assert (
        manager.find_most_recent(cwd=Path.cwd()).session_id == opened.store.session_id
    )


@pytest.mark.asyncio
async def test_resume_replays_historical_agent_wait_call_with_scripted_backend(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    historical = ToolCall("old-wait", "agent_wait", {"handles": ["child"]})
    opened.store.append_message(
        Message(MessageRole.ASSISTANT, [ToolUseContent(historical)])
    )
    opened.store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(
                historical.id, "agent children finished", is_error=False
            ),
        )
    )

    session_id = opened.store.session_id
    opened.store.close()
    resumed = (await asyncio.to_thread(manager.open, session_id))
    backend = FakeBackend([ScriptedTurn(content=[TextContent("resumed")])])
    loop = AgentLoop(backend, resumed.store, skill_catalog=SkillCatalog.empty())
    [event async for event in loop.run_turn("continue", origin=MessageOrigin.USER)]

    assert branch_messages(resumed.store)[-1].content[0].text == "resumed"
    assert historical.name == "agent_wait"


@pytest.mark.asyncio
async def test_resume_replays_the_same_context_branch(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("first")])])
    loop = AgentLoop(backend, opened.store, skill_catalog=SkillCatalog.empty())
    [event async for event in loop.run_turn("hello", origin=MessageOrigin.USER)]

    expected = await ContextAssembler(opened.store).assemble()
    session_id = opened.store.session_id
    opened.store.close()
    resumed = (await asyncio.to_thread(manager.open, session_id))
    actual = await ContextAssembler(resumed.store).assemble()

    assert actual == expected


def test_resume_reemits_pending_approval_state(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "zeta-home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    call = ToolCall("approval-1", "bash", {"command": "danger"})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )

    session_id = opened.store.session_id
    opened.store.close()
    resumed = manager.open(session_id)

    assert asyncio.run(resumed.store.pending_approval_page()).items == (
        (call.id, call.to_dict()),
    )


def test_future_metadata_version_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = create_app(_args())
    metadata_path = home / "sessions" / first.loop.store.session_id / "meta.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["version"] = 99
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(SessionError, match="unsupported session metadata version"):
        SessionManager(home).open(first.loop.store.session_id)


def test_new_session_stores_the_model_derived_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    # test-contract: seam avoid external model discovery while testing the real CLI flow
    monkeypatch.setattr(
        "zeta.tui.app._load_model_catalog", lambda provider, **kwargs: None
    )
    app = create_app(
        build_parser().parse_args(
            ["--provider", "claude", "--model", "claude-sonnet-4-6"]
        )
    )
    session_id = app.loop.store.session_id
    metadata = json.loads((home / "sessions" / session_id / "meta.json").read_text())
    assert metadata["compaction_budget"] == 1_000_000
    assert metadata["budget_pinned"] is False
    assert app.loop.context_assembler.token_budget == 1_000_000


def test_unknown_model_falls_back_to_the_default_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    app = create_app(_args())
    assert app.loop.context_assembler.token_budget == 1_050_000


def test_token_budget_override_pins_and_survives_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    # test-contract: seam avoid external model discovery while testing the real CLI flow
    monkeypatch.setattr(
        "zeta.tui.app._load_model_catalog", lambda provider, **kwargs: None
    )
    first = create_app(
        build_parser().parse_args(
            [
                "--provider",
                "claude",
                "--model",
                "claude-sonnet-4-6",
                "--token-budget",
                "12345",
            ]
        )
    )
    session_id = first.loop.store.session_id
    assert first.loop.context_assembler.token_budget == 12345
    metadata = json.loads((home / "sessions" / session_id / "meta.json").read_text())
    assert metadata["compaction_budget"] == 12345
    assert metadata["budget_pinned"] is True
    first.loop.store.close()

    resumed = create_app(build_parser().parse_args(["--resume", session_id]))
    assert resumed.loop.context_assembler.token_budget == 12345
    assert resumed._on_budget_change is None


def test_resume_retunes_an_unpinned_budget_to_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    # test-contract: seam avoid external model discovery while testing the real CLI flow
    monkeypatch.setattr(
        "zeta.tui.app._load_model_catalog", lambda provider, **kwargs: None
    )
    first = create_app(
        build_parser().parse_args(
            ["--provider", "claude", "--model", "claude-opus-4-5"]
        )
    )
    session_id = first.loop.store.session_id
    assert (
        json.loads((home / "sessions" / session_id / "meta.json").read_text())[
            "compaction_budget"
        ]
        == 200_000
    )
    first.loop.store.close()

    resumed = create_app(
        build_parser().parse_args(
            [
                "--resume",
                session_id,
                "--model",
                "claude-sonnet-4-6",
                "--force-provider",
            ]
        )
    )
    assert resumed.loop.context_assembler.token_budget == 1_000_000
    assert (
        json.loads((home / "sessions" / session_id / "meta.json").read_text())[
            "compaction_budget"
        ]
        == 1_000_000
    )


@pytest.mark.asyncio
async def test_model_command_leaves_a_pinned_budget_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    # test-contract: seam avoid external model discovery while testing the real CLI flow
    monkeypatch.setattr(
        "zeta.tui.app._load_model_catalog", lambda provider, **kwargs: None
    )
    app = await asyncio.to_thread(
        create_app,
        build_parser().parse_args(
            [
                "--provider",
                "claude",
                "--model",
                "claude-opus-4-5",
                "--token-budget",
                "9000",
            ]
        ),
    )
    assert await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-sonnet-4-6") == (
        "model: claude-sonnet-4-6 (model catalog unavailable for claude — using anyway)"
    )
    assert app.loop.context_assembler.token_budget == 9000


def test_model_fallback_persists_and_clears_with_settings(tmp_path):
    manager = SessionManager(tmp_path)
    opened = manager.create(provider="claude", model="claude-sonnet-4-6")
    metadata = opened.metadata
    fallback = (metadata.provider, metadata.model, metadata.compaction_budget)
    manager.record_session_settings(
        metadata,
        model="gpt-5.4-mini",
        provider="codex",
        approval_mode="ask",
        budget=200_000,
        model_fallback=fallback,
    )
    assert manager.read_metadata(metadata.session_id).model_fallback == fallback
    assert "model_fallback" not in metadata.to_dict()
    assert metadata.to_storage_dict()["model_fallback"] == list(fallback)
    stale = manager.read_metadata(metadata.session_id)
    manager.record_session_settings(
        metadata,
        model=metadata.model,
        provider=metadata.provider,
        approval_mode="ask",
        budget=metadata.compaction_budget,
    )
    assert manager.read_metadata(metadata.session_id).model_fallback is None
    with pytest.raises(SessionError, match="changed before commit"):
        manager.record_session_settings(
            stale,
            model=stale.model,
            provider=stale.provider,
            approval_mode="ask",
            budget=stale.compaction_budget,
        )


def test_copy_metadata_adopts_every_dataclass_field(tmp_path: Path) -> None:
    from zeta.core.session import SessionMetadata

    target = SessionMetadata.new(
        session_id="a" * 32,
        provider="codex",
        model="offline",
        cwd=str(tmp_path),
        retained_tail=8,
        compaction_budget=1000,
    )
    source = dataclasses.replace(target)
    for metadata_field in dataclasses.fields(SessionMetadata):
        setattr(source, metadata_field.name, {"copied": [metadata_field.name]})

    SessionManager._copy_metadata(target, source)

    for metadata_field in dataclasses.fields(SessionMetadata):
        copied = getattr(target, metadata_field.name)
        original = getattr(source, metadata_field.name)
        if metadata_field.name == "_execution_lease":
            assert copied is None
        else:
            assert copied == original
            assert copied is not original


def test_prompt_component_digest_must_match_owned_span(tmp_path: Path) -> None:
    from zeta.core.session import SessionMetadata

    metadata = SessionMetadata.new(
        session_id="a" * 32,
        provider="codex",
        model="offline",
        cwd=str(tmp_path),
        retained_tail=8,
        compaction_budget=1000,
        system_prompt="prefix-owned-suffix",
        prompt_recipe="custom",
        prompt_components={
            "project_memory": {
                "offset": 7,
                "length": 5,
                "digest": hashlib.sha256(b"wrong").hexdigest(),
            }
        },
    )

    with pytest.raises(SessionError, match="prompt components are invalid"):
        SessionMetadata.from_dict(metadata.to_dict(), path=tmp_path / "meta.json")


@pytest.mark.parametrize(
    "fallback",
    [
        "bad",
        [],
        [[], "model", 5],
        ["fake", "model", 5],
        ["codex", "", 5],
        ["codex", "model", True],
        ["codex", "model", -1],
    ],
)
def test_invalid_model_fallback_metadata_fails_closed(tmp_path, fallback):
    from zeta.core.session import SessionMetadata

    manager = SessionManager(tmp_path)
    metadata = manager.create(provider="claude", model="claude-sonnet-4-6").metadata
    data = metadata.to_dict()
    data["model_fallback"] = fallback
    with pytest.raises(SessionError, match="model fallback is invalid"):
        SessionMetadata.from_dict(data, path=tmp_path / "meta.json")


def test_session_rename_cli_persists_and_clears(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    manager = SessionManager(tmp_path)
    session = manager.create(provider="codex", model="offline", cwd=tmp_path)
    sid = session.metadata.session_id
    assert main(["session", "rename", sid[:8], "  useful   name "]) == 0
    assert SessionManager(tmp_path).read_metadata(sid).name == "useful name"
    assert main(["session", "rename", sid, "  "]) == 0
    assert manager.read_metadata(sid).name == ""
    assert main(["session", "rename", "missing", "name"]) == 1


@pytest.mark.platform
@pytest.mark.parametrize("link_location", ["session", "lock", "nested", "root"])
def test_session_delete_does_not_follow_links(tmp_path, link_location):
    manager = SessionManager(tmp_path / "home")
    root = manager.sessions_dir
    root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep"
    sentinel.write_text("keep")
    session_id = "ab" * 16
    session = root / session_id
    if link_location == "root":
        root.rmdir()
        root.symlink_to(outside, target_is_directory=True)
        (outside / session_id).mkdir()
    elif link_location == "session":
        session.symlink_to(outside, target_is_directory=True)
    else:
        session.mkdir()
        (session / (".lock" if link_location == "lock" else "nested")).symlink_to(
            sentinel if link_location == "lock" else outside
        )
    if link_location == "nested":
        manager.delete(session_id)
        assert not session.exists()
    else:
        with pytest.raises(SessionError, match="could not be deleted"):
            manager.delete(session_id)
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize(
    "corruption", ["missing_metadata", "bad_metadata", "bad_conversation"]
)
def test_session_delete_does_not_read_corrupt_data(tmp_path, corruption):
    manager = SessionManager(tmp_path)
    session = manager.create(provider="codex", model="offline", cwd=tmp_path)
    sid = session.metadata.session_id
    directory = manager.sessions_dir / sid
    if corruption == "missing_metadata":
        (directory / "meta.json").unlink()
    else:
        (
            directory
            / ("meta.json" if corruption == "bad_metadata" else "conversation.jsonl")
        ).write_bytes(b"\xff")
    session.store.close()
    manager.delete(sid)
    assert not directory.exists()
    assert manager.list_sessions() == []


def test_new_sessions_use_eviction_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))

    app = create_app(build_parser().parse_args(["--provider", "codex"]))

    assert "recall_history" in app.loop.tool_registry.registered_names
    metadata = json.loads(
        (home / "sessions" / app.loop.store.session_id / "meta.json").read_text()
    )
    assert "compaction" not in metadata
    assert "compaction_pinned" not in metadata


def test_removed_compaction_flag_reports_migration_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(["--provider", "codex", "--compaction", "summary"])

    assert exc_info.value.code == 2
    assert (
        "summary compaction mode was removed; eviction is always used"
        in capsys.readouterr().err
    )


def test_double_dash_compaction_positional_is_not_intercepted() -> None:
    args = build_parser().parse_args(
        ["session", "rename", "session-id", "--", "--compaction"]
    )

    assert args.name == "--compaction"


async def _install_legacy_summary_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, str]:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = await asyncio.to_thread(
        create_app, build_parser().parse_args(["--provider", "codex"])
    )
    session_id = first.loop.store.session_id
    session_dir = home / "sessions" / session_id
    await first.close()

    fixture = Path("tests/fixtures/legacy-summary-conversation.jsonl").read_text()
    metadata = json.loads((session_dir / "meta.json").read_text())
    transcript = fixture.replace("__SESSION_ID__", session_id).replace(
        "__CWD__", metadata["cwd"]
    )
    (session_dir / "conversation.jsonl").write_text(transcript, encoding="utf-8")
    return home, session_id


async def test_legacy_summary_marker_fixture_loads_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, session_id = await _install_legacy_summary_fixture(tmp_path, monkeypatch)
    resumed = await asyncio.to_thread(
        create_app, build_parser().parse_args(["--resume", session_id])
    )
    try:
        messages = await resumed.loop.context_assembler.assemble()
        rendered = "\n".join(
            block.text
            for message in messages
            for block in message.content
            if isinstance(block, TextContent)
        )
        assert "legacy summary preserves the prior decision" in rendered
        assert "current question" in rendered
        assert "legacy question" not in rendered
        assert "legacy answer" not in rendered
    finally:
        await resumed.close()


async def test_tui_resume_renders_legacy_summary_marker_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, session_id = await _install_legacy_summary_fixture(tmp_path, monkeypatch)
    resumed = await asyncio.to_thread(
        create_app, build_parser().parse_args(["--resume", session_id])
    )
    resumed._active_session = resumed._make_session()
    try:
        await resumed._rebuild_transcript_async()
        rendered = Text.from_ansi(resumed._transcript.render(120)).plain
        assert "compacted entries 1–2" in rendered
        assert "current question" in rendered
    finally:
        await resumed.close()


async def test_server_runtime_resumes_legacy_summary_history_and_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, session_id = await _install_legacy_summary_fixture(tmp_path, monkeypatch)
    runtime = ServerRuntime(
        home,
        cwd=tmp_path,
        provider="codex",
        backend_factory=lambda provider, model, root: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    try:
        await runtime.resume_session(session_id)
        assert runtime.opened is not None
        summary_entries = [
            entry
            for entry in branch_entries(runtime.opened.store)
            if entry.type == "compaction"
        ]
        assert [entry.data["summary"] for entry in summary_entries] == [
            "legacy summary preserves the prior decision"
        ]

        assert runtime.loop is not None
        messages = await runtime.loop.context_assembler.assemble()
        provider_context = "\n".join(
            block.text
            for message in messages
            for block in message.content
            if isinstance(block, TextContent)
        )
        assert "legacy summary preserves the prior decision" in provider_context
        assert "current question" in provider_context
    finally:
        await runtime.close()


def test_legacy_summary_session_setting_resumes_with_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    first = create_app(build_parser().parse_args(["--provider", "codex"]))
    session_id = first.loop.store.session_id
    metadata_path = home / "sessions" / session_id / "meta.json"
    metadata = json.loads(metadata_path.read_text())
    first.loop.store.close()
    metadata["compaction"] = "summary"
    metadata["compaction_pinned"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    resumed = create_app(build_parser().parse_args(["--resume", session_id]))

    assert "recall_history" in resumed.loop.tool_registry.registered_names
    assert "session requested removed summary compaction; using eviction" in caplog.text


def test_metadata_listing_skips_one_session_with_unknown_prompt_component_key(
    tmp_path: Path,
) -> None:
    from zeta.core.session import list_session_metadata_read_only

    manager = SessionManager(tmp_path / "zeta-home")
    broken = manager.create(provider="codex", model="offline", cwd=tmp_path)
    broken.store.close()
    healthy = manager.create(provider="codex", model="offline", cwd=tmp_path)
    healthy.store.close()
    meta = manager.sessions_dir / broken.metadata.session_id / "meta.json"
    data = json.loads(meta.read_text())
    data.update(system_prompt="x", context_files=[], prompt_recipe="default")
    data["prompt_components"] = {
        "identity": {
            "offset": 0,
            "length": 1,
            "digest": hashlib.sha256(b"x").hexdigest(),
            "unknown_future_key": 1,
        }
    }
    meta.write_text(json.dumps(data))

    listed = list_session_metadata_read_only(manager.sessions_dir)

    assert [item.session_id for item in listed] == [healthy.metadata.session_id]


def test_create_refused_by_reference_gate_leaves_no_claimed_directory(
    tmp_path: Path,
) -> None:
    from zeta.core.session_files import SessionReferenceUnavailable

    manager = SessionManager(tmp_path / "zeta-home")
    parent = manager.create(provider="codex", model="offline", cwd=tmp_path)
    parent.store.close()
    reservation = (
        manager.home / "session-trash" / "reservations"
        / f"{parent.metadata.session_id}.json"
    )
    reservation.parent.mkdir(parents=True)
    reservation.write_text("{}\n", encoding="utf-8")
    child_id = uuid.uuid4().hex

    with pytest.raises(SessionReferenceUnavailable):
        manager.create(
            provider="codex", model="offline", cwd=tmp_path,
            parent_session_id=parent.metadata.session_id, _session_id=child_id,
        )

    assert not (manager.sessions_dir / child_id).exists()
