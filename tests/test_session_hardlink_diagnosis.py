"""Hard-linked session files fail once at the root's live error surfaces."""

from __future__ import annotations

import asyncio
import os
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.replay_transport import replay_server
from tests.test_server_replay_install_window import Window, _backend
from zeta.agent.runner import spawn_child
from zeta.core.session_files import SessionError, read_session_file
from zeta.core.store import ConversationStore
from zeta.protocol.types import TextContent
from zeta.runtime.loop.agent import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

pytest_plugins = ("tests.support.socket_fixtures",)


def _fail_read(session_dir: Path, name: str, copy: Path) -> None:
    target = session_dir / name
    os.link(target, copy)
    try:
        directory_fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            read_session_file(directory_fd, name)
        finally:
            os.close(directory_fd)
    finally:
        copy.unlink()


def _backend_with_children() -> FakeBackend:
    return FakeBackend([ScriptedTurn([TextContent("child finished")])] * 2)


async def _failed_settlements(
    loop: AgentLoop, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> SessionError:
    owner = loop._background_owner
    names = iter(("conversation.jsonl", ".lock"))
    errors: list[SessionError] = []

    async def fail_question_close(child_instance_id: str, *, reason: str) -> int:
        name = next(names)
        try:
            await asyncio.to_thread(_fail_read, loop.store.session_dir, name, tmp_path / "copy")
        except SessionError as exc:
            errors.append(exc)
            raise
        raise AssertionError(f"hard-linked {name} was readable at settlement")

    # test-contract: seam inject real storage errors where settlement closes questions
    monkeypatch.setattr(owner.conversation_channel, "close_questions", fail_question_close)
    for name in ("first child", "second child"):
        await spawn_child(loop, agent_type="general", task=name, cwd=None)
        await await_or_fail(owner.wait(), what=f"settle {name}")
    assert len(errors) == 2, "both child settlements must reach the storage guard"
    return errors[0]


@pytest.mark.asyncio
async def test_tui_renders_first_storage_failure_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = ConversationStore(tmp_path / "session")
    loop = AgentLoop(_backend_with_children(), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    output = StringIO()
    app = TUIApp(loop, provider="codex", model="offline", console=Console(file=output, width=240))
    try:
        first = await _failed_settlements(loop, tmp_path, monkeypatch)
        rendered = output.getvalue()
        assert rendered.count(str(first)) == 1, "TUI must render the first storage failure exactly once"
        assert "session file .lock" not in rendered
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_serve_publishes_first_storage_failure_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    window = Window(replay_server(tmp_path, "unix", _backend(_backend_with_children())), "unix")
    try:
        client = await window.start()
        controller = window.server.controllers.attached()
        first = await _failed_settlements(controller.runtime.state.loop, tmp_path, monkeypatch)
        await await_or_fail(asyncio.gather(*controller.publishers), what="publish live error frames")
        frames = [frame for frame in await window.live(client) if frame["event"] == "error"]
        errors = [frame["error"]["message"] for frame in frames]
        assert errors == [str(first)], "serve must publish the first storage failure exactly once"
        assert frames[0]["error"]["code"] == "session_storage_integrity"
        assert frames[0]["session_id"] == window.session_id
    finally:
        await window.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_failure", [True, False], ids=["hardlink", "no-prior-error"])
async def test_close_delivery_timeout_preserves_first_storage_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prior_failure: bool
) -> None:
    store = ConversationStore(tmp_path / "session")
    loop = AgentLoop(_backend_with_children(), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), width=240))
    late_task = None
    gate = asyncio.Event()
    close_registry = loop.tool_registry.close

    async def close_with_late_delivery() -> tuple[str, ...]:
        nonlocal late_task
        killed = await close_registry()
        late_task = loop._create_task(await_or_fail(gate.wait(), what="release late delivery"))
        return killed

    # test-contract: seam admit stalled delivery after close drains existing tasks
    try:
        first = await _failed_settlements(loop, tmp_path, monkeypatch) if prior_failure else None
        monkeypatch.setattr(loop.tool_registry, "close", close_with_late_delivery)
        with pytest.raises((SessionError, RuntimeError)) as closed:
            await loop.close()
        if prior_failure:
            assert closed.value is first, "close must report the first storage failure, not the delivery timeout"
        else:
            assert type(closed.value) is RuntimeError
            assert str(closed.value) == "shutdown delivery admission timed out"
    finally:
        gate.set()
        if late_task is not None:
            await await_or_fail(asyncio.gather(late_task, return_exceptions=True), what="settle late delivery")
        monkeypatch.setattr(loop.tool_registry, "close", close_registry)
        await app.close()


@pytest.mark.asyncio
async def test_close_ignores_late_delivery_cancelled_by_its_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ZETA-649: a serve shutdown cancels the turn that owns a late tool task;
    # that cancellation is not a close failure and must not leave loop.close.
    store = ConversationStore(tmp_path / "session")
    loop = AgentLoop(_backend_with_children(), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), width=240))
    late_task = None
    close_registry = loop.tool_registry.close

    async def close_with_cancelled_late_delivery() -> tuple[str, ...]:
        nonlocal late_task
        killed = await close_registry()
        late_task = loop._create_task(await_or_fail(asyncio.Event().wait(), what="late delivery cancelled by its turn"))
        # let the task start so its Event.wait coroutine is awaited before the cancel
        await asyncio.sleep(0)
        late_task.cancel()
        return killed

    # test-contract: seam admit a late delivery that its turn cancels after close drains existing tasks
    monkeypatch.setattr(loop.tool_registry, "close", close_with_cancelled_late_delivery)
    try:
        try:
            await loop.close()
        except asyncio.CancelledError:
            pytest.fail("loop.close re-raised a late delivery task's own cancellation")
        assert late_task is not None and late_task.cancelled()
    finally:
        monkeypatch.setattr(loop.tool_registry, "close", close_registry)
        await app.close()
