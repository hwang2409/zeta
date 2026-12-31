"""Workspace file transactions, bounded search, and projections."""

import asyncio
import errno
import os
import shutil
import stat
import sys
import threading
from contextlib import asynccontextmanager, contextmanager
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import read_pid_file, wait_pid_exited
from zeta.agent.receipt import receipt_tool_result
from zeta.core.abort import AbortSignal
from zeta.core.approval import ApprovalPolicy
from zeta.core.process.shell import ToolProcess
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from zeta.runtime.loop.agent import AgentLoop
from zeta.server.event_contract import tool_end
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools import _atomic_replace as publication
from zeta.tools import read as read_tool
from zeta.tools import search as search_tool
from zeta.tui.cards.base import Fold
from zeta.tui.render import render_event
from zeta.tui.transcript import TranscriptPresenter, TranscriptWidget


@asynccontextmanager
async def registry_at(path, **kwargs):
    registry = ToolRegistry(path, skill_catalog=SkillCatalog.empty(), **kwargs)
    try:
        yield registry
    finally:
        await registry.close()


def completed(call, result):
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=receipt_tool_result(call.id, result),
    )


def visible(event):
    console = Console(record=True, width=120, file=StringIO())
    rendered = render_event(event)
    console.print(rendered.summary if isinstance(rendered, Fold) else rendered)
    if isinstance(rendered, Fold):
        console.print(rendered.full)
    return console.export_text()


def edit(path, old, new):
    return {"path": path, "edits": [{"old_string": old, "new_string": new}]}


@pytest.mark.asyncio
async def test_read_numbered_ranges_and_live_projections(tmp_path):
    (tmp_path / "one").write_bytes(b"a\r\nb\n\nc\rd\n")
    (tmp_path / "two").write_text("first\nsecond\n")
    arguments = {"files": [{"path": "one", "ranges": [[4, 5], [2, 3], [3, 4]]}, {"path": "two"}]}
    call = ToolCall("ranges", "read", arguments)
    async with registry_at(tmp_path) as registry:
        result, legacy = await await_or_fail(asyncio.gather(
            registry.execute(call),
            registry.execute(ToolCall("legacy", "read", {"path": "two", "offset": 1, "limit": 1})),
        ), what="parallel reads")
    assert not result["isError"], result
    assert "2\tb\n3\t\n4\tc\n5\td" in result["content"][0]["text"]
    assert "1\tfirst\n2\tsecond" in result["content"][0]["text"]
    assert legacy["content"][0]["text"] == "second"
    event = completed(call, result)
    assert "2 files" in visible(event)
    assert "requested ranges" in visible(event)
    wire = tool_end(event, fidelity=True)
    assert wire["tool_call"]["arguments"] == arguments
    assert len(wire["tool_result"]["structured_content"]["files"]) == 2


@pytest.mark.asyncio
async def test_read_batch_output_budget_and_bad_range(tmp_path):
    for filename in ("a", "b"):
        (tmp_path / filename).write_text("é" * 500)
    async with registry_at(tmp_path, max_output_chars=80) as registry:
        result = await registry.execute(ToolCall("bound", "read", {"files": [{"path": "a"}, {"path": "b"}]}))
        bad = await registry.execute(ToolCall("range", "read", {"files": [{"path": "a", "ranges": [[2, 1]]}]}))
    block = result["content"][0]
    assert block["truncated"] and len(block["text"]) == 80 and block["full_size"] > 2000
    assert bad["isError"] and "range start" in bad["content"][0]["text"]


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep is not installed")
async def test_search_global_cap_context_and_untrusted_options(tmp_path, monkeypatch):
    (tmp_path / "-first").write_text("before\n--hidden\nafter\n")
    (tmp_path / "second").write_text("before\n--hidden\nafter\n--hidden\n")
    (tmp_path / "third").mkdir()
    (tmp_path / "third" / "leaf").write_text("--hidden\n")
    (tmp_path / "third" / "alias").symlink_to(tmp_path / "second")
    (tmp_path / "rg.conf").write_text("--invert-match\n")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(tmp_path / "rg.conf"))
    arguments = {"pattern": "--hidden", "paths": ["-first", "second", "third"], "context": 1, "max": 2}
    call = ToolCall("query", "search", arguments)
    async with registry_at(tmp_path) as registry:
        result = await registry.execute(call)
        recursive = await registry.execute(ToolCall("dir", "search", {"pattern": "--hidden", "paths": ["third"]}))
        unsupported = await registry.execute(ToolCall("opts", "search", {"pattern": "x", "options": ["--pre"]}))
    assert not result["isError"], result
    assert result["structuredContent"] == {"match_count": 2, "stopped": "match cap"}
    assert "-first-1-before" in result["content"][0]["text"]
    assert "second-3-after" in result["content"][0]["text"]
    assert "second:4:" not in result["content"][0]["text"]
    assert recursive["structuredContent"]["match_count"] == 1
    assert unsupported["isError"]
    event = completed(call, result)
    assert "2 matches" in visible(event)
    assert tool_end(event, fidelity=True)["tool_result"]["structured_content"]["match_count"] == 2


@pytest.mark.platform
@pytest.mark.asyncio
async def test_edit_all_preconditions_then_rollback_and_publish(tmp_path, monkeypatch):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.write_text("old\n")
    b.write_text("start\n" * 170 + "nearby anchor\ncurrent text\n")
    args = {"files": [edit("a", "old", "new"), edit("b", "nearby anchor\nmissing text", "new b")]}
    replace = publication.os.replace

    def fail_second(source, dest, *args, **kwargs):
        if dest == "b" and str(source).startswith(".zeta-edit."):
            raise OSError(errno.EIO, "injected publish failure")
        return replace(source, dest, *args, **kwargs)

    async with registry_at(tmp_path) as registry:
        conflict_call = ToolCall("miss", "edit", args)
        conflict = await registry.execute(conflict_call)
        assert conflict["isError"]
        diagnostic = "edits 1: old_string not found in b"
        assert conflict["content"][0]["text"] == diagnostic
        assert "current text" in conflict["content"][1]["text"]
        conflict_event = completed(conflict_call, conflict)
        assert "current text" in visible(conflict_event)
        payload = tool_end(conflict_event, fidelity=True)["tool_result"]["structured_content"]
        assert payload["error"]["message"] == diagnostic
        assert payload["current_excerpt"]["start_line"] > 1
        assert "current text" in payload["current_excerpt"]["text"]
        assert len(payload["current_excerpt"]["text"]) <= 800
        assert a.read_text() == "old\n"
        args["files"][1] = edit("b", "current text", "new b")
        with monkeypatch.context() as patch:
            patch.setattr(publication.os, "replace", fail_second)
            failed = await registry.execute(ToolCall("fail", "edit", args))
        assert failed["isError"] and "injected publish failure" in failed["content"][0]["text"]
        assert a.read_text() == "old\n" and b.read_text().endswith("current text\n")
        assert not list(tmp_path.glob(".zeta-edit.*"))
        call = ToolCall("commit", "edit", args)
        result = await registry.execute(call)
    assert not result["isError"], result
    assert a.read_text() == "new\n" and b.read_text().endswith("new b\n")
    event = completed(call, result)
    assert "2 files" in visible(event) and "+new b" in visible(event)
    assert len(tool_end(event, fidelity=True)["tool_result"]["structured_content"]["files"]) == 2


@pytest.mark.asyncio
async def test_every_batch_target_is_authorized(tmp_path):
    for filename in ("first", "second"):
        (tmp_path / filename).write_text("old\n")
    store = ConversationStore(tmp_path / "store", cwd=tmp_path)
    try:
        policy = ApprovalPolicy(
            store=store,
            always_allow=("edit(first)", "edit(second)", "read(first)"),
            always_deny=("read(second)",), default="deny",
        )
        async with registry_at(tmp_path, approval_policy=policy, enforce_approvals=True) as registry:
            read = await registry.execute(ToolCall("deny", "read", {"files": [{"path": "first"}, {"path": "second"}]}))
            change = await registry.execute(ToolCall("allow", "edit", {"files": [edit("first", "old", "new"), edit("second", "old", "new")]}))
        assert read["isError"] and "denied" in read["content"][0]["text"]
        assert not change["isError"], change
        assert all((tmp_path / name).read_text() == "new\n" for name in ("first", "second"))
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("fault", ["stage", "later_rename", "fsync", "rollback", "cleanup", "close", "stale_mode", "external_rollback"])
async def test_batch_publication_observable_outcomes(tmp_path, monkeypatch, fault):
    a, b = tmp_path / "a", tmp_path / "b"
    for path in (a, b):
        path.write_text("old")
        path.chmod(0o640)
    replace, fsync, unlink, close = os.replace, os.fsync, os.unlink, os.close
    stage = publication._write_temporary
    published = False
    staged = 0
    cleanup_failed = False

    def write(*args):
        nonlocal staged
        staged += 1
        if staged == 3:
            if fault == "stage":
                raise OSError(errno.EIO, "stage failure")
            if fault == "stale_mode":
                a.chmod(0o600)
        return stage(*args)

    def rename(source, dest, **kwargs):
        nonlocal published
        if str(source).startswith(".zeta-edit."):
            if dest == "b" and fault in {"later_rename", "rollback", "external_rollback"}:
                if fault == "external_rollback":
                    a.write_text("external")
                    a.chmod(0o600)
                raise OSError(errno.EIO, "rename failure")
            if dest == "a" and published and fault == "rollback":
                raise OSError(errno.EIO, "rollback failure")
        replace(source, dest, **kwargs)
        if dest == "a":
            published = True

    def sync(fd):
        nonlocal cleanup_failed
        if fault == "fsync" and published and not cleanup_failed:
            cleanup_failed = True
            raise OSError(errno.EIO, "directory fsync failure")
        fsync(fd)

    def cleanup(path, **kwargs):
        nonlocal cleanup_failed
        if fault == "cleanup" and published and not cleanup_failed and str(path).startswith(".zeta-edit."):
            cleanup_failed = True
            raise OSError(errno.EIO, "backup unlink failure")
        unlink(path, **kwargs)

    def close_fd(fd):
        nonlocal cleanup_failed
        directory = fault == "close" and published and not cleanup_failed and stat.S_ISDIR(os.fstat(fd).st_mode)
        close(fd)
        if directory:
            cleanup_failed = True
            raise OSError(errno.EIO, "parent close failure")

    async with registry_at(tmp_path) as registry:
        with monkeypatch.context() as patch:
            patch.setattr(publication, "_write_temporary", write)  # test-contract: seam inject a staging write failure
            patch.setattr(os, "replace", rename)
            patch.setattr(os, "fsync", sync)
            patch.setattr(os, "unlink", cleanup)
            patch.setattr(os, "close", close_fd)
            result = await registry.execute(ToolCall("fault", "edit", {"files": [edit("a", "old", "new"), edit("b", "old", "new")]}))
    info = result["structuredContent"]
    if fault in {"cleanup", "close"}:
        assert not result["isError"] and info["outcome"] == "committed", result
        assert info["cleanup_warnings"]
        assert (a.read_text(), b.read_text()) == ("new", "new")
    elif fault in {"rollback", "external_rollback"}:
        assert result["isError"] and info["outcome"] == "partial", result
        assert info["uncertain_paths"] == [str(a.resolve())]
        assert Path(info["backup_paths"][0]).read_text() == "old"
        assert (a.read_text(), b.read_text()) == ("new" if fault == "rollback" else "external", "old")
    else:
        assert result["isError"], result
        assert (a.read_text(), b.read_text()) == ("old", "old")
    assert stat.S_IMODE(a.stat().st_mode) == (0o600 if fault in {"stale_mode", "external_rollback"} else 0o640)
    assert stat.S_IMODE(b.stat().st_mode) == 0o640


@pytest.mark.asyncio
async def test_batch_counts_crlf_across_chunks_and_legacy_receipts(tmp_path):
    (tmp_path / "mixed").write_bytes(b"x" * 65535 + b"\r\nsecond\rthird")
    (tmp_path / "empty").touch()
    async with registry_at(tmp_path) as registry:
        batch = await registry.execute(ToolCall("mixed", "read", {"files": [{"path": "mixed", "ranges": [[2, 3]]}]}))
        legacy = await registry.execute(ToolCall("old-count", "read", {"path": "mixed", "offset": 1}))
        change = await registry.execute(ToolCall("fill", "edit", {"path": "empty", "old_string": "", "new_string": "filled"}))
    assert batch["structuredContent"]["files"][0]["line_count"] == 3
    assert "2\tsecond\n3\tthird" in batch["content"][0]["text"]
    assert legacy["structuredContent"]["line_count"] == 2
    assert not change["isError"], change
    assert (tmp_path / "empty").read_text() == "filled"


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["read", "search"])
async def test_file_open_does_not_block_unrelated_progress(tmp_path, monkeypatch, tool):
    (tmp_path / "blocked").write_text("match")
    (tmp_path / "ready").write_text("other")
    module, attr = (read_tool, "open_target") if tool == "read" else (search_tool, "open_search_root")
    original = getattr(module, attr)
    gate = threading.Event()
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    @contextmanager
    def open_blocked(registry, path, **kwargs):
        if path == "blocked":
            loop.call_soon_threadsafe(entered.set)
            assert gate.wait(hang_guard()), "blocked open was not released"
        with original(registry, path, **kwargs) as item:
            yield item

    monkeypatch.setattr(module, attr, open_blocked)
    args = {"files": [{"path": "blocked"}]} if tool == "read" else {"paths": ["blocked"], "pattern": "match"}
    async with registry_at(tmp_path) as registry:
        task = asyncio.create_task(registry.execute(ToolCall("blocked", tool, args)))
        try:
            await await_or_fail(entered.wait(), what="controlled file open entered")
            other = await await_or_fail(registry.execute(ToolCall("independent", "read", {"path": "ready"})), what="independent read")
            assert other["content"][0]["text"] == "other"
            assert not task.done()
        finally:
            gate.set()
            result = await await_or_fail(task, what="released file open")
        assert not result["isError"], result


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("restriction", ["deny", "ask", "read"])
async def test_recursive_search_refuses_restricted_descendants(tmp_path, restriction):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "secret").write_text("needle secret")
    (tmp_path / "plain").write_text("needle public")
    rules = {"always_ask" if restriction == "ask" else "always_deny": (
        "read(sub/secret)" if restriction == "read" else "search(sub/secret)",
    )}
    policy = ApprovalPolicy(always_allow=("search(sub)", "search(plain)"), default="deny", **rules)
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        async with registry_at(tmp_path, approval_policy=policy, enforce_approvals=True, approval_store=store) as registry:
            mixed = await registry.execute(ToolCall("mixed", "search", {"paths": ["plain", "sub"], "pattern": "needle"}))
            plain = await registry.execute(ToolCall("plain", "search", {"paths": ["plain"], "pattern": "needle"}))
    assert mixed["isError"] and "restricted path" in mixed["content"][0]["text"]
    assert "needle public" not in mixed["content"][0]["text"]
    assert plain["structuredContent"]["match_count"] == 1


@pytest.mark.platform
@pytest.mark.asyncio
async def test_search_refuses_substituted_approved_root(tmp_path, monkeypatch):
    sub = tmp_path / "sub"
    sub.mkdir()
    original = search_tool.open_search_root

    def swap(*args, **kwargs):
        sub.rename(tmp_path / "original")
        sub.mkdir()
        (sub / "file").write_text("needle")
        return original(*args, **kwargs)

    monkeypatch.setattr(search_tool, "open_search_root", swap)
    policy = ApprovalPolicy(always_allow=("search(sub)",), default="deny")
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        async with registry_at(tmp_path, approval_policy=policy, enforce_approvals=True, approval_store=store) as registry:
            result = await registry.execute(ToolCall("swap", "search", {"paths": ["sub"], "pattern": "needle"}))
    assert result["isError"] and "identity changed" in result["content"][0]["text"], result


@pytest.mark.platform
@pytest.mark.asyncio
async def test_search_cancels_and_reaps_silent_process(tmp_path, monkeypatch):
    executable = tmp_path / "rg"
    pid_file = tmp_path / "pid"
    executable.write_text(f"#!{sys.executable}\nimport os, signal\nwith open({str(pid_file)!r}, 'w') as f:\n    f.write(str(os.getpid()))\nsignal.pause()\n")
    executable.chmod(0o700)
    monkeypatch.setattr(search_tool.shutil, "which", lambda _: str(executable))
    abort = AbortSignal()
    async with registry_at(tmp_path, abort_signal=abort) as registry:
        task = asyncio.create_task(registry.execute(ToolCall("silent", "search", {"pattern": "x"})))
        try:
            pid = await read_pid_file(pid_file)
        finally:
            abort.abort()
            result = await await_or_fail(task, what="silent search aborted and reaped")
    assert result["isError"] and "canceled" in result["content"][0]["text"]
    await wait_pid_exited(pid)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_search_oversized_record_and_output_cap(tmp_path):
    (tmp_path / "huge").write_text("needle" * 50000)
    (tmp_path / "wide").write_text("needle" * 100)
    async with registry_at(tmp_path, max_output_chars=256) as registry:
        huge = await registry.execute(ToolCall("huge", "search", {"paths": ["huge"], "pattern": "needle"}))
        wide = await registry.execute(ToolCall("wide", "search", {"paths": ["wide"], "pattern": "needle"}))
    assert huge["structuredContent"]["stopped"] == "ripgrep emitted an oversized record"
    assert wide["structuredContent"]["stopped"] == "output cap"
    assert len(wide["content"][0]["text"]) <= 256


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep is not installed")
async def test_capped_search_stops_without_grace_and_leaves_no_process_group(tmp_path, monkeypatch):
    for index in range(25):
        (tmp_path / f"f{index}.py").write_text("def foo():\n    return 1\n" * 40)
    stops: list[tuple[int, float]] = []
    original_stop = ToolProcess.stop

    async def record_stop(self, grace):
        stops.append((self.pid, grace))
        await original_stop(self, grace)

    monkeypatch.setattr(ToolProcess, "stop", record_stop)
    async with registry_at(tmp_path) as registry:
        result = await registry.execute(ToolCall("capped", "search", {"pattern": "foo", "max": 5}))
    assert not result["isError"], result
    assert result["structuredContent"] == {"match_count": 5, "stopped": "match cap"}
    assert len(stops) == 1
    pid, grace = stops[0]
    assert grace == 0, f"capped search waited {grace}s stop grace"
    with pytest.raises((ProcessLookupError, PermissionError)):
        os.killpg(pid, 0)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_regular_file_search_launch_does_not_use_ambient_cwd(tmp_path, monkeypatch):
    if shutil.which("rg") is None:
        pytest.skip("ripgrep is not installed")
    workspace, ambient = tmp_path / "workspace", tmp_path / "ambient"
    workspace.mkdir()
    ambient.mkdir()
    # Use an outside file so the only workspace open for search is the launch cwd.
    target = tmp_path / "source"
    target.write_text("needle")
    loop = asyncio.get_running_loop()
    gate = threading.Event()
    entered = asyncio.Event()
    async with registry_at(workspace) as registry:
        original = registry._open_cwd

        def open_cwd():
            if not gate.is_set() and threading.current_thread() is not threading.main_thread():
                loop.call_soon_threadsafe(entered.set)
                assert gate.wait(hang_guard()), "launch cwd open was not released"
            return original()

        monkeypatch.setattr(registry, "_open_cwd", open_cwd)  # test-contract: seam block opening the launch cwd
        saved_fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.chdir(str(ambient.resolve()))
            ambient.rmdir()
            task = asyncio.create_task(registry.execute(ToolCall("search-file", "search", {
                "pattern": "needle", "paths": [str(target)],
            })))
            try:
                # No workspace-open barrier is used for the independent outside read.
                await await_or_fail(entered.wait(), what="regular-file search opening launch cwd")
                other = await await_or_fail(registry.execute(ToolCall("other", "read", {
                    "path": str(target),
                })), what="read progresses during launch cwd open")
                assert other["content"][0]["text"] == "needle"
                assert not task.done()
            finally:
                gate.set()
                result = await await_or_fail(task, what="search with no ambient cwd")
            assert not result["isError"], result
            assert result["structuredContent"]["match_count"] == 1
        finally:
            os.fchdir(saved_fd)
            os.close(saved_fd)


def _fail_backup_cleanup(monkeypatch):
    unlink = os.unlink

    def fail_backup_cleanup(path, **kwargs):
        if str(path).startswith(".zeta-edit."):
            # Let a missing staged name raise FileNotFoundError as it normally would.
            os.stat(path, dir_fd=kwargs.get("dir_fd"))
            raise OSError(errno.EIO, "backup cleanup failure")
        unlink(path, **kwargs)

    monkeypatch.setattr(os, "unlink", fail_backup_cleanup)


async def _present_workspace_turn(tmp_path, turns):
    backend = FakeBackend([*turns, ScriptedTurn([TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    with store:
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
        widget = TranscriptWidget()
        presenter = TranscriptPresenter(widget, Console(file=StringIO(), width=240), lambda: True, widget.append)
        completed = []

        async def run_turn():
            async for event in loop.run_turn("workspace tools", origin=MessageOrigin.USER):
                if event.type in {StreamEventType.TOOL_EXECUTION_START, StreamEventType.TOOL_EXECUTION_END}:
                    presenter.handle_tool_event(event, aborted=False)
                if event.type is StreamEventType.TOOL_EXECUTION_END:
                    completed.append(event)

        try:
            await await_or_fail(run_turn(), what="workspace tool turn")
            return widget, completed
        finally:
            await loop.close()


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["original", "updated"], ids=["zero-line", "short-diff"])
async def test_committed_edit_cleanup_has_recovery_fold_in_live_tui(tmp_path, monkeypatch, replacement):
    target = tmp_path / "input"
    target.write_text("original\n")
    _fail_backup_cleanup(monkeypatch)
    widget, events = await _present_workspace_turn(tmp_path, [
        ScriptedTurn(tool_calls=[ToolCall("edit", "edit", {"files": [edit("input", "original", replacement)]})]),
    ])
    (completed,) = events
    assert completed.tool_result is not None and not completed.tool_result.is_error
    assert target.read_text() == f"{replacement}\n"
    (backup,) = tmp_path.resolve().glob(".zeta-edit.*.tmp")
    assert backup.read_text() == "original\n"

    folded = widget.render(240)
    assert "committed with 1 cleanup warning" in folded
    assert backup.name not in folded, "hide the recovery path while folded"
    assert widget.toggle_all_folds(), "offer a recovery fold even when the diff fits or is empty"
    expanded = widget.render(240)
    assert "committed with 1 cleanup warning" in expanded
    assert str(backup) in expanded, "show the full retained backup path when expanded"
    assert "backup cleanup failure" in expanded
    assert ("+updated" in expanded) == (replacement == "updated")
    assert widget.toggle_all_folds()
    assert backup.name not in widget.render(240)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_workspace_tools_reach_live_tui_from_agent_loop(tmp_path, monkeypatch):
    old = "needle old\n" + "\n".join(f"old line {i}" for i in range(5))
    new = "edited line\n" + "\n".join(f"new line {i}" for i in range(5))
    target = tmp_path / "input"
    target.write_text(f"first\nother\n{old}\nneedle extra\n")
    _fail_backup_cleanup(monkeypatch)
    widget, _events = await _present_workspace_turn(tmp_path, [
        ScriptedTurn(tool_calls=[ToolCall("r", "read", {"files": [{"path": "input", "ranges": [[3, 3]]}]})]),
        ScriptedTurn(tool_calls=[ToolCall("s", "search", {"paths": ["input"], "pattern": "needle", "max": 1})]),
        ScriptedTurn(tool_calls=[ToolCall("e", "edit", {"files": [edit("input", old, new)]})]),
        ScriptedTurn(tool_calls=[ToolCall("m", "edit", {"files": [edit("input", "needle old", "retry")]})]),
    ])
    warning = "committed with 1 cleanup warning"
    (backup,) = tmp_path.resolve().glob(".zeta-edit.*.tmp")
    folded = widget.render(240)
    assert warning in folded
    assert backup.name not in folded
    assert "+new line 4" not in folded
    assert widget.toggle_all_folds()
    screen = widget.render(240)
    assert warning in screen and "+new line 4" in screen
    assert str(backup) in screen and "backup cleanup failure" in screen
    assert target.read_text() == f"first\nother\n{new}\nneedle extra\n"
    assert "needle old" in screen and "match cap" in screen
    assert "+edited line" in screen and "current excerpt" in screen


def _main_read_oracle(
    data: bytes,
    path: Path,
    *,
    offset: int = 0,
    limit: int | None = None,
    ranges: list[list[int]] | None = None,
    numbered: bool = False,
    batch_mode: bool = False,
    max_output_chars: int = 65536,
) -> dict[str, object]:
    """Reference implementation matching main's pre-optimization _read_handle."""
    import codecs
    import hashlib
    from collections import deque

    from zeta.tools.registry import _BoundedText

    output = _BoundedText(max_output_chars)
    if batch_mode:
        output.begin_line()
        output.append(f"==> {path} <==")
    pending = deque(sorted(ranges or []))
    line_count = 0
    last_byte: int | None = None
    decoder = codecs.getincrementaldecoder("utf-8")()
    digest = hashlib.sha256()
    line_index = 0
    selected_count = 0
    line_has_data = False
    line_started = False
    pending_cr = False

    def selected() -> bool:
        if ranges is None:
            return line_index >= offset and (limit is None or selected_count < limit)
        while pending and pending[0][1] <= line_index:
            pending.popleft()
        return bool(pending and pending[0][0] <= line_index + 1)

    def begin_line() -> None:
        output.begin_line()
        if numbered:
            output.append(f"{line_index + 1}\t")

    def append_newline() -> None:
        nonlocal line_has_data, line_index, line_started, selected_count
        if selected():
            if not line_started:
                begin_line()
            selected_count += 1
        line_index += 1
        line_has_data = False
        line_started = False

    def append_chunk(text: str) -> None:
        nonlocal line_has_data, line_started, pending_cr
        if not text:
            return
        if pending_cr:
            pending_cr = False
            append_newline()
            text = text.removeprefix("\n")
        if text.endswith("\r"):
            pending_cr = True
            text = text[:-1]
        parts = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for index, part in enumerate(parts):
            if part:
                line_has_data = True
                if selected():
                    if not line_started:
                        begin_line()
                        line_started = True
                    output.append(part)
            if index + 1 < len(parts):
                append_newline()

    for pos in range(0, len(data), 64 * 1024):
        chunk = data[pos : pos + 64 * 1024]
        digest.update(chunk)
        line_count += chunk.count(b"\n")
        last_byte = chunk[-1]
        append_chunk(decoder.decode(chunk, final=False))
    append_chunk(decoder.decode(b"", final=True))
    if pending_cr:
        pending_cr = False
        append_newline()
    if line_has_data and selected() and not line_started:
        begin_line()
    if batch_mode:
        line_count = line_index + int(line_has_data)
    elif last_byte is not None and last_byte != ord("\n"):
        line_count += 1
    receipt = {
        "path": str(path),
        "sha256": digest.hexdigest(),
        "line_count": line_count,
    }
    return {
        "content": [output.render()],
        "structuredContent": {"files": [receipt]} if batch_mode else receipt,
    }


@pytest.mark.asyncio
async def test_batch_read_ranges_succeeds_over_32_mib_and_enforces_whole_file_budget(tmp_path):
    import hashlib

    big = tmp_path / "big.log"
    digest = hashlib.sha256()
    line_template = b"2026-12-31T12:00:00Z INFO worker-01 handled request id=%06d status=200 ok!\n"
    # 500,000 lines * 75 bytes = 37,500,000 bytes (~35.8 MiB > 32 MiB)
    with big.open("wb") as handle:
        for batch_start in range(0, 500_000, 10_000):
            block = b"".join(line_template % i for i in range(batch_start + 1, batch_start + 10_001))
            handle.write(block)
            digest.update(block)
    expected_sha = digest.hexdigest()
    small = tmp_path / "small.txt"
    small.write_text("alpha\nbeta\n")

    async with registry_at(tmp_path) as registry:
        ranged = await registry.execute(
            ToolCall(
                "big-range",
                "read",
                {
                    "files": [
                        {"path": "big.log", "ranges": [[400_000, 400_040]]},
                        {"path": "small.txt"},
                    ]
                },
            )
        )
        whole = await registry.execute(
            ToolCall("big-whole", "read", {"files": [{"path": "big.log"}]})
        )

    assert not ranged["isError"], ranged
    text = ranged["content"][0]["text"]
    assert "400000\t2026-12-31T12:00:00Z INFO worker-01 handled request id=400000 status=200 ok!" in text
    assert "400040\t2026-12-31T12:00:00Z INFO worker-01 handled request id=400040 status=200 ok!" in text
    assert "399999\t" not in text
    assert "400041\t" not in text
    assert "1\talpha\n2\tbeta" in text
    big_receipt = ranged["structuredContent"]["files"][0]
    assert big_receipt == {
        "path": str(big.resolve()),
        "sha256": expected_sha,
        "line_count": 500_000,
    }
    assert whole["isError"]
    assert "32 MiB input budget" in whole["content"][0]["text"]


@pytest.mark.asyncio
async def test_read_fast_paths_match_main_oracle_across_chunk_edges(tmp_path):
    chunk = 64 * 1024
    snowman = "☃".encode()
    cases: dict[str, bytes] = {
        "empty": b"",
        "single_lf": b"\n",
        "single_cr": b"\r",
        "single_crlf": b"\r\n",
        "double_crlf": b"\r\n\r\n",
        "no_trailing": b"alpha\r\nbeta\rgamma\ndelta",
        "crlf_at_chunk_edge": (
            b"a" * (chunk - 1) + b"\r\n"
            + b"second\r" + b"b" * (chunk - 8) + b"\r\n"
            + b"fourth\r" + b"fifth"
        ),
        "cr_then_cr_at_chunk_edge": (
            b"x" * (chunk - 1) + b"\r"
            + b"\r\n" + b"y" * (chunk - 3) + b"\r"
            + b"\n"
        ),
        "split_utf8_and_mixed_eols": (
            b"p" * (chunk - 1) + snowman + b"\r\n"
            + b"mid1\r" + b"q" * (chunk - 9) + snowman + b"\r"
            + b"\nmid2\n" + b"r" * (chunk - 8) + snowman + b"\n"
            + b"tail\r"
        ),
        "many_lines_across_chunks": (
            b"".join(
                (
                    f"line-{i:04d}-".encode()
                    + (snowman if i % 7 == 0 else b"x") * 40
                    + (b"\r\n" if i % 3 == 0 else b"\r" if i % 3 == 1 else b"\n")
                )
                for i in range(1, 2200)
            )
            + b"last-unterminated"
        ),
    }

    async with registry_at(tmp_path, max_output_chars=65536) as registry:
        for name, data in cases.items():
            target = tmp_path / f"{name}.txt"
            target.write_bytes(data)
            resolved = target.resolve()

            for ranges in (None, [[1, 1]], [[2, 3]], [[1, 2], [4, 5]], [[1500, 1510]], [[99999, 100005]]):
                file_spec: dict[str, object] = {"path": target.name}
                if ranges is not None:
                    file_spec["ranges"] = ranges
                result = await registry.execute(
                    ToolCall(f"b-{name}", "read", {"files": [file_spec], "numbered": True})
                )
                expected = _main_read_oracle(
                    data, resolved, ranges=ranges, numbered=True, batch_mode=True, max_output_chars=65536,
                )
                assert not result["isError"], (name, ranges, result)
                assert result["structuredContent"] == expected["structuredContent"], (name, ranges)
                assert result["content"] == expected["content"], (name, ranges)

            for offset, limit in ((0, None), (0, 2), (2, 3), (1500, 5), (99999, 5)):
                args: dict[str, object] = {"path": target.name, "offset": offset}
                if limit is not None:
                    args["limit"] = limit
                result = await registry.execute(ToolCall(f"s-{name}", "read", args))
                expected = _main_read_oracle(
                    data, resolved, offset=offset, limit=limit, batch_mode=False, max_output_chars=65536,
                )
                assert not result["isError"], (name, offset, limit, result)
                assert result["structuredContent"] == expected["structuredContent"], (name, offset, limit)
                assert result["content"] == expected["content"], (name, offset, limit)

    # Also exercise fast_truncated with a tiny max_output_chars across chunk edges.
    async with registry_at(tmp_path, max_output_chars=32) as small_registry:
        for name, data in cases.items():
            target = tmp_path / f"{name}.txt"
            resolved = target.resolve()
            result = await small_registry.execute(
                ToolCall(f"t-{name}", "read", {"path": target.name})
            )
            expected = _main_read_oracle(
                data, resolved, offset=0, limit=None, batch_mode=False, max_output_chars=32,
            )
            assert not result["isError"], (name, result)
            assert result["structuredContent"] == expected["structuredContent"], name
            assert result["content"] == expected["content"], name
