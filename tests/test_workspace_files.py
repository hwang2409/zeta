"""Workspace file transactions, bounded search, and projections."""

import asyncio
import errno
import shutil
from contextlib import asynccontextmanager
from io import StringIO

import pytest
from rich.console import Console

from tests.support.owned import await_or_fail
from zeta.agent.receipt import receipt_tool_result
from zeta.core.approval import ApprovalPolicy
from zeta.core.store import ConversationStore
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall
from zeta.server.event_contract import tool_end
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools import _atomic_replace as publication
from zeta.tui.cards.base import Fold
from zeta.tui.render import render_event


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
