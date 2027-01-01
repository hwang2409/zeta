from __future__ import annotations

import asyncio
import hashlib
import json
import re
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text

import zeta.agent.child_context as child_context_module
import zeta.agent.finish_gate as finish_gate_module
import zeta.agent.result_payload as result_payload_module
import zeta.agent.runner as agent_runner_module
from tests.support.branch_reads import branch_entries, branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import owned_app
from zeta.agent.presets import AgentPreset
from zeta.agent.runner import run_finish_gate as real_run_finish_gate
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageOrigin, TextContent, ToolCall
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server.event_contract import shape_history_rows
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools import ToolRegistry
from zeta.tui.app import TUIApp


async def _unset_child_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, object]:
    nested_started = asyncio.Event()
    release_nested = asyncio.Event()

    class NestedBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            nested_started.set()
            await asyncio.wait_for(release_nested.wait(), timeout=10)
            async for event in FakeBackend.complete.__wrapped__(
                self, messages, tool_schemas
            ):
                yield event

    child_backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "todo-1",
                        "todo",
                        {"items": [{"content": "step", "status": "completed"}]},
                    )
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "nested-1",
                        "agent",
                        {
                            "prompt": "nested work",
                            "description": "nested child",
                            "agent_type": "nested",
                            "background": True,
                        },
                    )
                ]
            ),
            ScriptedTurn([]),
            ScriptedTurn([TextContent("child final")]),
            ScriptedTurn([TextContent("finish gate final")]),
            ScriptedTurn([TextContent("settled final")]),
        ]
    )
    nested_backend = NestedBackend([ScriptedTurn([TextContent("nested final")])])

    def resolve_child_backend(parent_loop, _model):
        if parent_loop.agent_instance_id is None:
            return child_backend, None
        return nested_backend, None

    monkeypatch.setattr(
        agent_runner_module, "resolve_child_backend", resolve_child_backend
    )
    finish_gate_calls = 0

    async def run_finish_gate(*args, **kwargs):
        nonlocal finish_gate_calls
        finish_gate_calls += 1
        return await real_run_finish_gate(*args, **kwargs)

    monkeypatch.setattr(agent_runner_module, "run_finish_gate", run_finish_gate)
    # test-contract: seam the baseline predates the child write sandbox, whose state differs by host OS.
    monkeypatch.setattr(child_context_module, "_build_write_scope", lambda cwd, key: None)

    # Release the nested child only after the finish-gate notice turn has run, so
    # its completion is always delivered as its own notification turn. Releasing
    # it at gate entry (before the notice turn) lets the completion race the
    # notice turn: if it publishes first, the notice turn clears the pending edge
    # and no separate turn runs, so the turn count flips between 5 and 6 under
    # load. _wait_for_finish is the gate's first step after the notice turn, so
    # the nested child is still owned (blocked) during the notice turn and its
    # completion lands strictly after.
    orig_wait_for_finish = finish_gate_module._wait_for_finish

    async def wait_for_finish(*args, **kwargs):
        release_nested.set()
        return await orig_wait_for_finish(*args, **kwargs)

    # test-contract: seam release the nested child after the finish-gate notice turn
    monkeypatch.setattr(finish_gate_module, "_wait_for_finish", wait_for_finish)
    # test-contract: seam fix foreground elapsed time so rounding cannot hide the duration
    monkeypatch.setattr(
        result_payload_module, "_lifecycle_elapsed", lambda _lifecycle: 0.1
    )
    catalog = AgentCatalog(
        (
            AgentPreset(
                name="unset",
                preamble="unset",
                selection_guidance="unset child",
                tool_names=None,
            ),
            AgentPreset(
                name="nested",
                preamble="nested",
                selection_guidance="nested child",
                tool_names=None,
            ),
        )
    )
    store = ConversationStore(tmp_path / "session", session_id="root", cwd=tmp_path)
    registry = ToolRegistry(
        store.cwd,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
    )

    call = ToolCall(
        "agent-1",
        "agent",
        {
            "prompt": "child work",
            "description": "unset child",
            "agent_type": "unset",
            "background": False,
        },
    )
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(tool_calls=[call])]),
        store,
        registry=registry,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
    )
    try:
        await asyncio.wait_for(
            asyncio.create_task(
                _collect(loop.run_turn("start", origin=MessageOrigin.USER))
            ),
            timeout=10,
        )
        assert nested_started.is_set()
        child_path = store.session_dir / "agents" / "1"
        child = ConversationStore(store.session_dir / "agents", session_id="1")
        try:
            result = store.tool_result("agent-1")
            assert result is not None
            lifecycle = child.agent_lifecycle()
            assert lifecycle is not None
            status_result = await loop.tool_registry.execute(ToolCall(
                "status", "agent_status", {"handle": f"{store.session_id}:1"},
            ))
            status, = status_result["structuredContent"]["children"]
            tui_output = StringIO()
            app = TUIApp(
                AgentLoop(
                    FakeBackend([]), store, skill_catalog=SkillCatalog.empty()
                ),
                provider="codex",
                model="offline",
                console=Console(file=tui_output, force_terminal=False),
            )
            # the baseline is the row a client without tool_timing_v1 receives
            serve_rows = shape_history_rows([
                row
                for entry in branch_entries(store)
                if entry.type in {"message", "notification"}
                for row in _history_entry_rows(entry, {}, fidelity=True, mirror_payload=store.completion_mirror_payload)
            ], include_restart_reason=True, tool_timing=False)
            async with owned_app(app):
                await app._rebuild_transcript_async()
            rendered = Text.from_ansi(tui_output.getvalue()).plain
            assert "2 tool calls · offline" in rendered
            assert "nested child" not in rendered
            completion, = (row["notification"] for row in serve_rows if "notification" in row)
            receipt, = (row["tool_result"] for row in serve_rows if row.get("tool_result"))
            assert completion["model"] == receipt["structured_content"]["model"] == "offline"
            child_messages = [
                {
                    "role": message.role.value,
                    "text": "".join(
                        block.text
                        for block in message.content
                        if isinstance(block, TextContent)
                    ),
                    "tool": message.tool_result.content
                    if message.tool_result is not None
                    else None,
                }
                for message in branch_messages(child)
            ]
            def stable(value: object) -> object:
                text = json.dumps(value)
                text = text.replace(str(tmp_path), "<TMP>")
                text = re.sub(r'\b[0-9a-f]{32}\b', "<ID>", text)
                text = re.sub(r'\b\d+\.\d+s\b', "<ELAPSED>", text)
                text = re.sub(r'"elapsed": \d+(?:\.\d+)?', '"elapsed": "<ELAPSED>"', text)
                text = re.sub(r'\d+\.\d+', "<FLOAT>", text)
                return json.loads(text)

            def digest(value: object) -> str:
                payload = json.dumps(stable(value), sort_keys=True).encode()
                return hashlib.sha256(payload).hexdigest()

            stable_messages = stable(child_messages)
            assert isinstance(stable_messages, list)
            return stable({
                "child_calls": len(child_backend.calls),
                "finish_gate_calls": finish_gate_calls,
                "message_roles": [message["role"] for message in stable_messages],
                "messages_sha256": digest(child_messages),
                "result": {
                    "content": result.content,
                    "is_error": result.is_error,
                    "structured": {
                        key: value
                        for key, value in (result.structured_content or {}).items()
                        if key != "child_session_path"
                    },
                },
                "lifecycle": {
                    key: lifecycle.get(key)
                    for key in (
                        "state",
                        "turns_used",
                        "tool_calls",
                        "current_step",
                        "depth",
                        "agent_type",
                        "model",
                        "description",
                        "final_result",
                        "final_result_is_receipt",
                    )
                },
                "status": {
                    key: value
                    for key, value in status.items()
                    if key
                    not in {
                        "child_session_path",
                        "cwd",
                        "elapsed",
                        "finished_at",
                        "last_progress_at",
                        "started_at",
                    }
                },
                "notice_count": sum(
                    message.metadata.get("zeta_event") == "child_turn_limit"
                    for message in branch_messages(child)
                ),
                "marker": "[zeta:turn-limit" in result.content,
                "handoff": (child_path / "turn-limit-handoff.md").exists(),
                "tui_sha256": digest(rendered),
                "serve_sha256": digest(serve_rows),
            })
        finally:
            child.close()
    finally:
        release_nested.set()
        await loop.close()
        store.close()


async def _collect(events):
    return [event async for event in events]


@pytest.mark.asyncio
async def test_child_without_max_turns_preserves_baseline_with_model_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = await _unset_child_snapshot(tmp_path, monkeypatch)
    expected = {
        "child_calls": 6,
        "finish_gate_calls": 1,
        "handoff": False,
        "lifecycle": {
            "agent_type": "unset",
            "current_step": "turn 6: thinking",
            "depth": 1,
            "description": "unset child",
            "final_result": "settled final · 6 turns · <ELAPSED> · 2 tool calls · error=false · canceled=false",
            "final_result_is_receipt": True,
            "model": "offline",
            "state": "completed",
            "tool_calls": 2,
            "turns_used": 6,
        },
        "marker": False,
        "message_roles": [
            "user",
            "assistant",
            "tool_result",
            "assistant",
            "tool_result",
            "assistant",
            "system",
            "assistant",
            "system",
            "assistant",
            "system",
            "assistant",
        ],
        "messages_sha256": "88dbfd3462c4b0854d5bf0468fd4b8fd90ff580686612eb7c32bbd369e0a41c7",
        "notice_count": 0,
        "result": {
            "content": "settled final · 6 turns · <ELAPSED> · 2 tool calls · error=false · canceled=false",
            "is_error": False,
            "structured": {
                "agent_type": "unset",
                "child_instance_id": "root:1",
                "model": "offline",
                "turns_used": 6,
            },
        },
        "serve_sha256": "2d7af9d9da4755bfdaf6dea312fc119e0823ec9f529338c902941145685552b3",
        "status": {
            "agent_type": "unset",
            "current_step": "turn 6: thinking",
            "depth": 1,
            "description": "unset child",
            "final_result": "settled final · 6 turns · <ELAPSED> · 2 tool calls · error=false · canceled=false",
            "handle": "root:1",
            "model": "offline",
            "seconds_since_progress": None,
            "state": "completed",
            "tool_calls": 2,
            "turns_used": 6,
        },
        # The receipt retains model identity without the display-only nested mirror.
        "tui_sha256": "c48b53ac503852515fccffc413d420d1d0a1763964fde578f1cf0ea10fb2d681",
    }
    assert snapshot == expected
