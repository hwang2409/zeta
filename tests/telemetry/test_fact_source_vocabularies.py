"""Product vocabularies that the slice-6 typed reader must not silently lose."""

import ast
import inspect
import textwrap
from typing import get_args

import pytest

from zeta.agent.runner import _run_child
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.approval._facts import _OUTCOMES
from zeta.providers.transport import CodexResponsesTransport
from zeta.runtime.prompt_resume import _notice_kind
from zeta.telemetry import facts
from zeta.telemetry.attempt_output import AttemptOutput
from zeta.tools._codex_side_call import post as codex_side_call


def _tree(method):
    return ast.parse(textwrap.dedent(inspect.getsource(method)))


def _strings(node):
    return {child.value for child in ast.walk(node) if isinstance(child, ast.Constant) and type(child.value) is str}


def test_child_refusal_tags_match_spawn_gate():
    source = _tree(_run_child)
    gates = {keyword.value.value for node in ast.walk(source) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'failure'
             for keyword in node.keywords if keyword.arg == 'refusal'}
    assert gates == set(get_args(facts.ChildRefusalClass))


def test_resume_notice_tags_match_classifier():
    returned = {node.attr for node in ast.walk(_tree(_notice_kind)) if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name) and node.value.id == 'ResumeNotice'}
    assert returned == set(facts.ResumeNotice.__members__)


def test_provider_terminal_adapters_match_closed_inventory():
    from zeta.subscription_proxy.codex_wire import CodexWire

    adapter_codes = set()
    for method in (AttemptOutput.finish_provider, CodexResponsesTransport.passthrough):
        adapter_codes |= {value for node in ast.walk(_tree(method)) if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'terminal' for target in node.targets)
                          for value in _strings(node.value)}
    adapter_codes |= {node.attr.lower() for node in ast.walk(_tree(codex_side_call)) if isinstance(node, ast.Attribute)
                      and isinstance(node.value, ast.Name) and node.value.id == 'ProviderTerminal'}
    adapter_codes |= {node.args[1].value for node in ast.walk(_tree(CodexWire.exchange)) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Name) and node.func.id == 'finish_output'}
    # Activity/effect terminal tags do not become provider-attempt terminals:
    # only final_body attaches an operation to AttemptOutput; search owns its own.
    reserved = {'closing', 'partial', 'process_exit', 'refused', 'other'}
    assert adapter_codes.isdisjoint(reserved)
    assert adapter_codes | reserved == set(facts.ProviderTerminal)


def test_native_headless_denial_and_approval_outcomes():
    assert set(_OUTCOMES) == set(ApprovalDecision)
    settle = _tree(ApprovalPolicy._settle_ask)
    gate, = [node for node in ast.walk(settle) if isinstance(node, ast.If) and ast.unparse(node.test) == 'self.asks_deny']
    headless_return, = gate.body
    assert isinstance(headless_return, ast.Return)
    observed = headless_return.value
    assert isinstance(observed, ast.Call) and ast.unparse(observed.func) == 'self._observed_decision'
    headless = facts.Decision.HEADLESS_ASK_DENIED.value
    trigger, decision, *_ = observed.args
    assert isinstance(trigger, ast.Constant) and trigger.value == headless == 'headless_ask_denied'
    assert ast.unparse(decision) == 'ApprovalDecision.DENY'

    # Delivery policy can deny independently of the headless setting.
    for node in ast.walk(settle):
        if not isinstance(node, ast.Return) or node is headless_return or node.value is None:
            continue
        if not any(isinstance(attr, ast.Attribute) and ast.unparse(attr) == 'ApprovalDecision.DENY'
                   for attr in ast.walk(node.value)):
            continue
        for call in ast.walk(node.value):
            if isinstance(call, ast.Call) and ast.unparse(call.func) == 'self._observed_decision':
                triggers = call.args[:1] + [kw.value for kw in call.keywords if kw.arg == 'trigger']
                assert all(not isinstance(arg, ast.Constant) or arg.value != headless for arg in triggers)


async def _run_producer_sites(env, run_id: str) -> object:
    """Run every production site that opens an output series, through its real call."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from tests.telemetry.test_capture_v2 import _facts
    from zeta.acp.config import ACPAgentConfig
    from zeta.acp.session import ACPSession
    from zeta.core.tool_dispatch import execute_owned_tool
    from zeta.protocol.types import ToolCall, ToolResult
    from zeta.telemetry import Telemetry
    from zeta.telemetry import effects as e
    from zeta.telemetry.final_body import begin_current_effect

    class Registry:
        def is_mcp_tool(self, _name):
            return True

        async def execute(self, _call, **_options):
            spec = e.FileEffectSpec("file", "edit", e.NormalizedPath("home", ("f.txt",)), "atomic_replace", 1, 2, 4)
            begin_current_effect(spec).finish(e.FileSuccess("success", "durable"))
            return {"content": [{"type": "text", "text": "tool reply"}]}

    async def commit(_record):
        pass

    loop = SimpleNamespace(tool_registry=Registry(), telemetry=Telemetry.disabled(), capture_recorder=env.recorder,
                           conversation_id="session:1", agent_profile="fixture")
    tool = await execute_owned_tool(loop, ToolCall("call-1", "example", {"count": 1}),
                                    lambda value, call_id: ToolResult(call_id, value["content"][0]["text"]))
    provider = env.recorder.begin_attempt_output("provider-1", _facts(0), socket_path=env.socket_path)
    provider.finish("success")
    child = (env.home / "sessions" / "session" / "agents" / "1").resolve()
    child.mkdir(parents=True)
    session = ACPSession(child, recorder=env.recorder)
    # The placeholder before start has no run id, so it opens no series.
    assert (session._process_activity.output, session._process_activity.id) == (None, None)
    fixture = Path(__file__).parents[1] / "fixtures" / "acp_agent.py"
    try:
        await session.start(ACPAgentConfig(sys.executable, (str(fixture), "ordinary")), str(child), run_id, "agy", commit)
        assert (await session.prompt("fixture task", lambda _: None, lambda _: None)).text.endswith("fixture task")
    finally:
        await session.close()
    return tool


def _stored_series(env) -> list[tuple]:
    import sqlite3
    from contextlib import closing

    from tests.support.owned import hang_guard
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.receiver.paths import database_path

    _WRITER.submit(lambda: None).result(hang_guard())
    with closing(sqlite3.connect(database_path(env.home))) as db:
        return db.execute("SELECT group_id,series_kind,child_run_id,tool_activity_id FROM output_attempts").fetchall()


@pytest.mark.asyncio
async def test_each_producer_site_sends_its_series_join(tmp_path):
    from tests.telemetry.test_capture_v2 import (
        _capture_env,
        _read_completed_outputs,
        _v2_obj_map,
    )

    with _capture_env(tmp_path, use_default_socket=True) as env:
        assert (await _run_producer_sites(env, "session:1:2")).content == "tool reply"
        rows = _stored_series(env)
        by_kind = {kind: (group, run, activity) for group, kind, run, activity in rows}
        assert len(rows) == len(by_kind) == 5
        native_group = by_kind["native_tool"][0]
        assert {kind: value[1:] for kind, value in by_kind.items()} == {
            "provider_attempt": (None, None), "native_tool": (None, None), "effect": (None, native_group),
            "acp_process": ("session:1:2", None), "acp_prompt": ("session:1:2", None),
        }
        # The native opening identity is exactly the producer's object.
        [native] = _read_completed_outputs(env, [native_group]).values()
        opening = {key: value for _, key, value in _v2_obj_map(native.records[0])}["value"]
        identity = {key: value for _, key, value in _v2_obj_map(opening)}["identity"]
        assert {key for _, key, _ in _v2_obj_map(identity)} == {"call_id", "name", "conversation_id"}


@pytest.mark.asyncio
@pytest.mark.parametrize("site", ["acp_deep", "acp_long", "native_tool", "effect"])
async def test_invalid_series_join_loses_only_that_capture(tmp_path, monkeypatch, site):
    from tests.telemetry.test_capture_v2 import _capture_env, _capture_loss
    from zeta.core import tool_dispatch
    from zeta.telemetry import capture_client
    from zeta.telemetry import effects as e

    run_id = {"acp_deep": "session" + ":1" * 17, "acp_long": "r" * 64 + ":1234567890" * 7}.get(site, "session:1")
    # test-contract: seam give one production site an invalid join identity; its caller must still succeed.
    if site == "native_tool":
        monkeypatch.setattr(tool_dispatch, "SeriesJoin", lambda _kind: capture_client.SeriesJoin("native_tool", child_run_id="session:1"))
    if site == "effect":
        monkeypatch.setattr(e, "SeriesJoin", lambda kind, tool_activity_id: capture_client.SeriesJoin(kind))
    with _capture_env(tmp_path, use_default_socket=True) as env:
        assert (await _run_producer_sites(env, run_id)).content == "tool reply"
        kinds = sorted(kind for _, kind, _, _ in _stored_series(env))
        lost = {"acp_deep": {"acp_process", "acp_prompt"}, "acp_long": {"acp_process", "acp_prompt"},
                "native_tool": {"native_tool", "effect"}, "effect": {"effect"}}[site]
        all_kinds = {"provider_attempt", "native_tool", "effect", "acp_process", "acp_prompt"}
        assert kinds == sorted(all_kinds - lost)
        expected = {"acp_deep": 2, "acp_long": 2, "native_tool": 1, "effect": 1}[site]
        assert _capture_loss(env)["capture_control_counts"].get("content_invalid") == expected
