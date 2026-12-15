from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from zeta.agent import run_consumer, runner
from zeta.agent.presets import GENERAL_PRESET
from zeta.agent.recovery_lease import activate_agent_children
from zeta.core.child_runs import LoadedAgentLifecycle, read_child_lifecycle
from zeta.core.delivery_tool_policy import PolicyRequest, PolicyRevision, _deferred
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageOrigin, MessageRole, TextContent
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools.registry import ToolRegistry

ALLOWLIST = ("agent", "agent_cancel", "agent_status", "read", "bash", "ask_parent", "agent_handoff", "finish")
FINISH_BLOCK = "current policy blocks required explicit-finish tools: finish"
PROFILE_BLOCK = "current tool policy cannot satisfy the saved profile's required tools"


def without(*names):
    return tuple(name for name in ALLOWLIST if name not in names)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("explicit_finish", "spawn_tools", "resume_tools", "required_tools", "block_reason"),
    [
        pytest.param(
            explicit_finish, spawn_tools, resume_tools, None,
            FINISH_BLOCK if explicit_finish and case == "removed-finish" else None,
            id=f"{case}-{'explicit' if explicit_finish else 'ordinary'}",
        )
        for explicit_finish in (True, False)
        for case, spawn_tools, resume_tools in (
            ("unrestricted", None, None),
            ("no-ask-parent", without("ask_parent"), without("ask_parent")),
            ("no-handoff", without("agent_handoff"), without("agent_handoff")),
            ("no-ask-parent-or-handoff", without("ask_parent", "agent_handoff"), without("ask_parent", "agent_handoff")),
            ("removed-finish", ALLOWLIST, without("finish")),
            ("removed-bash", ALLOWLIST, without("bash")),
        )
    ] + [
        pytest.param(False, ALLOWLIST, ALLOWLIST, frozenset({"read"}), None, id="profile-with-optional-runtime-tool"),
        pytest.param(False, ALLOWLIST, without("read"), frozenset({"read"}), PROFILE_BLOCK, id="required-profile-tool-removed"),
        pytest.param(False, ALLOWLIST, ALLOWLIST, None, "missing-policy", marks=pytest.mark.platform, id="cold-delivery-policy-missing"),
        pytest.param(False, ALLOWLIST, ALLOWLIST, None, "committed-policy", marks=pytest.mark.platform, id="cold-delivery-policy-committed"),
    ],
)
async def test_child_recovery_respects_spawn_tool_policy(
    tmp_path, monkeypatch, explicit_finish, spawn_tools, resume_tools, required_tools, block_reason,
):
    preset = replace(GENERAL_PRESET, tool_names=required_tools, explicit_finish=explicit_finish)
    catalog = AgentCatalog((preset,))
    running = asyncio.Event()
    both_recovered = asyncio.Event()
    recovering_pair = False
    recovered_tools = []
    release = asyncio.Event()
    seen_tools = []

    def build_loop(store, tools):
        backend = FakeBackend([])
        backend.model = "gpt-5.6-sol"
        backend.provider = "codex"
        skills = SkillCatalog.empty()
        registry = ToolRegistry(cwd=tmp_path, skill_catalog=skills, tool_allow=tools, agent_catalog=catalog)
        loop = AgentLoop(backend, store, registry=registry, skill_catalog=skills)
        loop.explicit_finish = explicit_finish
        return loop

    async def consume(child, prompt, **kwargs):
        seen_tools.append(child.tool_registry.registered_names if child.tool_registry.delivery_policy is None
                          else {schema["name"] for schema in child.tool_registry.schemas})
        running.set()
        if recovering_pair:
            recovered_tools.append(seen_tools[-1])
            if len(recovered_tools) == 2:
                both_recovered.set()
        await await_or_fail(release.wait(), what="child held open for restart")

    async def spawn(loop):
        running.clear()
        run_id = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="spawn child")
        await await_or_fail(running.wait(), what="spawned child ran")
        return run_id

    # test-contract: use an offline backend and hold the running child at dispatch.
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda loop, model, **kw: (loop.backend, None))
    monkeypatch.setattr(runner, "consume_child", consume)
    monkeypatch.setattr(
        run_consumer, "consume_run", lambda _consume, child, prompt, **kw: consume(child, prompt, **kw)
    )
    root = tmp_path / "sessions"
    try:
        with ConversationStore(root, cwd=tmp_path) as store:
            session_id = store.session_id
            loop = build_loop(store, spawn_tools)
            try:
                run_id = await spawn(loop)
                assert ("finish" in seen_tools[-1]) is explicit_finish
                second = await spawn(loop) if block_reason == "committed-policy" else None
                marker = store.agent_children()[run_id]
                assert marker["resume"]["explicit_finish"] is explicit_finish
                path = Path(marker["child_session_path"])
            finally:
                await await_or_fail(loop.close(), what="suspend child")
            lifecycle, _ = read_child_lifecycle(store, path)
            assert isinstance(lifecycle, LoadedAgentLifecycle)
            assert lifecycle.value["state"] == "suspended"

        if block_reason in {"missing-policy", "committed-policy"}:
            with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
                revision = PolicyRevision("0" * 32, session_id, 1, 0, PolicyRequest.from_wire({"tools": ["read"]}).admit_send(), "0" * 64)
                if block_reason == "committed-policy":
                    message = Message(MessageRole.USER, [TextContent("root")], metadata={"zeta.origin": MessageOrigin.USER.value})
                    store.append_client_delivery(
                        "root", "send", "delivered", {"accepted": True, "session_id": session_id, "delivery_tool_policy": revision.overlay.summary(inherited=False)},
                        message=message, policy_request_digest=revision.policy_request_digest, delivery_tool_policy=revision,
                    )
                    request = PolicyRequest.from_wire({"tools": []})
                    narrowed = replace(revision, revision=2, previous_revision=1, overlay=revision.overlay.narrow(request), policy_request_digest=request.digest())
                    store.append_client_delivery(
                        "steer", "steer", "queued", {"accepted": True, "delivery_tool_policy": narrowed.overlay.summary(inherited=False)},
                        accepted_message=message, policy_request_digest=narrowed.policy_request_digest, delivery_tool_policy=narrowed,
                    )
                # test-contract: durability write a native descriptor without a live causal owner
                with store._append_lock():
                    store._load_session_state_file()
                    store._child_markers.put(run_id, {**marker, "resume": {**marker["resume"], "delivery_tool_policy": revision.to_stored()}})
                    if second is not None:
                        second_marker = store.agent_children()[second]
                        second_revision = replace(revision, causal_policy_id="1" * 32)
                        store._child_markers.put(second, {**second_marker, "resume": {**second_marker["resume"], "delivery_tool_policy": second_revision.to_stored()}})
                    store._write_session_state(store.bash_cwd, store._todo_items)
                if second is not None:
                    store.append_client_delivery(
                        "second", "send", "delivered", {"accepted": True, "session_id": session_id, "delivery_tool_policy": second_revision.overlay.summary(inherited=False)},
                        message=message, policy_request_digest=second_revision.policy_request_digest, delivery_tool_policy=second_revision,
                    )

        if block_reason is None:
            with ConversationStore(root, cwd=tmp_path) as store:
                loop = build_loop(store, resume_tools)
                try:
                    await spawn(loop)
                    fresh_tools = seen_tools[-1]
                    if resume_tools is not None:
                        assert fresh_tools <= set(resume_tools)
                finally:
                    await await_or_fail(loop.close(), what="close fresh runtime")

        scans = []
        original_scan = _deferred._scan

        def count_scan(*args):
            scans.append(threading.get_ident())
            return original_scan(*args)

        # test-contract: complexity count validated physical scans and check worker thread ownership.
        monkeypatch.setattr(_deferred, "_scan", count_scan)
        recovering_pair = second is not None
        running.clear()
        with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
            loop = build_loop(store, resume_tools)
            try:
                await await_or_fail(activate_agent_children(loop), what="recover suspended child")
                lifecycle, _ = read_child_lifecycle(store, path)
                assert isinstance(lifecycle, LoadedAgentLifecycle)
                if block_reason == "committed-policy":
                    assert lifecycle.value["state"] == "running", "valid root chain must restore the native child"
                    await await_or_fail(both_recovered.wait(), what="both recovered policy children ran")
                    assert set() in recovered_tools, "recovery must enforce committed revision 2, not descriptor revision 1"
                    assert {"read"} in recovered_tools, "the independent child must keep its own root authority"
                    notices = [entry for entry in store.agent_notifications(pending_only=False)
                               if entry.data.get("kind") == "child_recovered"]
                    assert {entry.data["child_instance_id"] for entry in notices} == {run_id, second}
                    assert all(entry.data.get("delivery_policy_bounds") for entry in notices), (
                        "recovery notices must preserve their child cause"
                    )
                    assert len(scans) == 1, "native startup must reconstruct all retained causes in one validated scan"
                    assert scans[0] != threading.get_ident()
                elif block_reason is not None:
                    if block_reason == "missing-policy":
                        block_reason = "latest delivery tool policy is unavailable"
                    assert lifecycle.value["state"] == "suspended"
                    assert lifecycle.value["current_step"] == f"recovery blocked: {block_reason}"
                    assert not running.is_set()
                else:
                    assert lifecycle.value["state"] == "running", lifecycle.value["current_step"]
                    await await_or_fail(running.wait(), what="recovered child ran")
                    assert seen_tools[-1] == fresh_tools
            finally:
                await await_or_fail(loop.close(), what="close resumed runtime")
    finally:
        release.set()
