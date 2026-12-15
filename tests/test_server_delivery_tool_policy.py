"""Delivery policy admission through the serve socket and durable store."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager

import pytest

from tests.support.branch_reads import resident_entries
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.support.serve_contract import validate_reply
from tests.support.server_client import read_until, request, send
from tests.support.sockets import short_socket_path
from zeta.core.abort import AbortSignal
from zeta.core.approval import ApprovalPolicy
from zeta.core.store import ConversationStore
from zeta.core.store._rows import ResidentRows
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.server import ZetaServer
from zeta.storage_format import StorageFormatError, advance, open_writer
from zeta.tools.registry import ToolRegistry

pytest_plugins = ("tests.support.socket_fixtures",)
FIELD = "delivery_tool_policy"
FEATURE = "delivery_tool_policy_v1"
INVALID = {
    "code": -32602,
    "message": "invalid delivery_tool_policy",
}


class Backend:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0
        self.on_start = None

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.calls += 1
        if self.on_start is not None:
            self.on_start()
        self.started.set()
        await asyncio.wait_for(self.release.wait(), hang_guard(10))
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


@asynccontextmanager
async def serve(
    home, *, features=(FEATURE, "delivery_id", "user_message_event"), resume=None, policy_available=True, capture_events=False,
):
    backend = Backend()
    server = ZetaServer(
        provider="codex", home=home, socket_path=short_socket_path(home, "-policy"),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    await asyncio.wait_for(server.start(), hang_guard(10))
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(server.socket_path), hang_guard(10))
    number = 0

    async def rpc(method, **params):
        nonlocal number
        number += 1
        if capture_events:
            await send(reader, writer, number, method, params)
            frames = await read_until(reader, lambda frame: frame.get("id") == number, what=f"{method} response")
        else:
            frames = await asyncio.wait_for(request(reader, writer, number, method, params), hang_guard(10))
        return frames[-1], frames[:-1]

    try:
        hello, _ = await rpc("hello", protocol_version="1.2", features=list(features))
        if FEATURE in features:
            assert (FEATURE in hello["result"]["capabilities"]["features"]) is policy_available
        if resume is None:
            response, _ = await rpc("new_session", provider="codex")
        else:
            response, _ = await rpc("resume", session_id=resume)
        assert "result" in response, response
        control = server.controllers.attached().control
        yield rpc, control, backend
    finally:
        await close_serve(server, writer)


def summary(tools, approval, *, count=None, revision=1):
    expected = {"tools": tools, "approval_mode": approval, "revision": revision}
    if count is not None:
        expected["tool_count"] = count
    return expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("patch", "expected"), [
    ({"approval_mode": "ask"}, summary("base", "ask")),
    ({"approval_mode": "deny"}, summary("base", "deny")),
    ({"tools": []}, summary("restricted", "base", count=0)),
    *[({"tools": [name]}, summary("restricted", "base", count=1)) for name in (
        "known", "unknown", "hidden", "denied", "code_only", "server__tool(action)",
    )],
])
async def test_send_strict_and_inventory_independent(tmp_path, monkeypatch, patch, expected):
    async with serve(tmp_path) as (rpc, control, backend):
        def unexpected(*args, **kwargs):
            pytest.fail("admission consulted private inventory")

        # Provider preparation is outside admission. Block the turn entry so this
        # assertion covers only the request path and observes publication order.
        async def run_turn(*args, **kwargs):
            backend.started.set()
            assert control.deliveries.active_policy().revision == 1

        # test-contract: seam observe the policy before provider preparation
        monkeypatch.setattr(control, "_run_turn", run_turn)
        for name in ("resolve_tool_call_capability", "tool_is_allowed_by_policy", "allowed_schemas"):
            monkeypatch.setattr(ToolRegistry, name, unexpected)
        params = {"text": "root", FIELD: patch}
        response, _ = await rpc("send", **params)
        assert response["result"] == {"accepted": True, "session_id": control.runtime.session_id, FIELD: expected}
        validate_reply("send", params, response)
        await asyncio.wait_for(backend.started.wait(), hang_guard(10))
        store = control.runtime.opened.store
        entries = resident_entries(store)
        [row] = [row for row in entries if row.type == "client_delivery"]
        assert entries[entries.index(row) + 1].data["message"]["content"] == [{"type": "text", "text": "root"}]
        assert row.data[FIELD]["revision"] == 1
        assert row.data["policy_request_digest"] == row.data[FIELD]["policy_request_digest"]


@pytest.mark.asyncio
async def test_bad_policies_and_non_delivery_methods_do_not_mutate(tmp_path):
    async with serve(tmp_path) as (rpc, control, backend):
        store = control.runtime.opened.store
        before = resident_entries(store)
        for patch in (
            None, [], {}, {"approval_mode": "allow"}, {"approval_mode": "base"}, {"unknown": True},
            {"tools": "read"}, {"tools": ["é"]}, {"tools": ["a(b(c))"]},
            {"tools": ["a*", "a,bc"]}, {"tools": ["a" * 129]}, {"tools": ["a"] * 257},
            {"tools": [f"{i:03}" + "x" * 125 for i in range(256)]},
        ):
            for method in ("send", "steer"):
                response, frames = await rpc(method, text="never echo", delivery_tool_policy=patch)
                assert response["error"] == INVALID
                assert not frames
        for method in ("send_images", "child_run_send", "slash_run", "status", "notification_context_register"):
            response, _ = await rpc(method, delivery_tool_policy={"tools": []})
            assert response["error"] == {"code": -32602, "message": "invalid params"}
        assert resident_entries(store) == before
        assert backend.calls == 0


@pytest.mark.asyncio
async def test_narrowing_chain_conflict_and_restart_replay(tmp_path, monkeypatch):
    payload = {"text": "root", "delivery_id": "root", FIELD: {"tools": ["inbox", "inbox(list)", "read"], "approval_mode": "ask"}}
    async with serve(tmp_path) as (rpc, control, backend):
        sent, _ = await rpc("send", **payload)
        session_id = sent["result"]["session_id"]
        await asyncio.wait_for(backend.started.wait(), hang_guard(10))
        store = control.runtime.opened.store
        first = store.client_delivery("root").delivery_tool_policy
        assert first.overlay.contains("inbox") and first.overlay.contains("inbox", "list")
        assert not first.overlay.contains("inbox", "future")
        before = resident_entries(store)
        for patch in (
            {"approval_mode": "ask"}, {"tools": ["inbox", "inbox(list)", "read"]},
            {"tools": ["new"], "approval_mode": "deny"}, {"tools": None},
        ):
            rejected, frames = await rpc("steer", text="invalid", delivery_tool_policy=patch)
            assert rejected["error"] == INVALID
            assert not any(frame.get("params", {}).get("event") == "user_message" for frame in frames)
        assert resident_entries(store) == before
        assert not store.has_pending_client_steering

        for idx, patch in enumerate((
            {"tools": ["inbox", "inbox(list)", "read"], "approval_mode": "deny"},
            {"tools": ["inbox"], "approval_mode": "deny"},
            {"tools": []},
        ), 2):
            result, _ = await rpc("steer", text=f"steer {idx}", delivery_id=f"steer-{idx}", delivery_tool_policy=patch)
            assert result["result"] == {"accepted": True, FIELD: summary("restricted", "deny", count=len(patch["tools"]), revision=idx)}
            revision = store.client_delivery(f"steer-{idx}").delivery_tool_policy
            assert (revision.causal_policy_id, revision.previous_revision, revision.revision) == (first.causal_policy_id, idx - 1, idx)
            assert control.deliveries.active_policy() == revision
            if idx == 3:
                assert not revision.overlay.contains("inbox", "list")
        rejected, _ = await rpc("steer", text="invalid", delivery_tool_policy={"approval_mode": "ask"})
        assert rejected["error"] == INVALID
        inherited, _ = await rpc("steer", text="no policy")
        assert inherited["result"] == {"accepted": True, FIELD: summary("restricted", "deny", count=0, revision=4)}
        [row] = [row for row in resident_entries(store) if row.type == "client_delivery"
                 and row.data.get("accepted_message", {}).get("content") == [{"type": "text", "text": "no policy"}]]
        assert row.data[FIELD] == revision.to_stored()
        assert row.data["policy_request_digest"] != revision.policy_request_digest

        monkeypatch.setattr(ToolRegistry, "tool_is_allowed_by_policy", lambda *args: False)
        reordered = {**payload, FIELD: {"approval_mode": "ask", "tools": ["read", "read", "inbox(list)", "inbox"]}}
        replay, _ = await rpc("send", **reordered)
        assert replay["result"] == {**sent["result"], "duplicate": True}
        before = resident_entries(store)
        for method, params in (
            ("send", {**payload, "text": "changed"}),
            ("send", {**payload, FIELD: {"tools": ["read"]}}),
            ("send", {**payload, FIELD: {**payload[FIELD], "approval_mode": "deny"}}),
            ("send", {"text": "root", "delivery_id": "root"}),
            ("steer", payload),
        ):
            conflict, _ = await rpc(method, **params)
            assert conflict["error"]["code"] == -32010
        assert resident_entries(store) == before
        assert backend.calls == 1

    async with serve(tmp_path, resume=session_id) as (rpc, control, backend):
        replay, _ = await rpc("send", **payload)
        assert replay["result"] == {**sent["result"], "duplicate": True}
        dropped, _ = await rpc("steer", text="steer 4", delivery_id="steer-4", delivery_tool_policy={"tools": []})
        assert dropped["result"] == {"accepted": False, "duplicate": True, "status": "dropped", FIELD: summary("restricted", "deny", count=0, revision=4)}
        assert backend.calls == 0


@pytest.mark.asyncio
async def test_first_activation_and_legacy(tmp_path):
    async with serve(tmp_path) as (rpc, control, backend):
        accepted, _ = await rpc("send", text="legacy", delivery_id="legacy")
        assert accepted["result"] == {"accepted": True, "session_id": control.runtime.session_id}
        await asyncio.wait_for(backend.started.wait(), hang_guard(10))
        store = control.runtime.opened.store
        before = resident_entries(store)
        rejected, frames = await rpc("steer", text="never echo", delivery_id="nope", delivery_tool_policy={"tools": []})
        assert rejected["error"] == INVALID
        assert not any(frame.get("params", {}).get("event") == "user_message" for frame in frames)
        assert resident_entries(store) == before
        assert not store.has_pending_client_steering
        assert store.client_delivery("nope") is None
        conflict, _ = await rpc("send", text="legacy", delivery_id="legacy", delivery_tool_policy={"tools": []})
        assert conflict["error"]["code"] == -32010
    async with serve(tmp_path, features=("delivery_id",)) as (rpc, control, _backend):
        for method in ("send", "steer"):
            response, _ = await rpc(method, text="legacy", delivery_tool_policy={"tools": []})
            assert response["error"] == {"code": -32602, "message": "invalid params"}
        first, _ = await rpc("send", text="legacy", delivery_id="legacy")
        replay, _ = await rpc("send", text="different", delivery_id="legacy")
        assert first["result"] == {"accepted": True, "session_id": control.runtime.session_id}
        assert replay["result"] == {**first["result"], "duplicate": True}


@pytest.mark.asyncio
async def test_top_to_finite_steer_without_client_id(tmp_path):
    async with serve(tmp_path) as (rpc, control, backend):
        await rpc("send", text="root", delivery_tool_policy={"approval_mode": "ask"})
        await asyncio.wait_for(backend.started.wait(), hang_guard(10))
        steered, _ = await rpc("steer", text="action only", delivery_tool_policy={"tools": ["inbox(list)"]})
        assert steered["result"] == {"accepted": True, FIELD: summary("restricted", "ask", count=1, revision=2)}
        store = control.runtime.opened.store
        [row] = [row for row in resident_entries(store) if row.type == "client_delivery" and row.data["method"] == "steer"]
        snapshot = store.client_delivery(row.data["delivery_id"]).delivery_tool_policy
        assert snapshot.overlay.contains("inbox", "list")
        assert not snapshot.overlay.contains("inbox")
        assert snapshot.revision == 2
        replay, _ = await rpc("steer", text="action only", delivery_id=row.data["delivery_id"], delivery_tool_policy={"tools": ["inbox(list)"]})
        assert replay["result"] == {**steered["result"], "duplicate": True}


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["send", "steer"])
@pytest.mark.parametrize("fault", ["before_commit", "before_install", "cancel_after_commit"])
async def test_policy_commit_faults(tmp_path, monkeypatch, method, fault):
    from zeta.server.session_controllers import SessionControllers

    async with serve(tmp_path) as (rpc, control, backend):
        if method == "steer":
            await rpc("send", text="root", delivery_tool_policy={"approval_mode": "ask"})
            await asyncio.wait_for(backend.started.wait(), hang_guard(10))
        store = control.runtime.opened.store
        before = resident_entries(store)
        initial = control.deliveries.active_policy()
        params = {"text": "work", "delivery_id": "faulted", FIELD: {"tools": []}}
        if fault == "before_commit":
            def fail():
                raise OSError("pre-commit fault")

            with monkeypatch.context() as m:
                # test-contract: durability inject failure before submitting the append
                m.setattr(store, "_before_mutation_submit", fail)
                rejected, frames = await rpc(method, **params)
            assert "error" in rejected
            assert not any(frame.get("params", {}).get("event") == "user_message" for frame in frames)
            assert resident_entries(store) == before
            assert store.client_delivery("faulted") is None
            assert control.deliveries.active_policy() == initial
            assert not store.has_pending_client_steering
            assert backend.calls == int(method == "steer")
            return
        if fault == "before_install":
            async def fail_install():
                if not did_fail.is_set():
                    did_fail.set()
                    raise OSError("post-commit fault before resident install")

            owner_thread = threading.get_ident()
            refresh_threads = []
            refresh = ConversationStore.refresh

            def record_refresh(store):
                refresh_threads.append(threading.get_ident())
                return refresh(store)

            did_fail = asyncio.Event()
            with monkeypatch.context() as m:
                # test-contract: durability inject failure between durable write and owner install
                m.setattr(store, "_before_committed_install", fail_install)
                m.setattr(ConversationStore, "refresh", record_refresh)
                accepted, _ = await rpc(method, **params)
            assert did_fail.is_set()
            assert refresh_threads and owner_thread not in refresh_threads
            assert accepted["result"]["accepted"] is True
        else:
            append = store.append_client_delivery_async

            async def cancel_after_commit(*args, **kwargs):
                await append(*args, **kwargs)
                raise asyncio.CancelledError

            use = SessionControllers(control).owned(None)
            with monkeypatch.context() as m:
                m.setattr(store, "append_client_delivery_async", cancel_after_commit)
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(
                        getattr(control.deliveries, method)(use, params, frozenset({FEATURE, "delivery_id"})),
                        hang_guard(10),
                    )
        await asyncio.wait_for(backend.started.wait(), hang_guard(10))
        row = store.client_delivery("faulted")
        assert row.delivery_tool_policy.overlay.stored_outcome_summary()["tools"] == "narrowed"
        assert control.deliveries.active_policy() == row.delivery_tool_policy
        assert store.has_pending_client_steering == (method == "steer")
        replay, _ = await rpc(method, **params)
        expected = {"accepted": True, "duplicate": True, FIELD: (
            summary("restricted", "base", count=0) if method == "send"
            else summary("restricted", "ask", count=0, revision=2)
        )}
        if method == "send":
            expected["session_id"] = control.runtime.session_id
        assert replay["result"] == expected


@pytest.mark.asyncio
async def test_exact_replay_after_recent_detail_eviction(tmp_path, monkeypatch):
    from zeta.core.store import _client_delivery

    monkeypatch.setattr(_client_delivery, "MAX_RECENT_CLIENT_DELIVERIES", 1)
    async with serve(tmp_path) as (rpc, control, backend):
        params = {"text": "root", "delivery_id": "root", FIELD: {"tools": ["read"]}}
        sent, _ = await rpc("send", **params)
        await asyncio.wait_for(backend.started.wait(), hang_guard(10))
        await rpc("steer", text="next", delivery_id="next", delivery_tool_policy={"tools": []})
        assert control.runtime.opened.store.client_delivery("root") is None
        owner_thread = threading.get_ident()
        read_threads = []
        stream = ResidentRows.stream_rows

        def record_stream(rows, refs, **kwargs):
            read_threads.append(threading.get_ident())
            return stream(rows, refs, **kwargs)

        with monkeypatch.context() as m:
            # test-contract: seam observe the actual row streaming thread on a detail miss
            m.setattr(ResidentRows, "stream_rows", record_stream)
            replay, _ = await rpc("send", **params)
        assert replay["result"] == {**sent["result"], "duplicate": True}
        assert read_threads and owner_thread not in read_threads


@pytest.mark.platform
@pytest.mark.asyncio
async def test_epoch_17_home_stays_legacy_until_advanced(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    async with serve(tmp_path, policy_available=False) as (rpc, control, backend):
        rejected, _ = await rpc("send", text="no write", delivery_tool_policy={"tools": []})
        assert rejected["error"] == {"code": -32602, "message": "invalid params"}
        store = control.runtime.opened.store
        before = resident_entries(store)
        with pytest.raises(StorageFormatError, match="requires an advanced storage epoch"):
            await store.append_client_delivery_async(
                "bad", "send", "delivered", {"accepted": True, "session_id": store.session_id},
                policy_request_digest="a" * 64,
            )
        assert resident_entries(store) == before
        legacy, _ = await rpc("send", text="legacy", delivery_id="legacy")
        assert legacy["result"] == {"accepted": True, "session_id": store.session_id}
        assert store.client_delivery("legacy").policy_request_digest is None
        await asyncio.wait_for(backend.started.wait(), hang_guard(10))


@pytest.mark.platform
def test_epoch_17_writer_refuses_epoch_18_home(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    advance(tmp_path, expected_epoch=17, target_epoch=18)
    with pytest.raises(StorageFormatError, match="stored format 18 is newer than writer capability 17"):
        open_writer(tmp_path, capability=17).close()


@pytest.mark.asyncio
async def test_provider_schema_is_exact_and_independent_send_restores_base(tmp_path, monkeypatch):
    observed = []
    original = Backend.complete.__wrapped__

    @owned_completion
    async def complete(self, messages, tool_schemas):
        observed.append({schema["name"] for schema in tool_schemas})
        async for event in original(self, messages, tool_schemas):
            yield event

    monkeypatch.setattr(Backend, "complete", complete)
    async with serve(tmp_path) as (rpc, control, backend):
        response, _ = await rpc("send", text="root", delivery_tool_policy={"tools": ["read", "task"]})
        assert "result" in response
        await asyncio.wait_for(backend.started.wait(), hang_guard(10))
        assert observed == [{"read"}]
        backend.release.set()
        await asyncio.wait_for(asyncio.shield(control._turn_task), hang_guard(10))
        response, _ = await rpc("send", text="independent")
        assert "result" in response
        await asyncio.wait_for(asyncio.shield(control._turn_task), hang_guard(10))
        assert "bash" in observed[-1]


@pytest.mark.platform
def test_epoch_18_writer_refuses_child_policy_home(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=18)
    advance(tmp_path, expected_epoch=18, target_epoch=19)
    with pytest.raises(StorageFormatError, match="stored format 19 is newer than writer capability 18"):
        open_writer(tmp_path, capability=18)


@asynccontextmanager
async def dispatch_probe(home, monkeypatch, policy, run):
    """Exercise a dispatch inside the actual negotiated root turn task."""
    async with serve(home) as (rpc, control, _backend):
        results = asyncio.get_running_loop().create_future()
        registry = control.runtime.loop.tool_registry

        @owned_completion
        async def complete(self, messages, tool_schemas):
            if not results.done():
                try:
                    results.set_result(await run(registry, tool_schemas))
                except Exception as exc:  # noqa: BLE001 - relay probe failure to the test
                    results.set_exception(exc)
            yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(
                MessageRole.ASSISTANT, [TextContent("done")],
            ))

        monkeypatch.setattr(Backend, "complete", complete)
        response, _ = await rpc("send", text="root", delivery_tool_policy=policy)
        assert "result" in response
        yield rpc, control, results


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ask", "deny"])
async def test_approval_floor_preserves_base_deny_and_no_approval(tmp_path, monkeypatch, mode):
    asked = []
    invoked = []

    async def run(registry, schemas):
        policy = ApprovalPolicy(default="allow", always_allow=("needs",), always_deny=("blocked",))
        policy.bind_store(control.runtime.opened.store)
        def handler(name):
            return lambda args: invoked.append(name) or name
        for name in ("needs", "blocked", "free"):
            registry.register(name, handler(name), requires_approval=name != "free")
        registry.set_approval_policy(policy)
        results = []
        for name in ("needs", "blocked", "free"):
            def event(kind, name=name):
                if kind == "approval_start":
                    asked.append(name)
                    control.runtime.opened.store.resolve_approval(name, "allow")
            results.append(await registry.execute(ToolCall(name, name, {}), _lifecycle_sink=event))
        return [result.get("isError", False) for result in results]

    async with dispatch_probe(tmp_path, monkeypatch, {"approval_mode": mode}, run) as (_, control, results):
        errors = await await_or_fail(results, what="registry dispatch results")
        assert asked == (["needs"] if mode == "ask" else [])
        assert invoked == (["needs", "free"] if mode == "ask" else ["free"])
        assert errors == [mode == "deny", True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["approval", "hook", "handler-task", "inline-span"])
async def test_steer_revokes_not_started_work(tmp_path, monkeypatch, boundary):
    entered = asyncio.Event()
    release = asyncio.Event()
    invoked = []
    from zeta.runtime import execution

    # test-contract: pause inside the newly scheduled task before handler entry
    if boundary == "handler-task":
        original = execution._invoke_then_close

        async def invoke(*args, **kwargs):
            entered.set()
            await await_or_fail(release.wait(), what="steer before handler task enters")
            return await original(*args, **kwargs)

        # test-contract: seam suspend the already-queued handler task before invocation.
        monkeypatch.setattr(execution, "_invoke_then_close", invoke)

    async def run(registry, schemas):
        store = control.runtime.opened.store
        policy = ApprovalPolicy(default="ask" if boundary == "approval" else "allow")
        policy.bind_store(store)
        registry.set_approval_policy(policy)
        name = "bash" if boundary == "inline-span" else "probe"
        registry.register(name, lambda args: invoked.append(args) or "ran")

        def event(kind):
            if kind == "approval_start":
                entered.set()

        async def hook(name, args):
            entered.set()
            await await_or_fail(release.wait(), what="steer during hook")
            return True

        if boundary == "hook":
            registry.set_pre_execute_hook(hook)
        if boundary == "inline-span":
            prepared = await registry.prepare_inline_shell_batch(
                ("one", "two"), timeout=10, output_limit=100, abort_signal=AbortSignal(),
                lifecycle=lambda *_: None, host_environment={},
            )
            assert callable(prepared), prepared
            entered.set()
            await await_or_fail(release.wait(), what="steer before inline spans")
            return await prepared(10)
        return await registry.execute(ToolCall("probe", name, {}), _lifecycle_sink=event)

    async with dispatch_probe(tmp_path, monkeypatch, {"tools": ["probe", "bash"]}, run) as (rpc, control, results):
        try:
            await await_or_fail(entered.wait(), what="dispatch reached race seam")
            # An approval-only steer leaves the exact capability in the set.
            response, _ = await rpc("steer", text="narrow", delivery_tool_policy={"approval_mode": "deny"})
            assert "result" in response, response
            if boundary == "approval":
                control.runtime.opened.store.resolve_approval("probe", "allow")
            release.set()
            result = await await_or_fail(results, what="revoked dispatch result")
            assert not invoked
            assert result.get("isError"), result
        finally:
            release.set()


@pytest.mark.asyncio
@pytest.mark.platform
async def test_bound_external_spawn_refuses_before_selection_or_publication(tmp_path, monkeypatch):
    from zeta.agent import runner

    profiles = tmp_path / "agents"
    profiles.mkdir()
    (profiles / "external-fixture.md").write_text(
        "---\nname: external-fixture\ndescription: offline profile\nharness: agy\n---\nOffline fixture.\n"
    )
    selected = []

    async def select(*args, **kwargs):
        selected.append(True)
        raise ValueError("offline fixture must not select")

    monkeypatch.setattr(runner._ExternalChild, "select", select)

    async def run(registry, schemas):
        loop = control.runtime.loop
        args = {"preset": "external-fixture", "prompt": "work", "description": "work", "background": True, "model": "gemini-4-neon-high"}
        before = set(loop.store.session_dir.glob("agents/*"))
        result = await runner.run_agent_tool(
            loop, ToolCall("external", "agent", args), args, AbortSignal(),
            None, runner.validated_tool_result, str,
        )
        assert set(loop.store.session_dir.glob("agents/*")) == before
        assert not loop.store.agent_children()
        return result

    async with dispatch_probe(tmp_path, monkeypatch, {"tools": ["agent"]}, run) as (_, control, results):
        result = await await_or_fail(results, what="external spawn refusal")
        assert not selected
        assert result.get("structuredContent", {}).get("error_code") == "delivery_tool_policy_external_harness", result
        assert result["content"][0]["text"] == "the external harness cannot be governed by delivery tool policy"


@pytest.mark.asyncio
async def test_child_clone_keeps_live_cause_after_steer(tmp_path, monkeypatch):
    ready = asyncio.Event()
    proceed = asyncio.Event()
    observed = []

    async def run(registry, schemas):
        store = await asyncio.to_thread(ConversationStore, tmp_path / "clone", cwd=tmp_path)
        try:
            child = registry.clone_for_session(store)
            try:
                observed.append({schema["name"] for schema in child.schemas})
                ready.set()
                await await_or_fail(proceed.wait(), what="root publishes a narrower revision")
                return {schema["name"] for schema in child.schemas}
            finally:
                await child.close()
        finally:
            await asyncio.to_thread(store.close)

    async with dispatch_probe(tmp_path, monkeypatch, {"tools": ["bash", "read"]}, run) as (rpc, _, results):
        try:
            waiter = asyncio.create_task(await_or_fail(ready.wait(), what="native registry clone is ready"))
            try:
                finished, _ = await asyncio.wait({waiter, results}, timeout=hang_guard(10), return_when=asyncio.FIRST_COMPLETED)
                if results in finished:
                    results.result()
                assert waiter in finished, "native registry clone did not become ready"
            finally:
                waiter.cancel()
            assert observed == [{"bash", "read"}]
            response, _ = await rpc("steer", text="narrow", delivery_tool_policy={"tools": ["read"]})
            assert "result" in response, response
        finally:
            proceed.set()
        assert await await_or_fail(results, what="clone observes live steer") == {"read"}


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("selected", [["read"], ["code"], ["code", "read"]])
async def test_code_wrapper_and_nested_call_need_separate_atoms(tmp_path, monkeypatch, selected):
    (tmp_path / "sentinel.txt").write_text("slice-three-visible")
    script = 'try { output((await tools.read({path: "SENTINEL_PATH"})).content); } catch (e) { output(String(e)); }'
    outer = ToolCall("policy-code", "code", {"script": script.replace("SENTINEL_PATH", str(tmp_path / "sentinel.txt"))})

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.calls += 1
        content = [ToolUseContent(outer)] if self.calls == 1 else [TextContent("done")]
        yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT, content))

    monkeypatch.setattr(Backend, "complete", complete)
    async with serve(tmp_path) as (rpc, control, _backend):
        policy = ApprovalPolicy(default="allow")
        policy.bind_store(control.runtime.opened.store)
        control.runtime.loop.tool_registry.set_approval_policy(policy)
        reply, _ = await rpc("send", text="test the code wrapper", delivery_tool_policy={"tools": selected})
        assert "result" in reply
        # test-contract: seam wait for the real provider and nested dispatch pipeline.
        await await_or_fail(asyncio.shield(control._turn_task), what="code tool dispatch completed")
        result = control.runtime.opened.store.tool_result(outer.id)
        assert result is not None
        assert result.is_error == ("code" not in selected)
        if "code" in selected:
            assert ("slice-three-visible" in result.content) == ("read" in selected)


@pytest.mark.asyncio
async def test_action_schema_and_dispatch_intersect_private_and_public(tmp_path, monkeypatch):
    from tests.test_action_policy import _registry

    async def run(registry, schemas):
        probe = _registry(tmp_path / "action", tool_deny=("task(kill)",))
        try:
            # Bind the real accepted cause to a registry with a known private deny.
            bind = getattr(probe, "delivery_turn", None)
            from contextlib import nullcontext
            with bind(registry.delivery_policy) if bind is not None else nullcontext():
                private = _registry(tmp_path / "snapshot")
                try:
                    current, = probe.schemas
                    supplied, = probe.allowed_schemas(private.schemas)
                    rejected = await probe.execute(ToolCall("bad", "task", {"action": "start", "command": "unused"}))
                    allowed = await probe.execute(ToolCall("ok", "task", {"action": "output", "task_id": "fixture"}))
                    return [item["parameters"]["properties"]["action"]["enum"] for item in (current, supplied)], rejected, allowed
                finally:
                    await private.close()
        finally:
            await probe.close()

    selection = {"tools": ["task", "task(output)", "task(kill)"]}
    async with dispatch_probe(tmp_path, monkeypatch, selection, run) as (_, _, results):
        actions, denied, allowed = await await_or_fail(results, what="exact action registry dispatch")
        assert actions == [["output"], ["output"]]
        assert denied.get("isError")
        assert not allowed.get("isError")


@pytest.mark.asyncio
async def test_policy_surfaces_serve_replay_and_tui(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from zeta.agent import runner
    from zeta.tui.layout import viewed_session_status
    from zeta.tui.render import format_status, render_event

    changed = "delivery_tool_policy_changed"
    features = (FEATURE, "delivery_id", "user_message_event", "child_runs", "child_run_history", "child_run_events", "session_replay_seq", "serve_observers")
    child_backend = Backend()
    monkeypatch.setattr(runner, "resolve_child_backend", lambda *a, **kw: (child_backend, None))
    selector = "fixture_private_selector"
    payload = {"text": "root prompt", "delivery_id": "root", FIELD: {"tools": ["agent", selector]}}

    def changes(frames):
        return [frame["params"] for frame in frames if frame.get("params", {}).get("event") == changed]

    async with serve(tmp_path, features=features, capture_events=True) as (rpc, control, backend):
        child_task = None
        observer = None
        loop = control.runtime.loop
        sid = control.runtime.session_id
        def start_child():
            nonlocal child_task
            args = {"preset": "general", "prompt": "child prompt", "description": "child", "background": True, "model": "gpt-5.6-sol"}
            child_task = asyncio.create_task(runner.run_agent_tool(
                loop, ToolCall("spawn", "agent", args), args, AbortSignal(),
                None, runner.validated_tool_result, str,
            ))
            backend.on_start = None

        backend.on_start = start_child
        try:
            sent, frames = await rpc("send", **payload)
            await await_or_fail(backend.started.wait(), what="root provider started")
            spawned = await await_or_fail(child_task, what="native child spawn completed")
            assert not spawned.get("isError"), spawned
            await await_or_fail(child_backend.started.wait(), what="native child provider started")
            root_status, _ = await rpc("status")
            [child] = (await rpc("child_run_list", session_id=sid))[0]["result"]["runs"]
            app = SimpleNamespace(
                loop=loop, _agent_navigation=SimpleNamespace(child_metadata=lambda: None),
                provider="codex", model="offline", _usage={}, _streaming=False,
                _spinner_active=False, _undo_candidate=None, _root_loop_state=lambda: "streaming",
                viewed_child_approvals=(), pending_approvals=(), _loop_state="streaming",
            )
            assert format_status(**viewed_session_status(app), width=20).plain == "streaming  policy"
            child_metadata = {"handle": child["run_id"], "state": "waiting", "model": "offline"}
            app._agent_navigation.child_metadata = lambda: child_metadata
            child_view = viewed_session_status(app)
            assert format_status(**child_view, width=25).plain == "waiting  root policy"
            assert format_status(**child_view, width=20).plain == "waiting  root policy"
            assert format_status(**child_view, width=15).plain == "root policy"

            initial = summary("restricted", "base", count=2)
            assert sent["result"] == {"accepted": True, "session_id": sid, FIELD: initial}
            [event] = changes(frames)
            assert event == {"event": changed, "session_id": sid, "data": initial}
            assert frames.index(next(frame for frame in frames if frame["params"] == event)) < next(
                i for i, frame in enumerate(frames) if frame["params"]["event"] == "user_message"
            )
            assert root_status["result"][FIELD] == initial
            assert child[FIELD] == initial

            reader, observer = await await_or_fail(asyncio.open_unix_connection(control.server.socket_path), what="legacy observer connected")
            hello = await await_or_fail(request(reader, observer, 1, "hello", {
                "protocol_version": "1.2", "role": "observer", "features": ["serve_observers", "child_runs", "child_run_history", "child_run_events", "session_replay_seq"],
            }), what="legacy hello")
            assert "result" in hello[-1], hello
            joined = await await_or_fail(request(reader, observer, 2, "session_history_and_subscribe", {
                "session_id": sid,
            }), what="legacy starts replay stream")
            assert "result" in joined[-1], joined
            assert FIELD not in str(joined) and changed not in str(joined)

            steer = {"text": "steer prompt", "delivery_id": "steer", FIELD: {"approval_mode": "deny"}}
            steered, frames = await rpc("steer", **steer)
            final = summary("restricted", "deny", count=2, revision=2)
            assert steered["result"] == {"accepted": True, FIELD: final}
            [event] = changes(frames)
            assert event == {"event": changed, "session_id": sid, "data": final}
            replay, frames = await rpc("steer", **steer)
            assert replay["result"] == {**steered["result"], "duplicate": True}
            assert not changes(frames)
            original, frames = await rpc("send", **payload)
            assert original["result"] == {**sent["result"], "duplicate": True}
            assert not changes(frames)
            unchanged, frames = await rpc("steer", text="ordinary steer")
            assert unchanged["result"] == steered["result"]
            assert not changes(frames)
            history, _ = await rpc("session_history", session_id=sid)
            rows = [row for row in history["result"]["messages"] if row.get("event") == changed]
            assert [{k: v for k, v in row.items() if k != "id"} for row in rows] == [
                {"role": "system", "event": changed, "data": value} for value in (initial, final)
            ]

            status, _ = await rpc("status")
            child_page, _ = await rpc("child_run_list", session_id=sid)
            [child] = child_page["result"]["runs"]
            assert status["result"][FIELD] == final
            assert child[FIELD] == final
            notice = render_event(StreamEvent(StreamEventType(changed), data=event["data"]))
            assert notice.plain == "policy: tools restricted, approval deny"
            assert render_event(StreamEvent(StreamEventType(changed), data={**event["data"], "private": selector})) is None
            app._agent_navigation.child_metadata = lambda: None
            root_text = format_status(**viewed_session_status(app), width=120).plain
            assert "policy: tools restricted, approval deny" in root_text
            app._agent_navigation.child_metadata = lambda: child_metadata
            viewed = format_status(**viewed_session_status(app), width=120).plain
            assert "waiting  parent: streaming" in viewed
            assert "root policy: tools restricted, approval deny" in viewed
            sibling = "not-a-live-run"
            app._agent_navigation.child_metadata = lambda: {"handle": sibling, "state": "waiting", "model": "offline"}
            assert "policy" not in format_status(**viewed_session_status(app)).plain

            child_join, _ = await rpc("child_run_events", session_id=sid, run_id=child["run_id"])
            assert "result" in child_join, child_join
            assert child_join["result"]["child"][FIELD] == final
            for n, (method, params) in enumerate((
                ("status", {}),
                ("session_history", {"session_id": sid}),
                ("child_run_list", {"session_id": sid}),
                ("child_run_events", {"session_id": sid, "run_id": child["run_id"]}),
            ), 3):
                await send(reader, observer, n, method, params)
                frames = await read_until(reader, lambda frame, n=n: frame.get("id") == n, what=f"legacy {method}")
                assert "result" in frames[-1], frames[-1]
                assert FIELD not in str(frames) and not changes(frames)
            wire_and_text = str((sent, steered, status, history, child_page, event, root_text, viewed))
            revision = control.deliveries.active_policy()
            for secret in (selector, "causal_policy_id", "policy_request_digest", "delivery_policy_bounds", revision.causal_policy_id, revision.policy_request_digest):
                assert secret not in wire_and_text
        finally:
            backend.release.set()
            child_backend.release.set()
            if child_task is not None:
                await await_or_fail(asyncio.gather(child_task, return_exceptions=True), what="native child spawn cleanup")
            if observer is not None:
                observer.close()
                await observer.wait_closed()

    async with serve(tmp_path, features=features, resume=sid, capture_events=True) as (rpc, _, _):
        duplicate, frames = await rpc("send", **payload)
        assert duplicate["result"] == {**sent["result"], "duplicate": True}
        history, _ = await rpc("session_history_and_subscribe", session_id=sid)
        assert [row for row in history["result"]["messages"] if row.get("event") == changed] == rows
        assert not changes(frames)
