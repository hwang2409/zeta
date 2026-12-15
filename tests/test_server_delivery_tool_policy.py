"""Delivery policy admission through the serve socket and durable store."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager

import pytest

from tests.support.branch_reads import resident_entries
from tests.support.owned import hang_guard
from tests.support.serve_close import close_serve
from tests.support.server_client import request
from tests.support.sockets import short_socket_path
from zeta.core.store import ConversationStore
from zeta.core.store._rows import ResidentRows
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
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
    "message": "delivery tool policy is invalid or not a narrowing",
    "data": {"code": "delivery_tool_policy_invalid"},
}


class Backend:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.calls += 1
        self.started.set()
        await asyncio.wait_for(self.release.wait(), hang_guard(10))
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


@asynccontextmanager
async def serve(
    home, *, features=(FEATURE, "delivery_id", "user_message_event"), resume=None, policy_available=True,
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


def summary(tools, approval):
    return {"active": True, "tools": tools, "approval_mode": approval, "source": "local"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("patch", "expected"), [
    ({"approval_mode": "ask"}, summary("base", "ask")),
    ({"approval_mode": "deny"}, summary("base", "deny")),
    ({"tools": []}, summary("narrowed", "base")),
    *[({"tools": [name]}, summary("narrowed", "base")) for name in (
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
        response, _ = await rpc("send", text="root", delivery_tool_policy=patch)
        assert response["result"] == {"accepted": True, "session_id": control.runtime.session_id, FIELD: expected}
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
            None, [], {}, {"approval_mode": "allow"}, {"unknown": True},
            {"tools": "read"}, {"tools": ["é"]}, {"tools": ["a(b(c))"]},
            {"tools": ["a*", "a,bc"]}, {"tools": ["a" * 129]}, {"tools": ["a"] * 257},
            {"tools": [f"{i:03}" + "x" * 125 for i in range(256)]},
        ):
            for method in ("send", "steer"):
                response, frames = await rpc(method, text="never echo", delivery_tool_policy=patch)
                assert response["error"] == INVALID
                assert not frames
        for method in ("send_images", "child_run_send", "slash_run", "status", "set_turn_context"):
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
            assert result["result"] == {"accepted": True, FIELD: summary("narrowed", "deny")}
            revision = store.client_delivery(f"steer-{idx}").delivery_tool_policy
            assert (revision.causal_policy_id, revision.previous_revision, revision.revision) == (first.causal_policy_id, idx - 1, idx)
            assert control.deliveries.active_policy() == revision
            if idx == 3:
                assert not revision.overlay.contains("inbox", "list")
        rejected, _ = await rpc("steer", text="invalid", delivery_tool_policy={"approval_mode": "ask"})
        assert rejected["error"] == INVALID
        inherited, _ = await rpc("steer", text="no policy")
        assert inherited["result"] == {"accepted": True, FIELD: summary("narrowed", "deny")}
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
        assert dropped["result"] == {"accepted": False, "duplicate": True, "status": "dropped", FIELD: summary("narrowed", "deny")}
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
        assert steered["result"] == {"accepted": True, FIELD: summary("narrowed", "ask")}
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
        assert row.delivery_tool_policy.overlay.summary(inherited=False)["tools"] == "narrowed"
        assert control.deliveries.active_policy() == row.delivery_tool_policy
        assert store.has_pending_client_steering == (method == "steer")
        replay, _ = await rpc(method, **params)
        assert replay["result"] == {**row.outcome, "duplicate": True}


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
    advance(tmp_path, expected_epoch=17)
    with pytest.raises(StorageFormatError, match="stored format 18 is newer than writer capability 17"):
        open_writer(tmp_path, capability=17).close()
