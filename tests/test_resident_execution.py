"""Tests for ZETA-560 slice 3: trusted-assignment admission, execution barrier, and bounded reconciliation."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import httpx
import pytest

from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_contract import ServeContract
from tests.test_resident_lifecycle import (
    _create_resident_fixture_async,
    _enroll_relay,
    _RelayWire,
    _write_account,
)
from zeta.core import session_tree_budget
from zeta.core.session import SessionManager
from zeta.core.session_tree_budget import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_TOKEN_LIMIT,
    BudgetCapacityRefusal,
    BudgetSource,
    RelayEnvelope,
    SessionTreeBudget,
    render_resident_reply_body,
    resident_reply_id,
)
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from zeta.providers.completion import CompletionControl, CompletionRun
from zeta.relay.bridge import RelayBridge
from zeta.relay.client import Join, RelayClient, exchange_enrollment
from zeta.resident import (
    EXIT_OK,
    EXIT_STORAGE_OR_RUNTIME_ERROR,
    ResidentHealth,
    ResidentSession,
    ResidentStartupError,
)
from zeta.resident import (
    health as resident_health,
)
from zeta.resident._execution import terminal_reply_title
from zeta.runtime._async_close import CloseOutcome
from zeta.tui.slash_handlers import SlashHandlerMixin

_SENDER_PROJECT = "p_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
_SENDER_SESSION = "e" * 32
_SENDER_ADDRESS = f"ctrl/{_SENDER_PROJECT}/lead"
_DAY_1 = datetime(2027, 7, 1, 12, 0, tzinfo=UTC)
_DAY_2 = datetime(2027, 7, 2, 12, 0, tzinfo=UTC)
_ALLOW_INBOX_RELAY_TOML = (
    "[approval]\n"
    'allow = ["inbox(claim)", "inbox(done)", "relay(send)"]\n'
)


class _MutableClock:
    def __init__(self, current: datetime = _DAY_1) -> None:
        self.current = current

    def utc_now(self) -> datetime:
        return self.current


def _hex_id(n: int) -> str:
    return f"{n:032x}"


class _FakeCompletionRun:
    def __init__(self, inner: AsyncIterator[StreamEvent]) -> None:
        self._inner = inner

    def __aiter__(self) -> _FakeCompletionRun:
        return self

    async def __anext__(self) -> StreamEvent:
        return await self._inner.__anext__()

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close is not None:
            await close()

    def commit(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _ScriptedBackend:
    """Owned CompletionBackend double that honors turn.admit_attempt() and settles usage."""

    def __init__(
        self,
        provider: str,
        model: str,
        handler: Callable[
            [int, Sequence[Message], Sequence[Any], CompletionControl],
            AsyncIterator[StreamEvent],
        ],
    ) -> None:
        self.provider = provider
        self.model = model
        self._handler = handler
        self.call_count = 0
        self.closed = False

    @property
    def connection_setup_count(self) -> int:
        return 1

    def set_token_budget(self, token_budget: int | None) -> None:
        del token_budget

    def retire(self) -> None:
        pass

    async def aclose(self, *, report_failure: Any = None) -> CloseOutcome:
        del report_failure
        self.closed = True
        return CloseOutcome(())

    def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        self.call_count += 1
        index = self.call_count
        return _FakeCompletionRun(self._handler(index, messages, tool_schemas, control))  # type: ignore[return-value]


def _make_backend_builder(
    handler: Callable[
        [int, Sequence[Message], Sequence[Any], CompletionControl],
        AsyncIterator[StreamEvent],
    ],
    backends: list[_ScriptedBackend],
) -> Callable[..., tuple[_ScriptedBackend, str]]:
    def build(provider: str, model: str | None, **kwargs: Any) -> tuple[_ScriptedBackend, str]:
        del kwargs
        backend = _ScriptedBackend(provider, model or "claude-sonnet-4-6", handler)
        backends.append(backend)
        return backend, backend.model

    return build


async def _join_sender(
    wire: _RelayWire,
    *,
    machine: str = "ctrl",
    project_id: str = _SENDER_PROJECT,
    session_id: str = _SENDER_SESSION,
    name: str = "lead",
) -> tuple[RelayClient, Join]:
    cred = await exchange_enrollment(ORIGIN, machine, wire.fake.issue_token(), transport=wire)
    client = RelayClient(cred, transport=wire)
    join = await client.join(project_id, session_id, name)
    return client, join


def _publish_relay_inbox_message(
    home: Path,
    project_id: str,
    session_id: str,
    relay_address: str,
    *,
    message_id: str,
    sender_address: str = _SENDER_ADDRESS,
    sender_session: str = _SENDER_SESSION,
    title: str = "task",
    body: str = "do work",
    created_at: str = "2027-07-01T12:00:00Z",
) -> Literal["imported", "duplicate"]:
    registry = ProjectRegistry(home / "projects")
    try:
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        return inbox.publish_relay_information(
            {
                "id": message_id,
                "from": sender_address,
                "from_session_id": sender_session,
                "to": relay_address,
                "to_session_id": session_id,
                "kind": "change_request",
                "title": title,
                "body": body,
                "in_reply_to": None,
                "created_at": created_at,
                "expires_at": "2027-07-05T12:00:00Z",
            },
            recipient_project=project_id,
            recipient_session=session_id,
        )
    finally:
        registry._storage_lease.close()


def _read_inbox_snapshot(home: Path, project_id: str) -> dict[str, list[dict[str, Any]]]:
    registry = ProjectRegistry(home / "projects")
    try:
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        return inbox.snapshot(project_id)
    finally:
        registry._storage_lease.close()


def _sent_replies(fake: FakeRelay, to_address: str) -> list[dict[str, Any]]:
    return [
        msg.data
        for msg in fake._messages.values()
        if msg.data["to"] == to_address and msg.data["kind"] == "reply"
    ]


@pytest.mark.asyncio
async def test_authorized_sender_wakes_once_executes_turn_replies_and_does_not_replay(
    tmp_path: Path,
) -> None:
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path, settings_toml=_ALLOW_INBOX_RELAY_TOML
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, sender_join = await _join_sender(wire)

    assignment_id = _hex_id(1)
    model_steps = 0
    turn_finished = asyncio.Event()

    async def handle_complete(
        step: int,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        control: CompletionControl,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal model_steps
        del messages, tool_schemas
        model_steps += 1
        lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
        usage = {"input_tokens": 120, "output_tokens": 30}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            if step == 1:
                calls = [
                    ToolCall("tc_claim", "inbox", {"action": "claim", "id": assignment_id}),
                    ToolCall(
                        "tc_reply",
                        "relay",
                        {
                            "action": "send",
                            "to": _SENDER_ADDRESS,
                            "kind": "reply",
                            "title": "Completed",
                            "body": "all done",
                            "in_reply_to": assignment_id,
                        },
                    ),
                    ToolCall(
                        "tc_done",
                        "inbox",
                        {"action": "done", "id": assignment_id, "outcome": "completed"},
                    ),
                ]
                msg = Message(
                    MessageRole.ASSISTANT,
                    [ToolUseContent(call) for call in calls],
                )
                yield StreamEvent(
                    type=StreamEventType.MESSAGE_END,
                    message=msg,
                    data={"usage": usage, "stop_reason": "tool_use"},
                )
            else:
                msg = Message(MessageRole.ASSISTANT, [TextContent("handled")])
                yield StreamEvent(
                    type=StreamEventType.MESSAGE_END,
                    message=msg,
                    data={"usage": usage, "stop_reason": "end_turn"},
                )
                turn_finished.set()
        finally:
            await lease.settle(usage)

    backends: list[_ScriptedBackend] = []
    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handle_complete, backends),
        relay_transport=wire,
    )
    try:
        assert model_steps == 0  # zero startup model turn
        await sender_client.send(
            sender_join,
            assignment_id,
            relay_address,
            "change_request",
            "Build it",
            "please run task",
            None,
        )
        await await_or_fail(turn_finished.wait(), what="resident model turn completion")
        await await_or_fail(resident.wait_until_idle(), what="resident idle after turn")

        assert model_steps == 2  # one notification turn: tool step + final answer
        health = resident.health()
        assert health.assignments["used"] == 1
        assert health.assignments["remaining"] == RESIDENT_ASSIGNMENT_LIMIT - 1
        assert health.assignments["reconciling"] == 0
        assert health.tokens["used"] == 300
        assert health.last_turn["outcome"] == "completed"
        assert health.last_turn["error_code"] is None
        assert health.inbox["turn"] == "idle"

        inbox_state = await asyncio.to_thread(_read_inbox_snapshot, home, project_id)
        assert inbox_state["new"] == []
        assert inbox_state["claimed"] == []
        assert len(inbox_state["done"]) == 1
        assert inbox_state["done"][0]["id"] == assignment_id
        assert inbox_state["done"][0]["outcome"] == "completed"
        assert inbox_state["done"][0]["reply"] is None

        replies = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies) == 1
        assert replies[0]["in_reply_to"] == assignment_id
        assert replies[0]["body"] == "all done"
        assert "reply_cause" not in replies[0], "a normal turn's reply has no provider cause"

        # Duplicate wake causes zero extra calls or charges.
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="idle after duplicate wake")
        assert model_steps == 2
        assert resident.health().assignments["used"] == 1
    finally:
        await resident.close("done")

    # Restarting the resident does not replay completed work.
    reopened = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handle_complete, backends),
        relay_transport=wire,
    )
    try:
        reopened.wake_inbox()
        await await_or_fail(reopened.wait_until_idle(), what="reopened idle without replay")
        assert model_steps == 2
        assert reopened.health().assignments["used"] == 1
        assert reopened.health().assignments["reconciling"] == 0
    finally:
        await reopened.close("done")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_nonmember_case_mismatch_and_local_inbox_never_wake_or_charge(
    tmp_path: Path,
) -> None:
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path,
        senders=(f"ctrl/{_SENDER_PROJECT}/Lead",),
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    # 1. Nonmember relay message
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=_hex_id(10),
        sender_address=f"other/{_SENDER_PROJECT}/rogue",
    )
    # 2. Case-mismatched relay sender (Lead vs lead)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=_hex_id(11),
        sender_address=f"ctrl/{_SENDER_PROJECT}/lead",
    )

    # 3. Local user inbox message (trusted locally, but NOT origin == "relay")
    def _send_local() -> None:
        reg = ProjectRegistry(home / "projects")
        try:
            inbox = ProjectInbox(reg, sessions_root=home / "sessions")
            inbox.send_user(
                from_project=project_id,
                from_session=session_id,
                to_project=project_id,
                kind="change_request",
                title="local note",
                body="not relay",
                to_session=session_id,
            )
        finally:
            reg._storage_lease.close()

    await asyncio.to_thread(_send_local)

    builder_calls = 0

    def forbid_builder(provider: str, model: str | None, **kwargs: Any):
        nonlocal builder_calls
        builder_calls += 1
        raise AssertionError("untrusted or local messages must never resolve provider")

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=forbid_builder,
        relay_transport=wire,
    )
    try:
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="idle after untrusted/local scan")
        assert builder_calls == 0
        assert resident.health().assignments["used"] == 0
        assert resident.health().assignments["reconciling"] == 0
        assert resident.loop.store.agent_notifications() == []
        snap = await asyncio.to_thread(_read_inbox_snapshot, home, project_id)
        assert len(snap["new"]) == 3
        assert snap["claimed"] == []
        assert snap["done"] == []
    finally:
        await resident.close("done")


@pytest.mark.asyncio
async def test_assignment_limit_200_admitted_201st_refused_and_mixed_batch_order(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path, settings_toml=_ALLOW_INBOX_RELAY_TOML
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _sender_join = await _join_sender(wire)

    # Pre-seed 199 completed admissions in today's UTC bucket using the real budget owner.
    def _seed_199() -> None:
        mgr = SessionManager(home, owner_surface="headless")
        opened = mgr.open(session_id)
        try:
            budget = SessionTreeBudget(
                home, session_id, opened.store.execution_lease.epoch, clock=clock
            )
            ids = [_hex_id(i) for i in range(1000, 1199)]
            asyncio.run(budget.admit_assignments(ids))
            asyncio.run(budget.mark_assignments_started(ids))
            for aid in ids:
                asyncio.run(budget.finish_assignment(aid))
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_seed_199)

    # Mixed batch: untrusted at t=1, trusted early at t=2 (id=f..f), trusted late at t=3 (id=0..1).
    untrusted_id = _hex_id(50)
    early_trusted_id = "f" * 32
    late_trusted_id = _hex_id(1)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=untrusted_id,
        sender_address=f"other/{_SENDER_PROJECT}/rogue",
        created_at="2027-07-01T12:00:01Z",
    )
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=early_trusted_id,
        created_at="2027-07-01T12:00:02Z",
    )
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=late_trusted_id,
        created_at="2027-07-01T12:00:03Z",
    )

    executed_calls = 0

    async def handle_complete(
        step: int,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        control: CompletionControl,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal executed_calls
        del messages, tool_schemas
        executed_calls += 1
        lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
        usage = {"input_tokens": 50, "output_tokens": 10}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            if step == 1:
                msg = Message(
                    MessageRole.ASSISTANT,
                    [
                        ToolUseContent(
                            ToolCall("tc1", "inbox", {"action": "claim", "id": early_trusted_id})
                        ),
                        ToolUseContent(
                            ToolCall(
                                "tc2",
                                "inbox",
                                {"action": "done", "id": early_trusted_id, "outcome": "ok"},
                            )
                        ),
                    ],
                )
                yield StreamEvent(
                    type=StreamEventType.MESSAGE_END,
                    message=msg,
                    data={"usage": usage, "stop_reason": "tool_use"},
                )
            else:
                msg = Message(MessageRole.ASSISTANT, [TextContent("slot 200 done")])
                yield StreamEvent(
                    type=StreamEventType.MESSAGE_END,
                    message=msg,
                    data={"usage": usage, "stop_reason": "end_turn"},
                )
        finally:
            await lease.settle(usage)

    backends: list[_ScriptedBackend] = []
    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handle_complete, backends),
        relay_transport=wire,
        clock=clock,
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="mixed batch settled")
        assert executed_calls == 2  # only slot 200 (early_trusted_id) ran the model
        health = resident.health()
        assert health.assignments["used"] == RESIDENT_ASSIGNMENT_LIMIT
        assert health.assignments["remaining"] == 0
        assert health.assignments["reconciling"] == 0

        snap = await asyncio.to_thread(_read_inbox_snapshot, home, project_id)
        assert [row["id"] for row in snap["new"]] == [untrusted_id]
        done_by_id = {row["id"]: row for row in snap["done"]}
        assert done_by_id[early_trusted_id]["outcome"] == "ok"
        assert done_by_id[late_trusted_id]["outcome"] == "assignment_limit"
        assert done_by_id[late_trusted_id]["reply"] is None

        replies = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies) == 1
        assert replies[0]["id"] == resident_reply_id(late_trusted_id)
        assert replies[0]["in_reply_to"] == late_trusted_id
        assert replies[0]["body"] == render_resident_reply_body("assignment_limit", "2027-07-01")
    finally:
        await resident.close("done")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_pre_barrier_token_limit_and_provider_unavailable_never_start_and_recover(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)
    # Part A: exhausted observed token budget (5,000,000 settled from a child in root tree).
    home_tok, _, sid_tok, pid_tok, addr_tok = await _create_resident_fixture_async(
        tmp_path / "tok"
    )
    await asyncio.to_thread(_write_account, home_tok)
    wire_tok = _RelayWire()
    await _enroll_relay(home_tok, wire_tok)
    sender_tok, _ = await _join_sender(wire_tok)

    def _exhaust_tokens() -> None:
        mgr = SessionManager(home_tok, owner_surface="headless")
        opened = mgr.open(sid_tok)
        try:
            budget = SessionTreeBudget(
                home_tok, sid_tok, opened.store.execution_lease.epoch, clock=clock
            )
            turn = asyncio.run(budget.admit_turn(BudgetSource("child_sub_1", "background")))
            attempt = asyncio.run(budget.admit_attempt(turn))
            asyncio.run(
                budget.settle_attempt(
                    attempt, {"input_tokens": RESIDENT_TOKEN_LIMIT, "output_tokens": 0}
                )
            )
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_exhaust_tokens)
    tok_aid = _hex_id(201)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home_tok,
        pid_tok,
        sid_tok,
        addr_tok,
        message_id=tok_aid,
    )

    builder_calls = 0

    def spy_forbid(provider: str, model: str | None, **kwargs: Any):
        nonlocal builder_calls
        builder_calls += 1
        raise AssertionError("token-exhausted assignment must never resolve provider or start")

    resident_tok = await ResidentSession.open(
        home_tok,
        sid_tok,
        pid_tok,
        backend_builder=spy_forbid,
        relay_transport=wire_tok,
        clock=clock,
    )
    try:
        await await_or_fail(resident_tok.wait_until_idle(), what="token_limit terminalized")
        assert builder_calls == 0
        assert resident_tok.health().tokens["state"] == "exhausted"
        assert resident_tok.health().assignments["reconciling"] == 0
        replies = _sent_replies(wire_tok.fake, _SENDER_ADDRESS)
        assert len(replies) == 1
        assert replies[0]["id"] == resident_reply_id(tok_aid)
        assert replies[0]["body"] == render_resident_reply_body("token_limit", "2027-07-01")
        assert "reply_cause" not in replies[0], "a budget refusal has no provider cause"
        snap = await asyncio.to_thread(_read_inbox_snapshot, home_tok, pid_tok)
        assert snap["done"][0]["outcome"] == "token_limit"
        assert snap["done"][0]["reply"] is None
    finally:
        await resident_tok.close("done")
        await sender_tok.aclose()

    # Part B: missing provider credentials -> terminal provider_unavailable -> repair -> live recovery!
    home_p, _, sid_p, pid_p, addr_p = await _create_resident_fixture_async(
        tmp_path / "prov", settings_toml=_ALLOW_INBOX_RELAY_TOML
    )
    wire_p = _RelayWire()
    await _enroll_relay(home_p, wire_p)
    sender_p, _ = await _join_sender(wire_p)

    aid_fail = _hex_id(202)
    aid_ok = _hex_id(203)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home_p,
        pid_p,
        sid_p,
        addr_p,
        message_id=aid_fail,
        created_at="2027-07-01T12:00:01Z",
    )

    ran_model = 0

    async def ok_handler(
        step: int,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        control: CompletionControl,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal ran_model
        del step, messages, tool_schemas
        ran_model += 1
        lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
        usage = {"input_tokens": 10, "output_tokens": 5}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("recovered")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(usage)

    backends_p: list[_ScriptedBackend] = []
    resident_p = await ResidentSession.open(
        home_p,
        sid_p,
        pid_p,
        backend_builder=_make_backend_builder(ok_handler, backends_p),
        relay_transport=wire_p,
        clock=clock,
    )
    try:
        await await_or_fail(resident_p.wait_until_idle(), what="provider_unavailable terminalized")
        assert ran_model == 0
        assert resident_p.health().provider == {
            "state": "degraded",
            "reason": "provider_credentials_unavailable",
        }
        assert resident_p.health().relay["state"] == "live"
        replies = _sent_replies(wire_p.fake, _SENDER_ADDRESS)
        assert len(replies) == 1
        assert replies[0]["id"] == resident_reply_id(aid_fail)
        assert replies[0]["body"] == render_resident_reply_body(
            "provider_unavailable", "2027-07-01"
        )
        snap1 = await asyncio.to_thread(_read_inbox_snapshot, home_p, pid_p)
        assert snap1["done"][0]["outcome"] == "provider_unavailable"

        # Repair credentials on disk WITHOUT restarting -> next assignment succeeds!
        await asyncio.to_thread(_write_account, home_p)
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home_p,
            pid_p,
            sid_p,
            addr_p,
            message_id=aid_ok,
            created_at="2027-07-01T12:00:05Z",
        )
        resident_p.wake_inbox()
        await await_or_fail(resident_p.wait_until_idle(), what="recovered assignment completed")
        assert ran_model == 1
        assert resident_p.health().provider == {"state": "ready", "reason": None}
        assert resident_p.health().process["state"] == "ready"
        assert resident_p.health().last_turn["outcome"] == "completed"
    finally:
        await resident_p.close("done")
        await sender_p.aclose()


_INBOX_ROW_KEYS = {
    "message_id", "project_id", "kind", "status", "sender", "summary", "created_ns", "updated_ns",
    "trusted_assignment", "has_body", "origin", "relay_message_id",
}


class _SignalInbox(ProjectInbox):
    """Signal each relay import on the test loop; the import itself wakes pollers through the inbox."""

    def __init__(self, registry: ProjectRegistry, *, sessions_root: Path) -> None:
        super().__init__(registry, sessions_root=sessions_root)
        self._owner = asyncio.get_running_loop()
        self.imported = asyncio.Event()

    def publish_relay_information(self, record: dict[str, Any], **recipient: Any) -> Any:
        outcome = super().publish_relay_information(record, **recipient)
        if outcome == "imported":
            self._owner.call_soon_threadsafe(self.imported.set)
        return outcome


@pytest.mark.asyncio
async def test_logged_out_terminal_relay_reply_has_typed_cause(tmp_path: Path) -> None:
    """A logged-out node's terminal reply reaches the host's inbox, serve, and /inbox with its cause."""
    host_home, _, host_sid, host_pid, host_address = await _create_resident_fixture_async(
        tmp_path / "host", relay_machine="ctrl", relay_name="lead", senders=(), with_v3_budget=False,
    )
    node_home, _, node_sid, node_pid, node_address = await _create_resident_fixture_async(
        tmp_path / "node", settings_toml=_ALLOW_INBOX_RELAY_TOML, senders=(host_address,),
    )
    wire = _RelayWire()
    await _enroll_relay(node_home, wire)
    await _enroll_relay(host_home, wire, machine="ctrl")

    # The host is a real relay bridge that imports into its project inbox.
    host_registry = ProjectRegistry(host_home / "projects")
    host_inbox = _SignalInbox(host_registry, sessions_root=host_home / "sessions")
    imported = host_inbox.imported
    bridge = RelayBridge(
        host_home, host_inbox, project_id=host_pid, session_id=host_sid,
        notice=lambda _notice: None, transport=wire,
    )
    aid = _hex_id(621)
    try:
        assert await bridge.join("lead") == host_address
        await asyncio.to_thread(
            _publish_relay_inbox_message, node_home, node_pid, node_sid, node_address,
            message_id=aid, sender_address=host_address, sender_session=host_sid,
        )
        ran_model = 0

        async def never(*_args: Any) -> AsyncIterator[StreamEvent]:
            nonlocal ran_model
            ran_model += 1
            yield StreamEvent(type=StreamEventType.MESSAGE_START)

        # No account was ever written: the node is logged out.
        resident = await ResidentSession.open(
            node_home, node_sid, node_pid,
            backend_builder=_make_backend_builder(never, []),
            relay_transport=wire, clock=_MutableClock(_DAY_1),
        )
        try:
            await await_or_fail(resident.wait_until_idle(), what="logged-out terminal reply")
        finally:
            await resident.close("done")
        assert ran_model == 0
        replies = _sent_replies(wire.fake, host_address)
        assert len(replies) == 1
        reply = replies[0]
        assert reply.get("reply_cause") == {"code": "logged_out"}, "terminal reply carries no typed cause"
        assert reply["id"] == resident_reply_id(aid)
        # Title and body stay the bytes every old peer reads.
        assert reply["title"] == terminal_reply_title("provider_unavailable")
        assert reply["body"] == render_resident_reply_body("provider_unavailable", "2027-07-01")

        await await_or_fail(imported.wait(), what="host relay import")
    finally:
        await bridge.aclose()
        host_registry._storage_lease.close()

    record = (await asyncio.to_thread(_read_inbox_snapshot, host_home, host_pid))["new"][0]
    assert record["id"] == resident_reply_id(aid)
    assert record["reply_cause"] == {"code": "logged_out"}

    # TUI: the real /inbox slash handler shows the stored field.
    tui_registry = ProjectRegistry(host_home / "projects")
    try:
        tui = SimpleNamespace(loop=SimpleNamespace(
            project_registry=tui_registry,
            session_metadata=SimpleNamespace(project_id=host_pid, session_id=host_sid),
        ))
        listed = json.loads(await SlashHandlerMixin.slash_inbox(tui, ""))
    finally:
        tui_registry._storage_lease.close()
    assert listed["new"][0]["reply_cause"] == {"code": "logged_out"}

    # Serve: a real `zeta serve` on the host home projects the field only when negotiated.
    contract = await ServeContract.start(tmp_path / "host", "websocket")
    try:
        client = await contract.connect()
        assert "result" in await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "inbox_reply_cause_v1"],
        })
        params = {"project_id": host_pid}
        rows = (await client.request("list", "state_inbox", params))["result"]["items"]
        assert [row["reply_cause"] for row in rows] == [{"code": "logged_out"}]
        assert rows[0]["trusted_assignment"] is False, "the cause never grants trust"
        detail = (await client.request("detail", "state_inbox_detail", {
            **params, "message_id": rows[0]["message_id"],
        }))["result"]
        assert detail["message"] == rows[0]

        old = await contract.connect("observer")
        assert "result" in await old.request("hello", "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1", "serve_observers"], "role": "observer",
        })
        old_rows = (await old.request("old-list", "state_inbox", params))["result"]["items"]
        assert [set(row) for row in old_rows] == [_INBOX_ROW_KEYS], "an old client sees today's exact row"
    finally:
        await contract.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("epoch", [27, 28])
async def test_logged_out_reply_cause_survives_restart_and_is_epoch_gated(tmp_path: Path, epoch: int) -> None:
    home, _, sid, pid, address = await _create_resident_fixture_async(
        tmp_path, settings_toml=_ALLOW_INBOX_RELAY_TOML, epoch=epoch,
    )
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    aid = _hex_id(622)
    await asyncio.to_thread(_publish_relay_inbox_message, home, pid, sid, address, message_id=aid)

    async def open_until_idle() -> None:
        resident = await ResidentSession.open(
            home, sid, pid, backend_builder=_make_backend_builder(_never_called, []),
            relay_transport=wire, clock=_MutableClock(_DAY_1),
        )
        try:
            await await_or_fail(resident.wait_until_idle(), what="terminal reply staged")
        finally:
            await resident.close("done")

    # The sender is not joined yet, so the staged reply cannot be sent before the restart.
    await open_until_idle()
    ledger = json.loads((home / "sessions" / sid / "session_tree_budget.json").read_text())
    (row,) = ledger["resident_reconciliation"]
    assert row["state"] == "reply_intent"
    assert row.get("cause") == ({"code": "logged_out"} if epoch >= 28 else None)

    sender, _ = await _join_sender(wire)
    try:
        await open_until_idle()
    finally:
        await sender.aclose()
    assert len(_sent_replies(wire.fake, _SENDER_ADDRESS)) == 1
    expected = {
        "id": resident_reply_id(aid), "to": _SENDER_ADDRESS, "kind": "reply",
        "title": terminal_reply_title("provider_unavailable"),
        "body": render_resident_reply_body("provider_unavailable", "2027-07-01"), "in_reply_to": aid,
    }
    if epoch >= 28:
        expected["reply_cause"] = {"code": "logged_out"}
    assert wire.fake._messages[resident_reply_id(aid)].request == expected, "a home below 28 sends today's bytes"


async def _never_called(*_args: Any) -> AsyncIterator[StreamEvent]:
    raise AssertionError("a logged-out node never calls the model")
    yield  # pragma: no cover


@pytest.mark.asyncio
async def test_post_barrier_budget_capacity_refusal_stages_ledger_capacity_and_continues(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)

    aid_refused = _hex_id(301)
    aid_next = _hex_id(302)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=aid_refused,
        created_at="2027-07-01T12:00:01Z",
    )

    refuse_first_attempt = True
    provider_http_starts = 0

    async def handler(
        step: int,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        control: CompletionControl,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal refuse_first_attempt, provider_http_starts
        del step, messages, tool_schemas
        if refuse_first_attempt:
            refuse_first_attempt = False
            snap = await control.session_tree_turn._owner.snapshot()  # type: ignore[union-attr]
            assert snap is not None
            raise BudgetCapacityRefusal(snap)
        lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
        provider_http_starts += 1
        usage = {"input_tokens": 25, "output_tokens": 10}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("after capacity release")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(usage)

    backends: list[_ScriptedBackend] = []
    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handler, backends),
        relay_transport=wire,
        clock=clock,
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="ledger_capacity terminalized")
        assert provider_http_starts == 0
        h1 = resident.health()
        assert h1.process["state"] == "ready"
        assert h1.inbox["state"] == "healthy"
        assert h1.inbox["reason"] is None
        assert h1.last_turn["outcome"] == "refused"
        assert h1.last_turn["error_code"] == "session_tree_budget_capacity_reserved"
        assert h1.assignments["reconciling"] == 0
        assert resident.loop.store.agent_notifications() == []  # stale notification acked!

        replies = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies) == 1
        assert replies[0]["id"] == resident_reply_id(aid_refused)
        assert replies[0]["body"] == render_resident_reply_body("ledger_capacity", "2027-07-01")
        snap1 = await asyncio.to_thread(_read_inbox_snapshot, home, project_id)
        assert snap1["done"][0]["outcome"] == "ledger_capacity"
        assert snap1["done"][0]["reply"] is None

        # Next assignment executes cleanly after capacity release!
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_next,
            created_at="2027-07-01T12:00:02Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="subsequent assignment executed")
        assert provider_http_starts == 1
        assert resident.health().last_turn["outcome"] == "completed"
    finally:
        await resident.close("done")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_restart_crash_matrix_reserved_started_intent_accept_and_done_authoritative(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)

    # Case 1: `reserved` before notification -> restart executes ONCE (no double charge).
    home1, _, sid1, pid1, addr1 = await _create_resident_fixture_async(tmp_path / "reserved")
    await asyncio.to_thread(_write_account, home1)
    wire1 = _RelayWire()
    await _enroll_relay(home1, wire1)
    aid1 = _hex_id(401)
    await asyncio.to_thread(
        _publish_relay_inbox_message, home1, pid1, sid1, addr1, message_id=aid1
    )

    def _seed_reserved() -> None:
        mgr = SessionManager(home1, owner_surface="headless")
        opened = mgr.open(sid1)
        try:
            b = SessionTreeBudget(home1, sid1, opened.store.execution_lease.epoch, clock=clock)
            asyncio.run(b.admit_assignments([aid1]))
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_seed_reserved)
    runs1 = 0

    async def run_once(step, messages, tool_schemas, control):
        nonlocal runs1
        del step, messages, tool_schemas
        runs1 += 1
        lease = await control.session_tree_turn.admit_attempt()
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
                data={"usage": {"input_tokens": 5, "output_tokens": 5}, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle({"input_tokens": 5, "output_tokens": 5})

    r1 = await ResidentSession.open(
        home1, sid1, pid1,
        backend_builder=_make_backend_builder(run_once, []),
        relay_transport=wire1,
        clock=clock,
    )
    try:
        await await_or_fail(r1.wait_until_idle(), what="reserved restart executed")
        assert runs1 == 1
        assert r1.health().assignments["used"] == 1
        assert r1.health().assignments["reconciling"] == 0
    finally:
        await r1.close("done")

    # Case 1b: `reserved` AFTER notification publication (before `started`) ->
    # restart dedupes existing durable notification row and executes ONCE.
    home1b, _, sid1b, pid1b, addr1b = await _create_resident_fixture_async(tmp_path / "reserved_notified")
    await asyncio.to_thread(_write_account, home1b)
    wire1b = _RelayWire()
    await _enroll_relay(home1b, wire1b)
    aid1b = _hex_id(411)
    await asyncio.to_thread(
        _publish_relay_inbox_message, home1b, pid1b, sid1b, addr1b, message_id=aid1b
    )

    def _seed_reserved_with_notification() -> int:
        from zeta.agent.pending_delivery import NotificationInput
        from zeta.project_inbox_sent.notifications import NEUTRAL_INBOX_TEXT

        mgr = SessionManager(home1b, owner_surface="headless")
        opened = mgr.open(sid1b)
        try:
            b = SessionTreeBudget(home1b, sid1b, opened.store.execution_lease.epoch, clock=clock)
            asyncio.run(b.admit_assignments([aid1b]))
            asyncio.run(
                opened.store.commit_delivery_input(
                    NotificationInput(
                        "inbox",
                        {
                            "project_id": pid1b,
                            "message_ids": [aid1b],
                            "message_senders": [
                                {
                                    "message_id": aid1b,
                                    "sender": {"project": _SENDER_ADDRESS, "session": _SENDER_SESSION},
                                }
                            ],
                            "description": "project inbox",
                            "status": "new",
                            "text": NEUTRAL_INBOX_TEXT,
                        },
                        dedupe_key=pid1b,
                    )
                )
            )
            return len(opened.store.delivery_fold.notification_ids)
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    notif_count_before = await asyncio.to_thread(_seed_reserved_with_notification)
    runs1b = 0

    async def run_once_1b(step, messages, tool_schemas, control):
        nonlocal runs1b
        del step, messages, tool_schemas
        runs1b += 1
        lease = await control.session_tree_turn.admit_attempt()
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("deduped ok")]),
                data={"usage": {"input_tokens": 5, "output_tokens": 5}, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle({"input_tokens": 5, "output_tokens": 5})

    r1b = await ResidentSession.open(
        home1b, sid1b, pid1b,
        backend_builder=_make_backend_builder(run_once_1b, []),
        relay_transport=wire1b,
        clock=clock,
    )
    try:
        await await_or_fail(r1b.wait_until_idle(), what="reserved notified restart executed")
        assert runs1b == 1
        assert len(r1b.loop.store.delivery_fold.notification_ids) == notif_count_before
        assert r1b.health().assignments["used"] == 1
        assert r1b.health().assignments["reconciling"] == 0
    finally:
        await r1b.close("done")

    # Case 2b: `started` + completed `turn_end` in transcript (crash before finish_assignment) ->
    # removes reconciliation record without re-executing or sending outcome_unknown.
    home2b, _, sid2b, pid2b, addr2b = await _create_resident_fixture_async(tmp_path / "started_turn_end")
    wire2b = _RelayWire()
    await _enroll_relay(home2b, wire2b)
    sender2b, _ = await _join_sender(wire2b)
    aid2b = _hex_id(412)
    await asyncio.to_thread(
        _publish_relay_inbox_message, home2b, pid2b, sid2b, addr2b, message_id=aid2b
    )

    def _seed_started_with_turn_end() -> None:
        mgr = SessionManager(home2b, owner_surface="headless")
        opened = mgr.open(sid2b)
        try:
            b = SessionTreeBudget(home2b, sid2b, opened.store.execution_lease.epoch, clock=clock)
            asyncio.run(b.admit_assignments([aid2b]))
            asyncio.run(b.mark_assignments_started([aid2b]))
            asyncio.run(
                opened.store.append_turn_end_async(
                    _hex_id(999), "completed", inbox_message_ids=(aid2b,)
                )
            )
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_seed_started_with_turn_end)

    def _forbid_2b(*args: Any, **kwargs: Any):
        raise AssertionError("completed turn_end crash recovery must never call model")

    r2b = await ResidentSession.open(
        home2b, sid2b, pid2b, backend_builder=_forbid_2b, relay_transport=wire2b, clock=clock
    )
    try:
        assert r2b.health().assignments["reconciling"] == 0
        assert _sent_replies(wire2b.fake, _SENDER_ADDRESS) == []
    finally:
        await r2b.close("done")
        await sender2b.aclose()

    # Case 2: `started` + inbox `done` (no completed turn_end) -> authoritative!
    # Zero model calls, zero outcome_unknown, zero synthetic turn_end, record removed!
    home2, _, sid2, pid2, addr2 = await _create_resident_fixture_async(tmp_path / "started_done")
    wire2 = _RelayWire()
    await _enroll_relay(home2, wire2)
    sender2, _ = await _join_sender(wire2)
    aid2 = _hex_id(402)
    await asyncio.to_thread(
        _publish_relay_inbox_message, home2, pid2, sid2, addr2, message_id=aid2
    )

    def _seed_started_and_done() -> None:
        mgr = SessionManager(home2, owner_surface="headless")
        opened = mgr.open(sid2)
        try:
            b = SessionTreeBudget(home2, sid2, opened.store.execution_lease.epoch, clock=clock)
            asyncio.run(b.admit_assignments([aid2]))
            asyncio.run(b.mark_assignments_started([aid2]))
            inbox = ProjectInbox(mgr.project_registry, sessions_root=home2 / "sessions")
            inbox.claim(pid2, aid2, sid2)
            inbox.done_with_outcome(pid2, aid2, sid2, "model_done", reply=None)
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_seed_started_and_done)

    def forbid_model(*args: Any, **kwargs: Any):
        raise AssertionError("already-started crash recovery must never call model")

    r2 = await ResidentSession.open(
        home2, sid2, pid2, backend_builder=forbid_model, relay_transport=wire2, clock=clock
    )
    try:
        assert r2.health().assignments["reconciling"] == 0
        assert _sent_replies(wire2.fake, _SENDER_ADDRESS) == []
        assert aid2 not in r2.loop.store.delivery_fold.completed_inbox_message_ids
    finally:
        await r2.close("done")
        await sender2.aclose()

    # Case 3: `reply_intent` where relay ALREADY accepted 201 before `mark_replies_accepted` ->
    # restart resends SAME reply_id, relay returns 200 (zero duplicate!), completes inbox!
    home3, _, sid3, pid3, addr3 = await _create_resident_fixture_async(tmp_path / "replay_200")
    wire3 = _RelayWire()
    await _enroll_relay(home3, wire3)
    sender3, _ = await _join_sender(wire3)
    aid3 = _hex_id(403)
    await asyncio.to_thread(
        _publish_relay_inbox_message, home3, pid3, sid3, addr3, message_id=aid3
    )

    # First open to pre-send the exact reply_id on FakeRelay (simulating server 201 before crash).
    def _seed_reply_intent() -> RelayEnvelope:
        env = RelayEnvelope(
            to=_SENDER_ADDRESS,
            in_reply_to=aid3,
            title=terminal_reply_title("outcome_unknown"),
        )
        mgr = SessionManager(home3, owner_surface="headless")
        opened = mgr.open(sid3)
        try:
            b = SessionTreeBudget(home3, sid3, opened.store.execution_lease.epoch, clock=clock)
            asyncio.run(b.admit_assignments([aid3]))
            asyncio.run(b.mark_assignments_started([aid3]))
            asyncio.run(b.stage_terminal_reply(aid3, "outcome_unknown", env))
            inbox = ProjectInbox(mgr.project_registry, sessions_root=home3 / "sessions")
            inbox.claim(pid3, aid3, sid3)
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()
        return env

    env3 = await asyncio.to_thread(_seed_reply_intent)
    # Pre-deliver reply_id to FakeRelay directly as resident's relay client (201).
    from zeta.relay.credential import load_credential

    res_cred = await asyncio.to_thread(load_credential, home3)
    assert res_cred is not None
    res_client = RelayClient(res_cred, transport=wire3)
    try:
        res_join = await res_client.join(pid3, sid3, "resident")
        sent_first = await res_client.send(
            res_join,
            resident_reply_id(aid3),
            env3.to,
            env3.kind,
            env3.title,
            render_resident_reply_body("outcome_unknown", "2027-07-01"),
            env3.in_reply_to,
        )
        assert sent_first.created is True
    finally:
        await res_client.aclose()

    r3 = await ResidentSession.open(
        home3, sid3, pid3, backend_builder=forbid_model, relay_transport=wire3, clock=clock
    )
    try:
        assert r3.health().assignments["reconciling"] == 0
        replies3 = _sent_replies(wire3.fake, _SENDER_ADDRESS)
        assert len(replies3) == 1  # idempotent 200 replay, zero duplicate!
        assert replies3[0]["id"] == resident_reply_id(aid3)
        snap3 = await asyncio.to_thread(_read_inbox_snapshot, home3, pid3)
        assert snap3["done"][0]["outcome"] == "outcome_unknown"
        assert snap3["done"][0]["reply"] is None
    finally:
        await r3.close("done")
        await sender3.aclose()

    # Case 4: `relay_accepted` + inbox stale-recovered to `new` -> ZERO relay send, completes inbox!
    home4, _, sid4, pid4, addr4 = await _create_resident_fixture_async(tmp_path / "relay_accepted")
    wire4 = _RelayWire()
    await _enroll_relay(home4, wire4)
    aid4 = _hex_id(404)
    await asyncio.to_thread(
        _publish_relay_inbox_message, home4, pid4, sid4, addr4, message_id=aid4
    )

    def _seed_relay_accepted() -> None:
        env = RelayEnvelope(
            to=_SENDER_ADDRESS,
            in_reply_to=aid4,
            title=terminal_reply_title("outcome_unknown"),
        )
        mgr = SessionManager(home4, owner_surface="headless")
        opened = mgr.open(sid4)
        try:
            b = SessionTreeBudget(home4, sid4, opened.store.execution_lease.epoch, clock=clock)
            asyncio.run(b.admit_assignments([aid4]))
            asyncio.run(b.mark_assignments_started([aid4]))
            asyncio.run(b.stage_terminal_reply(aid4, "outcome_unknown", env))
            asyncio.run(b.mark_replies_accepted((aid4,)))
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_seed_relay_accepted)
    r4 = await ResidentSession.open(
        home4, sid4, pid4, backend_builder=forbid_model, relay_transport=wire4, clock=clock
    )
    try:
        assert "send" not in wire4.routes
        assert r4.health().assignments["reconciling"] == 0
        snap4 = await asyncio.to_thread(_read_inbox_snapshot, home4, pid4)
        assert snap4["done"][0]["outcome"] == "outcome_unknown"
        assert snap4["done"][0]["reply"] is None
    finally:
        await r4.close("done")

    # Case 5: Conflicting inbox claimer -> fatal exit 70 (`project_inbox_error`), zero reply sent!
    home5, _, sid5, pid5, addr5 = await _create_resident_fixture_async(tmp_path / "conflict")
    wire5 = _RelayWire()
    await _enroll_relay(home5, wire5)
    sender5, _ = await _join_sender(wire5)
    aid5 = _hex_id(405)
    await asyncio.to_thread(
        _publish_relay_inbox_message, home5, pid5, sid5, addr5, message_id=aid5
    )

    def _seed_conflict() -> None:
        mgr = SessionManager(home5, owner_surface="headless")
        opened = mgr.open(sid5)
        try:
            b = SessionTreeBudget(home5, sid5, opened.store.execution_lease.epoch, clock=clock)
            asyncio.run(b.admit_assignments([aid5]))
            asyncio.run(b.mark_assignments_started([aid5]))
            inbox = ProjectInbox(mgr.project_registry, sessions_root=home5 / "sessions")
            inbox.claim(pid5, aid5, sid5)
            # Tamper claimer_session on disk to simulate conflicting claimer.
            claimed_path = home5 / "projects" / pid5 / "inbox" / "claimed" / f"{aid5}.json"
            data = json.loads(claimed_path.read_text(encoding="utf-8"))
            data["claimer_session"] = "9" * 32
            claimed_path.write_text(json.dumps(data), encoding="utf-8")
            os.chmod(claimed_path, 0o600)
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_seed_conflict)
    with pytest.raises(ResidentStartupError) as exc5:
        await ResidentSession.open(
            home5, sid5, pid5, backend_builder=forbid_model, relay_transport=wire5, clock=clock
        )
    assert exc5.value.exit_code == EXIT_STORAGE_OR_RUNTIME_ERROR
    assert exc5.value.reason == "project_inbox_error"
    assert _sent_replies(wire5.fake, _SENDER_ADDRESS) == []
    await sender5.aclose()


@pytest.mark.asyncio
async def test_ordinary_cancel_after_started_sends_outcome_unknown_and_keeps_running(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)

    aid1 = _hex_id(501)
    aid2 = _hex_id(502)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=aid1,
        created_at="2027-07-01T12:00:01Z",
    )

    entered_first = asyncio.Event()
    calls = 0

    async def handler(step, messages, tool_schemas, control):
        nonlocal calls
        del step, messages, tool_schemas
        calls += 1
        lease = await control.session_tree_turn.admit_attempt()
        try:
            if calls == 1:
                entered_first.set()
                await asyncio.Future()  # waits for ordinary cancellation
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("second ok")]),
                data={"usage": {"input_tokens": 10, "output_tokens": 5}, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle({"input_tokens": 10, "output_tokens": 5})

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handler, []),
        relay_transport=wire,
        clock=clock,
    )
    try:
        await await_or_fail(entered_first.wait(), what="enter first turn after started barrier")
        assert resident.shutdown_latched is False
        assert resident._notification_task is not None
        resident._notification_task.cancel()
        await await_or_fail(resident.wait_until_idle(), what="reconciled canceled turn")

        assert resident.health().last_turn["outcome"] == "canceled"
        assert resident.health().assignments["reconciling"] == 0
        replies = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies) == 1
        assert replies[0]["id"] == resident_reply_id(aid1)
        assert replies[0]["body"] == render_resident_reply_body("outcome_unknown", "2027-07-01")

        # Resident process keeps running and executes the next assignment cleanly!
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid2,
            created_at="2027-07-01T12:00:02Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="second assignment ran")
        assert calls == 2
        assert resident.health().last_turn["outcome"] == "completed"
    finally:
        await resident.close("done")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_shutdown_after_started_defers_outcome_unknown_until_next_startup_before_new_rows(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)

    aid1 = _hex_id(601)
    aid2 = _hex_id(602)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=aid1,
        created_at="2027-07-01T12:00:01Z",
    )

    entered = asyncio.Event()

    async def blocking_handler(step, messages, tool_schemas, control):
        del step, messages, tool_schemas
        lease = await control.session_tree_turn.admit_attempt()
        try:
            entered.set()
            await asyncio.Future()
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
        finally:
            await lease.settle(None)

    resident1 = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(blocking_handler, []),
        relay_transport=wire,
        clock=clock,
    )
    try:
        await await_or_fail(entered.wait(), what="first turn entered after started barrier")
    finally:
        await resident1.close("sigterm", exit_code=EXIT_OK)

    # Zero terminal sends during shutdown; aid1 retained as `started`.
    assert _sent_replies(wire.fake, _SENDER_ADDRESS) == []

    # Queue a brand-new assignment aid2 BEFORE restart.
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home,
        project_id,
        session_id,
        relay_address,
        message_id=aid2,
        created_at="2027-07-01T12:00:05Z",
    )

    events_order: list[str] = []

    async def second_handler(step, messages, tool_schemas, control):
        del step, messages, tool_schemas
        # By the time aid2 runs, aid1's outcome_unknown must ALREADY have been sent and finished!
        assert len(_sent_replies(wire.fake, _SENDER_ADDRESS)) == 1
        events_order.append("aid2_model")
        lease = await control.session_tree_turn.admit_attempt()
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("aid2 done")]),
                data={"usage": {"input_tokens": 10, "output_tokens": 5}, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle({"input_tokens": 10, "output_tokens": 5})

    resident2 = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(second_handler, []),
        relay_transport=wire,
        clock=clock,
    )
    try:
        # Startup reconciliation already sent aid1's outcome_unknown BEFORE returning from open()!
        replies_at_open = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies_at_open) == 1
        assert replies_at_open[0]["id"] == resident_reply_id(aid1)
        assert replies_at_open[0]["body"] == render_resident_reply_body(
            "outcome_unknown", "2027-07-01"
        )

        await await_or_fail(resident2.wait_until_idle(), what="aid2 executed after startup reconcile")
        assert events_order == ["aid2_model"]
        assert resident2.health().assignments["used"] == 2
        assert resident2.health().assignments["reconciling"] == 0
    finally:
        await resident2.close("done")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_relay_outage_513_backlog_utc_rollover_and_reconnect_drain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path
    )
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)

    # Pre-seed 510 pending reply_intent rows (simulating 200 admitted + 310 over-limit under outage)
    # and place 5 more new trusted inbox rows (#511..#515) so total hits the 512 bound with 3 excess!
    pre_ids = [_hex_id(i) for i in range(1, 511)]
    new_ids = [_hex_id(i) for i in range(511, 516)]

    def _seed_outage_backlog() -> None:
        reg = ProjectRegistry(home / "projects")
        try:
            inbox = ProjectInbox(reg, sessions_root=home / "sessions")
            base = datetime(2027, 7, 1, 10, 0, tzinfo=UTC)
            for idx, aid in enumerate(pre_ids + new_ids):
                ts = (base + timedelta(seconds=idx)).isoformat().replace("+00:00", "Z")
                inbox.publish_relay_information(
                    {
                        "id": aid,
                        "from": _SENDER_ADDRESS,
                        "from_session_id": _SENDER_SESSION,
                        "to": relay_address,
                        "to_session_id": session_id,
                        "kind": "change_request",
                        "title": "backlog",
                        "body": "work",
                        "in_reply_to": None,
                        "created_at": ts,
                        "expires_at": "2027-07-05T12:00:00Z",
                    },
                    recipient_project=project_id,
                    recipient_session=session_id,
                )
        finally:
            reg._storage_lease.close()

        mgr = SessionManager(home, owner_surface="headless")
        opened = mgr.open(session_id)
        try:
            b = SessionTreeBudget(home, session_id, opened.store.execution_lease.epoch, clock=clock)
            envelopes = {
                aid: RelayEnvelope(
                    to=_SENDER_ADDRESS,
                    in_reply_to=aid,
                    title=terminal_reply_title("assignment_limit"),
                )
                for aid in pre_ids
            }
            asyncio.run(b.admit_assignments(pre_ids, refusal_envelopes=envelopes))
            # Convert the 200 reserved rows to provider_unavailable reply_intent as well.
            for aid in pre_ids[:200]:
                env = RelayEnvelope(
                    to=_SENDER_ADDRESS,
                    in_reply_to=aid,
                    title=terminal_reply_title("provider_unavailable"),
                )
                asyncio.run(b.stage_terminal_reply(aid, "provider_unavailable", env))
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_seed_outage_backlog)

    # Fault relay `send` to simulate outage while bridge stays connected/degraded.
    outage_active = True

    orig_handle = wire._handle

    async def gated_handle(request: httpx.Request) -> httpx.Response:
        if outage_active and request.url.path.endswith("/send"):
            raise httpx.ConnectError("relay send outage")
        return await orig_handle(request)

    wire.handler = gated_handle  # type: ignore[assignment]

    resident = await ResidentSession.open(
        home, session_id, project_id, relay_transport=wire, clock=clock, heartbeat_interval=0
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="outage reached 512 bound")
        h_outage = resident.health()
        assert h_outage.process["state"] == "degraded"  # stays live, never exits 70!
        assert h_outage.assignments["used"] == RESIDENT_ASSIGNMENT_LIMIT
        assert h_outage.assignments["reconciling"] == 512
        # #511 and #512 entered reconciliation (510 + 2 = 512); #513..#515 remain durably `new`!
        recs = {row.assignment_id for row in await resident.budget.resident_reconciliation()}
        assert new_ids[0] in recs and new_ids[1] in recs
        assert all(aid not in recs for aid in new_ids[2:])
        snap_outage = await asyncio.to_thread(_read_inbox_snapshot, home, project_id)
        new_on_disk = {row["id"] for row in snap_outage["new"]}
        assert set(new_ids[2:]).issubset(new_on_disk)

        # Roll over UTC day while still under outage: Day 1 IDs cleared, all 512 intents preserved!
        clock.current = _DAY_2
        snap_rollover = await resident.verify_budget_integrity()
        assert snap_rollover.assignments is not None
        assert snap_rollover.assignments.window_id == "2027-07-02"
        assert snap_rollover.assignments.used == 0
        assert snap_rollover.assignments.reconciling == 512

        # Restore relay & repair provider credentials -> drains 512 prior intents,
        # then admits & executes #513..#515 in exact stable order on Day 2!
        await asyncio.to_thread(_write_account, home)
        executed_day2: list[str] = []

        async def day2_handler(step, messages, tool_schemas, control):
            del step, messages, tool_schemas
            lease = await control.session_tree_turn.admit_attempt()
            try:
                executed_day2.append("run")
                yield StreamEvent(type=StreamEventType.MESSAGE_START)
                yield StreamEvent(
                    type=StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("day2 ok")]),
                    data={"usage": {"input_tokens": 5, "output_tokens": 5}, "stop_reason": "end_turn"},
                )
            finally:
                await lease.settle({"input_tokens": 5, "output_tokens": 5})

        resident.backend_owner._backend_builder = _make_backend_builder(day2_handler, [])
        await resident.flush_health()
        published: list[int] = []
        quiet_published = asyncio.Event()
        loop = asyncio.get_running_loop()
        write_health = resident_health.write_resident_health

        def count_health(home: Path, health: ResidentHealth) -> Path:
            reconciling = health.assignments["reconciling"]
            published.append(reconciling)
            path = write_health(home, health)
            if reconciling == 0:
                loop.call_soon_threadsafe(quiet_published.set)
            return path

        drain_write_counts: list[int] = []
        drain_terminal_records = resident._execution._drain_terminal_records

        async def observe_drain(ordered):
            before = len(published)
            progressed = await drain_terminal_records(ordered)
            if len(ordered) == 512 and progressed:
                drain_write_counts.append(len(published) - before)
            return progressed

        # test-contract: seam the 512-record batch has no public entry/exit signal
        monkeypatch.setattr(resident._execution, "_drain_terminal_records", observe_drain)
        monkeypatch.setattr(resident_health, "write_resident_health", count_health)
        outage_active = False
        started = loop.time()
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="drained 512 intents and ran Day 2 prefix")
        elapsed = loop.time() - started
        await await_or_fail(quiet_published.wait(), what="quiet health publication without flush")
        print(f"reconnect: {elapsed:.3f}s, drain writes={drain_write_counts}, quiet writes={published}")
        assert drain_write_counts == [0], "no durable health writes inside the 512-intent drain"
        assert published == [0], "publish exactly one final snapshot after the productive passes"

        h_after = resident.health()
        assert h_after.assignments["window_id"] == "2027-07-02"
        assert h_after.assignments["used"] == 3
        assert h_after.assignments["reconciling"] == 0
        assert len(executed_day2) == 3
        replies = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies) == 512
        assert [reply["in_reply_to"] for reply in replies] == pre_ids + new_ids[:2]
        assert [reply["id"] for reply in replies] == [
            resident_reply_id(aid) for aid in pre_ids + new_ids[:2]
        ]
    finally:
        await resident.close("done")
        await sender_client.aclose()


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "failure"),
    [
        (1, "accept-before"),
        (3, "accept-before"),
        (3, "accept-after"),
        (3, "done-replace"),
        (3, "done-rename"),
        (3, "retire-before"),
        (3, "retire-after"),
        (3, "cancel-done"),
        (34, "retire-before"),
    ],
)
async def test_reconnect_recovers_terminal_publication_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, failure: str,
) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, sid, pid, addr = await _create_resident_fixture_async(tmp_path)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender, _ = await _join_sender(wire)
    ids = [_hex_id(603 - n) for n in range(size)]  # inbox order, not ledger sort order
    prefix = ids[:min(32, size - 1)] if size > 1 else ids
    tail = ids[len(prefix):]
    outage = True
    block_tail = True
    attempts: list[str] = []
    reached = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    async def gated_handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/send"):
            aid = json.loads(request.content)["in_reply_to"]
            if outage:
                raise httpx.ConnectError("relay send outage")
            attempts.append(aid)
            if tail and aid == tail[0] and block_tail:
                raise httpx.ConnectError("relay accepted only the prefix")
        return await wire._handle(request)

    async def deliver(i: int) -> str:
        return await asyncio.to_thread(
            _publish_relay_inbox_message, home, pid, sid, addr,
            message_id=ids[i], created_at=f"2027-07-01T12:00:{i:02}Z",
        )

    wire.handler = gated_handle  # type: ignore[assignment]
    publish = session_tree_budget.atomic_publish_file
    publish_record = ProjectInbox._publish_record
    rename = os.rename

    def interrupt_budget(fd: int, filename: str, raw: bytes) -> None:
        rows = json.loads(raw)["resident_reconciliation"]
        accepted = {row["assignment_id"] for row in rows if row["state"] == "relay_accepted"}
        remaining = {row["assignment_id"] for row in rows}
        if (failure.startswith("accept") and accepted == set(prefix)) or (
            failure.startswith("retire") and remaining == set(tail)
        ):
            if failure.endswith("after"):
                publish(fd, filename, raw)
            raise OSError("lost resident at budget publication")
        publish(fd, filename, raw)

    def interrupt_done(inbox, fd, name, record, **kwargs):
        if record.get("done_at") and record["id"] == prefix[1]:
            if failure == "done-replace":
                raise OSError("lost resident replacing the second result")
            if failure == "cancel-done":
                loop.call_soon_threadsafe(reached.set)
                if not release.wait(hang_guard()):
                    raise RuntimeError("test did not release done publication")
        publish_record(inbox, fd, name, record, **kwargs)

    def interrupt_rename(src, dst, **kwargs):
        if dst == f"{prefix[1]}.json":
            raise OSError("lost resident moving the second result")
        rename(src, dst, **kwargs)

    try:
        for i in range(size):
            assert await deliver(i) == "imported"
        resident = await ResidentSession.open(home, sid, pid, relay_transport=wire, clock=clock)
        try:
            await await_or_fail(resident.wait_until_idle(), what="terminal replies queued under outage")
            assert resident.health().assignments["reconciling"] == size
            with monkeypatch.context() as fault:
                if failure.startswith(("accept", "retire")):
                    fault.setattr(session_tree_budget, "atomic_publish_file", interrupt_budget)
                elif failure == "done-rename":
                    fault.setattr(os, "rename", interrupt_rename)
                else:
                    # test-contract: durability interrupt a real record write, not the reconciliation result
                    fault.setattr(ProjectInbox, "_publish_record", interrupt_done)
                outage = False
                resident.wake_inbox()
                if failure == "cancel-done":
                    try:
                        await await_or_fail(reached.wait(), what="worker reached done publication")
                        async with asyncio.TaskGroup() as tasks:
                            closing = tasks.create_task(resident.close("shutdown"))
                            await asyncio.sleep(0)  # let close latch shutdown before release
                            # test-contract: durability shutdown must join the in-flight writer
                            assert not closing.done()
                            release.set()
                            await await_or_fail(closing, what="shutdown joins completion worker")
                    finally:
                        release.set()
                else:
                    await await_or_fail(resident.wait_until_idle(), what="publication interrupted")
                    outcome = await await_or_fail(resident.run(), what="resident fails closed")
                    assert outcome.exit_code == EXIT_STORAGE_OR_RUNTIME_ERROR
                    assert outcome.reason == (
                        "assignment_budget_unreadable" if failure.startswith(("accept", "retire"))
                        else "project_inbox_error"
                    )
            # The relay bridge retries a transport error once; a full chunk
            # retires before it gets as far as the next chunk's first send.
            assert attempts == [*prefix, *([tail[0]] * 2 if tail and size < 32 else [])]
            if failure != "cancel-done":
                rows = await resident.budget.resident_reconciliation()
                assert {row.assignment_id: row.state for row in rows} == {
                    **dict.fromkeys(tail, "reply_intent"),
                    **({} if failure == "retire-after" else dict.fromkeys(
                        prefix, "reply_intent" if failure == "accept-before" else "relay_accepted"
                    )),
                }
            done = (await asyncio.to_thread(_read_inbox_snapshot, home, pid))["done"]
            expected_done = (
                prefix if failure.startswith("retire") or failure == "cancel-done"
                else prefix[:1] if failure == "done-rename" else []
            )
            assert {row["id"] for row in done} == set(expected_done)
            assert await deliver(0) == "duplicate"
        finally:
            await resident.close("done")

        attempts.clear()
        block_tail = False
        reopened = await ResidentSession.open(home, sid, pid, relay_transport=wire, clock=clock)
        try:
            await await_or_fail(reopened.wait_until_idle(), what="batch recovered after restart")
            assert attempts == (ids if failure == "accept-before" else tail)
            assert not await reopened.budget.resident_reconciliation()
            assert [reply["id"] for reply in _sent_replies(wire.fake, _SENDER_ADDRESS)] == [
                resident_reply_id(aid) for aid in ids
            ]
            assert await deliver(0) == "duplicate"
        finally:
            await reopened.close("done")
    finally:
        await sender.aclose()


@pytest.mark.asyncio
async def test_concurrent_sender_replacement_never_widens_trust_and_budget_loss_exits_70(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)
    sender_a = f"ctrl/{_SENDER_PROJECT}/alpha"
    sender_b = f"ctrl/{_SENDER_PROJECT}/beta"
    sender_c = f"ctrl/{_SENDER_PROJECT}/gamma"
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path, senders=(sender_a,)
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    aid_a = _hex_id(701)
    aid_b = _hex_id(702)
    aid_c = _hex_id(703)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home, project_id, session_id, relay_address,
        message_id=aid_a, sender_address=sender_a, created_at="2027-07-01T12:00:01Z",
    )

    # Pre-reserve aid_a while sender_a was trusted, THEN replace senders (A -> B) before startup!
    def _reserve_then_replace() -> None:
        mgr = SessionManager(home, owner_surface="headless")
        opened = mgr.open(session_id)
        try:
            b = SessionTreeBudget(home, session_id, opened.store.execution_lease.epoch, clock=clock)
            asyncio.run(b.admit_assignments([aid_a]))
            mgr.set_relay_assignment_senders(opened.metadata, (sender_b,))
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_reserve_then_replace)
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home, project_id, session_id, relay_address,
        message_id=aid_b, sender_address=sender_b, created_at="2027-07-01T12:00:02Z",
    )
    await asyncio.to_thread(
        _publish_relay_inbox_message,
        home, project_id, session_id, relay_address,
        message_id=aid_c, sender_address=sender_c, created_at="2027-07-01T12:00:03Z",
    )

    ran_turns = 0

    async def handler(step, messages, tool_schemas, control):
        nonlocal ran_turns
        del step, messages, tool_schemas
        ran_turns += 1
        lease = await control.session_tree_turn.admit_attempt()
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("only beta")]),
                data={"usage": {"input_tokens": 5, "output_tokens": 5}, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle({"input_tokens": 5, "output_tokens": 5})

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handler, []),
        relay_transport=wire,
        clock=clock,
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="settled after sender replacement")
        # Only sender_b ran! Revoked sender_a and nonmember sender_c NEVER executed!
        assert ran_turns == 1
        assert aid_b in resident.loop.store.delivery_fold.completed_inbox_message_ids
        assert aid_a not in resident.loop.store.delivery_fold.completed_inbox_message_ids
        assert aid_c not in resident.loop.store.delivery_fold.completed_inbox_message_ids

        # Now delete budget file during live execution -> fails closed with exit 70!
        (home / "sessions" / session_id / "session_tree_budget.json").unlink()
        aid_b2 = _hex_id(704)
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home, project_id, session_id, relay_address,
            message_id=aid_b2, sender_address=sender_b, created_at="2027-07-01T12:00:04Z",
        )
        resident.wake_inbox()
        outcome = await await_or_fail(resident.run(), what="fail closed on missing budget")
        assert outcome.exit_code == EXIT_STORAGE_OR_RUNTIME_ERROR
        assert outcome.reason == "assignment_budget_unreadable"
        assert ran_turns == 1  # zero model calls when budget lost!
    finally:
        await resident.close("done")


@pytest.mark.asyncio
async def test_constrained_context_commits_only_staged_receipt_assignments(
    tmp_path: Path,
) -> None:
    from zeta.agent._delivery_notifications import _notification_message
    from zeta.project_inbox_sent.notifications import NEUTRAL_INBOX_TEXT

    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)

    observed_states: list[dict[str, str]] = []
    block_turn_id: str | None = None
    blocked_entered = asyncio.Event()

    async def handler(
        step: int,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        control: CompletionControl,
    ) -> AsyncIterator[StreamEvent]:
        del step, messages, tool_schemas
        recs = await resident.budget.resident_reconciliation()
        state_map = {row.assignment_id: row.state for row in recs}
        observed_states.append(state_map)
        lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
        usage = {"input_tokens": 10, "output_tokens": 5}
        try:
            if block_turn_id is not None and state_map.get(block_turn_id) == "started":
                blocked_entered.set()
                await asyncio.Future()
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("handled subset")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(usage)

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handler, []),
        relay_transport=wire,
        clock=clock,
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="initial empty idle")

        def _append_inbox_notification(aid: str) -> Any:
            store = resident.loop.store
            data = {
                "origin": "notification",
                "kind": "project_inbox",
                "project_id": project_id,
                "message_ids": [aid],
                "message_senders": [
                    {
                        "message_id": aid,
                        "sender": {"project": _SENDER_ADDRESS, "session": _SENDER_SESSION},
                    }
                ],
                "description": "project inbox",
                "status": "new",
                "text": NEUTRAL_INBOX_TEXT,
            }
            with store._append_lock():
                return store._snapshot_entry(store._append_row_unlocked("notification", data))

        # Part A: 3 pending reserved assignments in active inbox notifications, budget fits only 1.
        aid1, aid2, aid3 = _hex_id(801), _hex_id(802), _hex_id(803)
        for idx, aid in enumerate((aid1, aid2, aid3), start=1):
            await asyncio.to_thread(
                _publish_relay_inbox_message,
                home,
                project_id,
                session_id,
                relay_address,
                message_id=aid,
                created_at=f"2027-07-01T12:00:0{idx}Z",
            )
        await resident.budget.admit_assignments([aid1, aid2, aid3])
        entries = [_append_inbox_notification(aid) for aid in (aid1, aid2, aid3)]

        assembler = resident.loop.context_assembler
        one_tokens = assembler.estimate_messages((_notification_message([entries[0]], digest=True),))
        two_tokens = assembler.estimate_messages(
            (_notification_message(entries[:2], digest=True),)
        )
        assert one_tokens < two_tokens

        constrained_budget = (one_tokens + two_tokens) // 2
        assert one_tokens <= constrained_budget < two_tokens
        assembler._request_budget.notification_budget = lambda _limit: constrained_budget  # type: ignore[method-assign]

        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="all 3 constrained turns completed")

        assert observed_states == [
            {aid1: "started", aid2: "reserved", aid3: "reserved"},
            {aid2: "started", aid3: "reserved"},
            {aid3: "started"},
        ]
        assert _sent_replies(wire.fake, _SENDER_ADDRESS) == []
        assert resident.health().assignments["used"] == 3
        assert resident.health().assignments["reconciling"] == 0
        assert {aid1, aid2, aid3} <= resident.loop.store.delivery_fold.completed_inbox_message_ids

        # Part B: Cancel Turn 1 while aid5 is unselected -> only aid4 gets outcome_unknown, aid5 runs cleanly.
        observed_states.clear()
        aid4, aid5 = _hex_id(804), _hex_id(805)
        for idx, aid in enumerate((aid4, aid5), start=4):
            await asyncio.to_thread(
                _publish_relay_inbox_message,
                home,
                project_id,
                session_id,
                relay_address,
                message_id=aid,
                created_at=f"2027-07-01T12:00:0{idx}Z",
            )
        await resident.budget.admit_assignments([aid4, aid5])
        for aid in (aid4, aid5):
            _append_inbox_notification(aid)

        block_turn_id = aid4
        resident.wake_inbox()
        await await_or_fail(blocked_entered.wait(), what="aid4 started under constrained budget")
        assert observed_states == [{aid4: "started", aid5: "reserved"}]
        assert resident._notification_task is not None
        block_turn_id = None
        resident._notification_task.cancel()
        await await_or_fail(resident.wait_until_idle(), what="aid4 reconciled and aid5 completed")

        assert observed_states == [
            {aid4: "started", aid5: "reserved"},
            {aid5: "started"},
        ]
        replies = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies) == 1
        assert replies[0]["id"] == resident_reply_id(aid4)
        assert replies[0]["body"] == render_resident_reply_body("outcome_unknown", "2027-07-01")
        assert aid5 in resident.loop.store.delivery_fold.completed_inbox_message_ids
        assert aid4 not in resident.loop.store.delivery_fold.completed_inbox_message_ids
        assert resident.health().assignments["reconciling"] == 0

        # Part C: Zero notification budget defers cleanly without starting or sending outcome_unknown.
        observed_states.clear()
        constrained_budget = 0
        aid6 = _hex_id(806)
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid6,
            created_at="2027-07-01T12:00:09Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="zero-budget deferral reached idle")

        assert observed_states == []
        assert len(_sent_replies(wire.fake, _SENDER_ADDRESS)) == 1  # still only aid4 from Part B
        recs_after_defer = {
            row.assignment_id: row.state
            for row in await resident.budget.resident_reconciliation()
        }
        assert recs_after_defer == {aid6: "reserved"}
    finally:
        await resident.close("done")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_non_inbox_receipt_cannot_start_resident_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.agent._delivery_notifications import _notification_message

    home, _, sid, pid, address = await _create_resident_fixture_async(tmp_path)
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    aid = _hex_id(807)
    observed_states: list[dict[str, str]] = []
    backends: list[_ScriptedBackend] = []
    tool_calls = 0

    async def handler(step, messages, tool_schemas, control):
        del step, messages, tool_schemas
        observed_states.append({
            row.assignment_id: row.state for row in await resident.budget.resident_reconciliation()
        })
        lease = await control.session_tree_turn.admit_attempt()
        usage = {"input_tokens": 5, "output_tokens": 5}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("completed assignment")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(usage)

    resident = await ResidentSession.open(
        home, sid, pid, backend_builder=_make_backend_builder(handler, backends),
        relay_transport=wire, clock=_MutableClock(),
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="initial empty idle")
        store = resident.loop.store
        older = store.append_task_notification(task_id="old-task", command="old task", exit_code=1)
        assembler = resident.loop.context_assembler
        fit_older_only = assembler.estimate_messages((_notification_message([older], digest=True),))
        staged: list[tuple[str, ...]] = []
        original_barrier = resident._execution._admit_dispatch_barrier
        original_execute = resident.loop.tool_registry.execute

        async def observe_barrier(prepared, flow, state):
            staged.append(tuple(prepared.notification_ids))
            return await original_barrier(prepared, flow, state)

        async def observe_tool(*args, **kwargs):
            nonlocal tool_calls
            tool_calls += 1
            return await original_execute(*args, **kwargs)

        # test-contract: seam observe exact selected receipt without replacing the barrier.
        monkeypatch.setattr(resident._execution, "_admit_dispatch_barrier", observe_barrier)
        monkeypatch.setattr(resident.loop.tool_registry, "execute", observe_tool)
        with monkeypatch.context() as constrained:
            constrained.setattr(
                assembler._request_budget, "notification_budget", lambda _limit: fit_older_only
            )
            await asyncio.to_thread(
                _publish_relay_inbox_message, home, pid, sid, address, message_id=aid
            )
            resident.wake_inbox()
            await await_or_fail(resident.wait_until_idle(), what="older receipt selected")
            resident.wake_inbox()
            await await_or_fail(resident.wait_until_idle(), what="unchanged older receipt stays idle")
            assert staged == [(older.id,)]
            assert resident.backend_owner.dispatch_count == 0  # No assignment was in the receipt.
            # test-contract: seam count actual backend and tool calls in the staged-only turn.
            assert sum(backend.call_count for backend in backends) == tool_calls == 0
            rows = await resident.budget.resident_reconciliation()
            assert [(row.assignment_id, row.state) for row in rows] == [(aid, "reserved")]

        await store.record_agent_notification_delivery_async(older.id, acknowledged=True)
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="assignment receipt selected")
        assert observed_states == [{aid: "started"}]
        assert resident.backend_owner.dispatch_count == 1
        assert aid in store.delivery_fold.completed_inbox_message_ids
    finally:
        await resident.close("done")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fault", "seam", "record_at_stop", "setup"),
    [
        pytest.param(None, None, None, None, id="success"),
        pytest.param("cancel", "validate", "reserved", None, id="cancel-validation"),
        pytest.param("cancel", "finish_done", "reserved", "done", id="cancel-completed-cleanup"),
        pytest.param("cancel", "ack_matching", "reserved", "blocked", id="cancel-blocked-ack"),
        pytest.param("cancel", "ack_matching", "reserved", "revoked", id="cancel-revoked-ack"),
        pytest.param("cancel", "ack_entries", None, "done", id="cancel-completed-ack"),
        pytest.param("cancel", "integrity", "reserved", None, id="cancel-integrity-check"),
        pytest.param("cancel", "start", "reserved", None, id="cancel-before-start-commit"),
        pytest.param("cancel_after", "start", "started", None, id="cancel-after-start-commit"),
        pytest.param("fail", "admit", None, None, id="fail-admission-commit"),
        pytest.param("fail", "publish", "reserved", None, id="fail-notification-publication"),
        pytest.param("fail", "stage", "reserved", None, id="fail-receipt-staging"),
        pytest.param("fail", "start", "reserved", None, id="fail-start-commit"),
    ],
)
async def test_resident_dispatch_barrier_restart_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str | None,
    seam: str | None,
    record_at_stop: str | None,
    setup: str | None,
) -> None:
    home, _, sid, pid, address = await _create_resident_fixture_async(tmp_path)
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)
    await sender_client.aclose()
    aid = _hex_id(808)
    backends: list[_ScriptedBackend] = []
    clock = _MutableClock()

    async def handler(step, messages, tool_schemas, control):
        del step, messages, tool_schemas
        lease = await control.session_tree_turn.admit_attempt()
        usage = {"input_tokens": 5, "output_tokens": 5}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("completed assignment")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(usage)

    async def open_resident() -> ResidentSession:
        return await ResidentSession.open(
            home, sid, pid, backend_builder=_make_backend_builder(handler, backends),
            relay_transport=wire, clock=clock,
        )

    async def publish_input() -> Literal["imported", "duplicate"]:
        return await asyncio.to_thread(
            _publish_relay_inbox_message, home, pid, sid, address, message_id=aid
        )

    resident = await open_resident()
    reached = asyncio.Event()
    release = asyncio.Event()
    canceled = asyncio.Event()
    try:
        await await_or_fail(resident.wait_until_idle(), what="initial empty idle")
        owner = resident._execution
        if setup == "done":
            validate = owner._validate_barrier_candidates

            def complete_inbox_after_staging() -> None:
                registry = ProjectRegistry(home / "projects")
                try:
                    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
                    inbox.claim(pid, aid, sid)
                    inbox.done_with_outcome(pid, aid, sid, "completed", reply=None)
                finally:
                    registry._storage_lease.close()

            async def validate_done(ids):
                await asyncio.to_thread(complete_inbox_after_staging)
                return await validate(ids)

            # test-contract: seam make inbox completion land after selection.
            monkeypatch.setattr(owner, "_validate_barrier_candidates", validate_done)
        elif setup in {"blocked", "revoked"}:
            # Revoke at validation, or later at the locked authority proof.
            name = (
                "_validate_barrier_candidates" if setup == "blocked"
                else "_commit_started_with_authority_proof"
            )
            original = getattr(owner, name)

            async def revoke_then_check(*args):
                await resident.loop.set_relay_assignment_senders((f"ctrl/{_SENDER_PROJECT}/replacement",))
                return await original(*args)

            monkeypatch.setattr(owner, name, revoke_then_check)

        if seam is not None:
            target, method = {
                "validate": (owner, "_validate_barrier_candidates"),
                "finish_done": (owner, "_finish_already_done_barrier_ids"),
                "ack_matching": (owner, "_ack_matching_entries"),
                "ack_entries": (owner, "_ack_notification_entries"),
                "integrity": (resident, "verify_budget_integrity"),
                "start": (resident.budget, "mark_assignments_started"),
                "admit": (resident.budget, "admit_assignments"),
                "publish": (resident.loop.store, "commit_delivery_input"),
                "stage": (resident.loop.store, "stage_delivery_request"),
            }[seam]
            operation = getattr(target, method)

            async def inject_fault(*args, **kwargs):
                if seam == "integrity" and asyncio.current_task() is not resident._notification_task:
                    # Leave the earlier preflight check and the test's reads alone.
                    return await operation(*args, **kwargs)
                if fault == "cancel_after":
                    await operation(*args, **kwargs)
                reached.set()
                if fault == "fail":
                    raise OSError(f"injected {seam} write failure")
                try:
                    await asyncio.wait_for(release.wait(), timeout=hang_guard())
                except asyncio.CancelledError:
                    canceled.set()
                    raise

            monkeypatch.setattr(target, method, inject_fault)

        assert await publish_input() == "imported"
        resident.wake_inbox()
        if fault in {"cancel", "cancel_after"}:
            await await_or_fail(reached.wait(), what=f"reached {seam} before shutdown")
        else:
            await await_or_fail(resident.wait_until_idle(), what="resident settled success or failure")
            if fault == "fail":
                assert reached.is_set(), seam
        assert resident.backend_owner.dispatch_count == (1 if fault is None else 0)
        rows = await resident.budget.resident_reconciliation()
        assert [(row.assignment_id, row.state) for row in rows] == (
            [] if record_at_stop is None else [(aid, record_at_stop)]
        )
        assert _sent_replies(wire.fake, _SENDER_ADDRESS) == []
    finally:
        try:
            await await_or_fail(resident.close("sigterm"), what="drain interrupted resident")
        finally:
            release.set()
    if fault in {"cancel", "cancel_after"}:
        assert canceled.is_set(), seam

    reopened = await open_resident()
    try:
        if setup in {"blocked", "revoked"}:
            await reopened.loop.set_relay_assignment_senders((_SENDER_ADDRESS,))
        reopened.wake_inbox()
        await await_or_fail(reopened.wait_until_idle(), what="resident restarted")
        dispatches = 0 if setup == "done" or record_at_stop == "started" else 1
        # test-contract: seam count backend calls across both resident lifetimes.
        assert sum(backend.call_count for backend in backends) == dispatches
        assert reopened.health().assignments["used"] == 1
        assert await reopened.budget.resident_reconciliation() == ()
        if record_at_stop == "started":
            (reply,) = _sent_replies(wire.fake, _SENDER_ADDRESS)
            assert reply["id"] == resident_reply_id(aid)
            assert reply["body"] == render_resident_reply_body("outcome_unknown", "2027-07-01")
        else:
            assert _sent_replies(wire.fake, _SENDER_ADDRESS) == []
        if dispatches:
            assert aid in reopened.loop.store.delivery_fold.completed_inbox_message_ids

        # Re-import the exact same message and check both work and charge are unchanged.
        assert await publish_input() == "duplicate"
        reopened.wake_inbox()
        await await_or_fail(reopened.wait_until_idle(), what="duplicate input settled")
        # test-contract: seam count backend calls across both resident lifetimes.
        assert sum(backend.call_count for backend in backends) == dispatches
        assert reopened.health().assignments["used"] == 1
        assert await reopened.budget.resident_reconciliation() == ()
    finally:
        await reopened.close("done")


@pytest.mark.asyncio
async def test_forced_interleaving_sender_replacement_after_publication_blocks_execution(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)
    sender_a = f"ctrl/{_SENDER_PROJECT}/alpha"
    sender_b = f"ctrl/{_SENDER_PROJECT}/beta"
    sender_c = f"ctrl/{_SENDER_PROJECT}/gamma"
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path, senders=(sender_a,)
    )
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)

    model_calls = 0
    tool_calls = 0

    async def handler(
        step: int,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        control: CompletionControl,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal model_calls
        del step, messages, tool_schemas
        model_calls += 1
        lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
        usage = {"input_tokens": 10, "output_tokens": 5}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("authorized only")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(usage)

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handler, []),
        relay_transport=wire,
        clock=clock,
    )
    release_after_a = asyncio.Event()
    release_lock_b = asyncio.Event()
    try:
        await await_or_fail(resident.wait_until_idle(), what="initial empty idle")

        orig_execute = resident.loop.tool_registry.execute

        async def spy_execute(*args: Any, **kwargs: Any) -> Any:
            nonlocal tool_calls
            tool_calls += 1
            return await orig_execute(*args, **kwargs)

        resident.loop.tool_registry.execute = spy_execute  # type: ignore[method-assign]

        # Interleaving 1: pause immediately after notification publication, replace sender A -> B,
        # release barrier, prove zero model/tool execution and zero reserved -> started transition.
        published_after_a = asyncio.Event()
        orig_publish = resident._execution._publish_reserved_notification

        async def paused_publish(aid: str, state: Any) -> None:
            await orig_publish(aid, state)
            if aid == aid_a:
                published_after_a.set()
                await asyncio.wait_for(release_after_a.wait(), timeout=hang_guard())

        resident._execution._publish_reserved_notification = paused_publish  # type: ignore[method-assign]

        aid_a = _hex_id(901)
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_a,
            sender_address=sender_a,
            created_at="2027-07-01T12:00:01Z",
        )
        resident.wake_inbox()
        await await_or_fail(published_after_a.wait(), what="aid_a notification published")

        # Notification is durably published, assignment is still reserved before barrier.
        assert any(
            aid_a in entry.data.get("message_ids", ())
            for entry in resident.loop.store.agent_notifications()
        )
        recs_before = {
            row.assignment_id: row.state
            for row in await resident.budget.resident_reconciliation()
        }
        assert recs_before == {aid_a: "reserved"}
        assert model_calls == 0

        # Replace authorized sender while paused after publication.
        await resident.loop.set_relay_assignment_senders((sender_b,))
        release_after_a.set()
        await await_or_fail(
            resident.wait_until_idle(), what="idle after post-publication sender replacement"
        )

        assert model_calls == 0
        assert tool_calls == 0
        assert resident.backend_owner.dispatch_count == 0
        assert resident.loop.store.agent_notifications() == []
        assert aid_a not in resident.loop.store.delivery_fold.completed_inbox_message_ids
        recs_after_a = {
            row.assignment_id: row.state
            for row in await resident.budget.resident_reconciliation()
        }
        assert recs_after_a == {aid_a: "reserved"}
        assert _sent_replies(wire.fake, sender_a) == []

        # Interleaving 2: pause right before locked barrier commit (after staging and initial check),
        # replace sender B -> C, release, prove locked metadata proof blocks reserved -> started.
        resident._execution._publish_reserved_notification = orig_publish  # type: ignore[method-assign]
        before_lock_b = asyncio.Event()
        orig_commit = resident._execution._commit_started_with_authority_proof

        async def paused_commit(starting_ids: tuple[str, ...], states: Any) -> tuple[bool, tuple[str, ...]]:
            if aid_b in starting_ids:
                before_lock_b.set()
                await asyncio.wait_for(release_lock_b.wait(), timeout=hang_guard())
            return await orig_commit(starting_ids, states)

        resident._execution._commit_started_with_authority_proof = paused_commit  # type: ignore[method-assign]

        aid_b = _hex_id(902)
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_b,
            sender_address=sender_b,
            created_at="2027-07-01T12:00:02Z",
        )
        resident.wake_inbox()
        await await_or_fail(before_lock_b.wait(), what="aid_b reached final barrier seam")

        await resident.loop.set_relay_assignment_senders((sender_c,))
        release_lock_b.set()
        await await_or_fail(
            resident.wait_until_idle(), what="idle after barrier-seam sender replacement"
        )

        assert model_calls == 0
        assert tool_calls == 0
        assert resident.backend_owner.dispatch_count == 0
        assert resident.loop.store.agent_notifications() == []
        assert aid_b not in resident.loop.store.delivery_fold.completed_inbox_message_ids
        recs_after_b = {
            row.assignment_id: row.state
            for row in await resident.budget.resident_reconciliation()
        }
        assert recs_after_b == {aid_a: "reserved", aid_b: "reserved"}
        assert _sent_replies(wire.fake, sender_b) == []

        # Authorized sender_c executes cleanly while revoked aid_a and aid_b never execute.
        resident._execution._commit_started_with_authority_proof = orig_commit  # type: ignore[method-assign]
        aid_c = _hex_id(903)
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_c,
            sender_address=sender_c,
            created_at="2027-07-01T12:00:03Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="authorized sender_c executed")

        assert model_calls == 1
        assert tool_calls == 0
        assert aid_c in resident.loop.store.delivery_fold.completed_inbox_message_ids
        assert aid_a not in resident.loop.store.delivery_fold.completed_inbox_message_ids
        assert aid_b not in resident.loop.store.delivery_fold.completed_inbox_message_ids

        # Reauthorize the same reserved assignment, without changing model or account.
        await resident.loop.set_relay_assignment_senders((sender_b,))
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="reauthorized aid_b settled")
        assert aid_b in resident.loop.store.delivery_fold.completed_inbox_message_ids, (
            "reauthorized reservation did not dispatch"
        )
        assert model_calls == 2
        assert aid_a not in resident.loop.store.delivery_fold.completed_inbox_message_ids
    finally:
        release_after_a.set()
        release_lock_b.set()
        await await_or_fail(resident.close("done"), what="drain sender replacement turn")


@pytest.mark.asyncio
@pytest.mark.parametrize("backlog", ["fleet-only", "inbox", "registered-completion"])
async def test_fleet_dispatch_survives_inbox_io(tmp_path, monkeypatch, backlog):
    from tests.test_notification_context_registry import TASK, _register, _task_catalog
    from zeta.attention_forks import create_discussion_fork_async
    from zeta.attention_records import AttentionStore
    from zeta.core.context import ContextAssembler
    from zeta.core.store.notification_context import claimed_event
    from zeta.fleet.provenance import FleetIngress, FleetSendRequest
    from zeta.fleet.spool import accept_fleet_send
    from zeta.resident import _execution
    from zeta.runtime.loop import fleet_delivery
    from zeta.storage_format import WRITER_EPOCH

    mixed = backlog != "fleet-only"
    registered = backlog == "registered-completion"

    home, _, sid, project_id, relay_address = await _create_resident_fixture_async(tmp_path)
    await asyncio.to_thread(_write_account, home)
    # test-contract: seam shorten the polling clock while keeping spool admission real.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 0.01)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)
    aid = _hex_id(921)
    calls = []
    scanned = asyncio.Event()
    staged = asyncio.Event()
    run_pass = asyncio.Event()
    release_barrier = asyncio.Event()
    frozen = []
    original_sources = []
    owner_loop = asyncio.get_running_loop()

    def fail_scan(*_args):
        owner_loop.call_soon_threadsafe(scanned.set)
        raise OSError("project inbox unavailable")

    async def handle_complete(step, messages, _tools, control):
        assert step == 1
        notices = [msg for msg in messages if msg.metadata.get("zeta_event") == "agent_notifications"]
        bodies = notices[-1].metadata["notifications"]
        if not calls:
            assert len(notices) == 1, "fleet fallback included unvalidated inbox context"
        state = {row.assignment_id: row.state for row in await resident.budget.resident_reconciliation()}
        calls.append((bodies, state, claimed_event(notices[-1])))
        lease = await control.session_tree_turn.admit_attempt()
        usage = {"input_tokens": 12, "output_tokens": 3}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("noted")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(usage)

    backends = []
    async def open_resident():
        return await ResidentSession.open(
            home, sid, project_id, backend_builder=_make_backend_builder(handle_complete, backends),
            relay_transport=wire, clock=_MutableClock(_DAY_1),
        )

    resident = await open_resident()
    original_scan = _execution._scan_new_trusted_assignments_sync
    original_inspect = _execution._inspect_inbox_records_sync
    try:
        await await_or_fail(resident.wait_until_idle(), what="initial empty idle")
        if mixed:
            run_once = resident._execution._run_pass

            async def gated_pass():
                await await_or_fail(run_pass.wait(), what="mixed backlog ready")
                return await run_once()

            async def park_before_dispatch(prepared, flow, _state):
                frozen.extend(
                    entry.data["kind"] for entry in flow.active_publications.notifications
                    if entry.id in prepared.notification_ids
                )
                (batch,) = resident.loop.store.delivery_fold.staged_notification_batches.newest_first
                original_sources.append(batch.source)
                assert (claimed_event(batch.message) is not None) == registered
                staged.set()
                await await_or_fail(release_barrier.wait(), what="stop before dispatch")
                return False

            # test-contract: seam pause the worker until all input is durable, then stop at the
            # pre-dispatch boundary without making an assignment start or a provider call.
            monkeypatch.setattr(resident._execution, "_run_pass", gated_pass)  # test-contract: seam gate scheduling
            monkeypatch.setattr(resident._execution, "_admit_dispatch_barrier", park_before_dispatch)  # test-contract: seam park after staging
        else:
            # test-contract: seam fail inbox I/O, not the production dispatch barrier.
            monkeypatch.setattr(_execution, "_scan_new_trusted_assignments_sync", fail_scan)
        if mixed:
            await asyncio.to_thread(
                _publish_relay_inbox_message, home, project_id, sid, relay_address, message_id=aid,
            )
            state = await asyncio.to_thread(
                _execution._inspect_inbox_record_sync, resident._execution._inbox(), project_id, aid,
            )
            assert state is not None and state.trusted
            await resident.budget.admit_assignments([aid])
            # test-contract: seam seed the real durable notification from a prior pass.
            await resident._execution._publish_reserved_notification(aid, state)
        if registered:
            store = resident.loop.store
            await asyncio.to_thread(_task_catalog, store, [TASK])
            registration = await _register(store)
            assert isinstance(registration, dict) and registration["accepted"]
            store.append_task_notification(task_id=TASK, command="true", exit_code=0)
        assignments_before_fleet = resident.health().assignments["used"]
        request = FleetSendRequest.from_wire({
            "target": resident.loop.fleet_presence.address.to_wire(),
            "operation_id": "resident-fleet-io", "text": "status only",
        })
        receipt = await asyncio.to_thread(accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER)
        async with asyncio.timeout(hang_guard(20)):
            while not resident.loop.store.delivery_fold.fleet_notifications.get(receipt.event_id):
                await asyncio.sleep(0)
        run_pass.set()
        if mixed:
            resident.wake_inbox()
            await await_or_fail(staged.wait(), what="original receipt persisted before inbox failure")
            assert resident.backend_owner.dispatch_count == 0
            await await_or_fail(resident.close("sigterm"), what="restart after durable staging")
            execution_type = type(resident._execution)
            original_pass = execution_type._run_pass
            retry = asyncio.Event()

            async def gated_retry(execution):
                await await_or_fail(retry.wait(), what="runtime inbox fault installed")
                return await original_pass(execution)

            # test-contract: seam let startup reconcile, then fail runtime inbox reads before the retry.
            with monkeypatch.context() as startup:
                startup.setattr(execution_type, "_run_pass", gated_retry)  # test-contract: seam hold retry until fault installed
                try:
                    resident = await open_resident()
                    # test-contract: seam inject I/O errors after the real startup.
                    monkeypatch.setattr(_execution, "_scan_new_trusted_assignments_sync", fail_scan)
                    # test-contract: seam inject the same fault during reservation reconciliation.
                    monkeypatch.setattr(_execution, "_inspect_inbox_records_sync", fail_scan)
                finally:
                    retry.set()
            assert await asyncio.to_thread(
                accept_fleet_send, home, request, ingress=FleetIngress.FLEET_CONTROLLER,
            ) == receipt
        scanned.clear()
        resident.wake_inbox()
        await await_or_fail(scanned.wait(), what="degraded inbox scan")
        await await_or_fail(resident.wait_until_idle(), what="resident settled after scan")
        assert resident.backend_owner.dispatch_count == 1, "inbox I/O blocked independent fleet dispatch"
        ((fleet,), fleet_state, fleet_context), = calls
        assert fleet_context is None
        assert fleet["event_id"] == receipt.event_id
        assert fleet["fleet"]["authority"] == "information"
        assert fleet_state == ({aid: "reserved"} if mixed else {})
        assert resident.health().assignments["used"] == assignments_before_fleet
        pending = resident.loop.store.agent_notifications()
        expected_pending = {"project_inbox"} if mixed else set()
        if registered:
            expected_pending.add("task_exited")
        assert {entry.data["kind"] for entry in pending} == expected_pending
        if mixed:
            # test-contract: seam restore real inbox reads for recovery.
            monkeypatch.setattr(_execution, "_scan_new_trusted_assignments_sync", original_scan)
            # test-contract: seam restore reservation reconciliation reads.
            monkeypatch.setattr(_execution, "_inspect_inbox_records_sync", original_inspect)
            resident.wake_inbox()
            await await_or_fail(resident.wait_until_idle(), what="assignment recovered behind the barrier")
            assert resident.backend_owner.dispatch_count == 2, "staged context stranded the restored assignment"
            assignments, assignment_state, assignment_context = calls[1]
            assert {body["kind"] for body in assignments} == expected_pending
            assert (assignment_context is not None) == registered, "restored inbox lost its frozen registered context"
            assert assignment_state == {aid: "started"}
            assert aid in resident.loop.store.delivery_fold.completed_inbox_message_ids
            assert not resident.loop.store.agent_notifications()
            store = resident.loop.store

            async def assert_one_historical_fleet(history_store):
                messages = await ContextAssembler(history_store, token_budget=10_000).assemble()
                event_ids = [
                    body.get("event_id") for message in messages
                    if message.metadata.get("zeta_event") == "agent_notifications"
                    for body in message.metadata["notifications"]
                ]
                assert event_ids.count(receipt.event_id) == 1, "a staged fleet event replayed twice"

            await assert_one_historical_fleet(store)
            assert set(frozen) == expected_pending, "original stage mixed fleet with nonfleet input"
            refs = store.resident_refs()
            rows = await asyncio.to_thread(lambda: tuple(store.stream_rows(refs)))
            nonfleet_sources = [
                (entry.id, entry.seq) for entry in rows
                if entry.type == "message" and any(
                    body["kind"] == "project_inbox"
                    for body in entry.data["message"].get("metadata", {}).get("notifications", [])
                )
            ]
            assert nonfleet_sources == original_sources, "restored inbox replaced its staged receipt"
            anchor = await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("Need a choice")]))
            record = await asyncio.to_thread(
                AttentionStore(store.session_dir, writer_epoch=WRITER_EPOCH).request,
                session_id=sid, project_id=project_id, entry_id=anchor.id, entry_seq=anchor.seq,
                title="Pick one", why="Decide how to continue",
            )
            fork_id = await create_discussion_fork_async(home, sid, record.id)
            manager = await asyncio.to_thread(SessionManager, home)
            try:
                fork = await asyncio.to_thread(manager.open, fork_id)
                try:
                    await assert_one_historical_fleet(fork.store)
                    assert not fork.store.agent_notifications()
                finally:
                    await asyncio.to_thread(fork.store.close)
            finally:
                await asyncio.to_thread(manager._storage_lease.close)
                if manager.project_registry is not None:
                    await asyncio.to_thread(manager.project_registry._storage_lease.close)
    finally:
        run_pass.set()
        release_barrier.set()
        await resident.close("sigterm")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_resident_inbox_failed_wake_does_not_spin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, _, sid, project, relay = await _create_resident_fixture_async(tmp_path)
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    old, new = _hex_id(101), _hex_id(102)
    dispatched: list[tuple[str, ...]] = []

    async def complete(step, messages, schemas, control):
        del step, schemas
        notifications = next(
            (m.metadata["notifications"] for m in reversed(messages) if "notifications" in m.metadata), [],
        )
        dispatched.append(tuple(
            mid for item in notifications if item["kind"] == "project_inbox" for mid in item["message_ids"]
        ))
        lease = await control.session_tree_turn.admit_attempt()
        usage = {"input_tokens": 5, "output_tokens": 5}
        try:
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(
                MessageRole.ASSISTANT, [TextContent("handled")],
            ), data={"usage": usage, "stop_reason": "end_turn"})
        finally:
            await lease.settle(usage)

    resident = await ResidentSession.open(
        home, sid, project, backend_builder=_make_backend_builder(complete, []),
        relay_transport=wire, clock=_MutableClock(),
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="initial resident idle")
        store = resident.loop.store
        barrier = resident._execution._admit_dispatch_barrier
        block = True

        async def cancel_before_admission(prepared, flow, state):
            if block:
                raise asyncio.CancelledError
            return await barrier(prepared, flow, state)

        # test-contract: seam cancel the wake before the assignment is started.
        monkeypatch.setattr(resident._execution, "_admit_dispatch_barrier", cancel_before_admission)

        async def scan() -> None:
            resident.wake_inbox()
            await await_or_fail(resident.wait_until_idle(), what="resident inbox scan settles")

        async def publish(mid: str, at: str) -> None:
            assert await asyncio.to_thread(
                _publish_relay_inbox_message, home, project, sid, relay,
                message_id=mid, created_at=at,
            ) == "imported"
            await scan()

        await publish(old, "2027-07-01T12:00:01Z")
        await scan()
        await scan()
        assert sum(
            ref.type == "warning" and store.entry(ref).data.get("kind") == "wake_start"
            for ref in store.resident_refs()
        ) == 1, "unchanged resident assignment retried before admission"
        assert dispatched == []
        assert old not in store.delivery_fold.completed_inbox_message_ids

        block = False
        await publish(new, "2027-07-01T12:00:02Z")
        # The changed receipt can release the older reservation too. Count
        # each actual assignment once, before checking the unchanged rescan.
        assert sorted(dispatched) == [(old,), (new,)]
        assert store.delivery_fold.completed_inbox_message_ids == {old, new}
        await scan()
        assert len(dispatched) == 2, "resident rescan dispatched another provider turn"
    finally:
        await resident.close("test_done")
