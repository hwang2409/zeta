"""ZETA-621: the typed provider cause on resident terminal relay replies (wire, storage, peers)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.support.fake_relay import FakeRelay
from tests.support.owned import await_or_fail
from tests.test_resident_lifecycle import (
    _create_resident_fixture_async,
    _enroll_relay,
    _RelayWire,
)
from zeta.accounts import AccountLockBusyError, AccountUnavailableError
from zeta.accounts.exhaustion import SubscriptionLimit
from zeta.accounts.store import AccountId
from zeta.core.session_tree_budget._resident import (
    RelayEnvelope,
    ResidentReconciliation,
    _build_reply_intent_row,
    validate_reconciliation_record,
)
from zeta.oauth import CredentialReadError, ProviderLoginRequiredError
from zeta.project_inbox import InboxError, ProjectInbox, validate_inbox_record
from zeta.project_registry import ProjectRegistry
from zeta.protocol.terminal_error import (
    ProviderCause,
    provider_cause,
    read_provider_cause,
)
from zeta.protocol.types import ErrorInfo
from zeta.providers.anthropic_errors import AnthropicAuthError
from zeta.relay.bridge import RelayBridge
from zeta.relay.client import RelayError
from zeta.relay.message import resident_reply_id
from zeta.resident.backend import provider_failure_cause

LOGGED_OUT = {"code": "logged_out"}
AID = "a" * 32
REPLY_ID = resident_reply_id(AID)


def test_read_provider_cause_accepts_only_the_closed_shape() -> None:
    assert read_provider_cause({"code": "logged_out"}) == ProviderCause("logged_out")
    reset = {"code": "usage_limit", "resets_at": "2027-07-01T12:00:01Z"}
    assert read_provider_cause(reset) == ProviderCause("usage_limit", "2027-07-01T12:00:01Z")
    for bad in (
        None, "logged_out", {}, {"code": "quota"}, {"code": "logged_out", "extra": 1},
        {"code": "logged_out", "resets_at": "2027-07-01T12:00:01Z"},
        {"code": "usage_limit", "resets_at": "2027-07-01T12:00:01.5Z"},
        {"code": "usage_limit", "resets_at": "2027-13-01T12:00:01Z"}, {"code": 1},
    ):
        assert read_provider_cause(bad) is None, bad


@pytest.mark.parametrize(("error", "expected"), [
    pytest.param(ProviderLoginRequiredError("log in"), LOGGED_OUT, id="login-required"),
    pytest.param(AccountUnavailableError("credentials missing"), LOGGED_OUT, id="account-unavailable"),
    pytest.param(AnthropicAuthError("refused", status_code=401), LOGGED_OUT, id="auth-401"),
    pytest.param(AnthropicAuthError("no credentials"), LOGGED_OUT, id="auth-missing"),
    pytest.param(AccountLockBusyError(), {"code": "provider_error"}, id="lock-busy"),
    pytest.param(CredentialReadError("unreadable"), {"code": "provider_error"}, id="credential-io"),
    pytest.param(httpx.ConnectError("down"), {"code": "provider_error"}, id="transport"),
    pytest.param(RuntimeError("malformed provider response"), {"code": "provider_error"}, id="unknown"),
    pytest.param(ErrorInfo("auth_error", "x", status_code=401, provider_error=True), LOGGED_OUT, id="turn-401"),
    pytest.param(ErrorInfo("server_error", "x", status_code=503, provider_error=True),
                 {"code": "provider_error"}, id="turn-5xx"),
    pytest.param(ErrorInfo("model_not_found", "x", provider_error=True), {"code": "provider_error"}, id="model"),
    # the runtime's local listing refusal (feature/model-registry) is no provider response but still a provider cause
    pytest.param(ErrorInfo("model_not_found", "x"), {"code": "provider_error"}, id="local-model-refusal"),
    pytest.param(ErrorInfo("subscription_limit", "x", provider_error=True), {"code": "usage_limit"}, id="limit"),
    pytest.param(ErrorInfo("harness_error", "x"), None, id="harness"),
])
def test_provider_failure_cause_uses_typed_facts_only(error: Any, expected: dict | None) -> None:
    cause = provider_failure_cause(error)
    assert (None if cause is None else cause.to_wire()) == expected


def test_auth_error_from_credential_io_is_provider_error() -> None:
    error = AnthropicAuthError("credentials could not be read")
    error.__cause__ = OSError("disk")
    assert provider_failure_cause(error) == ProviderCause("provider_error")


def test_usage_limit_keeps_only_a_real_provider_reset_rounded_up() -> None:
    reset = datetime(2027, 7, 1, 12, 0, 0, 250_000, tzinfo=UTC)
    error = RuntimeError("limited")
    error.subscription_limit = SubscriptionLimit(AccountId("codex", "work"), reset, 300)  # type: ignore[attr-defined]
    assert provider_failure_cause(error) == ProviderCause("usage_limit", "2027-07-01T12:00:01Z")
    info = ErrorInfo("subscription_limit", "x", provider_error=True)
    assert provider_failure_cause(info, resets_at=reset).to_wire() == {  # type: ignore[union-attr]
        "code": "usage_limit", "resets_at": "2027-07-01T12:00:01Z",
    }


def _row(reason: str, cause: ProviderCause | None, *, to: str = "ctrl/p_x/lead", title: str = "t") -> dict:
    envelope = RelayEnvelope(to=to, in_reply_to=AID, title=title, cause=cause)
    return _build_reply_intent_row(AID, reason, envelope, "2027-07-01T12:00:00.000000Z", "2027-07-01")  # type: ignore[arg-type]


def test_reconciliation_row_stores_cause_only_for_provider_replies() -> None:
    def check(row: dict) -> dict:
        return validate_reconciliation_record(row, "2027-07-01", lambda v: isinstance(v, str))

    row = check(_row("provider_unavailable", ProviderCause("logged_out")))
    assert row["cause"] == LOGGED_OUT
    intent = ResidentReconciliation.from_stored(row).reply_intent()
    assert intent is not None and intent.cause == ProviderCause("logged_out")
    assert "cause" not in _row("token_limit", ProviderCause("logged_out")), "budget refusals never carry a cause"
    for bad in ({**_row("token_limit", None), "cause": LOGGED_OUT},
                {**_row("outcome_unknown", None), "cause": {"code": "quota"}}):
        with pytest.raises(ValueError, match="cause"):
            check(bad)
    # Worst case: longest address, all provenance, longest title, a cause with a reset.
    worst = _row(
        "outcome_unknown", provider_cause("usage_limit", datetime(2027, 7, 1, tzinfo=UTC)),
        to="a" * 32 + "/" + "p" * 128 + "/" + "n" * 32, title="Resident assignment outcome unknown",
    )
    worst.update(reserved_at="2027-07-01T12:00:00.000000Z", started_at="2027-07-01T12:00:00.000000Z")
    assert len(json.dumps(worst, separators=(",", ":"))) <= 768
    check(worst)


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


async def _host(tmp_path: Path, wire: _RelayWire, *, epoch: int | None = None, machine: str = "ctrl"):
    kwargs = {} if epoch is None else {"epoch": epoch}
    home, _, sid, pid, address = await _create_resident_fixture_async(
        tmp_path, relay_machine=machine, relay_name="lead", senders=(), with_v3_budget=False, **kwargs,
    )
    await _enroll_relay(home, wire, machine=machine)
    registry = ProjectRegistry(home / "projects")
    inbox = _SignalInbox(registry, sessions_root=home / "sessions")
    bridge = RelayBridge(
        home, inbox, project_id=pid, session_id=sid,
        notice=lambda _n: None, transport=wire,
    )
    assert await bridge.join("lead") == address
    return bridge, registry, inbox, pid, address, inbox.imported


@pytest.mark.asyncio
async def test_bridge_retries_the_other_exact_form_once_on_id_conflict(tmp_path: Path) -> None:
    wire = _RelayWire()
    host, host_registry, _, _, host_address, _ = await _host(tmp_path / "host", wire)
    node, node_registry, *_ = await _host(tmp_path / "node", wire, machine="node-a")
    try:
        # The relay holds the no-cause copy (sent before the join gained the capability).
        assert (await node.send(host_address, "reply", "t", "b", AID, message_id=REPLY_ID))["retried"] is False
        sends = len([r for r in wire.routes if r == "send"])
        sent = await node.send(host_address, "reply", "t", "b", AID, message_id=REPLY_ID,
                               reply_cause=ProviderCause("logged_out"))
        assert sent["retried"] is True
        assert len([r for r in wire.routes if r == "send"]) - sends == 2, "one 409, one resend without the cause"
        assert "reply_cause" not in wire.fake._messages[REPLY_ID].request
        # A real conflict fails both forms and stays a relay error (the node retries later).
        with pytest.raises(RelayError) as conflict:
            await node.send(host_address, "reply", "other", "b", AID, message_id=REPLY_ID,
                            reply_cause=ProviderCause("logged_out"))
        assert conflict.value.code == "id_conflict"
    finally:
        await node.aclose()
        await host.aclose()
        node_registry._storage_lease.close()
        host_registry._storage_lease.close()


@pytest.mark.asyncio
async def test_old_relay_and_old_host_never_see_the_field(tmp_path: Path) -> None:
    old_relay = _RelayWire()
    old_relay.fake = FakeRelay(old_relay.fake.clock, capabilities=frozenset())
    host, host_registry, _, _, host_address, _ = await _host(tmp_path / "a-host", old_relay)
    node, node_registry, *_ = await _host(tmp_path / "a-node", old_relay, machine="node-a")
    try:
        await node.send(host_address, "reply", "t", "b", AID, message_id=REPLY_ID,
                        reply_cause=ProviderCause("logged_out"))
        assert "reply_cause" not in wire_request(old_relay), "an old relay join echoes no capability"
    finally:
        await node.aclose()
        await host.aclose()
        node_registry._storage_lease.close()
        host_registry._storage_lease.close()

    wire = _RelayWire()
    host, host_registry, host_inbox, host_pid, host_address, imported = await _host(
        tmp_path / "b-host", wire, epoch=27,
    )
    node, node_registry, *_ = await _host(tmp_path / "b-node", wire, machine="node-a")
    try:
        assert host._offer() == frozenset(), "a home below epoch 28 never asks for the field"
        await node.send(host_address, "reply", "t", "b", AID, message_id=REPLY_ID,
                        reply_cause=ProviderCause("logged_out"))
        assert wire_request(wire)["reply_cause"] == LOGGED_OUT, "the relay stores it for a later join"
        await await_or_fail(imported.wait(), what="old host import")
        record = (await await_or_fail(asyncio.to_thread(host_inbox.snapshot, host_pid), what="host inbox"))["new"][0]
        assert "reply_cause" not in record
    finally:
        await node.aclose()
        await host.aclose()
        node_registry._storage_lease.close()
        host_registry._storage_lease.close()


def wire_request(wire: _RelayWire) -> dict:
    return wire.fake._messages[REPLY_ID].request


def _relay_record(pid: str, sid: str, *, message_id: str = REPLY_ID, kind: str = "reply",
                  cause: object = LOGGED_OUT) -> dict:
    return {
        "id": message_id, "from": "node-a/p_x/resident", "from_session_id": "b" * 32,
        "to": f"ctrl/{pid}/lead", "to_session_id": sid, "kind": kind, "title": "t", "body": "b",
        "in_reply_to": AID, "created_at": "2027-07-01T12:00:00Z", "expires_at": "2027-07-05T12:00:00Z",
        "reply_cause": cause,
    }


@pytest.mark.asyncio
async def test_import_binds_the_cause_to_the_resident_reply_id(tmp_path: Path) -> None:
    home, _, sid, pid, _ = await _create_resident_fixture_async(
        tmp_path, relay_machine="ctrl", relay_name="lead", senders=(), with_v3_budget=False,
    )

    def run() -> list[dict]:
        registry = ProjectRegistry(home / "projects")
        try:
            inbox = ProjectInbox(registry, sessions_root=home / "sessions")
            # A random id, a non-reply kind, or an unknown code imports the message without the cause.
            for ident, kind, cause in (
                ("c" * 32, "reply", LOGGED_OUT), ("d" * 32, "info", LOGGED_OUT), ("e" * 32, "reply", {"code": "quota"}),
            ):
                record = _relay_record(pid, sid, message_id=ident, kind=kind, cause=cause)
                assert inbox.publish_relay_information(record, recipient_project=pid,
                                                       recipient_session=sid) == "imported"
            # Redelivery with a cause the first import dropped stays a duplicate; the first copy wins.
            first = {k: v for k, v in _relay_record(pid, sid).items() if k != "reply_cause"}
            assert inbox.publish_relay_information(first, recipient_project=pid, recipient_session=sid) == "imported"
            assert inbox.publish_relay_information(
                _relay_record(pid, sid), recipient_project=pid, recipient_session=sid,
            ) == "duplicate"
            return inbox.snapshot(pid)["new"]
        finally:
            registry._storage_lease.close()

    records = await asyncio.to_thread(run)
    assert len(records) == 4
    assert all("reply_cause" not in record for record in records), records
    stored = {**_relay_record(pid, sid), "schema_version": 1, "origin": "local", "to_project": pid}
    stored["from"] = {"project": "p_x", "session": "b" * 32}
    with pytest.raises(InboxError, match="reply cause"):
        validate_inbox_record(stored, f"{REPLY_ID}.json")


@pytest.mark.asyncio
async def test_inbox_message_carries_a_streamed_cause(tmp_path: Path) -> None:
    wire = _RelayWire()
    host, host_registry, host_inbox, host_pid, host_address, imported = await _host(tmp_path / "host", wire)
    node, node_registry, *_ = await _host(tmp_path / "node", wire, machine="node-a")
    try:
        await node.send(host_address, "reply", "t", "b", AID, message_id=REPLY_ID,
                        reply_cause=ProviderCause("usage_limit", "2027-07-01T12:00:01Z"))
        await await_or_fail(imported.wait(), what="host import")
        record = (await await_or_fail(asyncio.to_thread(host_inbox.snapshot, host_pid), what="host inbox"))["new"][0]
        assert record["reply_cause"] == {"code": "usage_limit", "resets_at": "2027-07-01T12:00:01Z"}
    finally:
        await node.aclose()
        await host.aclose()
        node_registry._storage_lease.close()
        host_registry._storage_lease.close()
