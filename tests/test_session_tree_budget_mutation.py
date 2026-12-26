"""Focused storage, concurrency, recovery, serve, and TUI tests for ZETA-577."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.server_client import open_serve_tcp
from tests.test_server import _connect, _event, _request
from tests.test_session_tree_budget_enforcement import _Attempt, _Backend, _end
from zeta.core import session_tree_budget as budget_module
from zeta.core.session_tree_budget import (
    MAX_SESSION_TREE_BUDGET_OPERATION_BYTES,
    MAX_SESSION_TREE_BUDGET_OPERATIONS,
    OPERATIONS_DIR,
    AttemptLease,
    BudgetConfig,
    BudgetConflict,
    BudgetCounters,
    BudgetError,
    BudgetLimits,
    BudgetNotConfiguredError,
    BudgetOperationConflictError,
    BudgetOperationIdentity,
    BudgetOperationLimitError,
    BudgetRefusal,
    BudgetSnapshot,
    BudgetSource,
    BudgetWindowPolicy,
    SessionTreeBudget,
    TurnLease,
    _V4Ledger,
    parse_window_event,
)
from zeta.core.session_tree_budget._receipts import encode_receipt, pending_receipt
from zeta.core.slash import UsageTracker, _format_status, build_slash_status
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from zeta.protocol.usage import normalize_usage
from zeta.providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    ResetPolicy,
    complete,
)
from zeta.runtime.status import capture_slash_status
from zeta.server import ZetaServer
from zeta.storage_format import WRITER_EPOCH, StorageFormatError, advance, open_writer
from zeta.tui.layout import viewed_session_status
from zeta.tui.render import format_status, render_event

pytestmark = [pytest.mark.asyncio, pytest.mark.platform]

FEATURE = "session_tree_budget_v1"
WINDOW_FEATURE = "session_tree_budget_windows_v1"
SET_FEATURE = "session_tree_budget_set_v1"
POLICY = BudgetWindowPolicy((70, 90))
POLICY_WIRE = {"kind": "utc_day", "warning_percents": [70, 90]}
LIMITS = BudgetLimits(10, 1000, 10)
LIMITS_WIRE = {"request_limit": 10, "token_limit": 1000, "provider_turn_limit": 10}
_OWNER = "a" * 32
_OTHER = "b" * 32
_ROOT_ID = "0123456789abcdef0123456789abcdef"
_ROOT_SRC = BudgetSource(_ROOT_ID, "foreground")
_USAGE = {"input_tokens": 30, "output_tokens": 20}


class _Clock:
    def __init__(self, now: datetime | None = None) -> None:
        self.now = now or datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    def utc_now(self) -> datetime:
        return self.now


def _prepare_root(home: Path, *, epoch: int = WRITER_EPOCH, root_id: str = _ROOT_ID) -> Path:
    advance(home, expected_epoch=0, target_epoch=epoch)
    root_dir = home / "sessions" / root_id
    root_dir.mkdir(parents=True, exist_ok=True)
    return root_dir


def _read_ledger(root_dir: Path) -> dict:
    return json.loads((root_dir / "session_tree_budget.json").read_text(encoding="utf-8"))


async def _hello(reader, writer, features: list[str], *, version: str = "1.2", role: str = "controller") -> dict:
    params: dict[str, object] = {"protocol_version": version, "features": features}
    if role != "controller":
        params["role"] = role
    return (await _request(reader, writer, 1, "hello", params))[-1]


async def test_v4_closed_parsing_and_fail_closed_validation(tmp_path: Path) -> None:
    root_dir = _prepare_root(tmp_path)
    clock = _Clock()
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=clock)
    await owner.create(LIMITS)
    await owner.set_config("op-v4", BudgetConfig(LIMITS, None))
    raw = (root_dir / "session_tree_budget.json").read_bytes()
    valid = json.loads(raw.decode("utf-8"))
    assert valid["version"] == 4
    assert valid["configuration_revision"] == 1
    assert valid["last_mutation"] is not None

    # Unknown / missing top-level field
    with pytest.raises(BudgetError):
        _V4Ledger.parse({**valid, "extra": 1}, _ROOT_ID)
    with pytest.raises(BudgetError):
        _V4Ledger.parse({k: v for k, v in valid.items() if k != "updated_at"}, _ROOT_ID)
    # Wrong active generation reference
    with pytest.raises(BudgetError):
        _V4Ledger.parse({**valid, "active_generation_id": 99}, _ROOT_ID)
    # Wrong outbox policy (outbox row on cumulative generation)
    bad_gen = {**valid["generations"][0], "outbox": [{"transition": "renewal"}]}
    with pytest.raises(BudgetError):
        _V4Ledger.parse({**valid, "generations": [bad_gen]}, _ROOT_ID)
    # Duplicate generation ID
    with pytest.raises(BudgetError):
        _V4Ledger.parse({**valid, "generations": [valid["generations"][0], valid["generations"][0]]}, _ROOT_ID)

    # Non-canonical JSON on disk fails closed
    (root_dir / "session_tree_budget.json").write_bytes(json.dumps(valid, indent=2).encode("utf-8"))
    with pytest.raises(BudgetError):
        await owner.snapshot()

    # Oversized ledger fails closed
    (root_dir / "session_tree_budget.json").write_bytes(b" " * (1024 * 1024 + 5))
    with pytest.raises(BudgetError):
        await owner.snapshot()

    # Restore valid ledger and test oversized receipt fails closed
    (root_dir / "session_tree_budget.json").write_bytes(raw)
    ops_dir = root_dir / OPERATIONS_DIR
    ops_dir.mkdir(mode=0o700, exist_ok=True)
    ident = BudgetOperationIdentity.from_request(_ROOT_ID, "oversized-op", None)
    (ops_dir / ident.filename).write_bytes(b"x" * (MAX_SESSION_TREE_BUDGET_OPERATION_BYTES + 1))
    os.chmod(ops_dir / ident.filename, 0o600)
    with pytest.raises(BudgetError):
        await owner.set_config("oversized-op", None)


async def test_v1_and_v2_stay_legacy_until_set_then_migrate_losslessly(tmp_path: Path) -> None:
    clock = _Clock(datetime(2026, 12, 23, 23, 59, tzinfo=UTC))
    # Case 1: a v1 cumulative ledger survives recover() after epoch advance 16 -> 22; set migrates it.
    h1 = tmp_path / "v1"
    root1 = _prepare_root(h1, epoch=16)
    pre1 = SessionTreeBudget(h1, _ROOT_ID, _OWNER, clock=clock)
    await pre1.create(LIMITS)
    t1 = await pre1.admit_turn(_ROOT_SRC)
    a1 = await t1.admit_attempt()
    await a1.settle(_USAGE)
    v1_bytes = (root1 / "session_tree_budget.json").read_bytes()
    assert json.loads(v1_bytes)["version"] == 1

    advance(h1, expected_epoch=16, target_epoch=23)

    def _check_writer_cap() -> None:
        with open_writer(h1, capability=23):
            pass
        with pytest.raises(StorageFormatError):
            open_writer(h1, capability=22)

    await asyncio.to_thread(_check_writer_cap)

    store1 = await asyncio.to_thread(ConversationStore, h1 / "sessions", session_id=_ROOT_ID)
    try:
        post1 = SessionTreeBudget(h1, _ROOT_ID, store1.execution_lease.epoch, clock=clock)
        rec1 = await post1.recover(store1.execution_lease)
        assert rec1.state == "active" and rec1.owner_required and rec1.configuration_revision == 0
        assert isinstance(rec1.projection, BudgetSnapshot)
        assert rec1.projection.used == BudgetCounters(1, 50, 1)
        assert (root1 / "session_tree_budget.json").read_bytes() == v1_bytes
        result1 = await post1.set_config("op-v1", BudgetConfig(BudgetLimits(20, 2000, 20), None))
        assert result1.committed is True and result1.configuration_revision == 1
        data1 = _read_ledger(root1)
        assert data1["version"] == 4 and data1["configuration_revision"] == 1
        assert data1["lineages"][0]["used"] == {"requests": 1, "tokens": 50, "provider_turns": 1}
    finally:
        await asyncio.to_thread(store1.close)

    # Case 2: a v2 window ledger with a pending outbox stays v2 through admit_turn; set migrates it.
    h2 = tmp_path / "v2"
    root2 = _prepare_root(h2, epoch=17)
    pre2 = SessionTreeBudget(h2, _ROOT_ID, _OWNER, clock=clock)
    await pre2.create(BudgetLimits(5, 100, 5), window_policy=POLICY)
    t2 = await pre2.admit_turn(_ROOT_SRC)
    a2 = await t2.admit_attempt()
    await a2.settle({"input_tokens": 80, "output_tokens": 0})
    v2_data = _read_ledger(root2)
    assert v2_data["version"] == 2 and len(v2_data["outbox"]) == 1
    assert "generation_id" not in v2_data["outbox"][0]

    advance(h2, expected_epoch=17, target_epoch=23)
    post2 = SessionTreeBudget(h2, _ROOT_ID, _OWNER, clock=clock)
    turn_after = await post2.admit_turn(_ROOT_SRC)
    assert turn_after.turn_ref_id is None
    await turn_after.retire()
    assert _read_ledger(root2)["version"] == 2
    result2 = await post2.set_config("op-v2", BudgetConfig(BudgetLimits(5, 100, 5), POLICY))
    assert result2.committed is True and result2.configuration_revision == 1
    data2 = _read_ledger(root2)
    assert data2["version"] == 4 and data2["configuration_revision"] == 1
    migrated = next(gen for gen in data2["generations"] if gen["id"] == 1)
    outbox_row = migrated["outbox"][0]
    assert outbox_row["generation_id"] == 1
    assert parse_window_event(outbox_row).window_id == "2026-12-23"


async def test_interrupted_set_on_v2_root_applies_once_on_exact_retry(tmp_path: Path) -> None:
    root_dir = _prepare_root(tmp_path)
    clock = _Clock()
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=clock)
    await owner.create(LIMITS, window_policy=POLICY)
    assert _read_ledger(root_dir)["version"] == 2
    request = BudgetConfig(BudgetLimits(20, 2000, 20), POLICY)

    class _PreLedgerCrash(RuntimeError):
        pass

    owner._after_pending_receipt_published = lambda: (_ for _ in ()).throw(_PreLedgerCrash("boom"))  # type: ignore[method-assign]
    with pytest.raises(_PreLedgerCrash):
        await owner.set_config("op-v2-crash", request)
    ident = BudgetOperationIdentity.from_request(_ROOT_ID, "op-v2-crash", request)
    receipt = root_dir / OPERATIONS_DIR / ident.filename
    assert json.loads(receipt.read_text())["state"] == "pending"
    assert _read_ledger(root_dir)["version"] == 2

    # Recovery and accounting before the retry keep the root at v2 and the receipt pending.
    store = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id=_ROOT_ID)
    try:
        restarted = SessionTreeBudget(tmp_path, _ROOT_ID, store.execution_lease.epoch, clock=clock)
        recovery = await restarted.recover(store.execution_lease)
        assert recovery.state == "active" and recovery.configuration_revision == 0
        turn = await restarted.admit_turn(_ROOT_SRC)
        attempt = await turn.admit_attempt()
        await attempt.settle(_USAGE)
        await turn.retire()
        assert _read_ledger(root_dir)["version"] == 2
        assert json.loads(receipt.read_text())["state"] == "pending"

        resumed = await restarted.set_config("op-v2-crash", request)
        assert resumed.duplicate is True and resumed.committed is True and resumed.configuration_revision == 1
        again = await restarted.set_config("op-v2-crash", request)
        assert again.duplicate is True and again.committed is False
        assert again.to_wire() == resumed.to_wire()
    finally:
        await asyncio.to_thread(store.close)

    data = _read_ledger(root_dir)
    assert data["version"] == 4 and data["configuration_revision"] == 1
    assert [path.name for path in (root_dir / OPERATIONS_DIR).iterdir()] == [ident.filename]
    assert json.loads(receipt.read_text())["state"] == "complete"
    lineage = data["lineages"][0]
    assert lineage["windows"][lineage["current_window_id"]]["used"] == {
        "requests": 1, "tokens": 50, "provider_turns": 1,
    }


def _lineage_used(data: dict) -> dict:
    lineage = data["lineages"][0]
    return lineage["used"] if lineage["mode"] == "cumulative" else lineage["windows"][lineage["current_window_id"]]["used"]


@pytest.mark.parametrize("policy", [None, POLICY], ids=["v1", "v2"])
@pytest.mark.parametrize("resume", [False, True], ids=["direct_set", "resumed_pending_set"])
async def test_leases_issued_before_migration_settle_once_on_the_migrated_generation(
    tmp_path: Path, policy: BudgetWindowPolicy | None, resume: bool,
) -> None:
    root_dir = _prepare_root(tmp_path)
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    await owner.create(LIMITS, window_policy=policy)
    assert _read_ledger(root_dir)["version"] == (1 if policy is None else 2)
    turn = await owner.admit_turn(_ROOT_SRC)
    attempt = await turn.admit_attempt()
    # A child in another process owns its own budget object for the same root and lease epoch.
    child_owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    child_src = BudgetSource("child-session", "foreground")
    child_attempt = await (await child_owner.admit_turn(child_src)).admit_attempt()
    assert attempt.generation_id is None and child_attempt.generation_id is None

    request = BudgetConfig(BudgetLimits(20, 2000, 20), policy)
    if resume:
        owner._after_pending_receipt_published = lambda: (_ for _ in ()).throw(RuntimeError("crash"))  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            await owner.set_config("op-migrate", request)
        assert _read_ledger(root_dir)["version"] == (1 if policy is None else 2)
        owner._after_pending_receipt_published = lambda: None  # type: ignore[method-assign]
    result = await owner.set_config("op-migrate", request)
    assert result.committed is True and result.duplicate is resume
    assert _read_ledger(root_dir)["version"] == 4

    await attempt.settle(_USAGE)
    # The child's marker keeps the migrated generation alive, so a retry in the legacy turn stays on it.
    retry = await turn.admit_attempt()
    assert retry._id is not None and retry.generation_id == 1
    await retry.settle(_USAGE)
    await child_attempt.settle(_USAGE)
    # The migrated generation is now retired; a legacy turn cannot get a free lease.
    with pytest.raises(BudgetError) as retired:
        await turn.admit_attempt()
    assert type(retired.value) is budget_module.BudgetGenerationRetiredError
    await turn.retire()

    data = _read_ledger(root_dir)
    assert [gen["id"] for gen in data["generations"]] == [2]
    assert all(gen["in_flight_attempts"] == [] for gen in data["generations"])
    assert _lineage_used(data) == {"requests": 3, "tokens": 150, "provider_turns": 2}

    next_turn = await owner.admit_turn(_ROOT_SRC)
    next_attempt = await next_turn.admit_attempt()
    assert next_attempt.generation_id == 2
    await next_attempt.settle(_USAGE)
    await next_turn.retire()
    data = _read_ledger(root_dir)
    assert all(gen["in_flight_attempts"] == [] for gen in data["generations"])
    assert _lineage_used(data) == {"requests": 4, "tokens": 200, "provider_turns": 3}


async def test_all_transition_rules_clear_reactivation_and_lowered_limits(tmp_path: Path) -> None:
    root_dir = _prepare_root(tmp_path)
    clock = _Clock(datetime(2026, 12, 23, 10, 0, tzinfo=UTC))
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=clock)

    # Absent refuses set_config
    with pytest.raises(BudgetNotConfiguredError):
        await owner.set_config("op-absent", None)

    await owner.create(LIMITS)
    t1 = await owner.admit_turn(_ROOT_SRC)
    a1 = await t1.admit_attempt()
    await a1.settle(_USAGE)  # used: req=1, tok=50, turns=1
    await t1.retire()

    # 1) cum -> cum (same lineage, lower limits below used allowed!)
    r1 = await owner.set_config("op-1", BudgetConfig(BudgetLimits(1, 25, 1), None))
    assert r1.state == "active" and r1.configuration_revision == 1 and not r1.duplicate
    assert r1.session_tree_budget is not None and r1.session_tree_budget_window is None
    assert r1.session_tree_budget.used == BudgetCounters(1, 50, 1)
    assert r1.session_tree_budget.state == "exhausted"
    with pytest.raises(BudgetRefusal) as refused:
        await owner.admit_turn(_ROOT_SRC)
    assert refused.value.reason == "exhausted"

    # 2) cum -> utc_day (cross-mode: zero lineage)
    r2 = await owner.set_config("op-2", BudgetConfig(LIMITS, POLICY))
    assert r2.state == "active" and r2.configuration_revision == 2
    assert r2.session_tree_budget is None and r2.session_tree_budget_window is not None
    assert r2.session_tree_budget_window.used == BudgetCounters(0, 0, 0)

    # Use some utc_day budget
    t2 = await owner.admit_turn(_ROOT_SRC)
    a2 = await t2.admit_attempt()
    await a2.settle({"input_tokens": 100, "output_tokens": 0})
    await t2.retire()

    # 3) utc_day -> utc_day (same lineage preserves today's counters)
    r3 = await owner.set_config("op-3", BudgetConfig(BudgetLimits(20, 2000, 20), BudgetWindowPolicy((60, 85))))
    assert r3.session_tree_budget_window is not None
    assert r3.session_tree_budget_window.used == BudgetCounters(1, 100, 1)
    assert r3.session_tree_budget_window.warning_percents == (60, 85)

    # 4) active utc_day -> clear
    r4 = await owner.set_config("op-4", None)
    assert r4.state == "cleared" and r4.configuration_revision == 4
    assert r4.session_tree_budget is None and r4.session_tree_budget_window is None

    # 5) clear -> clear commits a new revision
    r5 = await owner.set_config("op-5", None)
    assert r5.state == "cleared" and r5.configuration_revision == 5 and r5.committed

    # Cleared root conflicts with non-null legacy create/resume (never reactivates)
    with pytest.raises(BudgetConflict) as conflict:
        await owner.create(LIMITS)
    assert conflict.value.limits is None

    # 6) cleared -> same mode (utc_day) reuses continuation lineage with preserved counters
    r6 = await owner.set_config("op-6", BudgetConfig(LIMITS, POLICY))
    assert r6.state == "active" and r6.session_tree_budget_window is not None
    assert r6.session_tree_budget_window.used == BudgetCounters(1, 100, 1)

    # 7) utc_day -> cum (cross-mode: zero lineage)
    r7 = await owner.set_config("op-7", BudgetConfig(LIMITS, None))
    assert r7.state == "active" and r7.session_tree_budget is not None
    assert r7.session_tree_budget.used == BudgetCounters(0, 0, 0)
    assert _read_ledger(root_dir)["configuration_revision"] == 7


async def test_generation_lifetime_exact_turn_ref_retry_retirement_and_disabled_lease(tmp_path: Path) -> None:
    root_dir = _prepare_root(tmp_path)
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    await owner.create(BudgetLimits(5, 500, 5))
    # The first set migrates the v1 root to v4; its generation G2 shares lineage 1.
    await owner.set_config("op-v4", BudgetConfig(BudgetLimits(5, 500, 5), None))

    # Admit budgeted turn on G2
    turn = await owner.admit_turn(_ROOT_SRC)
    assert turn.turn_ref_id is not None and turn.generation_id == 2 and turn.lineage_id == 1
    stored_before = _read_ledger(root_dir)
    assert len(stored_before["generations"][0]["admitted_turns"]) == 1
    assert stored_before["generations"][0]["admitted_turns"][0]["id"] == turn.turn_ref_id

    # Replace with much lower limits AND then clear; G2 stays addressable via exact turn_ref_id!
    await owner.set_config("op-lower", BudgetConfig(BudgetLimits(1, 1, 1), None))
    await owner.set_config("op-clear", None)
    data = _read_ledger(root_dir)
    assert data["state"] == "cleared"
    assert [g["id"] for g in data["generations"]] == [2]
    assert data["generations"][0]["status"] == "settlement_only"

    # Wrong turn_ref_id / generation_id / lineage_id / source cannot select or retire the record
    for bad_turn in (
        TurnLease(owner, _ROOT_SRC, turn.update, "f" * 32, 2, 1),
        TurnLease(owner, _ROOT_SRC, turn.update, turn.turn_ref_id, 3, 1),
        TurnLease(owner, _ROOT_SRC, turn.update, turn.turn_ref_id, 2, 2),
        TurnLease(owner, BudgetSource("other", "foreground"), turn.update, turn.turn_ref_id, 2, 1),
    ):
        with pytest.raises(BudgetError):
            await bad_turn.admit_attempt()
        with pytest.raises(BudgetError):
            await bad_turn.retire()

    # First attempt and retry both use exact lease R on G2's original limits (5/500/5), unaffected by clear!
    first = await turn.admit_attempt()
    assert first.generation_id == 2 and first.lineage_id == 1
    # Mismatched generation on settle is refused
    with pytest.raises(BudgetError):
        await AttemptLease(owner, first._id, _ROOT_SRC, first.update, 3, 1).settle(_USAGE)
    await first.settle(_USAGE)
    # G2 still retained because R is not retired yet!
    assert [g["id"] for g in _read_ledger(root_dir)["generations"]] == [2]

    retry = await turn.admit_attempt()
    assert retry.generation_id == 2 and retry.lineage_id == 1
    await retry.settle(_USAGE)
    assert [g["id"] for g in _read_ledger(root_dir)["generations"]] == [2]

    # Terminal retirement of exact R collects G2!
    await turn.retire()
    assert _read_ledger(root_dir)["generations"] == []

    # Post-clear disabled lease has all-null IDs, creates no reference/marker, retires as no-op
    disabled = await owner.admit_turn(_ROOT_SRC)
    assert disabled.turn_ref_id is None and disabled.generation_id is None and disabled.lineage_id is None
    disabled_attempt = await disabled.admit_attempt()
    assert disabled_attempt._id is None and disabled_attempt.generation_id is None and disabled_attempt.lineage_id is None
    await disabled_attempt.settle(_USAGE)
    await disabled.retire()
    assert _read_ledger(root_dir)["generations"] == []

    # Prove real CompletionRun terminal path retires turn_ref_id after retry + completion
    await owner.set_config("op-reactivate", BudgetConfig(BudgetLimits(5, 500, 5), None))
    live_turn = await owner.admit_turn(_ROOT_SRC)
    assert live_turn.turn_ref_id is not None
    await owner.set_config("op-clear-2", None)
    retryable = ErrorInfo("server_error", "transient", status_code=503, retryable=True)
    backend = _Backend(
        _Attempt([StreamEvent(StreamEventType.ERROR, error=retryable)]),
        _Attempt([_end(normalize_usage(_USAGE))]),
    )
    control = CompletionControl(None, ResetPolicy.NO_RESET, CompletionRetryBudget(), None, session_tree_turn=live_turn)
    run = complete(backend, [Message(MessageRole.USER, [TextContent("hi")])], [], control=control, wait=lambda _: asyncio.sleep(0))
    events = [ev async for ev in run]
    assert any(ev.type is StreamEventType.MESSAGE_END for ev in events)
    assert _read_ledger(root_dir)["generations"] == []


async def test_generation_lifetime_crash_and_dead_incarnation_recovery(tmp_path: Path) -> None:
    root_dir = _prepare_root(tmp_path)
    clock = _Clock(datetime(2026, 12, 23, 10, 0, tzinfo=UTC))
    old_owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=clock)
    await old_owner.create(BudgetLimits(5, 100, 5), window_policy=POLICY)

    # Admit turn R and attempt marker on G1, emit an outbox row, then replace with cumulative G2 and crash
    turn_g1 = await old_owner.admit_turn(_ROOT_SRC)
    attempt_g1 = await turn_g1.admit_attempt()
    await attempt_g1.settle({"input_tokens": 80, "output_tokens": 0})  # creates warning outbox on G1
    attempt_g1_retry = await turn_g1.admit_attempt()  # leaves both R and marker on G1
    assert attempt_g1_retry._id is not None
    await old_owner.set_config("op-cross", BudgetConfig(LIMITS, None))

    # Restart under a new proven root execution lease incarnation
    store = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id=_ROOT_ID)
    try:
        new_owner = SessionTreeBudget(tmp_path, _ROOT_ID, store.execution_lease.epoch, clock=clock)
        # Admit a live turn on G2 under the current incarnation before testing retire_stale
        rec = await new_owner.recover(store.execution_lease)
        assert rec.state == "active"
        data = _read_ledger(root_dir)
        g1 = next(g for g in data["generations"] if g["id"] == 1)
        # Dead incarnation's R and marker were removed, but G1 stays until its outbox is acknowledged!
        assert g1["admitted_turns"] == [] and g1["in_flight_attempts"] == [] and len(g1["outbox"]) == 1

        # Current incarnation turn stays alive and keeps G2 addressable even after clear
        live_turn = await new_owner.admit_turn(_ROOT_SRC)
        await new_owner.set_config("op-clear-g2", None)
        await new_owner.retire_stale(frozenset({_OTHER}))
        assert any(g["id"] == 2 and len(g["admitted_turns"]) == 1 for g in _read_ledger(root_dir)["generations"])

        # Ack G1's outbox -> G1 is collected while G2 remains for live_turn!
        await new_owner._ack_window_event(g1["outbox"][0]["event_id"])
        assert [g["id"] for g in _read_ledger(root_dir)["generations"]] == [2]

        # Retire live_turn -> G2 is collected!
        await live_turn.retire()
        assert _read_ledger(root_dir)["generations"] == []
    finally:
        await asyncio.to_thread(store.close)


async def test_pending_receipt_pre_and_post_ledger_crashes_and_64_record_cap(tmp_path: Path) -> None:
    root_dir = _prepare_root(tmp_path)
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    await owner.create(LIMITS)

    # 1) Pre-ledger crash: pending receipt written, crash before ledger publication
    class _PreLedgerCrash(RuntimeError):
        pass

    owner._after_pending_receipt_published = lambda: (_ for _ in ()).throw(_PreLedgerCrash("boom"))  # type: ignore[method-assign]
    with pytest.raises(_PreLedgerCrash):
        await owner.set_config("op-pre-crash", BudgetConfig(BudgetLimits(20, 2000, 20), None))
    assert _read_ledger(root_dir)["version"] == 1
    ident_pre = BudgetOperationIdentity.from_request(
        _ROOT_ID, "op-pre-crash", BudgetConfig(BudgetLimits(20, 2000, 20), None),
    )
    assert json.loads((root_dir / OPERATIONS_DIR / ident_pre.filename).read_text())["state"] == "pending"

    # Restart owner cleanly; changed retry on pending conflicts with zero mutation
    owner2 = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    with pytest.raises(BudgetOperationConflictError):
        await owner2.set_config("op-pre-crash", None)
    assert _read_ledger(root_dir)["version"] == 1

    # Exact retry resumes same pending receipt, commits once, finalizes it, returns duplicate=True, committed=True
    resumed = await owner2.set_config("op-pre-crash", BudgetConfig(BudgetLimits(20, 2000, 20), None))
    assert resumed.duplicate is True and resumed.committed is True and resumed.configuration_revision == 1
    assert len(list((root_dir / OPERATIONS_DIR).iterdir())) == 1
    assert json.loads((root_dir / OPERATIONS_DIR / ident_pre.filename).read_text())["state"] == "complete"

    # Subsequent exact retry returns duplicate=True, committed=False (no event, no revision increment)
    again = await owner2.set_config("op-pre-crash", BudgetConfig(BudgetLimits(20, 2000, 20), None))
    assert again.duplicate is True and again.committed is False
    assert again.to_wire() == resumed.to_wire()
    assert _read_ledger(root_dir)["configuration_revision"] == 1

    # 2) Post-ledger crash -> accounting before retry -> barrier finalizes immutable original result!
    class _PostLedgerCrash(RuntimeError):
        pass

    owner2._after_ledger_published = lambda: (_ for _ in ()).throw(_PostLedgerCrash("boom"))  # type: ignore[method-assign]
    with pytest.raises(_PostLedgerCrash):
        await owner2.set_config("op-post-crash", BudgetConfig(BudgetLimits(30, 3000, 30), None))
    assert _read_ledger(root_dir)["configuration_revision"] == 2
    ident_post = BudgetOperationIdentity.from_request(
        _ROOT_ID, "op-post-crash", BudgetConfig(BudgetLimits(30, 3000, 30), None),
    )
    # In-process reconciliation already triggered the barrier; simulate hard SIGKILL
    # after ledger publish (receipt still pending on disk) before restart + accounting.
    (root_dir / OPERATIONS_DIR / ident_post.filename).write_bytes(encode_receipt(pending_receipt(ident_post)))
    os.chmod(root_dir / OPERATIONS_DIR / ident_post.filename, 0o600)
    assert json.loads((root_dir / OPERATIONS_DIR / ident_post.filename).read_text())["state"] == "pending"

    # Accounting runs BEFORE retry; barrier must finalize original (0-usage) receipt first!
    owner3 = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    t = await owner3.admit_turn(_ROOT_SRC)
    a = await t.admit_attempt()
    await a.settle(_USAGE)
    await t.retire()
    assert json.loads((root_dir / OPERATIONS_DIR / ident_post.filename).read_text())["state"] == "complete"
    retried_post = await owner3.set_config("op-post-crash", BudgetConfig(BudgetLimits(30, 3000, 30), None))
    assert retried_post.duplicate is True and retried_post.committed is False
    # Immutable original projection has used=(0,0,0), NOT post-accounting (1,50,1)!
    assert retried_post.session_tree_budget is not None
    assert retried_post.session_tree_budget.used == BudgetCounters(0, 0, 0)

    # 3) Conflicting marker vs pending receipt fails closed with zero mutation
    bad_home = tmp_path / "conflict-marker"
    bad_root = _prepare_root(bad_home)
    bad_owner = SessionTreeBudget(bad_home, _ROOT_ID, _OWNER, clock=_Clock())
    await bad_owner.create(LIMITS)
    await bad_owner.set_config("op-good", None)
    # Corrupt the complete receipt's request_identity_digest to disagree with last_mutation
    bad_ident = BudgetOperationIdentity.from_request(_ROOT_ID, "op-good", None)
    tampered = pending_receipt(BudgetOperationIdentity(bad_ident.operation_digest, "f" * 64))
    (bad_root / OPERATIONS_DIR / bad_ident.filename).write_bytes(encode_receipt(tampered))
    os.chmod(bad_root / OPERATIONS_DIR / bad_ident.filename, 0o600)
    before_bytes = (bad_root / "session_tree_budget.json").read_bytes()
    with pytest.raises(BudgetError):
        await bad_owner.set_config("op-good", None)
    assert (bad_root / "session_tree_budget.json").read_bytes() == before_bytes

    # 4) Fill to 64 retained records (with record #64 pending pre-ledger!); verify cap behavior
    # Currently owner3 has 2 complete records. Add 61 complete records -> 63.
    for i in range(61):
        res = await owner3.set_config(f"op-fill-{i}", BudgetConfig(BudgetLimits(30 + i, 3000, 30), None))
        assert not res.duplicate
    # Record #64 crashes pre-ledger -> 64 records total (63 complete + 1 pending)
    owner3._after_pending_receipt_published = lambda: (_ for _ in ()).throw(_PreLedgerCrash("cap-64"))  # type: ignore[method-assign]
    with pytest.raises(_PreLedgerCrash):
        await owner3.set_config("op-cap-64", None)
    owner4 = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    assert len(list((root_dir / OPERATIONS_DIR).iterdir())) == MAX_SESSION_TREE_BUDGET_OPERATIONS

    # New 65th ID is refused with BudgetOperationLimitError and ZERO mutation
    ledger_before_cap = (root_dir / "session_tree_budget.json").read_bytes()
    with pytest.raises(BudgetOperationLimitError):
        await owner4.set_config("op-cap-65", None)
    assert (root_dir / "session_tree_budget.json").read_bytes() == ledger_before_cap
    assert len(list((root_dir / OPERATIONS_DIR).iterdir())) == MAX_SESSION_TREE_BUDGET_OPERATIONS

    # Existing exact retry of record #64 (pre-ledger pending at cap!) resumes cleanly without creating #65!
    resumed_64 = await owner4.set_config("op-cap-64", None)
    assert resumed_64.duplicate is True and resumed_64.committed is True and resumed_64.state == "cleared"
    assert len(list((root_dir / OPERATIONS_DIR).iterdir())) == MAX_SESSION_TREE_BUDGET_OPERATIONS
    # Existing complete record #1 still returns exact original result; changed request conflicts
    dup_1 = await owner4.set_config("op-pre-crash", BudgetConfig(BudgetLimits(20, 2000, 20), None))
    assert dup_1.duplicate is True and dup_1.to_wire() == resumed.to_wire()
    with pytest.raises(BudgetOperationConflictError):
        await owner4.set_config("op-pre-crash", None)


async def test_cancellation_reconciliation_revision_order_and_off_loop_io(tmp_path: Path) -> None:
    _prepare_root(tmp_path)
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    await owner.create(LIMITS)

    reconciled: list[tuple[str, int]] = []
    resident_rev = -1
    resident_snap = None

    def on_reconcile(recovery) -> None:
        nonlocal resident_rev, resident_snap
        if recovery.configuration_revision < resident_rev:
            return
        resident_rev = recovery.configuration_revision
        resident_snap = recovery.projection
        reconciled.append((recovery.state, recovery.configuration_revision))

    owner.on_reconcile = on_reconcile

    # Assert filesystem work runs off the event-loop thread
    loop_thread = threading.get_ident()
    worker_threads: list[int] = []
    orig_publish = owner._publish

    def record_thread(fd, ledger) -> None:
        worker_threads.append(threading.get_ident())
        orig_publish(fd, ledger)

    owner._publish = record_thread  # type: ignore[method-assign]

    # 1) Cancel BEFORE worker starts
    gate_before = asyncio.Event()
    entered_before = asyncio.Event()

    async def pause_before() -> None:
        entered_before.set()
        await await_or_fail(gate_before.wait(), what="before worker gate")

    owner._before_set_config_worker = pause_before  # type: ignore[method-assign]
    t_before = asyncio.create_task(owner.set_config("cancel-before", None))
    await await_or_fail(entered_before.wait(), what="entered before worker")
    t_before.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(t_before, what="cancel before worker")
    assert resident_rev == 0 and resident_snap is not None

    # 2) Cancel AFTER worker starts, BEFORE ledger publication -> worker completes, reconcile repairs to rev 1
    owner._before_set_config_worker = SessionTreeBudget._before_set_config_worker.__get__(owner)  # type: ignore[method-assign]
    entered_mid = threading.Event()
    release_mid = threading.Event()

    def pause_before_publish() -> None:
        entered_mid.set()
        release_mid.wait(timeout=hang_guard())

    owner._after_pending_receipt_published = pause_before_publish  # type: ignore[method-assign]
    t_mid = asyncio.create_task(owner.set_config("cancel-before-publish", BudgetConfig(BudgetLimits(40, 4000, 40), None)))
    await await_or_fail(asyncio.to_thread(entered_mid.wait, hang_guard()), what="entered before publish")
    assert entered_mid.is_set()
    t_mid.cancel()
    release_mid.set()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(t_mid, what="cancel before publish")
    assert resident_rev == 1 and resident_snap is not None and resident_snap.limits.requests == 40
    owner._after_pending_receipt_published = SessionTreeBudget._after_pending_receipt_published.__get__(owner)  # type: ignore[method-assign]
    dup_mid = await owner.set_config("cancel-before-publish", BudgetConfig(BudgetLimits(40, 4000, 40), None))
    assert dup_mid.duplicate is True and dup_mid.committed is False and dup_mid.configuration_revision == 1

    # 3) Cancel AFTER ledger publication, BEFORE callback returns -> reconcile repairs resident state to rev 2
    entered_after = asyncio.Event()
    gate_after = asyncio.Event()

    async def pause_after() -> None:
        entered_after.set()
        await await_or_fail(gate_after.wait(), what="after worker gate")

    owner._after_set_config_worker = pause_after  # type: ignore[method-assign]
    t_after = asyncio.create_task(owner.set_config("cancel-after", None))
    await await_or_fail(entered_after.wait(), what="entered after worker")
    t_after.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(t_after, what="cancel after worker")
    assert resident_rev == 2 and resident_snap is None
    assert worker_threads and all(tid != loop_thread for tid in worker_threads)

    # 4) Older reconciliation never overwrites a newer committed revision
    owner._after_set_config_worker = SessionTreeBudget._after_set_config_worker.__get__(owner)  # type: ignore[method-assign]
    res3 = await owner.set_config("op-rev3", BudgetConfig(BudgetLimits(50, 5000, 50), None))
    assert res3.configuration_revision == 3 and resident_rev == 3 and resident_snap is not None
    # Simulate stale revision 1 reconciliation arriving late
    on_reconcile(budget_module.BudgetRecovery("cleared", True, None, 1))
    assert resident_rev == 3 and resident_snap is not None


async def test_serve_negotiation_ownership_events_tui_and_whole_root_retention(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    # 1) Below epoch 23: hello omits session_tree_budget_set_v1, reports the current writer epoch as the target, method returns -32601
    old_home = tmp_path / "epoch22"
    advance(old_home, expected_epoch=0, target_epoch=22)
    old_server = ZetaServer(
        home=old_home, port=0, provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"),
    )
    reader, writer = await _connect(old_server)
    try:
        hello_old = (await _hello(reader, writer, [FEATURE, WINDOW_FEATURE, SET_FEATURE]))["result"]
        assert SET_FEATURE not in hello_old["capabilities"]["features"]
        assert hello_old["storage_upgrade"]["target_epoch"] == WRITER_EPOCH
        assert SET_FEATURE in hello_old["storage_upgrade"]["unavailable_features"]
        unneg = (await _request(reader, writer, 2, "session_tree_budget_set", {
            "session_id": _ROOT_ID, "operation_id": "x", "budget": None,
        }))[-1]["error"]
        assert unneg["code"] == -32601
    finally:
        writer.close()
        await writer.wait_closed()
        await old_server.close()

    # 2) Full epoch 23 serve E2E: negotiation, ownership, event field-gating, TUI render & status, resume cleared
    home = tmp_path / "epoch23"
    advance(home, expected_epoch=0, target_epoch=23)
    server = ZetaServer(
        home=home, port=0, provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"),
    )
    owner_r, owner_w = await _connect(server)
    obs_nowin_r = obs_nowin_w = None
    try:
        # Protocol 1.1 omits session_tree_budget_set_v1 on an epoch 23 home
        p11_r, p11_w = await open_serve_tcp(server)
        try:
            h_p11 = (await _hello(
                p11_r, p11_w, ["serve_observers", FEATURE, SET_FEATURE], version="1.1", role="observer",
            ))["result"]
            assert SET_FEATURE not in h_p11["capabilities"]["features"]
        finally:
            p11_w.close()
            await p11_w.wait_closed()

        h_owner = (await _hello(owner_r, owner_w, [
            FEATURE, WINDOW_FEATURE, SET_FEATURE, "serve_observers", "multi_controller",
            "resume_attach", "child_run_control_v1",
        ]))["result"]
        assert SET_FEATURE in h_owner["capabilities"]["features"]

        # Unbudgeted root returns session_tree_budget_not_configured
        unbudgeted = (await _request(owner_r, owner_w, 2, "new_session", {}))[-1]["result"]
        unbudgeted_sid = unbudgeted["session"]["session_id"]
        not_cfg = (await _request(owner_r, owner_w, 3, "session_tree_budget_set", {
            "session_id": unbudgeted_sid, "operation_id": "op-no-budget", "budget": None,
        }))[-1]["error"]
        assert not_cfg["code"] == -32005 and not_cfg["data"] == {"code": "session_tree_budget_not_configured"}

        # Create budgeted root
        created = (await _request(owner_r, owner_w, 4, "new_session", {
            "session_tree_budget": LIMITS_WIRE,
        }))[-1]["result"]
        sid = created["session"]["session_id"]
        loop = server.controllers.resident(sid).runtime.loop

        # Connect an observer WITHOUT session_tree_budget_windows_v1 (has SET_FEATURE + FEATURE only)
        obs_nowin_r, obs_nowin_w = await open_serve_tcp(server)
        h_obs = (await _hello(obs_nowin_r, obs_nowin_w, [
            "serve_observers", "session_replay_seq", FEATURE, SET_FEATURE,
        ], role="observer"))["result"]
        assert SET_FEATURE in h_obs["capabilities"]["features"]
        assert WINDOW_FEATURE not in h_obs["capabilities"]["features"]
        await _request(obs_nowin_r, obs_nowin_w, 2, "session_history_and_subscribe", {"session_id": sid})

        # Observer cannot mutate -> -32008
        obs_err = (await _request(obs_nowin_r, obs_nowin_w, 3, "session_tree_budget_set", {
            "session_id": sid, "operation_id": "obs-op", "budget": None,
        }))[-1]["error"]
        assert obs_err["code"] == -32008

        # Mismatched root ID -> session_mismatch; malformed params -> -32602
        mismatch = (await _request(owner_r, owner_w, 5, "session_tree_budget_set", {
            "session_id": "f" * 32, "operation_id": "bad-root", "budget": None,
        }))[-1]["error"]
        assert mismatch["code"] == -32003
        bad_param = (await _request(owner_r, owner_w, 6, "session_tree_budget_set", {
            "session_id": sid, "operation_id": "", "budget": None,
        }))[-1]["error"]
        assert bad_param["code"] == -32602

        # Replace with utc_day window; raw operation_id canary must never appear in reply, event, or logs!
        secret_op = "canary-op-id-never-disclosed-999"
        frames_win = await _request(owner_r, owner_w, 7, "session_tree_budget_set", {
            "session_id": sid,
            "operation_id": secret_op,
            "budget": {"limits": LIMITS_WIRE, "window": POLICY_WIRE},
        })
        rep_win = frames_win[-1]["result"]
        assert rep_win["duplicate"] is False and rep_win["state"] == "active"
        assert rep_win["session_tree_budget"] is None and rep_win["session_tree_budget_window"] is not None
        assert secret_op not in json.dumps(rep_win)

        # Owner receives full event WITH session_tree_budget_window; non-window observer receives event WITHOUT it!
        owner_win_events = [
            f["params"] for f in frames_win[:-1]
            if f.get("method") == "event" and f["params"].get("event") == "session_tree_budget_config_changed"
        ]
        ev_owner = (
            owner_win_events[0]
            if owner_win_events
            else await await_or_fail(_event(owner_r, "session_tree_budget_config_changed"), what="owner config event")
        )
        ev_obs = await await_or_fail(_event(obs_nowin_r, "session_tree_budget_config_changed"), what="obs config event")
        assert "session_tree_budget_window" in ev_owner["data"]
        assert "session_tree_budget_window" not in ev_obs["data"]
        assert ev_obs["data"]["change_id"] == ev_owner["data"]["change_id"] == rep_win["change_id"]
        assert ev_obs["data"]["state"] == "active"
        assert secret_op not in json.dumps(ev_owner) and secret_op not in json.dumps(ev_obs)
        assert not any(secret_op in rec.getMessage() for rec in caplog.records)

        # Real StreamEvent -> render_event for window replacement
        win_rendered = render_event(StreamEvent(StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED, data=ev_owner["data"]))
        assert win_rendered is not None
        assert win_rendered.plain == "root budget today replaced: requests 0/10, tokens 0/1000, provider turns 0/10"

        # Duplicate exact retry returns duplicate=True and emits NO event
        frames_dup = await _request(owner_r, owner_w, 8, "session_tree_budget_set", {
            "session_id": sid,
            "operation_id": secret_op,
            "budget": {"limits": LIMITS_WIRE, "window": POLICY_WIRE},
        })
        dup_win = frames_dup[-1]["result"]
        assert dup_win == {**rep_win, "duplicate": True}
        assert not any(
            f.get("method") == "event" and f["params"].get("event") == "session_tree_budget_config_changed"
            for f in frames_dup[:-1]
        )

        # Replace with cumulative + verify TUI render & status (root vs child view)
        frames_cum = await _request(owner_r, owner_w, 9, "session_tree_budget_set", {
            "session_id": sid,
            "operation_id": "op-cum-replace",
            "budget": {"limits": {"request_limit": 20, "token_limit": 5000, "provider_turn_limit": 15}, "window": None},
        })
        rep_cum = frames_cum[-1]["result"]
        owner_cum_events = [
            f["params"] for f in frames_cum[:-1]
            if f.get("method") == "event" and f["params"].get("event") == "session_tree_budget_config_changed"
        ]
        ev_cum = (
            owner_cum_events[0]
            if owner_cum_events
            else await await_or_fail(_event(owner_r, "session_tree_budget_config_changed"), what="cum config event")
        )
        assert ev_cum["data"]["change_id"] == rep_cum["change_id"]  # proves duplicate above emitted no event!
        cum_rendered = render_event(StreamEvent(StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED, data=ev_cum["data"]))
        assert cum_rendered is not None
        assert cum_rendered.plain == "root budget replaced: requests 0/20, tokens 0/5000, provider turns 0/15"

        child_meta = None
        app = SimpleNamespace(
            loop=loop, _agent_navigation=SimpleNamespace(child_metadata=lambda: child_meta),
            provider="codex", model="offline", _usage={}, _root_loop_state=lambda: "idle",
            _streaming=False, _spinner_active=False, _undo_candidate=None, _loop_state="idle",
            viewed_child_approvals=(), pending_approvals=(),
        )
        assert "budget 0%" in format_status(**viewed_session_status(app)).plain
        child_meta = {"handle": f"{sid}:1", "state": "running", "model": "offline"}
        child_segments = format_status(**viewed_session_status(app)).plain.split("  ")
        assert "budget 0%" not in child_segments
        assert "root budget 0%" in child_segments

        # Clear budget -> TUI render & status drops budget segment; external child check allows cleared root!
        frames_clear = await _request(owner_r, owner_w, 10, "session_tree_budget_set", {
            "session_id": sid, "operation_id": "op-clear-e2e", "budget": None,
        })
        cleared = frames_clear[-1]["result"]
        assert cleared["state"] == "cleared" and cleared["session_tree_budget"] is None
        owner_clear_events = [
            f["params"] for f in frames_clear[:-1]
            if f.get("method") == "event" and f["params"].get("event") == "session_tree_budget_config_changed"
        ]
        ev_clear = (
            owner_clear_events[0]
            if owner_clear_events
            else await await_or_fail(_event(owner_r, "session_tree_budget_config_changed"), what="clear event")
        )
        clear_rendered = render_event(StreamEvent(StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED, data=ev_clear["data"]))
        assert clear_rendered is not None and clear_rendered.plain == "root budget cleared"
        assert render_event(StreamEvent(StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED, data={"bad": 1})) is None

        child_meta = None
        assert "budget" not in format_status(**viewed_session_status(app)).plain
        child_meta = {"handle": f"{sid}:1", "state": "running", "model": "offline"}
        assert "budget" not in format_status(**viewed_session_status(app)).plain
        status_snap = capture_slash_status(
            loop, session_id=sid, provider="codex", model="offline",
            context_files=(), vim_mode=False, pending_approvals=(),
            usage_tracker=UsageTracker(loop.context_assembler), project_context_health=None,
        )
        assert "budget" not in _format_status(build_slash_status(status_snap))
        await loop.check_external_child_budget()  # cleared root does NOT raise ExternalHarnessBudgetRefusal!

        # Pre-ledger pending receipt retry via serve emits ONE event (duplicate:true), second retry emits NONE
        pending_req = BudgetConfig(BudgetLimits(25, 2500, 25), None)
        pending_ident = BudgetOperationIdentity.from_request(sid, "op-serve-pending-resume", pending_req)
        ops_path = home / "sessions" / sid / OPERATIONS_DIR / pending_ident.filename
        ops_path.write_bytes(encode_receipt(pending_receipt(pending_ident)))
        os.chmod(ops_path, 0o600)
        frames_pending = await _request(owner_r, owner_w, 11, "session_tree_budget_set", {
            "session_id": sid,
            "operation_id": "op-serve-pending-resume",
            "budget": {"limits": {"request_limit": 25, "token_limit": 2500, "provider_turn_limit": 25}, "window": None},
        })
        rep_pending = frames_pending[-1]["result"]
        assert rep_pending["duplicate"] is True and rep_pending["state"] == "active"
        pending_events = [
            f["params"] for f in frames_pending[:-1]
            if f.get("method") == "event" and f["params"].get("event") == "session_tree_budget_config_changed"
        ]
        ev_pending = (
            pending_events[0]
            if pending_events
            else await await_or_fail(_event(owner_r, "session_tree_budget_config_changed"), what="pending resume event")
        )
        assert ev_pending["data"]["change_id"] == rep_pending["change_id"]
        frames_pending_dup = await _request(owner_r, owner_w, 12, "session_tree_budget_set", {
            "session_id": sid,
            "operation_id": "op-serve-pending-resume",
            "budget": {"limits": {"request_limit": 25, "token_limit": 2500, "provider_turn_limit": 25}, "window": None},
        })
        assert frames_pending_dup[-1]["result"] == rep_pending
        assert not any(
            f.get("method") == "event" and f["params"].get("event") == "session_tree_budget_config_changed"
            for f in frames_pending_dup[:-1]
        )
        # Re-clear for the restart-resume-cleared check below
        re_clear = (await _request(owner_r, owner_w, 13, "session_tree_budget_set", {
            "session_id": sid, "operation_id": "op-reclear-e2e", "budget": None,
        }))[-1]["result"]
        assert re_clear["state"] == "cleared"
    finally:
        if obs_nowin_w is not None:
            obs_nowin_w.close()
            await obs_nowin_w.wait_closed()
        owner_w.close()
        await owner_w.wait_closed()
        await server.close()

    # 3) Restart server: resume cleared root without budget fields -> cleared owner bound, null projection;
    #    resume cleared root WITH legacy budget fields -> conflict (never reactivates);
    #    window request without session_tree_budget_windows_v1 -> -32602!
    server2 = ZetaServer(
        home=home, port=0, provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"),
    )
    r2, w2 = await _connect(server2)
    try:
        await _hello(r2, w2, [FEATURE, SET_FEATURE])
        conflict = (await _request(r2, w2, 2, "resume", {
            "session_id": sid, "session_tree_budget": LIMITS_WIRE,
        }))[-1]["error"]
        assert conflict["code"] == -32005 and conflict["data"]["code"] == "session_tree_budget_conflict"

        resumed = (await _request(r2, w2, 3, "resume", {"session_id": sid}))[-1]["result"]
        assert "session_tree_budget" not in resumed and "session_tree_budget_window" not in resumed
        assert server2.controllers.attached().runtime.loop.context_assembler.request_admission.tree_budget is not None

        no_win_err = (await _request(r2, w2, 4, "session_tree_budget_set", {
            "session_id": sid, "operation_id": "op-no-win-feat",
            "budget": {"limits": LIMITS_WIRE, "window": POLICY_WIRE},
        }))[-1]["error"]
        assert no_win_err["code"] == -32602
    finally:
        w2.close()
        await w2.wait_closed()
        await server2.close()

    # 4) Whole-root deletion removes session_tree_budget_operations/ with the root!
    ops_dir = home / "sessions" / sid / OPERATIONS_DIR
    assert ops_dir.is_dir() and list(ops_dir.iterdir())
    server3 = ZetaServer(
        home=home, port=0, provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"),
    )
    r3, w3 = await _connect(server3)
    try:
        await _hello(r3, w3, [])
        deleted = (await _request(r3, w3, 2, "delete_session", {"session_id": sid}))[-1]["result"]
        assert deleted["session_id"] == sid
        assert not (home / "sessions" / sid).exists()
        assert not ops_dir.exists()
    finally:
        w3.close()
        await w3.wait_closed()
        await server3.close()


async def test_root_retention_removes_operation_directory_with_root(tmp_path: Path) -> None:
    from zeta.core.session import SessionManager
    from zeta.session_retention import RetentionPlanner, retention_authority

    home = tmp_path / "retention-home"
    advance(home, expected_epoch=0, target_epoch=23)
    def _seed_root() -> tuple[str, str]:
        manager = SessionManager(home)
        try:
            opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
            sid_val = opened.metadata.session_id
            inc_val = opened.store.execution_lease.epoch
            opened.store.close()
            return sid_val, inc_val
        finally:
            manager._storage_lease.close()

    sid, inc = await asyncio.to_thread(_seed_root)
    owner = SessionTreeBudget(home, sid, inc, clock=_Clock())
    await owner.create(LIMITS)
    await owner.set_config("op-ret-1", BudgetConfig(BudgetLimits(20, 2000, 20), None))
    await owner.set_config("op-ret-2", None)

    root_dir = home / "sessions" / sid
    ops_dir = root_dir / OPERATIONS_DIR
    assert ops_dir.is_dir() and len(list(ops_dir.iterdir())) == 2

    now_ns = time.time_ns() + 60 * 86_400 * 1_000_000_000

    def run_retention() -> None:
        with open_writer(home) as lease:
            with RetentionPlanner(home, lease, now_ns=lambda: now_ns) as planner:
                preview = planner.run_pass(days=30)
                assert preview.complete and preview.preview is not None and sid in preview.preview.root_ids
            assert retention_authority(home, lease, days=lambda: 30).applied
            with RetentionPlanner(home, lease, now_ns=lambda: now_ns) as planner:
                deleted = False
                for _ in range(30):
                    result = planner.run_pass(days=30)
                    if result.mode == "deleted":
                        deleted = True
                        break
                assert deleted

    await asyncio.to_thread(run_retention)
    assert not root_dir.exists()
    assert not ops_dir.exists()


async def test_window_event_generation_id_is_field_gated_live_and_in_history(tmp_path: Path) -> None:
    home = tmp_path / "win-gate"
    advance(home, expected_epoch=0, target_epoch=23)
    server = ZetaServer(
        home=home, port=0, provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"),
    )
    owner_r, owner_w = await _connect(server)
    win_only_r, win_only_w = await open_serve_tcp(server)
    try:
        await _hello(owner_r, owner_w, [
            FEATURE, WINDOW_FEATURE, SET_FEATURE, "serve_observers", "multi_controller",
            "session_replay_seq",
        ])
        await _hello(win_only_r, win_only_w, [
            "serve_observers", "session_replay_seq", FEATURE, WINDOW_FEATURE,
        ], role="observer")

        created = (await _request(owner_r, owner_w, 2, "new_session", {
            "session_tree_budget": {"request_limit": 5, "token_limit": 100, "provider_turn_limit": 5},
            "session_tree_budget_window": POLICY_WIRE,
        }))[-1]["result"]
        sid = created["session"]["session_id"]
        await _request(win_only_r, win_only_w, 2, "session_history_and_subscribe", {"session_id": sid})

        loop = server.controllers.resident(sid).runtime.loop
        # The first set migrates the v2 root to v4; its generation is G2.
        await loop.set_session_tree_budget("op-v4", BudgetConfig(BudgetLimits(5, 100, 5), POLICY))
        owner = await loop.prepare_session_tree_budget()
        t = await owner.admit_turn(BudgetSource(sid, "foreground"))
        a = await t.admit_attempt()
        await a.settle({"input_tokens": 80, "output_tokens": 0})
        await t.retire()

        ev_owner = await await_or_fail(_event(owner_r, "session_tree_budget_window_changed"), what="owner win event")
        ev_obs = await await_or_fail(_event(win_only_r, "session_tree_budget_window_changed"), what="obs win event")
        assert ev_owner["data"]["generation_id"] == 2
        assert "generation_id" not in ev_obs["data"]

        h_owner = (await _request(owner_r, owner_w, 3, "session_history", {"session_id": sid}))[-1]["result"]["messages"]
        h_obs = (await _request(win_only_r, win_only_w, 3, "session_history", {"session_id": sid}))[-1]["result"]["messages"]
        owner_rows = [r for r in h_owner if r.get("event") == "session_tree_budget_window_changed"]
        obs_rows = [r for r in h_obs if r.get("event") == "session_tree_budget_window_changed"]
        assert len(owner_rows) == len(obs_rows) == 1
        assert owner_rows[0]["data"]["generation_id"] == 2
        assert "generation_id" not in obs_rows[0]["data"]
    finally:
        win_only_w.close()
        await win_only_w.wait_closed()
        owner_w.close()
        await owner_w.wait_closed()
        await server.close()




_RESIDENT = {
    "limits": budget_module.RESIDENT_LIMITS,
    "window_policy": budget_module.RESIDENT_WINDOW_POLICY,
    "assignment_limit": budget_module.RESIDENT_ASSIGNMENT_LIMIT,
}


def _operation_files(root_dir: Path) -> list[str]:
    operations = root_dir / OPERATIONS_DIR
    return sorted(path.name for path in operations.iterdir()) if operations.exists() else []


@pytest.mark.parametrize(
    "request_config",
    [
        None,
        BudgetConfig(LIMITS, None),
        BudgetConfig(LIMITS, POLICY),
        BudgetConfig(budget_module.RESIDENT_LIMITS, budget_module.RESIDENT_WINDOW_POLICY),
    ],
    ids=["clear", "replace_cumulative", "replace_utc_day", "replace_with_resident_config"],
)
async def test_set_config_on_resident_v3_root_conflicts_without_mutation(
    tmp_path: Path, request_config: BudgetConfig | None,
) -> None:
    root_dir = _prepare_root(tmp_path)
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    await owner.create(_RESIDENT["limits"], window_policy=_RESIDENT["window_policy"],
                       assignment_limit=_RESIDENT["assignment_limit"])
    sidecar = root_dir / "session_tree_budget.json"
    before = sidecar.read_bytes()
    assert json.loads(before)["version"] == 3

    with pytest.raises(BudgetConflict):
        await owner.set_config("op-resident", request_config)

    assert sidecar.read_bytes() == before
    assert _operation_files(root_dir) == []


async def _v4_cumulative(owner: SessionTreeBudget) -> None:
    await owner.create(LIMITS)
    await owner.set_config("op-v4", BudgetConfig(LIMITS, None))


async def _v4_utc_day_with_resident_limits(owner: SessionTreeBudget) -> None:
    await owner.create(_RESIDENT["limits"], window_policy=_RESIDENT["window_policy"])
    await owner.set_config("op-v4", BudgetConfig(_RESIDENT["limits"], _RESIDENT["window_policy"]))


async def _v4_cleared(owner: SessionTreeBudget) -> None:
    await owner.create(LIMITS)
    await owner.set_config("op-clear", None)


@pytest.mark.parametrize(
    "make_v4",
    [_v4_cumulative, _v4_utc_day_with_resident_limits, _v4_cleared],
    ids=["active_cumulative", "active_utc_day_resident_limits", "cleared"],
)
async def test_resident_provisioning_on_v4_root_conflicts_without_mutation(tmp_path: Path, make_v4) -> None:
    root_dir = _prepare_root(tmp_path)
    owner = SessionTreeBudget(tmp_path, _ROOT_ID, _OWNER, clock=_Clock())
    await make_v4(owner)
    sidecar = root_dir / "session_tree_budget.json"
    before = sidecar.read_bytes()
    assert json.loads(before)["version"] == 4
    operations = _operation_files(root_dir)

    with pytest.raises(BudgetConflict) as conflict:
        await owner.create(_RESIDENT["limits"], window_policy=_RESIDENT["window_policy"],
                           assignment_limit=_RESIDENT["assignment_limit"])

    assert conflict.value.window_conflict is True
    assert sidecar.read_bytes() == before
    assert _operation_files(root_dir) == operations
