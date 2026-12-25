from __future__ import annotations

import asyncio
import copy
import json
import os
import stat
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.test_session_tree_budget_enforcement import (
    _Attempt,
    _Backend,
    _control,
    _end,
)
from zeta.core import session_files, session_tree_budget
from zeta.core.context_parts.admission import SessionRequestAdmission
from zeta.core.session import SessionManager
from zeta.core.session_tree_budget import (
    RESIDENT_ASSIGNMENT_LIMIT,
    BudgetCapacityRefusal,
    BudgetEnableBusy,
    RelayEnvelope,
    SessionTreeBudget,
    render_resident_reply_body,
    resident_reply_id,
)
from zeta.core.session_tree_budget import ledger as budget_ledger
from zeta.core.session_tree_budget._resident import (
    _MAX_RESIDENT_RECONCILIATION,
    _MAX_RESIDENT_RECORD_BYTES,
    canonical_record_bytes,
)
from zeta.core.session_tree_budget.ledger import (
    _MAX_ATTEMPT_TOKENS,
    _MAX_BYTES,
    _MAX_LIMIT,
    RESIDENT_LIMITS,
    RESIDENT_WINDOW_POLICY,
    BudgetConflict,
    BudgetCounters,
    BudgetError,
    BudgetLimits,
    BudgetSource,
    BudgetWindowPolicy,
    BudgetWindowSnapshot,
    _WindowLedger,
)
from zeta.memory.provider import complete_reconciliation
from zeta.protocol.types import MessageOrigin, StreamEventType
from zeta.protocol.usage import normalize_usage
from zeta.providers.completion import CompletionRetryBudget
from zeta.relay.bridge import RelayBridge
from zeta.relay.client import RelayError, RelayTransportError, Sent
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.storage_format import (
    FEATURE_EPOCHS,
    WRITER_EPOCH,
    StorageFeature,
    StorageFormatError,
    advance,
    open_writer,
)
from zeta.telemetry import Telemetry

_RESIDENT_EPOCH = FEATURE_EPOCHS[StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1]
pytestmark = [pytest.mark.asyncio, pytest.mark.platform]

_DAY_1 = "2026-12-17"
_DAY_2 = "2026-12-18"
_DAY_3 = "2026-12-19"
_T1 = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)
_T2 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
_T3 = datetime(2026, 12, 19, 0, 0, 0, tzinfo=UTC)
_ROOT_ID = "a" * 32
_OWNER_INC = "b" * 32
_ROOT_SRC = BudgetSource(_ROOT_ID, "foreground")
_CHILD_SRC = BudgetSource("c" * 32, "background")
_MAX_ADDR = f"{'m' * 32}/{'p' * 128}/{'a' * 32}"
_MAX_TITLE = "T" * 64


@dataclass
class Clock:
    now: datetime = _T1

    def utc_now(self) -> datetime:
        return self.now


def _hex_id(n: int) -> str:
    return f"{n:032x}"


def _setup_home(tmp_path: Path, *, epoch: int = WRITER_EPOCH) -> tuple[Path, Path]:
    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=epoch)
    session_dir = home / "sessions" / _ROOT_ID
    session_dir.mkdir(parents=True)
    return home, session_dir / "session_tree_budget.json"


def _canonical_bytes(data: dict) -> bytes:
    return (json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n").encode()


def _write_sidecar(sidecar: Path, data: dict) -> bytes:
    raw = _canonical_bytes(data)
    sidecar.write_bytes(raw)
    os.chmod(sidecar, 0o600)
    return raw


def _envelope(aid: str, *, to: str = "mac/proj/agent", title: str = "resident notice") -> RelayEnvelope:
    return RelayEnvelope(to=to, in_reply_to=aid, title=title)


def _worst_case_record(aid: str, *, body_code: str = "provider_unavailable") -> dict:
    return {
        "assignment_id": aid,
        "state": "relay_accepted",
        "reserved_at": "2026-12-17T00:00:00.000000Z",
        "started_at": "2026-12-17T00:00:01.000000Z",
        "reply_intent_at": "2026-12-17T00:00:02.000000Z",
        "relay_accepted_at": "2026-12-17T00:00:03.000000Z",
        "reply_id": resident_reply_id(aid),
        "to": _MAX_ADDR,
        "in_reply_to": aid,
        "kind": "reply",
        "title": _MAX_TITLE,
        "body_code": body_code,
        "window_id": _DAY_1,
    }


def _v3_payload(*, current: str = _DAY_1, used: dict | None = None,
                assignment_ids: list[str] | None = None,
                reconciliation: list[dict] | None = None,
                markers: list[dict] | None = None,
                outbox: list[dict] | None = None,
                extra_windows: dict | None = None) -> dict:
    windows = {
        current: {
            "used": dict(used or {"requests": 0, "tokens": 0, "provider_turns": 0}),
            "updated_at": f"{current}T12:00:00.000000Z",
            "assignment_ids": list(assignment_ids or []),
        },
        **(extra_windows or {}),
    }
    return {
        "version": 3,
        "root_session_id": _ROOT_ID,
        "config": {
            "limits": {"requests": _MAX_LIMIT, "tokens": 5_000_000, "provider_turns": _MAX_LIMIT},
            "policy": {"kind": "utc_day", "warning_percents": [80]},
            "assignment_limit": 200,
        },
        "current_window_id": current,
        "windows": windows,
        "in_flight_attempts": list(markers or []),
        "outbox": list(outbox or []),
        "resident_reconciliation": list(reconciliation or []),
    }


def _padding_outbox_events(root: str, target_free_bytes: int, base_payload: dict) -> list[dict]:
    """Build valid older-day renewal events in O(n) so the v3 projected size leaves exact spare bytes."""
    ledger = _WindowLedger.parse(copy.deepcopy(base_payload), root)
    _, start_proj = ledger.encode_checked()
    # Measure exact byte cost of one renewal event + one older bucket once.
    day = datetime(2016, 1, 2, tzinfo=UTC).date()
    sample_wid = day.isoformat()
    sample_prev = (day - timedelta(days=1)).isoformat()
    sample_stamp = f"{sample_wid}T00:00:00.000000Z"
    sample_snap = ledger._snapshot(sample_wid, {"requests": 0, "tokens": 0, "provider_turns": 0}, 0, sample_stamp)
    sample_event = ledger._event_payload("renewal", sample_snap, previous_window_id=sample_prev, skipped_windows=0)
    sample_bucket = {"used": {"requests": 0, "tokens": 0, "provider_turns": 0}, "updated_at": sample_stamp}
    per_entry_bytes = (
        len(canonical_record_bytes(sample_event))
        + len(f',"{sample_wid}":'.encode())
        + len(canonical_record_bytes(sample_bucket))
        + 1
    )
    budget_bytes = _MAX_BYTES - target_free_bytes - start_proj
    count = max(0, budget_bytes // per_entry_bytes)
    events: list[dict] = []
    extra_windows: dict[str, dict] = {}
    for offset in range(count):
        cur_day = day + timedelta(days=offset)
        wid = cur_day.isoformat()
        prev = (cur_day - timedelta(days=1)).isoformat()
        stamp = f"{wid}T00:00:00.000000Z"
        snap = ledger._snapshot(wid, {"requests": 0, "tokens": 0, "provider_turns": 0}, 0, stamp)
        events.append(ledger._event_payload("renewal", snap, previous_window_id=prev, skipped_windows=0))
        extra_windows[wid] = {"used": {"requests": 0, "tokens": 0, "provider_turns": 0}, "updated_at": stamp}
    base_payload["windows"] = {**base_payload["windows"], **extra_windows}
    base_payload["outbox"] = [*base_payload["outbox"], *events]
    # Trim any overshoot from first-comma / digit boundaries, or top up by 1-2 items.
    while True:
        try:
            _, proj = _WindowLedger.parse(copy.deepcopy(base_payload), root).encode_checked()
        except BudgetError:
            proj = _MAX_BYTES + 1
        if _MAX_BYTES - proj >= target_free_bytes:
            break
        removed = base_payload["outbox"].pop()
        del base_payload["windows"][removed["window_id"]]
        events.pop()
    next_offset = count
    while True:
        cur_day = day + timedelta(days=next_offset)
        wid = cur_day.isoformat()
        prev = (cur_day - timedelta(days=1)).isoformat()
        stamp = f"{wid}T00:00:00.000000Z"
        snap = ledger._snapshot(wid, {"requests": 0, "tokens": 0, "provider_turns": 0}, 0, stamp)
        ev = ledger._event_payload("renewal", snap, previous_window_id=prev, skipped_windows=0)
        bkt = {"used": {"requests": 0, "tokens": 0, "provider_turns": 0}, "updated_at": stamp}
        cand = {**base_payload, "windows": {**base_payload["windows"], wid: bkt}, "outbox": [*base_payload["outbox"], ev]}
        try:
            _, proj = _WindowLedger.parse(copy.deepcopy(cand), root).encode_checked()
        except BudgetError:
            break
        if _MAX_BYTES - proj < target_free_bytes:
            break
        base_payload["windows"][wid] = bkt
        base_payload["outbox"].append(ev)
        events.append(ev)
        next_offset += 1
    return events


async def test_worst_case_768_byte_record_and_full_512_record_200_id_ledger_bound(tmp_path):
    assert _MAX_RESIDENT_RECONCILIATION == 512
    assert _MAX_RESIDENT_RECORD_BYTES == 768
    assert len(_MAX_ADDR) == 194
    assert len(_MAX_TITLE) == 64

    worst = _worst_case_record(_hex_id(1))
    record_bytes = len(canonical_record_bytes(worst))
    assert record_bytes <= _MAX_RESIDENT_RECORD_BYTES
    assert record_bytes >= 680

    ids = [_hex_id(i) for i in range(1, 201)]
    recs = [_worst_case_record(_hex_id(i)) for i in range(1, 513)]
    payload = _v3_payload(assignment_ids=ids, reconciliation=recs)
    ledger = _WindowLedger.parse(payload, _ROOT_ID)
    raw, projected = ledger.encode_checked()
    assert len(raw) < _MAX_BYTES
    assert projected < _MAX_BYTES
    assert _MAX_BYTES - projected > 600_000

    home, sidecar = _setup_home(tmp_path)
    _write_sidecar(sidecar, payload)
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=Clock(_T1))
    snap = await owner.snapshot()
    assert isinstance(snap, BudgetWindowSnapshot)
    assert snap.assignments is not None
    assert (snap.assignments.used, snap.assignments.remaining, snap.assignments.reconciling) == (200, 0, 512)
    assert len(await owner.resident_reconciliation()) == 512


async def test_v2_readable_unchanged_and_explicit_v2_to_v3_upgrade_and_old_writer_refusal(tmp_path):
    home, sidecar = _setup_home(tmp_path, epoch=_RESIDENT_EPOCH - 1)
    clock = Clock(_T1)
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    # The preceding mesh epoch supports v2 but rejects resident v3 creation.
    await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY)
    v2_bytes = sidecar.read_bytes()
    assert json.loads(v2_bytes)["version"] == 2
    with pytest.raises(BudgetError, match="advanced storage epoch"):
        await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)
    assert sidecar.read_bytes() == v2_bytes

    # Snapshot / provider turn at the resident epoch keeps v2 unchanged without implicit upgrade.
    advance(home, expected_epoch=_RESIDENT_EPOCH - 1, target_epoch=_RESIDENT_EPOCH)
    snap = await owner.snapshot()
    assert isinstance(snap, BudgetWindowSnapshot) and snap.assignments is None
    assert sidecar.read_bytes() == v2_bytes
    turn = await owner.admit_turn(_ROOT_SRC)
    attempt = await turn.admit_attempt()
    # Active marker blocks v2 -> v3 upgrade (not idle).
    with pytest.raises(BudgetEnableBusy):
        await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)
    await attempt.settle(normalize_usage({"input_tokens": 100, "output_tokens": 50}))
    assert json.loads(sidecar.read_bytes())["version"] == 2

    # Explicit idle provisioning upgrades matching v2 -> v3 preserving provider usage.
    upgraded = await owner.create(
        RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=RESIDENT_ASSIGNMENT_LIMIT,
    )
    assert isinstance(upgraded, BudgetWindowSnapshot) and upgraded.assignments is not None
    assert upgraded.used == BudgetCounters(1, 150, 1)
    assert upgraded.assignments.limit == 200 and upgraded.assignments.used == 0
    assert json.loads(sidecar.read_bytes())["version"] == 3

    # Both parent build capabilities refuse the integrated home without mutating it.
    before_bytes = sidecar.read_bytes()
    manifest = home / "storage-format.json"
    manifest_bytes = manifest.read_bytes()
    for capability in (22, _RESIDENT_EPOCH - 1):
        with pytest.raises(StorageFormatError, match=f"stored format {_RESIDENT_EPOCH} is newer than writer capability {capability}"):
            await asyncio.to_thread(open_writer, home, capability=capability)
    assert manifest.read_bytes() == manifest_bytes
    assert sidecar.read_bytes() == before_bytes

    # Conflicting v2 root cannot upgrade to v3.
    other_dir = home / "sessions" / ("d" * 32)
    other_dir.mkdir(parents=True)
    other = SessionTreeBudget(home, "d" * 32, _OWNER_INC, clock=clock)
    await other.create(BudgetLimits(10, 1000, 10), window_policy=BudgetWindowPolicy((80,)))
    with pytest.raises(BudgetConflict):
        await other.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)
    assert json.loads((other_dir / "session_tree_budget.json").read_bytes())["version"] == 2


async def test_v3_parser_fail_closed_matrix(tmp_path):
    home, sidecar = _setup_home(tmp_path)
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=Clock(_T1))
    aid = _hex_id(1)
    base = _v3_payload(
        assignment_ids=[aid],
        reconciliation=[{"assignment_id": aid, "state": "reserved", "reserved_at": "2026-12-17T12:00:00.000000Z"}],
    )
    _write_sidecar(sidecar, base)
    assert (await owner.snapshot()).assignments.used == 1

    bad_cases = [
        # Wrong root
        {**base, "root_session_id": "f" * 32},
        # Wrong assignment_limit
        {**base, "config": {**base["config"], "assignment_limit": 201}},
        {**base, "config": {**base["config"], "assignment_limit": True}},
        # Wrong limits / policy for v3
        {**base, "config": {**base["config"], "limits": {"requests": 10, "tokens": 5_000_000, "provider_turns": 10}}},
        {**base, "config": {**base["config"], "policy": {"kind": "utc_day", "warning_percents": [70]}}},
        # Missing / extra top-level keys
        {k: v for k, v in base.items() if k != "resident_reconciliation"},
        {**base, "extra": 1},
        # Unsorted or duplicate assignment_ids
        {**base, "windows": {_DAY_1: {**base["windows"][_DAY_1], "assignment_ids": [_hex_id(2), _hex_id(1)]}}},
        {**base, "windows": {_DAY_1: {**base["windows"][_DAY_1], "assignment_ids": [_hex_id(1), _hex_id(1)]}}},
        # >200 assignment_ids
        {**base, "windows": {_DAY_1: {**base["windows"][_DAY_1], "assignment_ids": [_hex_id(i) for i in range(1, 202)]}}},
        # Invalid reconciliation state / keys / ordering / timestamp / fields
        {**base, "resident_reconciliation": [{"assignment_id": aid, "state": "bogus", "reserved_at": "2026-12-17T12:00:00.000000Z"}]},
        {**base, "resident_reconciliation": [{"assignment_id": aid, "state": "reserved", "reserved_at": "2026-12-17T12:00:00.000000Z", "extra": 1}]},
        {**base, "resident_reconciliation": [{"assignment_id": aid, "state": "started", "reserved_at": "2026-12-17T12:00:01.000000Z", "started_at": "2026-12-17T12:00:00.000000Z"}]},
        {**base, "resident_reconciliation": [{**_worst_case_record(aid), "state": "reply_intent"}]},  # has relay_accepted_at
        {**base, "resident_reconciliation": [{**_worst_case_record(aid), "reply_id": "0" * 32}]},
        {**base, "resident_reconciliation": [{**_worst_case_record(aid), "to": "invalid-address"}]},
        {**base, "resident_reconciliation": [{**_worst_case_record(aid), "title": "x" * 65}]},
        {**base, "resident_reconciliation": [{**_worst_case_record(aid), "title": "bad\nline"}]},
        {**base, "resident_reconciliation": [{**_worst_case_record(aid), "body_code": "free_form"}]},
        {**base, "resident_reconciliation": [
            {"assignment_id": _hex_id(2), "state": "reserved", "reserved_at": "2026-12-17T12:00:00.000000Z"},
            {"assignment_id": _hex_id(1), "state": "reserved", "reserved_at": "2026-12-17T12:00:00.000000Z"},
        ]},
        # >512 reconciliation rows
        {**base, "resident_reconciliation": [
            {"assignment_id": _hex_id(i), "state": "reserved", "reserved_at": "2026-12-17T12:00:00.000000Z"}
            for i in range(1, 514)
        ]},
    ]
    for case in bad_cases:
        _write_sidecar(sidecar, case)
        with pytest.raises(BudgetError):
            await owner.snapshot()

    # Older bucket containing assignment_ids is invalid.
    old_snap = _WindowLedger.parse(base, _ROOT_ID)._snapshot(_DAY_1, {"requests": 0, "tokens": 0, "provider_turns": 0}, 0, "2026-12-17T12:00:00.000000Z")
    old_event = _WindowLedger.parse(base, _ROOT_ID)._event_payload("renewal", old_snap, previous_window_id="2026-12-16", skipped_windows=0)
    old_with_ids = _v3_payload(
        current=_DAY_2,
        outbox=[old_event],
        extra_windows={_DAY_1: {"used": {"requests": 0, "tokens": 0, "provider_turns": 0}, "updated_at": "2026-12-17T12:00:00.000000Z", "assignment_ids": []}},
    )
    _write_sidecar(sidecar, old_with_ids)
    with pytest.raises(BudgetError):
        await owner.snapshot()

    # Unsafe mode / hardlink / symlink fail closed.
    _write_sidecar(sidecar, base)
    os.chmod(sidecar, 0o644)
    with pytest.raises(BudgetError):
        await owner.snapshot()
    os.chmod(sidecar, 0o600)
    hardlink = sidecar.with_name("hardlink.json")
    os.link(sidecar, hardlink)
    try:
        with pytest.raises(BudgetError):
            await owner.snapshot()
    finally:
        hardlink.unlink()
    target = sidecar.with_name("target.json")
    sidecar.rename(target)
    sidecar.symlink_to(target)
    try:
        with pytest.raises(BudgetError):
            await owner.snapshot()
    finally:
        sidecar.unlink()
        target.rename(sidecar)
    assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600


async def test_admit_assignments_199_200_201_concurrency_duplicates_and_transitions(tmp_path):
    home, sidecar = _setup_home(tmp_path)
    clock = Clock(_T1)
    owner_a = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    owner_b = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    await owner_a.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)

    # Seed 199 assignments (reverse caller order -> caller order preserved, storage sorted ascending).
    initial_ids = [_hex_id(i) for i in range(199, 0, -1)]
    batch = await owner_a.admit_assignments(initial_ids)
    assert [item.assignment_id for item in batch.items] == initial_ids
    assert all(item.status == "admitted" for item in batch.items)
    assert batch.assignments.used == 199 and batch.assignments.remaining == 1
    assert batch.window_snapshot.used == BudgetCounters(0, 0, 0)  # never changes provider counters
    stored = json.loads(sidecar.read_bytes())
    assert stored["windows"][_DAY_1]["assignment_ids"] == sorted(initial_ids)

    # Duplicate admission does not charge slot 200.
    dup = await owner_a.admit_assignments([_hex_id(50), _hex_id(1)])
    assert [item.status for item in dup.items] == ["duplicate", "duplicate"]
    assert dup.assignments.used == 199

    # Race two owners for slot 200 vs 201 under the root flock.
    id_200, id_201 = _hex_id(200), _hex_id(201)
    res_a, res_b = await await_or_fail(
        asyncio.gather(owner_a.admit_assignments([id_200]), owner_b.admit_assignments([id_201])),
        what="concurrent 199/200/201 admission",
    )
    statuses = sorted([res_a.items[0].status, res_b.items[0].status])
    assert statuses == ["admitted", "limit_refused"]
    winner = id_200 if res_a.items[0].status == "admitted" else id_201
    loser = id_201 if winner == id_200 else id_200

    # Transitions: reserved -> started -> finish (normal completion).
    await owner_a.mark_assignments_started([winner])
    with pytest.raises(BudgetError):
        await owner_a.mark_assignments_started([winner])  # cannot start twice
    await owner_a.finish_assignment(winner)
    await owner_a.finish_assignment(winner)  # idempotent

    # Terminal reply sequence for over-limit item: stage -> relay_accepted -> finish.
    env = _envelope(loser, title="limit reached")
    intent = await owner_a.stage_terminal_reply(loser, "assignment_limit", env)
    assert intent.reply_id == resident_reply_id(loser)
    assert intent.body == render_resident_reply_body("assignment_limit", _DAY_1)
    # Idempotent replay with same envelope; conflict with changed envelope.
    assert await owner_a.stage_terminal_reply(loser, "assignment_limit", env) == intent
    with pytest.raises(BudgetError):
        await owner_a.stage_terminal_reply(loser, "assignment_limit", _envelope(loser, title="different"))
    # Cannot finish before relay_accepted.
    with pytest.raises(BudgetError):
        await owner_a.finish_assignment(loser)
    await owner_a.mark_replies_accepted((loser,))
    await owner_a.mark_replies_accepted((loser,))  # idempotent
    await owner_a.finish_assignment(loser)
    assert len(await owner_a.resident_reconciliation()) == 199


async def test_513_backlog_stable_prefix_and_utc_rollover_preservation(tmp_path):
    home, sidecar = _setup_home(tmp_path)
    clock = Clock(_T1)
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)

    # 515 ordered candidates with refusal envelopes: 200 admitted, 312 limit_refused, 3 capacity_deferred.
    ids = [_hex_id(i) for i in range(1, 516)]
    envelopes = {aid: _envelope(aid) for aid in ids}
    batch = await owner.admit_assignments(ids, refusal_envelopes=envelopes)
    assert batch.available_reconciliation == 512
    assert [i.status for i in batch.items[:200]] == ["admitted"] * 200
    assert [i.status for i in batch.items[200:512]] == ["limit_refused"] * 312
    assert [i.status for i in batch.items[512:]] == ["capacity_deferred"] * 3
    assert batch.assignments.used == 200 and batch.assignments.reconciling == 512

    # Transition diverse states before UTC rollover: reserved, started, reply_intent, relay_accepted.
    await owner.mark_assignments_started([_hex_id(1)])
    await owner.mark_replies_accepted((_hex_id(201),))

    # Backward clock movement does not reopen an older day.
    clock.now = _T1 - timedelta(days=2)
    assert (await owner.snapshot()).window_id == _DAY_1

    # Advance across UTC rollover (skip 1 day -> DAY_3): old assignment_ids cleared, ALL 512 rows preserved!
    clock.now = _T3
    snap = await owner.snapshot()
    assert snap.window_id == _DAY_3
    assert snap.assignments.used == 0 and snap.assignments.remaining == 200 and snap.assignments.reconciling == 512
    stored = json.loads(sidecar.read_bytes())
    assert stored["windows"][_DAY_3]["assignment_ids"] == []
    assert "assignment_ids" not in stored["windows"].get(_DAY_1, {})

    # While 512 prior-day rows occupy capacity, new-day candidates are capacity_deferred (no bypass!).
    next_batch = await owner.admit_assignments(ids[512:], refusal_envelopes=envelopes)
    assert next_batch.available_reconciliation == 0
    assert [i.status for i in next_batch.items] == ["capacity_deferred"] * 3

    # Completing 2 prior-day rows opens exactly 2 slots for the next stable prefix.
    await owner.finish_assignment(_hex_id(1))
    await owner.finish_assignment(_hex_id(201))
    drained = await owner.admit_assignments(ids[512:], refusal_envelopes=envelopes)
    assert drained.available_reconciliation == 2
    assert [i.status for i in drained.items] == ["admitted", "admitted", "capacity_deferred"]
    assert drained.assignments.used == 2 and drained.assignments.reconciling == 512


@pytest.mark.parametrize("case", ["same-session", "another-session-in-root-tree"])
async def test_near_ceiling_provider_attempt_capacity_refusal_and_terminal_recovery(tmp_path, case):
    """Exact design round-4 regression: short active started row blocks marker+warning via 768-byte projection."""
    home, sidecar = _setup_home(tmp_path)
    clock = Clock(_T1)
    root_owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    await root_owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)

    caller_owner = (
        root_owner if case == "same-session"
        else SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    )
    caller_source = _ROOT_SRC if case == "same-session" else _CHILD_SRC
    # 1. Obtain a valid TurnLease before filling the ledger near 1 MiB.
    turn_lease = await caller_owner.admit_turn(caller_source)

    # 2. Commit a valid v3 ledger just below 1 MiB with requests 1 charge below 80% warning
    #    and one deliberately short active started row.
    aid = _hex_id(42)
    one_below_warning = (_MAX_LIMIT * 80) // 100
    assert one_below_warning * 100 < _MAX_LIMIT * 80 <= (one_below_warning + 1) * 100
    short_started = {
        "assignment_id": aid,
        "state": "started",
        "reserved_at": "2026-12-17T12:00:00.000000Z",
        "started_at": "2026-12-17T12:00:00.000000Z",
    }
    base = _v3_payload(
        used={"requests": one_below_warning, "tokens": 0, "provider_turns": 1},
        assignment_ids=[aid],
        reconciliation=[short_started],
    )
    # Measure exact projected growth of marker + warning outbox + settlement headroom.
    probe = _WindowLedger.parse(copy.deepcopy(base), _ROOT_ID)
    probe._observed_at = "2026-12-17T12:00:00.000000Z"
    _, base_proj = probe.encode_checked()
    probe.markers.append({
        "id": "e" * 32, "owner_incarnation": _OWNER_INC,
        "source_session_id": caller_source.session_id, "source_kind": caller_source.kind,
        "window_id": _DAY_1, "created_at": "2026-12-17T12:00:00.000000Z",
    })
    probe.charge("requests", 1, caller_source)
    probe_raw, probe_proj = probe.encode_checked()
    needed_proj_delta = probe_proj - base_proj
    needed_raw_delta = len(probe_raw) - len(_canonical_bytes(base))
    assert needed_proj_delta > needed_raw_delta + 500
    # Leave spare projected bytes strictly LESS than needed_proj_delta, but MORE than needed_proj_delta - 768
    # (so actual bytes fit, projected exceeds before finish, and projected fits after finish frees 768 bytes!).
    target_free = needed_proj_delta - 750
    _padding_outbox_events(_ROOT_ID, target_free, base)
    ledger_now = _WindowLedger.parse(copy.deepcopy(base), _ROOT_ID)
    raw_before, proj_before = ledger_now.encode_checked()
    spare_proj = _MAX_BYTES - proj_before
    assert spare_proj < needed_proj_delta
    assert spare_proj + _MAX_RESIDENT_RECORD_BYTES > needed_proj_delta
    assert len(raw_before) + needed_raw_delta <= _MAX_BYTES

    on_disk_before = _write_sidecar(sidecar, base)
    updates_seen: list = []
    window_events_seen: list = []
    caller_owner.on_update = updates_seen.append

    async def _capture_events(events):
        window_events_seen.append(events)

    caller_owner.on_window_events = _capture_events
    backend = _Backend(_Attempt([_end()]))

    # 3. Attempting provider dispatch via admit_attempt fails with BudgetCapacityRefusal before dispatch.
    with pytest.raises(BudgetCapacityRefusal) as exc_info:
        await turn_lease.admit_attempt()
    exc = exc_info.value
    assert exc.code == "session_tree_budget_capacity_reserved"
    assert exc.reason == "resident_reservation"
    assert exc.provider_error is False
    assert exc.snapshot.used.requests == one_below_warning
    assert exc.snapshot.in_flight == 0
    assert exc.snapshot.exhausted == ()
    assert backend.dispatched == 0 and backend.opened == []
    assert sidecar.read_bytes() == on_disk_before
    assert updates_seen == [] and window_events_seen == []
    assert (await root_owner.snapshot()).used.requests == one_below_warning

    # 4. Transition the same short started row to a maximum-size ledger_capacity terminal intent -> succeeds!
    max_env = RelayEnvelope(to=_MAX_ADDR, in_reply_to=aid, title=_MAX_TITLE)
    intent = await root_owner.stage_terminal_reply(aid, "ledger_capacity", max_env)
    assert intent.body_code == "ledger_capacity"
    await root_owner.mark_replies_accepted((aid,))
    await root_owner.finish_assignment(aid)

    # 5. Now the previously refused attempt admission commits its marker and warning outbox!
    attempt = await turn_lease.admit_attempt()
    assert attempt.update.snapshot.used.requests == one_below_warning + 1
    assert attempt.update.snapshot.in_flight == 1
    stored_after = json.loads(sidecar.read_bytes())
    assert len(stored_after["in_flight_attempts"]) == 1
    assert any(
        ev["transition"] == "warning" and ev["metric"] == "requests"
        for ev in stored_after["outbox"]
    )
    await attempt.settle(None)


async def test_near_ceiling_zero_active_rows_actual_oversize_returns_capacity_refusal(tmp_path):
    """Zero-active-row v3 ledger near 1 MiB maps actual-byte oversize on turn/attempt admission to BudgetCapacityRefusal."""
    home, sidecar = _setup_home(tmp_path)
    clock = Clock(_T1)
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)

    # Obtain a valid TurnLease before filling the ledger near 1 MiB.
    turn_lease = await owner.admit_turn(_ROOT_SRC)

    # Build a valid v3 ledger with ZERO active reconciliation rows and committed outbox right below 1 MiB.
    # provider_turns is 1 below 80% warning so admit_turn adds a warning event (>400 bytes), and
    # admit_attempt adds an in-flight marker (~190 bytes); leave < 120 actual bytes spare so BOTH
    # fail on actual encoded bytes > _MAX_BYTES (not merely projected headroom).
    one_below_turn_warn = (_MAX_LIMIT * 80) // 100
    assert one_below_turn_warn * 100 < _MAX_LIMIT * 80 <= (one_below_turn_warn + 1) * 100
    base = _v3_payload(
        used={"requests": 0, "tokens": 0, "provider_turns": one_below_turn_warn},
        assignment_ids=[],
        reconciliation=[],
    )
    _padding_outbox_events(_ROOT_ID, 0, base)
    extra_idx = 1
    while True:
        raw_now, proj_now = _WindowLedger.parse(copy.deepcopy(base), _ROOT_ID).encode_checked()
        assert len(raw_now) == proj_now
        if _MAX_BYTES - len(raw_now) < 120:
            break
        base["windows"][_DAY_1]["assignment_ids"].append(_hex_id(extra_idx))
        base["windows"][_DAY_1]["assignment_ids"].sort()
        extra_idx += 1

    raw_before, proj_before = _WindowLedger.parse(copy.deepcopy(base), _ROOT_ID).encode_checked()
    assert len(raw_before) == proj_before <= _MAX_BYTES
    assert _MAX_BYTES - len(raw_before) < 120
    on_disk_before = _write_sidecar(sidecar, base)

    updates_seen: list = []
    window_events_seen: list = []
    owner.on_update = updates_seen.append

    async def _capture_events(events):
        window_events_seen.append(events)

    owner.on_window_events = _capture_events

    # 1. Provider turn admission exceeds actual 1 MiB -> typed BudgetCapacityRefusal, unchanged disk.
    with pytest.raises(BudgetCapacityRefusal) as turn_exc_info:
        await owner.admit_turn(_ROOT_SRC)
    turn_exc = turn_exc_info.value
    assert turn_exc.code == "session_tree_budget_capacity_reserved"
    assert turn_exc.reason == "resident_reservation"
    assert turn_exc.provider_error is False
    assert turn_exc.snapshot.used.provider_turns == one_below_turn_warn
    assert turn_exc.snapshot.in_flight == 0
    assert sidecar.read_bytes() == on_disk_before
    assert updates_seen == [] and window_events_seen == []

    # 2. Provider attempt admission exceeds actual 1 MiB -> typed BudgetCapacityRefusal, unchanged disk.
    with pytest.raises(BudgetCapacityRefusal) as attempt_exc_info:
        await turn_lease.admit_attempt()
    attempt_exc = attempt_exc_info.value
    assert attempt_exc.code == "session_tree_budget_capacity_reserved"
    assert attempt_exc.reason == "resident_reservation"
    assert attempt_exc.provider_error is False
    assert attempt_exc.snapshot.used.requests == 0
    assert attempt_exc.snapshot.in_flight == 0
    assert sidecar.read_bytes() == on_disk_before
    assert updates_seen == [] and window_events_seen == []

    # 3. Provider request admission refuses pre-dispatch with typed error and zero backend calls.
    backend = _Backend(_Attempt([_end()]))
    admission = SessionRequestAdmission(
        estimate=lambda *_: 1, budget=lambda: 100, begin_attempt=lambda *_: None,
        backend=backend, inference_span=lambda _: Telemetry.disabled().inference_span(
            "offline", provider="codex", stream=True, conversation_id=_ROOT_ID,
        ),
    )
    admission.tree_budget = owner
    admission.source_session_id = _ROOT_ID
    with pytest.raises(BudgetCapacityRefusal) as dispatch_exc_info:
        await admission.dispatch(backend, [], [], control=_control(), purpose="background")
    assert dispatch_exc_info.value.code == "session_tree_budget_capacity_reserved"
    assert backend.dispatched == 0 and backend.opened == []
    assert sidecar.read_bytes() == on_disk_before

    # 4. Non-admission actual oversize (no capacity_refusal_snapshot) remains generic BudgetError.
    aid = _hex_id(999)
    with pytest.raises(BudgetError, match="size limit") as generic_exc_info:
        await owner.stage_terminal_reply(aid, "assignment_limit", _envelope(aid))
    assert not isinstance(generic_exc_info.value, BudgetCapacityRefusal)
    assert sidecar.read_bytes() == on_disk_before

    # 5. Parser still fails closed on an oversized v3 payload.
    oversized = copy.deepcopy(base)
    oversized["windows"][_DAY_1]["assignment_ids"].extend(_hex_id(i) for i in range(500, 510))
    oversized["windows"][_DAY_1]["assignment_ids"].sort()
    with pytest.raises(BudgetError, match="invalid session tree budget data"):
        _WindowLedger.parse(oversized, _ROOT_ID)


async def test_ordinary_provider_owners_handle_capacity_refusal_non_retryably(tmp_path):
    """Foreground, background, notification, compaction, and memory all refuse cleanly without backend dispatch."""
    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    sidecar = opened.store.session_dir / "session_tree_budget.json"
    clock = Clock(_T1)
    owner = SessionTreeBudget(home, sid, opened.store.execution_lease.epoch, clock=clock)
    try:
        await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)

        # Fill ledger right below 1 MiB with 6 short started rows so provider_turn warning (~430 bytes)
        # refuses at admit_turn before backend.complete is called, and finishing them frees 6*768 bytes.
        aids = [_hex_id(i) for i in range(91, 97)]
        one_below_turn_warn = (_MAX_LIMIT * 80) // 100
        base = _v3_payload(
            used={"requests": 0, "tokens": 0, "provider_turns": one_below_turn_warn},
            assignment_ids=aids,
            reconciliation=[
                {"assignment_id": aid, "state": "started", "reserved_at": "2026-12-17T12:00:00.000000Z",
                 "started_at": "2026-12-17T12:00:00.000000Z"}
                for aid in aids
            ],
        )
        base["root_session_id"] = sid
        _padding_outbox_events(sid, 10, base)
        # Fine-tune with extra current-day assignment_ids (35 bytes each) so spare projected bytes < 350.
        extra_idx = 200
        while True:
            _, proj = _WindowLedger.parse(copy.deepcopy(base), sid).encode_checked()
            if _MAX_BYTES - proj < 350:
                break
            base["windows"][_DAY_1]["assignment_ids"].append(_hex_id(extra_idx))
            base["windows"][_DAY_1]["assignment_ids"].sort()
            extra_idx += 1
        on_disk = _write_sidecar(sidecar, base)

        backend = _Backend(_Attempt([_end()]))
        loop = AgentLoop(backend, opened.store, skill_catalog=SkillCatalog.empty(), budget_home=home)
        loop.context_assembler.request_admission.tree_budget = owner
        loop.context_assembler.request_admission.source_session_id = sid
        try:
            # 1. Foreground turn emits typed session_tree_budget_capacity_reserved error, ends turn, 0 backend calls.
            events = [ev async for ev in loop.run_turn("hello", origin=MessageOrigin.USER)]
            errors = [ev for ev in events if ev.type is StreamEventType.ERROR]
            assert len(errors) == 1
            assert errors[0].error is not None
            assert errors[0].error.code == "session_tree_budget_capacity_reserved"
            assert errors[0].error.provider_error is False
            assert errors[0].error.retryable is False
            assert any(ev.type is StreamEventType.AGENT_END for ev in events)
            assert not any(ev.type is StreamEventType.RETRY for ev in events)
            assert backend.dispatched == 0 and backend.opened == []
            assert sidecar.read_bytes() == on_disk

            # 2. Compaction, memory, background, and notification refuse pre-dispatch with BudgetCapacityRefusal.
            admission = SessionRequestAdmission(
                estimate=lambda *_: 1, budget=lambda: 100, begin_attempt=lambda *_: None,
                backend=backend, inference_span=lambda _: Telemetry.disabled().inference_span(
                    "offline", provider="codex", stream=True, conversation_id=sid,
                ),
            )
            admission.tree_budget = owner
            admission.source_session_id = sid
            with pytest.raises(BudgetCapacityRefusal) as comp_exc:
                [ev async for ev in admission.complete([], [], control=_control())]
            assert comp_exc.value.code == "session_tree_budget_capacity_reserved"
            with pytest.raises(BudgetCapacityRefusal) as mem_exc:
                await complete_reconciliation(backend, "memory", CompletionRetryBudget(), admission=admission)
            assert mem_exc.value.code == "session_tree_budget_capacity_reserved"
            for purpose in ("background", "notification"):
                with pytest.raises(BudgetCapacityRefusal):
                    await admission.dispatch(backend, [], [], control=_control(), purpose=purpose)
            assert backend.dispatched == 0 and backend.opened == []
            assert sidecar.read_bytes() == on_disk

            # 3. After finishing the active reconciliation rows releases 3*768 bytes, a later turn succeeds!
            for aid in aids:
                await owner.finish_assignment(aid)
            later_events = [ev async for ev in loop.run_turn("after capacity freed", origin=MessageOrigin.USER)]
            assert not [ev for ev in later_events if ev.type is StreamEventType.ERROR]
            assert backend.dispatched == 1 and len(backend.opened) == 1
        finally:
            await loop.close()
    finally:
        opened.store.close()
        manager._storage_lease.close()


async def test_settlement_bound_with_max_tokens_crossings_and_later_day_renewal(tmp_path):
    """Prove any admitted provider attempt can always settle with max tokens, crossings, and later-day renewal."""
    home, sidecar = _setup_home(tmp_path)
    clock = Clock(_T1)
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)

    aid = _hex_id(7)
    base = _v3_payload(
        assignment_ids=[aid],
        reconciliation=[{"assignment_id": aid, "state": "reserved", "reserved_at": "2026-12-17T12:00:00.000000Z"}],
    )
    # Leave room for 2 concurrent attempts (root foreground + root compaction) with their full settlement headroom.
    _padding_outbox_events(_ROOT_ID, 4200, base)
    _write_sidecar(sidecar, base)

    t1 = await owner.admit_turn(_ROOT_SRC)
    t2 = await owner.admit_turn(BudgetSource(_ROOT_ID, "compaction"))
    a1 = await t1.admit_attempt()
    a2 = await t2.admit_attempt()

    # Settle a1 on DAY_2 with maximum possible observed tokens (triggering warning + exhausted + DAY_2 renewal).
    clock.now = _T2
    max_usage = {
        "input_tokens": _MAX_LIMIT,
        "output_tokens": _MAX_LIMIT,
        "cache_read_input_tokens": _MAX_LIMIT,
        "cache_creation_input_tokens": _MAX_LIMIT,
        "reasoning_tokens": _MAX_LIMIT,
    }
    u1 = await a1.settle(max_usage)
    assert u1.snapshot.window_id == _DAY_2
    assert u1.snapshot.in_flight == 0

    # Settle a2 on DAY_3 (a second later-day renewal while active row remains reserved!).
    clock.now = _T3
    u2 = await a2.settle(max_usage)
    assert u2.snapshot.window_id == _DAY_3
    stored = json.loads(sidecar.read_bytes())
    assert stored["windows"][_DAY_1]["used"]["tokens"] == 2 * _MAX_ATTEMPT_TOKENS
    assert any(ev["transition"] == "warning" and ev["window_id"] == _DAY_1 for ev in stored["outbox"])
    assert any(ev["transition"] == "exhausted" and ev["window_id"] == _DAY_1 for ev in stored["outbox"])
    assert any(ev["transition"] == "renewal" and ev["window_id"] == _DAY_2 for ev in stored["outbox"])
    assert any(ev["transition"] == "renewal" and ev["window_id"] == _DAY_3 for ev in stored["outbox"])
    assert len(stored["resident_reconciliation"]) == 1


async def test_active_reconciliation_zero_markers_rollover_stage_terminal_reply_and_boundary(tmp_path):
    """Active started row with zero markers reserves rollover headroom so UTC rollover + stage_terminal_reply succeeds."""
    home, sidecar = _setup_home(tmp_path)
    clock = Clock(_T1)
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)

    # 1. Ordinary no-active ledger (no reconciliation, no markers) reserves zero rollover headroom.
    no_active = _v3_payload(assignment_ids=[], reconciliation=[], markers=[])
    no_active_raw, no_active_proj = _WindowLedger.parse(copy.deepcopy(no_active), _ROOT_ID).encode_checked()
    assert len(no_active_raw) == no_active_proj

    # 2. Active started row with zero provider markers and a DAY_1 warning event in outbox
    #    (so DAY_1 bucket is retained after midnight rollover and DAY_2 adds both bucket and renewal event).
    aid = _hex_id(55)
    at_turn_warn = (_MAX_LIMIT * 80 + 99) // 100
    base = _v3_payload(
        used={"requests": 0, "tokens": 0, "provider_turns": at_turn_warn},
        assignment_ids=[aid],
        reconciliation=[{
            "assignment_id": aid,
            "state": "started",
            "reserved_at": "2026-12-17T12:00:00.000000Z",
            "started_at": "2026-12-17T12:00:00.000000Z",
        }],
    )
    seed_ledger = _WindowLedger.parse(copy.deepcopy(base), _ROOT_ID)
    seed_ledger._emit(
        "warning",
        seed_ledger.snapshot(_DAY_1),
        metric="provider_turns",
        threshold_percent=80,
        source_session_id=_ROOT_ID,
        source_kind="foreground",
    )
    base["outbox"] = list(seed_ledger.outbox)
    older_events = _padding_outbox_events(_ROOT_ID, 0, base)

    # Fine-tune with current-day assignment_ids (35 bytes each) until right at the projected 1 MiB ceiling.
    extra_idx = 200
    while True:
        _, proj_now = _WindowLedger.parse(copy.deepcopy(base), _ROOT_ID).encode_checked()
        if _MAX_BYTES - proj_now < 35:
            break
        base["windows"][_DAY_1]["assignment_ids"].append(_hex_id(extra_idx))
        base["windows"][_DAY_1]["assignment_ids"].sort()
        extra_idx += 1

    raw_before, proj_before = _WindowLedger.parse(copy.deepcopy(base), _ROOT_ID).encode_checked()
    assert len(raw_before) < proj_before <= _MAX_BYTES
    assert _MAX_BYTES - proj_before < 35

    # Boundary check: adding one more 35-byte assignment_id crosses projected ceiling and fails closed
    # even though actual encoded bytes remain below 1 MiB.
    over_boundary = copy.deepcopy(base)
    over_boundary["windows"][_DAY_1]["assignment_ids"].append(_hex_id(extra_idx))
    over_boundary["windows"][_DAY_1]["assignment_ids"].sort()
    assert len(_canonical_bytes(over_boundary)) <= _MAX_BYTES
    with pytest.raises(BudgetError, match="invalid session tree budget data"):
        _WindowLedger.parse(over_boundary, _ROOT_ID)

    # Without draining, the bounded outbox can block a rollover: it cannot append
    # the new event and still leave room for another. The prior file stays intact.
    before = _write_sidecar(sidecar, base)
    clock.now = _T2
    max_env = RelayEnvelope(to=_MAX_ADDR, in_reply_to=aid, title=_MAX_TITLE)
    with pytest.raises(BudgetError, match="ledger exceeds reserved capacity"):
        await owner.stage_terminal_reply(aid, "ledger_capacity", max_env)
    assert sidecar.read_bytes() == before

    # Acknowledge one old event before midnight to make room for both the new
    # event and the renewed reservation. The day-one warning stays unacknowledged.
    clock.now = _T1
    await owner._ack_window_event(older_events[0]["event_id"])
    clock.now = _T2
    intent = await owner.stage_terminal_reply(aid, "ledger_capacity", max_env)
    assert intent.assignment_id == aid
    assert intent.body_code == "ledger_capacity"
    assert intent.window_id == _DAY_2

    # 4. On-disk ledger remains strictly valid and within 1 MiB actual and projected bounds.
    stored = json.loads(sidecar.read_bytes())
    parsed_after = _WindowLedger.parse(stored, _ROOT_ID)
    raw_after, proj_after = parsed_after.encode_checked()
    assert len(raw_after) <= _MAX_BYTES and proj_after <= _MAX_BYTES
    assert _DAY_1 in stored["windows"] and _DAY_2 in stored["windows"]
    assert any(ev["transition"] == "renewal" and ev["window_id"] == _DAY_2 for ev in stored["outbox"])
    assert stored["resident_reconciliation"][0]["state"] == "reply_intent"

    # 5. Subsequent terminalization steps on the new day also succeed and leave disk valid.
    await owner.mark_replies_accepted((aid,))
    await owner.finish_assignment(aid)
    final_stored = json.loads(sidecar.read_bytes())
    final_raw, final_proj = _WindowLedger.parse(final_stored, _ROOT_ID).encode_checked()
    assert len(final_raw) == final_proj <= _MAX_BYTES
    assert final_stored["resident_reconciliation"] == []


async def test_unacknowledged_renewal_does_not_reserve_the_second_rollover(tmp_path, monkeypatch):
    # test-contract: seam lower only the ceiling to reach capacity with public admissions.
    monkeypatch.setattr(budget_ledger, "_MAX_BYTES", 3780)
    home, sidecar = _setup_home(tmp_path)
    clock = Clock()
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)
    aid = _hex_id(1)
    assert (await owner.admit_assignments([aid])).items[0].status == "admitted"
    await owner.mark_assignments_started([aid])

    clock.now = _T2
    assert (await owner.snapshot()).window_id == _DAY_2
    # Retain a few completed IDs for day two only. These occupy admission space,
    # but fall away at the next midnight so a fresh reservation can fit.
    for i in range(20, 23):
        completed = _hex_id(i)
        assert (await owner.admit_assignments([completed])).items[0].status == "admitted"
        await owner.stage_terminal_reply(completed, "ledger_capacity", _envelope(completed))
        await owner.mark_replies_accepted((completed,))
        await owner.finish_assignment(completed)
    batch = await owner.admit_assignments([_hex_id(i) for i in range(2, 8)])
    assert batch.items[-1].status == "capacity_deferred"
    before = json.loads(sidecar.read_bytes())
    assert before["in_flight_attempts"] == []
    assert [(ev["transition"], ev["window_id"]) for ev in before["outbox"]] == [("renewal", _DAY_2)]

    clock.now = _T3
    failure = None
    try:
        intent = await owner.stage_terminal_reply(aid, "ledger_capacity", _envelope(aid))
    except BudgetError as exc:
        failure = str(exc)
    assert failure is None, f"terminalization must survive the second midnight: {failure}"
    assert intent.window_id == _DAY_3
    await owner.mark_replies_accepted((aid,))
    await owner.finish_assignment(aid)

    reopened = SessionTreeBudget(home, _ROOT_ID, _hex_id(100), clock=clock)
    assert (await reopened.snapshot()).window_id == _DAY_3
    assert aid not in {row.assignment_id for row in await reopened.resident_reconciliation()}
    after = json.loads(sidecar.read_bytes())
    assert after["in_flight_attempts"] == []
    assert [(ev["transition"], ev["window_id"]) for ev in after["outbox"]] == [
        ("renewal", _DAY_2), ("renewal", _DAY_3),
    ]


@pytest.mark.parametrize(("stop", "published"), [
    ("success", True),
    ("cancel-lock", False),
    ("cancel-worker", True),
    ("cancel-delivery", True),
    ("open", False),
    ("fdopen", False),
    ("write", False),
    ("flush", False),
    ("file-fsync", False),
    ("replace", False),
    ("directory-fsync", True),  # rename is visible even if the durability barrier fails
    ("restart", True),
    ("duplicate", True),
])
async def test_v3_publication_capacity_lifetime(tmp_path, monkeypatch, stop, published):
    # test-contract: seam one reserved row fits with the stored renewal, but two do not.
    monkeypatch.setattr(budget_ledger, "_MAX_BYTES", 3100)
    home, sidecar = _setup_home(tmp_path)
    clock = Clock()
    owner = SessionTreeBudget(home, _ROOT_ID, _OWNER_INC, clock=clock)
    await owner.create(RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=200)
    clock.now = _T2
    assert (await owner.snapshot()).window_id == _DAY_2
    before = sidecar.read_bytes()
    aid, next_id = _hex_id(1), _hex_id(2)
    updates, deliveries = [], []
    owner.on_update = updates.append

    async def deliver(events):
        deliveries.extend(events)

    owner.on_window_events = deliver
    entered = asyncio.Event()
    released = threading.Event()
    loop = asyncio.get_running_loop()

    async def cancel_at_seam():
        task = asyncio.create_task(owner.admit_assignments([aid]))
        if stop == "cancel-lock":
            # Task dispatch queues on the held lock before this callback.
            loop.call_soon(entered.set)
        try:
            await await_or_fail(entered.wait(), what=stop)
        finally:
            task.cancel()
            released.set()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what=f"drain {stop}")

    def disk_failure(*args, **kwargs):
        raise OSError(f"injected {stop}")

    def patch_publication(patch):
        # Replace only the filesystem calls made by the real atomic writer.
        writer_os = SimpleNamespace(**vars(os))
        patch.setattr(session_files, "os", writer_os)
        open_session_file = session_files.open_session_file

        def open_file(fd, name, flags):
            if name.startswith(f".{sidecar.name}."):
                disk_failure()
            return open_session_file(fd, name, flags)

        @contextmanager
        def open_stream(fd, mode):
            with os.fdopen(fd, mode) as stream:
                handle = Mock(wraps=stream)
                setattr(handle, stop, disk_failure)
                yield handle

        def sync(fd):
            is_directory = stat.S_ISDIR(os.fstat(fd).st_mode)
            if is_directory == (stop == "directory-fsync"):
                disk_failure()
            os.fsync(fd)

        match stop:
            case "open":
                patch.setattr(session_files, "open_session_file", open_file)
            case "fdopen" | "replace":
                setattr(writer_os, stop, disk_failure)
            case "write" | "flush":
                writer_os.fdopen = open_stream
            case "file-fsync" | "directory-fsync":
                writer_os.fsync = sync
            case _:
                pytest.fail(f"unknown publication step: {stop}")

    if stop == "cancel-lock":
        async with owner._updates:
            await cancel_at_seam()
    elif stop == "cancel-worker":
        publish = session_tree_budget.atomic_publish_file

        def blocked_publish(*args):
            loop.call_soon_threadsafe(entered.set)
            assert released.wait(timeout=hang_guard(10)), "publication worker was not released"
            publish(*args)

        with monkeypatch.context() as patch:
            patch.setattr(session_tree_budget, "atomic_publish_file", blocked_publish)
            await cancel_at_seam()
    elif stop == "cancel-delivery":
        async def blocked_delivery(events):
            entered.set()
            await asyncio.wait_for(asyncio.Event().wait(), timeout=hang_guard(10))

        owner.on_window_events = blocked_delivery
        await cancel_at_seam()
    elif stop in {"success", "restart", "duplicate"}:
        inputs = [aid, aid] if stop == "duplicate" else [aid]
        batch = await owner.admit_assignments(inputs)
        assert [item.status for item in batch.items] == (
            ["admitted", "duplicate"] if stop == "duplicate" else ["admitted"]
        )
        assert len(deliveries) == 1
    else:
        with monkeypatch.context() as patch:
            patch_publication(patch)
            with pytest.raises(BudgetError, match="storage unavailable"):
                await owner.admit_assignments([aid])
        assert not deliveries

    assert len(updates) == int(published and stop != "directory-fsync")
    assert not list(sidecar.parent.glob(f".{sidecar.name}.*.tmp"))
    if not published:
        assert sidecar.read_bytes() == before
    if stop == "restart" or not published or stop == "directory-fsync":
        owner = SessionTreeBudget(home, _ROOT_ID, _hex_id(100), clock=clock)
    else:
        owner.on_window_events = None

    rows = await owner.resident_reconciliation()
    assert [row.assignment_id for row in rows] == ([aid] if published else [])
    batch = await owner.admit_assignments([aid, next_id])
    assert [item.status for item in batch.items] == [
        "duplicate" if published else "admitted", "capacity_deferred",
    ]
    intent = await owner.stage_terminal_reply(aid, "ledger_capacity", _envelope(aid))
    assert intent.window_id == _DAY_2
    await owner.mark_replies_accepted((aid,))
    await owner.finish_assignment(aid)
    assert not await owner.resident_reconciliation()
    assert (await owner.admit_assignments([next_id])).items[0].status == "admitted"


async def test_relay_bridge_send_supports_caller_message_id_and_preserves_old_callers(tmp_path):
    sent_calls: list[tuple[str, str, str, str, str, str | None]] = []
    failures: list[Exception] = [RelayTransportError("transient"), RelayError(503, "busy")]
    seen_ids: set[str] = set()

    class _FakeClient:
        async def send(self, join, id, to, kind, title, body, in_reply_to=None, *, authority_envelope=None):
            assert authority_envelope is None
            sent_calls.append((id, to, kind, title, body, in_reply_to))
            if failures:
                raise failures.pop(0)
            created = id not in seen_ids
            seen_ids.add(id)
            return Sent(id=id, expires_at=datetime(2026, 12, 18, tzinfo=UTC), created=created)

    bridge = RelayBridge.__new__(RelayBridge)
    bridge._client = _FakeClient()
    bridge._join = object()
    bridge._stop = asyncio.Event()
    bridge._last_error = None
    bridge._requests = set()
    bridge._auth = asyncio.Lock()

    caller_id = resident_reply_id(_hex_id(1))
    # First call retries after transport error with the EXACT same caller_id (503 busy tested on next call).
    failures[:] = [RelayTransportError("transient")]
    first = await bridge.send("mac/proj/sender", "reply", "title", "body", in_reply_to=_hex_id(1), message_id=caller_id)
    assert first["id"] == caller_id and first["retried"] is False
    assert [call[0] for call in sent_calls] == [caller_id, caller_id]

    # Replay after 503 busy returns 200 (retried=True) with the exact same caller_id.
    sent_calls.clear()
    failures[:] = [RelayError(503, "busy")]
    second = await bridge.send("mac/proj/sender", "reply", "title", "body", in_reply_to=_hex_id(1), message_id=caller_id)
    assert second["id"] == caller_id and second["retried"] is True
    assert [call[0] for call in sent_calls] == [caller_id, caller_id]

    # Old callers without message_id still receive generated 32-hex IDs.
    sent_calls.clear()
    legacy = await bridge.send("mac/proj/sender", "info", "hi", "there")
    assert len(legacy["id"]) == 32 and legacy["id"] != caller_id and legacy["retried"] is False

    # Invalid caller message_id fails closed before touching client.
    sent_calls.clear()
    with pytest.raises(RelayError) as err:
        await bridge.send("mac/proj/sender", "reply", "t", "b", message_id="not-32-hex")
    assert err.value.status == 422 and sent_calls == []
