"""Resident roots whose owner chose no assignment and/or no token ceiling (ZETA-594)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from zeta.core.session_tree_budget import (
    NO_CEILING,
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_LIMITS,
    RESIDENT_WINDOW_POLICY,
    BudgetConfig,
    BudgetConflict,
    BudgetError,
    BudgetOperationConflictError,
    BudgetSource,
    SessionTreeBudget,
    _ledger_bytes,
    resident_limits,
)
from zeta.server import resident_budget_wire as wire
from zeta.storage_format import FEATURE_EPOCHS, StorageFeature, advance, writer_epoch

pytestmark = pytest.mark.asyncio

_ROOT = "0123456789abcdef0123456789abcdef"
_OWNER = "f" * 32
_CEILING_EPOCH = FEATURE_EPOCHS[StorageFeature.SESSION_TREE_BUDGET_RESIDENT_CEILINGS]


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    def utc_now(self) -> datetime:
        return self.now


def _root(home: Path, *, epoch: int | None = None) -> Path:
    advance(home, expected_epoch=0, target_epoch=writer_epoch() if epoch is None else epoch)
    root_dir = home / "sessions" / _ROOT
    root_dir.mkdir(parents=True)
    return root_dir


def _ids(start: int, count: int) -> list[str]:
    return [f"{n:032x}" for n in range(start, start + count)]


def _config(*, assignments: bool, tokens: bool) -> BudgetConfig:
    return BudgetConfig(
        resident_limits(token_ceiling=tokens), RESIDENT_WINDOW_POLICY,
        RESIDENT_ASSIGNMENT_LIMIT if assignments else NO_CEILING,
    )


async def _create(owner: SessionTreeBudget, *, assignments: bool, tokens: bool):
    config = _config(assignments=assignments, tokens=tokens)
    return await owner.create(config.limits, window_policy=config.window, assignment_limit=config.assignment_limit)


async def test_no_assignment_ceiling_admits_past_200_dedupes_and_round_trips(tmp_path: Path) -> None:
    root_dir = _root(tmp_path)
    clock = _Clock()
    owner = SessionTreeBudget(tmp_path, _ROOT, _OWNER, clock=clock)
    await _create(owner, assignments=False, tokens=True)

    first = await owner.admit_assignments(_ids(1, 201))
    assert [item.status for item in first.items] == ["admitted"] * 201
    assert first.assignments.used == 201 and first.assignments.limit == NO_CEILING
    again = await owner.admit_assignments(_ids(201, 1))
    assert again.items[0].status == "duplicate"

    reopened = SessionTreeBudget(tmp_path, _ROOT, _OWNER, clock=clock)
    snapshot = await reopened.snapshot()
    assert snapshot.assignments.used == 201 and snapshot.assignments.limit == NO_CEILING
    stored = json.loads((root_dir / "session_tree_budget.json").read_bytes())
    assert stored["version"] == 3 and stored["config"]["assignment_limit"] == NO_CEILING


async def test_capacity_deferral_never_starves_a_foreground_turn(tmp_path: Path) -> None:
    root_dir = _root(tmp_path)
    clock = _Clock()
    await _create(SessionTreeBudget(tmp_path, _ROOT, _OWNER, clock=clock), assignments=False, tokens=False)
    # Prefill today's completed ids near the byte limit, so bytes (not the row cap) end admission.
    ledger_path = root_dir / "session_tree_budget.json"
    stored = json.loads(ledger_path.read_bytes())
    stored["windows"][stored["current_window_id"]]["assignment_ids"] = _ids(1, 26_000)
    ledger_path.write_bytes(_ledger_bytes(stored, canonical=True))
    owner = SessionTreeBudget(tmp_path, _ROOT, _OWNER, clock=clock)

    batch = await owner.admit_assignments(_ids(100_000, 512))
    statuses = [item.status for item in batch.items]
    assert "capacity_deferred" in statuses and statuses.count("admitted") < 512, "row cap, not bytes, deferred"
    # Deferred ids stay out of the ledger: the same id is deferred again, never admitted.
    retry = await owner.admit_assignments([batch.items[-1].assignment_id])
    assert retry.items[0].status == "capacity_deferred"

    # The reserve still holds 64 concurrent turn markers.
    turns = [await owner.admit_turn(BudgetSource(f"{n:032x}", "background")) for n in range(1, 65)]
    attempts = [await turn.admit_attempt() for turn in turns]
    for attempt, turn in zip(attempts, turns):
        await attempt.settle({"input_tokens": 1, "output_tokens": 1})
        await turn.retire()


async def test_set_widens_and_narrows_a_resident_root_in_place(tmp_path: Path) -> None:
    root_dir = _root(tmp_path)
    owner = SessionTreeBudget(tmp_path, _ROOT, _OWNER, clock=_Clock())
    await _create(owner, assignments=True, tokens=True)
    await owner.admit_assignments(_ids(1, 200))
    lease = await owner.admit_turn(BudgetSource(_ROOT, "foreground"))

    widened = await owner.set_config("op-widen", _config(assignments=False, tokens=False))
    assert widened.committed is True and widened.duplicate is False
    assert json.loads((root_dir / "session_tree_budget.json").read_bytes())["version"] == 3
    retry = await owner.set_config("op-widen", _config(assignments=False, tokens=False))
    assert retry.duplicate is True and retry.committed is False and retry.change_id == widened.change_id
    with pytest.raises(BudgetOperationConflictError):
        await owner.set_config("op-widen", _config(assignments=True, tokens=False))

    admitted = await owner.admit_assignments(_ids(201, 1))
    assert admitted.items[0].status == "admitted"
    # Narrowing the assignment ceiling below today's use is refused without mutation.
    before = (root_dir / "session_tree_budget.json").read_bytes()
    with pytest.raises(BudgetConflict):
        await owner.set_config("op-narrow-a", _config(assignments=True, tokens=False))
    assert (root_dir / "session_tree_budget.json").read_bytes() == before
    # Narrowing only the token ceiling keeps the ids.
    narrowed = await owner.set_config("op-narrow-t", _config(assignments=False, tokens=True))
    assert narrowed.committed is True
    # A plain (non-resident) body never converts a resident root.
    with pytest.raises(BudgetConflict):
        await owner.set_config("op-plain", BudgetConfig(RESIDENT_LIMITS, RESIDENT_WINDOW_POLICY))
    # The live turn admitted before both changes still runs an attempt and settles.
    attempt = await lease.admit_attempt()
    await attempt.settle({"input_tokens": 1, "output_tokens": 1})
    await lease.retire()


async def test_no_ceiling_needs_the_ceiling_epoch(tmp_path: Path) -> None:
    _root(tmp_path, epoch=_CEILING_EPOCH - 1)
    owner = SessionTreeBudget(tmp_path, _ROOT, _OWNER, clock=_Clock())
    with pytest.raises(BudgetError):
        await _create(owner, assignments=False, tokens=True)
    with pytest.raises(BudgetError):
        await _create(owner, assignments=True, tokens=False)
    # The default capped root still works below the ceiling epoch.
    snapshot = await _create(owner, assignments=True, tokens=True)
    assert snapshot.assignments.limit == RESIDENT_ASSIGNMENT_LIMIT


def _health(assignment_limit: int, token_limit: int) -> dict:
    return {
        "assignments": {"limit": assignment_limit, "remaining": assignment_limit, "used": 0},
        "tokens": {"limit": token_limit, "remaining": token_limit, "used": 0},
        "deferred_assignments": 3,
    }


@pytest.mark.parametrize("uncapped", ["assignments", "tokens"])
async def test_old_clients_never_receive_the_stored_max_limit(uncapped: str) -> None:
    limits = {"assignments": RESIDENT_ASSIGNMENT_LIMIT, "tokens": 5_000_000, uncapped: NO_CEILING}
    value = _health(limits["assignments"], limits["tokens"])
    old = ("resident_health_v1",)
    new = (*old, wire.FEATURE)
    assert wire.health(value, old) is None
    shaped = wire.health(value, new)
    assert shaped[uncapped] == {"limit": None, "remaining": None, "used": 0}
    assert shaped["deferred_assignments"] == 3
    capped = wire.health(_health(RESIDENT_ASSIGNMENT_LIMIT, 5_000_000), old)
    assert "deferred_assignments" not in capped and capped["assignments"]["limit"] == RESIDENT_ASSIGNMENT_LIMIT

    window = {"window_id": "2026-12-23", "assignments": value["assignments"]}
    assert "assignments" not in wire.committed({"session_tree_budget_window": window}, old)["session_tree_budget_window"]
    if uncapped == "assignments":
        assert "assignments" not in wire.window(window, old)
        assert wire.window(window, new)["assignments"]["limit"] is None


async def test_null_and_max_limit_bodies_share_one_identity() -> None:
    body = {"limits": {"request_limit": None, "token_limit": None, "provider_turn_limit": None},
            "window": {"kind": "utc_day", "warning_percents": [80], "assignment_limit": None}}
    stored = wire.canonical_set_budget(body)
    assert stored["limits"] == dict.fromkeys(("request_limit", "token_limit", "provider_turn_limit"), NO_CEILING)
    assert stored["window"]["assignment_limit"] == NO_CEILING
    assert wire.canonical_set_budget(stored) == stored
