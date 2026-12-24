"""Limits and observation semantics of mesh source history."""

from datetime import UTC, datetime, timedelta

import pytest

from zeta.authority import wire as w
from zeta.mesh_status import history

OWNER = {"mesh_id": "sha256:" + "a" * 64, "device_id": "device", "orchestrator_id": "b" * 32}
START = datetime(2026, 1, 1, 12, tzinfo=UTC)


def test_empty_and_partial_first_day_have_explicit_completeness():
    days = []
    started = w.ts(START)
    through = START + timedelta(hours=1)
    state = history.list_days(days, started, "2025-12-01", through)
    assert state == {"completeness": {"state": "complete_since", "since": started, "through": w.ts(through)},
                     "days": []}
    history.admit(days, through, [], OWNER)
    history.record(days, through, OWNER, "one_way_tap", "episode_opened")
    state = history.list_days(days, started, "2026-01-01", through)
    assert state["completeness"]["since"] == started
    assert state["days"] == [{"utc_day": "2026-01-01", "day_revision": history.revision(days[0])}]
    future = history.list_days(days, started, "2026-01-02", through)
    assert future == {"completeness": {"state": "complete_since", "since": "2026-01-02T00:00:00.000000Z",
                                       "through": w.ts(through)}, "days": []}


def test_project_never_splits_history_and_closed_day_keeps_revision():
    days = []
    history.admit(days, START, [], OWNER)
    history.record(days, START, OWNER | {"project_id": "old"}, "one_way_tap", "episode_opened")
    history.record(days, START, OWNER | {"project_id": "new"}, "one_way_tap", "episode_opened")
    closed = history.get_day(days, "2026-01-01")
    history.admit(days, START + timedelta(days=1), [OWNER])
    history.record(days, START + timedelta(days=1), OWNER, "one_way_tap", "episode_closed")
    assert closed == history.get_day(days, "2026-01-01")
    assert closed["identities"] == [OWNER | {"cells": [{"reason": "one_way_tap", "source_outcome": "episode_opened",
                                                       "count": 2, "first_occurred_at": w.ts(START),
                                                       "last_occurred_at": w.ts(START)}]}]
    history.validate(days, w.ts(START))
    days[0]["identities"][0]["project_id"] = "new"
    with pytest.raises(w.AuthorityRefusal):
        history.validate(days, w.ts(START))


def test_retention_is_exclusive_end_of_day_plus_thirty_days():
    days = []
    for offset in range(31):
        history.admit(days, START + timedelta(days=offset), [OWNER])
        history.record(days, START + timedelta(days=offset), OWNER, "terminal_failure", "episode_opened")
    boundary = START.replace(hour=0) + timedelta(days=31)
    assert not history.prune(days, boundary - timedelta(microseconds=1))
    assert len(days) == 31
    assert history.prune(days, boundary)
    assert history.get_day(days, "2026-01-01") is None
    history.admit(days, boundary, [OWNER])
    history.record(days, boundary, OWNER, "terminal_failure", "episode_closed")
    assert len(days) == 31
    state = history.list_days(days, w.ts(START), "2026-01-01", boundary)
    assert state["completeness"]["since"] == "2026-01-02T00:00:00.000000Z"


def test_closed_cap_matrix_uses_exact_canonical_day_and_history_bytes():
    cells = [{"reason": reason, "source_outcome": outcome, "count": w.MAX_INTEGER,
              "first_occurred_at": w.ts(START), "last_occurred_at": w.ts(START)}
             for reason in sorted(history.REASONS) for outcome in sorted(history.OUTCOMES)]
    identities = [OWNER | {"device_id": "d" * 60 + f"{index:04d}", "cells": cells} for index in range(256)]
    day = {"utc_day": "2026-01-01", "identities": identities}
    assert len(w.canonical(day)) == history.MAX_DAY_BYTES == 949_287
    assert len(w.canonical([day] * 31)) == history.MAX_HISTORY_BYTES == 29_427_929


def test_daily_admission_is_independent_of_current_shells():
    identities = [OWNER | {"orchestrator_id": f"{i:032x}"} for i in range(257)]
    days = []
    history.admit(days, START, identities[:255], identities[255])
    assert len(days[0]["identities"]) == 256
    before = w.canonical(days)
    with pytest.raises(w.AuthorityRefusal, match="^history_identity_capacity$"):
        history.admit(days, START, identities[1:255], identities[256])
    assert w.canonical(days) == before
    history.admit(days, START, identities[1:255], identities[0])
    assert w.canonical(days) == before
    history.admit(days, START + timedelta(days=1), identities[1:256], identities[256])
    assert days[-1]["identities"] == [row | {"cells": []} for row in identities[1:]]
