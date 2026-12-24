"""Bounded, project-free source aggregates under the receiver fence."""

from datetime import UTC, date, datetime, timedelta

from ..authority import wire as w
from .schema import hex_id

IDENTITY_FIELDS = ("mesh_id", "device_id", "orchestrator_id")
MAX_IDENTITIES = 256
MAX_DAYS = 31
MAX_DAY_BYTES = 949_287
MAX_HISTORY_BYTES = 29_427_929
REASONS = ("security_event", "one_way_tap", "terminal_failure", "budget_exhausted",
           "unresolved_blocker", "requested_work_complete")
OUTCOMES = ("episode_opened", "episode_closed", "security_invalidated")


def revision(value):
    return w.sha(w.canonical(value))[7:]


def identity_key(row):
    return tuple(row[field] for field in IDENTITY_FIELDS)


def identity(row):
    return dict(zip(IDENTITY_FIELDS, identity_key(row), strict=True))


def validate_identity(row):
    w.digest(row["mesh_id"])
    w.device(row["device_id"])
    hex_id(row["orchestrator_id"])


def _cell_key(cell):
    return cell["reason"], cell["source_outcome"]


def _day_start(day):
    return datetime.fromisoformat(w.day(day)).replace(tzinfo=UTC)


def _floor(now):
    earliest = max(date.min.toordinal(), now.date().toordinal() - (MAX_DAYS - 1))
    return _day_start(date.fromordinal(earliest).isoformat())


def validate(days, observed_since):
    since = w.timestamp(observed_since)

    def day(row):
        w.exact(row, "utc_day identities")
        start = _day_start(row["utc_day"])
        end = start + timedelta(days=1)

        def cell(value):
            w.exact(value, "reason source_outcome count first_occurred_at last_occurred_at")
            w.enum(value["reason"], REASONS)
            w.enum(value["source_outcome"], OUTCOMES)
            w.integer(value["count"], 1)
            first = w.timestamp(value["first_occurred_at"])
            last = w.timestamp(value["last_occurred_at"])
            w.require(max(start, since) <= first <= last < end)

        def entry(value):
            w.exact(value, "mesh_id device_id orchestrator_id cells")
            validate_identity(value)
            w.sequence(value["cells"], cell, len(REASONS) * len(OUTCOMES), order=_cell_key)

        w.sequence(row["identities"], entry, MAX_IDENTITIES, order=identity_key)
        w.require(bool(row["identities"]) and len(w.canonical(row)) <= MAX_DAY_BYTES)

    w.sequence(days, day, MAX_DAYS, order=lambda row: row["utc_day"])
    w.require(len(w.canonical(days)) <= MAX_HISTORY_BYTES)


def prune(days, now):
    floor = _floor(now).date().isoformat()
    retained = [day for day in days if day["utc_day"] >= floor]
    changed = len(retained) != len(days)
    if changed:
        days[:] = retained
    return changed


def admit(days, now, shells, candidate=None):
    """Seed from pre-transition shells; tentatively admit a verified candidate."""
    day = w.ts(now)[:10]
    w.require(not days or days[-1]["utc_day"] <= day, "history_clock_regressed")
    today = bool(days and days[-1]["utc_day"] == day)
    rows = days[-1]["identities"] if today else [identity(row) | {"cells": []} for row in shells]
    if candidate is not None and all(identity_key(row) != identity_key(candidate) for row in rows):
        w.require(len(rows) < MAX_IDENTITIES, "history_identity_capacity")
        rows.append(identity(candidate) | {"cells": []})
        rows.sort(key=identity_key)
    if not today:
        prune(days, now)
        if rows:
            days.append({"utc_day": day, "identities": rows})


def record(days, now, owner, reason, outcome):
    """Record one semantic occurrence for an already admitted identity."""
    stamp = w.ts(now)
    w.enum(reason, REASONS)
    w.enum(outcome, OUTCOMES)
    w.require(outcome != "security_invalidated" or reason == "security_event")
    w.require(bool(days and days[-1]["utc_day"] == stamp[:10]), "history_not_admitted")
    key = identity_key(owner)
    row = next((entry for entry in days[-1]["identities"] if identity_key(entry) == key), None)
    w.require(row is not None, "history_not_admitted")
    cells = row["cells"]
    cell = next((value for value in cells if _cell_key(value) == (reason, outcome)), None)
    if cell is None:
        cells.append({"reason": reason, "source_outcome": outcome, "count": 1,
                      "first_occurred_at": stamp, "last_occurred_at": stamp})
        cells.sort(key=_cell_key)
    else:
        w.require(cell["count"] < w.MAX_INTEGER, "history_counter_exhausted")
        cell["count"] += 1
        cell["first_occurred_at"] = min(stamp, cell["first_occurred_at"])
        cell["last_occurred_at"] = max(stamp, cell["last_occurred_at"])


def list_days(days, observed_since, since_day, now):
    since = max(w.timestamp(observed_since), _floor(now), _day_start(since_day))
    floor = since.date().isoformat()
    today = now.date().isoformat()
    return {"completeness": {"state": "complete_since", "since": w.ts(since), "through": w.ts(now)},
            "days": [{"utc_day": row["utc_day"], "day_revision": revision(row)} for row in days
                     if since <= now and floor <= row["utc_day"] <= today]}


def get_day(days, day):
    w.day(day)
    row = next((row for row in days if row["utc_day"] == day), None)
    return row | {"day_revision": revision(row)} if row is not None else None
