"""Closed signed current facts; no classification or authority decisions."""

from uuid import uuid4

from ..authority import wire as w

MAX_BYTES = 16_384
_TERMINAL_STATES = ("completed", "failed", "cancelled")
_SOURCES = ("imessage", "web", "front_door_agent", "mesh_agent", "mesh_device", "local")


def _blocker(value):
    row = w.exact(value, "blocker_id blocked_at")
    w.oid(row["blocker_id"])
    w.timestamp(row["blocked_at"])


def validate(value):
    facts = w.exact(value, "tap_operation_ids terminal retry_pending recovery_pending budget blockers")
    w.sequence(facts["tap_operation_ids"], w.oid, 32, order=lambda oid: oid)
    terminal = facts["terminal"]
    if terminal is not None:
        w.exact(terminal, "result_id state request_source notify_on_complete")
        w.oid(terminal["result_id"])
        w.enum(terminal["state"], _TERMINAL_STATES)
        if terminal["request_source"] is not None:
            w.enum(terminal["request_source"], _SOURCES)
        w.require(type(terminal["notify_on_complete"]) is bool)
    for field in ("retry_pending", "recovery_pending"):
        w.require(type(facts[field]) is bool)
        w.require(not facts[field] or (terminal is not None and terminal["state"] == "failed"))
    budget = w.exact(facts["budget"], "used limit exhausted")
    used, limit, exhausted = budget["used"], budget["limit"], budget["exhausted"]
    w.require(type(exhausted) is bool)
    if used is None or limit is None:
        w.require(used is None and limit is None and not exhausted)
    else:
        w.require(w.integer(used) < w.integer(limit, 1) or exhausted)
    w.sequence(facts["blockers"], _blocker, 32, order=lambda row: row["blocker_id"])
    w.require(len(w.canonical(facts)) <= MAX_BYTES, "object_too_large")


def check_continuity(previous, current):
    """Verify immutable fields of continuing occurrences, including across refresh."""
    before, after = previous["terminal"], current["terminal"]
    if before is not None and after is not None and before["result_id"] == after["result_id"]:
        w.require(before == after, "status_occurrence_conflict")
    prior = {row["blocker_id"]: row["blocked_at"] for row in previous["blockers"]}
    for row in current["blockers"]:
        w.require(prior.get(row["blocker_id"], row["blocked_at"]) == row["blocked_at"], "status_occurrence_conflict")


def declared_occurrences(declarations, previous, new_id, stamp):
    """Only explicit status blocker declarations enter here, not rendered labels or attention."""
    continuing = {}
    if previous is not None:
        prior = previous["wake_facts"]["blockers"]
        for row in previous["declared"]["blockers"]:
            declaration = row["id"]
            for occurrence in prior:
                if occurrence["blocker_id"].startswith(_blocker_prefix(declaration, new_id)):
                    continuing[declaration] = occurrence
                    break
    return sorted((continuing.get(row["id"]) or {
        "blocker_id": _blocker_prefix(row["id"], new_id) + uuid4().hex, "blocked_at": stamp,
    } for row in declarations), key=lambda row: row["blocker_id"])


def _blocker_prefix(declaration, identity):
    return w.sha(w.canonical([identity, declaration])) + ":"
