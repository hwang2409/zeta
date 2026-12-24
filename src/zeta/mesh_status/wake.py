"""Classify only facts admitted by the receiver's signature and authority fence."""

from datetime import timedelta

from ..authority import wire as w
from . import history

MAX_EPISODES = 64


def tap_deadlines(facts):
    return {history.revision(op): expiry for op, expiry in zip(
        facts["tap_operation_ids"], facts["tap_expiries"], strict=True)}


def _taps(facts):
    return ((op, None, None) for op in facts["tap_operation_ids"])


def _terminal_failure(facts):
    result = facts["terminal"]
    if result is not None and result["state"] == "failed" and not (
        facts["retry_pending"] or facts["recovery_pending"]
    ):
        yield result["result_id"], None, None


def _requested_completion(facts):
    result = facts["terminal"]
    if result is not None and result["state"] in ("completed", "cancelled") and (
        result["request_source"] == "imessage" or result["notify_on_complete"]
    ):
        yield result["result_id"], None, None


def _budget(facts):
    budget = facts["budget"]
    if budget["exhausted"]:
        # A changed limit supersedes the old episode, even when still exhausted.
        yield (budget["scope"], budget["metric"], budget["limit"]), None, None


# Slice 2's blocker facts are manual declarations. They assert occurrence, not
# that policy cannot resolve it. They stay information-only until that owner
# can attest to the latter predicate. Security events are receiver-only.
_TRUSTED_PREDICATES = (
    ("one_way_tap", _taps),
    ("terminal_failure", _terminal_failure),
    ("budget_exhausted", _budget),
    ("requested_work_complete", _requested_completion),
)


def episode_key(row):
    return row["reason"], row["subject_id"], row["episode_id"]


def validate(row):
    w.exact(row, "episode_id reason subject_id authority_generation opened_at due_at delivery predicate_revision")
    validate_generation(row["authority_generation"])
    w.digest("sha256:" + row["episode_id"] if isinstance(row["episode_id"], str) else "")
    w.enum(row["reason"], history.REASONS)
    w.oid(row["subject_id"])
    opened = w.timestamp(row["opened_at"])
    w.integer(row["predicate_revision"], 1)
    if row["reason"] == "unresolved_blocker":
        w.require(row["delivery"] == "wake_at" and w.timestamp(row["due_at"]) - opened == timedelta(minutes=15))
    else:
        w.require(row["delivery"] == "wake_now" and row["due_at"] is None)
    w.require(len(w.canonical(row)) <= 1024)


def validate_generation(row):
    w.exact(row, "state_revision digest")
    w.integer(row["state_revision"], 1)
    w.digest(row["digest"])


def current(identity, generation, revision, now, previous, *, facts=None, security=False):
    """Return the full next current set; absent facts never create an episode."""
    specs = [("security_event", "authority", None, None)] if security else []
    if facts is not None:
        for reason, source in _TRUSTED_PREDICATES:
            specs.extend((reason, *spec) for spec in source(facts))
    w.require(len(specs) <= MAX_EPISODES, "wake_episode_capacity")
    continuing = {(p["reason"], p["subject_id"]): p for p in previous if p["authority_generation"] == generation}
    rows = []
    for reason, subject, opened, due in specs:
        subject = history.revision(subject)
        if reason == "one_way_tap" and tap_deadlines(facts)[subject] <= w.ts(now):
            continue
        row = continuing.get((reason, subject))
        if row is None:
            episode_id = history.revision({"identity": history.identity(identity), "authority_generation": generation,
                                           "reason": reason, "subject_id": subject, "opened_marker": opened or revision})
            row = {"episode_id": episode_id, "reason": reason, "subject_id": subject,
                   "authority_generation": generation, "opened_at": opened or w.ts(now), "due_at": due,
                   "delivery": "wake_at" if due else "wake_now", "predicate_revision": revision}
        rows.append(row)
    return sorted(rows, key=episode_key)


def transition(days, now, owner, before, after, *, security=False):
    previous = {row["episode_id"]: row for row in before}
    current_rows = {row["episode_id"]: row for row in after}
    for eid in previous.keys() - current_rows.keys():
        history.record(days, now, owner, previous[eid]["reason"], "episode_closed")
    for eid in current_rows.keys() - previous.keys():
        reason = current_rows[eid]["reason"]
        if reason != "security_event":
            history.record(days, now, owner, reason, "episode_opened")
    if security:
        history.record(days, now, owner, "security_event", "security_invalidated")


def dispositions(identity, before_head, after_head, before, after, now):
    """A committed hint, never a second wake queue or a classification input."""
    generation = after_head["generation"]
    transition_id = history.revision({"identity": history.identity(identity), "authority_generation": generation,
                                      "before_revision": before_head["revision"] if before_head else None,
                                      "after_revision": after_head["revision"], "after_digest": after_head["digest"],
                                      "transition_kind": "verified"})
    previous, current_rows = ({p["episode_id"]: p for p in rows} for rows in (before, after))
    out = []
    for phase, left, right in (("open", current_rows, previous), ("close", previous, current_rows)):
        for key in left.keys() - right.keys():
            row = left[key]
            out.append({"transition_id": transition_id, "episode_id": key, "identity": history.identity(identity),
                        "authority_generation": row["authority_generation"], "status_revision": after_head["revision"],
                        "phase": phase, "delivery": row["delivery"] if phase == "open" else "suppress",
                        "reason": row["reason"], "subject_id": row["subject_id"], "occurred_at": w.ts(now),
                        "due_at": row["due_at"]})
    return sorted(out, key=lambda p: (*episode_key(p), p["phase"]))
