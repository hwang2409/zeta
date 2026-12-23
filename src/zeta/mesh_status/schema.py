"""Closed validators for what may leave a mesh status owner."""

from __future__ import annotations

from datetime import datetime, timedelta

from ..authority import wire as w
from ..core.session_execution import parse_owner_surface
from ..project_schema import validate_project_id
from ..relay.address import valid_address
from ..relay.message import address_project
from ..storage_format import ACCEPTED_KEY_SETS, require_closed_variant
from .wake_facts import validate as validate_wake_facts

MAX_WRAPPER = 64 << 10
LIFETIME = timedelta(minutes=5)
SKEW = timedelta(seconds=w.REMOTE_CLOCK_SKEW_SECONDS)

PUBLIC_TEXT = {
    "turn_completed": "turn completed", "turn_failed": "turn failed", "turn_cancelled": "turn cancelled",
    "attention_action": "action required", "attention_info": "information",
    "blocker_operator_decision": "operator decision required", "blocker_external": "external blocker",
    "blocker_policy": "policy blocker", "blocker_technical": "technical blocker",
}


def validate_runtime_state(value: object) -> str:
    from ..server.read_sessions import SESSION_STATES

    return w.enum(value, SESSION_STATES)


def validate_runtime_health(value: object) -> str:
    return w.enum(value, ("healthy", "degraded", "unhealthy", "unknown"))


def validate_runtime_launcher(value: object) -> str:
    launcher = parse_owner_surface(value)
    w.require(launcher is not None and launcher != "child")
    return launcher


def validate_attention_kind(value: object) -> str:
    try:
        w.require(type(value) is str)
        return require_closed_variant("attention.kind", value)
    except ValueError:
        raise w.AuthorityRefusal("invalid_schema") from None


def validate_policy_source(value: object) -> str:
    return w.enum(value, ("standing",))


def project(value: object) -> str:
    try:
        return validate_project_id(value)
    except ValueError:
        raise w.AuthorityRefusal("invalid_schema") from None


def hex_id(value: object) -> str:
    return w.pattern(value, r"[0-9a-f]{32}")


def validate_merge(row: object) -> None:
    row = w.exact(row, "project revision at")
    project(row["project"])
    w.pattern(row["revision"], r"[0-9a-f]{40}|[0-9a-f]{64}")
    w.timestamp(row["at"])


def public_text(row: object) -> None:
    if row is not None:
        row = w.exact(row, "code args")
        w.enum(row["code"], PUBLIC_TEXT)
        w.exact(row["args"], "")


def _lane(row: object) -> None:
    row = w.exact(row, "id state updated_at title")
    w.oid(row["id"])
    w.enum(row["state"], ("planned", "active", "blocked", "review", "done", "cancelled"))
    w.timestamp(row["updated_at"])
    public_text(row["title"])


def _blocker(row: object) -> None:
    row = w.exact(row, "id class public_text attention_id")
    w.oid(row["id"])
    w.enum(row["class"], ("operator_decision", "external", "policy", "technical"))
    public_text(row["public_text"])
    if row["attention_id"] is not None:
        hex_id(row["attention_id"])


def declared(row: object) -> dict:
    row = w.exact(row, "lanes blockers recent_merges")
    w.sequence(row["lanes"], _lane, 32, order=lambda x: x["id"])
    w.sequence(row["blockers"], _blocker, 32, order=lambda x: x["id"])
    w.sequence(row["recent_merges"], validate_merge, 16, order=lambda x: (x["project"], x["revision"], x["at"]))
    return row


def _attention(row: object) -> None:
    row = w.exact(row, "attention_id kind created_at title")
    hex_id(row["attention_id"])
    validate_attention_kind(row["kind"])
    w.timestamp(row["created_at"])
    public_text(row["title"])


def _counters(row: object, keys: str) -> None:
    for count in w.exact(row, keys).values():
        if count is not None:
            w.integer(count)


def _observed(row: object) -> None:
    row = w.exact(row, "runtime policy budgets attention children last_result")
    runtime = w.exact(row["runtime"], "state health resident launcher")
    validate_runtime_state(runtime["state"])
    validate_runtime_health(runtime["health"])
    w.require(type(runtime["resident"]) is bool)
    if runtime["resident"]:
        validate_runtime_launcher(runtime["launcher"])
    else:
        w.require(runtime["launcher"] is None)
    policy = w.exact(row["policy"], "id revision hash source")
    w.oid(policy["id"])
    w.integer(policy["revision"], 1)
    w.digest(policy["hash"])
    validate_policy_source(policy["source"])
    _counters(row["budgets"], "assignments tokens in_flight")
    _counters(row["children"], "running blocked failed")
    attention = w.exact(row["attention"], "action_required_total info_total items truncated")
    _counters({k: attention[k] for k in ("action_required_total", "info_total")}, "action_required_total info_total")
    w.sequence(attention["items"], _attention, 32, order=lambda x: (x["created_at"], x["attention_id"]))
    w.require(type(attention["truncated"]) is bool)
    if row["last_result"] is not None:
        result = w.exact(row["last_result"], "state public_text")
        w.enum(result["state"], ("completed", "failed", "cancelled"))
        public_text(result["public_text"])


def _rotation(row: object, revision: int) -> None:
    if row is None:
        return
    w.require(revision == 1 and type(row) is dict)
    if row.get("kind") == "no_control":
        w.exact(row, "kind")
    else:
        row = w.exact(row, "kind retires_orchestrator_id retired_revision retired_digest")
        w.enum(row["kind"], ("controlled",))
        hex_id(row["retires_orchestrator_id"])
        w.integer(row["retired_revision"], 1)
        w.digest(row["retired_digest"])


def status_interval(tbs: dict) -> tuple[datetime, datetime]:
    start = w.timestamp(tbs["observed_at"])
    end = w.timestamp(tbs["expires_at"])
    w.require(start < end, "invalid_status_interval")
    bounds = w.interval(tbs["observed_at"], tbs["expires_at"])
    w.require(end - start <= LIFETIME, "status_lifetime")
    w.duration(bounds, LIFETIME)
    return start, end


def expired(end: datetime, now: datetime) -> bool:
    return now - end >= SKEW


def validate_time(tbs: dict, now: datetime, certificate: tuple, policy: tuple) -> None:
    bounds = status_interval(tbs)
    w.require(bounds[0] - now <= SKEW, "status_from_future")
    try:
        w.within(bounds, certificate)
        w.within(bounds, policy)
    except w.AuthorityRefusal:
        raise w.AuthorityRefusal("status_outside_authority") from None
    w.valid_at(bounds, now)


def validate_tbs(tbs: dict) -> None:
    w.exact(tbs, "schema mesh_id device_id orchestrator_id project_id relay_address revision observed_at "
                 "expires_at signer rotation wake_facts observed declared")
    w.enum(tbs["schema"], ("mesh_status.v1",))
    w.digest(tbs["mesh_id"])
    w.device(tbs["device_id"])
    hex_id(tbs["orchestrator_id"])
    if tbs["project_id"] is not None:
        project(tbs["project_id"])
    address = tbs["relay_address"]
    if address is not None:
        w.require(type(address) is str and valid_address(address) and address_project(address) == tbs["project_id"])
    status_interval(tbs)
    for digest in w.exact(tbs["signer"], "key_id certificate_id").values():
        w.digest(digest)
    _rotation(tbs["rotation"], w.integer(tbs["revision"], 1))
    validate_wake_facts(tbs["wake_facts"])
    _observed(tbs["observed"])
    declarations = declared(tbs["declared"])
    w.require(tbs["project_id"] is not None or not declarations["recent_merges"])


def decode(value: bytes | dict) -> dict:
    if type(value) is bytes:
        w.require(len(value) <= MAX_WRAPPER, "object_too_large")
    row = w.decode(value)
    w.require(row.keys() == ACCEPTED_KEY_SETS["zeta.mesh_status.v1"])
    validate_tbs(row["tbs"])
    w.binary(row["signature"], 64)
    encoded = w.canonical(row)
    w.require(len(encoded) <= MAX_WRAPPER, "object_too_large")
    w.require(type(value) is not bytes or encoded == value, "noncanonical_status")
    return row
