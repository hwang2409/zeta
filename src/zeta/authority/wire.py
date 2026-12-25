"""Closed canonical encodings for signed mesh authority objects."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise

REMOTE_CLOCK_SKEW_SECONDS = 120
_SKEW = timedelta(seconds=REMOTE_CLOCK_SKEW_SECONDS)
MAX_INTEGER = 2**63 - 1
DOMAINS = {kind: f"zeta.mesh.{kind}.v1\0".encode() for kind in (
    "certificate", "policy", "recovery", "envelope", "status", "target", "recovery.target",
)}
_CAPS = {"certificate": 32 << 10, "policy": 1 << 20, "recovery": 8 << 10, "envelope": 8 << 10}

PRINCIPALS = frozenset({"operator", "front_door", "trusted_agent", "device"})
AUTHORITIES = frozenset({"operator", "operator_originated", "agent_delegated", "trusted_agent"})
SOURCES = frozenset({"root_one_shot", "imessage", "web", "front_door_agent", "mesh_agent", "mesh_device"})
DEVICE_JOIN = frozenset({"device.join.authorize", "device.rotate.authorize", "device.join.result.present"})
ROOT_ONLY = frozenset({"deploy.production", "data.delete", "storage.advance", "credential.grant",
                       "spend.raise", "feature.first_port", "repo.force_push"}) | DEVICE_JOIN
ASSIGNMENTS = frozenset({"work.request", "session.create", "child.spawn"})
PROJECT_WORK = frozenset({"work.request", "repo.merge", "feature.first_port", "deploy.production",
                          "data.delete", "spend.raise"})
CAPABILITIES = PROJECT_WORK | {
    "repo.force_push", "session.create", "child.spawn", "attention.reply",
    "storage.advance", "credential.grant", "status.publish", "peer.request",
} | DEVICE_JOIN
MERGE_FACTS = frozenset({"fresh_review", "required_ci_green", "protected_branch", "no_force", "merge_gate"})
DEFAULTS = ("new_sessions", "cross_project_requests", "production_writes", "destructive_actions",
            "stored_format_advance", "force_push")


class AuthorityRefusal(ValueError):
    """Typed refusal. Never interpolate input values into the error."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def require(condition: bool, code: str = "invalid_schema") -> None:
    if not condition:
        raise AuthorityRefusal(code)


def _pairs(pairs: list[tuple[str, object]]) -> dict:
    row = dict(pairs)
    require(len(row) == len(pairs))
    return row


def _not_integer(_: str) -> None:
    raise AuthorityRefusal("invalid_schema")


def _tree(value: object) -> object:
    if isinstance(value, Mapping):
        pairs = []
        for key, child in value.items():
            require(type(key) is str)
            pairs.append((key, _tree(child)))
        return _pairs(pairs)
    if type(value) is list:
        return [_tree(child) for child in value]
    require(value is None or type(value) in (bool, int, str))
    if type(value) is int:
        integer(value)
    return value


def decode(value: bytes | Mapping[str, object]) -> dict:
    try:
        if type(value) is bytes:
            value = json.loads(value.decode("utf-8"), object_pairs_hook=_pairs,
                               parse_float=_not_integer, parse_constant=_not_integer)
        normalized = _tree(value)
        require(type(normalized) is dict)
        canonical(normalized)  # Strict UTF-8, including escaped surrogates.
        return normalized
    except (TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, AuthorityRefusal):
            raise
        raise AuthorityRefusal("invalid_schema") from None


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def object_digest(kind: str, tbs: dict) -> str:
    return sha(signing_bytes(kind, tbs))


def signing_bytes(kind: str, tbs: dict) -> bytes:
    return DOMAINS[kind] + canonical(tbs)


def verify(kind: str, signed: dict, key: str) -> None:
    verify_ed25519(binary(key, 32), binary(signed["signature"], 64), signing_bytes(kind, signed["tbs"]))


def verify_ed25519(key: bytes, signature: bytes, message: bytes) -> None:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        Ed25519PublicKey.from_public_bytes(key).verify(signature, message)
    except InvalidSignature:
        raise AuthorityRefusal("invalid_signature") from None


def exact(row: object, keys: str) -> dict:
    require(type(row) is dict and row.keys() == frozenset(keys.split()))
    return row


def enum(value: object, choices) -> str:
    require(type(value) is str and value in choices)
    return value


def integer(value: object, minimum: int = 0) -> int:
    require(type(value) is int and minimum <= value <= MAX_INTEGER)
    return value


def pattern(value: object, regex: str) -> str:
    require(type(value) is str and re.fullmatch(regex, value) is not None)
    return value


def oid(value: object) -> str:
    return pattern(value, r"[A-Za-z0-9_:-]{1,128}")


def device(value: object) -> str:
    return pattern(value, r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")


def project(value: object) -> str:
    return pattern(value, r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def digest(value: object) -> str:
    return pattern(value, r"sha256:[0-9a-f]{64}")


def timestamp(value: object) -> datetime:
    value = pattern(value, r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise AuthorityRefusal("invalid_schema") from None


def ts(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def day(value: object) -> str:
    value = pattern(value, r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
    try:
        require(date.fromisoformat(value) != date.max)
    except ValueError:
        raise AuthorityRefusal("invalid_schema") from None
    return value


def binary(value: object, length: int) -> bytes:
    pattern(value, rf"[A-Za-z0-9_-]{{{(length * 8 + 5) // 6}}}")
    try:
        raw = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
    except binascii.Error:
        raise AuthorityRefusal("invalid_schema") from None
    require(len(raw) == length and base64.urlsafe_b64encode(raw).rstrip(b"=").decode() == value)
    return raw


def sequence(values: object, validator: Callable, limit: int, *, minimum: int = 0,
             order: Callable = lambda value: value) -> None:
    require(type(values) is list and minimum <= len(values) <= limit)
    for value in values:
        validator(value)
    keys = [order(value) for value in values]
    require(all(a < b for a, b in pairwise(keys)))


def interval(start: str, stop: str | None) -> tuple[datetime, datetime | None]:
    a, b = timestamp(start), timestamp(stop) if stop is not None else None
    require(b is None or a < b)
    return a, b


def valid_at(bounds: tuple[datetime, datetime | None], now: datetime) -> None:
    start, stop = bounds
    require(start - now <= _SKEW and (stop is None or now - stop < _SKEW), "outside_validity")


def within(inner: tuple[datetime, datetime | None], outer: tuple[datetime, datetime | None]) -> None:
    start, stop = inner
    lower, upper = outer
    require(start >= lower and (upper is None or (stop is not None and stop <= upper)), "outside_validity")


def duration(bounds: tuple[datetime, datetime | None], maximum: timedelta) -> None:
    start, stop = bounds
    require(stop is not None and stop - start <= maximum, "outside_validity")


def target(row: object, capability: str) -> None:
    exact(row, "device_id project_id session_id attention_id")
    device(row["device_id"])
    p, s, a = (row[key] for key in ("project_id", "session_id", "attention_id"))
    if capability in {"storage.advance", "credential.grant", "status.publish"} | DEVICE_JOIN:
        require(p is None and s is None and a is None)
        return
    project(p)
    if capability in {"repo.force_push", "session.create"}:
        require(s is None)
    elif s is not None or capability == "child.spawn":
        oid(s)
    if capability == "attention.reply":
        pattern(a, r"[0-9a-f]{32}")
    else:
        require(a is None)


def root(row: dict, role: str) -> None:
    exact(row, "role key_id public_key not_before not_after")
    require(row["role"] == role and row["key_id"] == sha(binary(row["public_key"], 32)))
    interval(row["not_before"], row["not_after"])


def _certificate(row: dict) -> None:
    exact(row, "version kind subject_key_id subject_public_key principal authority_ceiling "
          "capability_ceiling source_ceiling target_ceiling not_before not_after issuer_root_key_id")
    kind = enum(row["kind"], PRINCIPALS - {"operator"})
    require(row["principal"] == kind)
    require(row["subject_key_id"] == sha(binary(row["subject_public_key"], 32)))
    digest(row["issuer_root_key_id"])
    require(row["not_after"] is not None)
    interval(row["not_before"], row["not_after"])
    caps = CAPABILITIES if kind != "device" else {"status.publish", "peer.request"}
    sequence(row["capability_ceiling"], lambda value: enum(value, caps), 17, minimum=1)
    authorities, sources = row["authority_ceiling"], row["source_ceiling"]
    if kind == "front_door":
        sequence(authorities, lambda value: enum(value, {"operator_originated", "agent_delegated"}), 2, minimum=1)
        sequence(sources, lambda value: enum(value, {"imessage", "web", "front_door_agent"}), 3, minimum=1)
        require("front_door_agent" not in sources or "agent_delegated" in authorities)
        require(not {"imessage", "web"}.intersection(sources) or "operator_originated" in authorities)
    else:
        require(authorities == ["trusted_agent"] and sources == ["mesh_agent" if kind == "trusted_agent" else "mesh_device"])
    ceilings = exact(row["target_ceiling"], "device_ids project_ids")
    sequence(ceilings["device_ids"], device, 64, minimum=1)
    sequence(ceilings["project_ids"], project, 64, minimum=1)


def envelope_tbs(row: dict) -> None:
    exact(row, "version operation_id issued_at expires_at issuer_key_id certificate_id principal authority "
          "source capability target policy_id policy_revision payload_digest")
    oid(row["operation_id"])
    oid(row["policy_id"])
    integer(row["policy_revision"], 1)
    require(row["expires_at"] is not None)
    interval(row["issued_at"], row["expires_at"])
    digest(row["issuer_key_id"])
    digest(row["payload_digest"])
    if row["certificate_id"] is not None:
        digest(row["certificate_id"])
    principal = enum(row["principal"], PRINCIPALS)
    enum(row["authority"], AUTHORITIES)
    source = exact(row["source"], "class event_id")
    enum(source["class"], SOURCES)
    oid(source["event_id"])
    capability = enum(row["capability"], CAPABILITIES)
    if capability in PROJECT_WORK or capability == "child.spawn":
        require(principal != "device")
    elif capability in {"repo.force_push", "storage.advance", "credential.grant"} | DEVICE_JOIN:
        require(principal == "operator")
    elif capability in {"session.create", "attention.reply"}:
        require(principal in {"operator", "front_door"})
    else:
        require(principal in {"trusted_agent", "device"})
    target(row["target"], capability)


def _selectors(values: object, validator: Callable, *, wildcard: bool = True) -> None:
    if not (wildcard and values == ["*"]):
        sequence(values, validator, 64, minimum=1)


def _conditions(values: object, capabilities: list[str]) -> None:
    sequence(values, lambda value: enum(value, MERGE_FACTS), 5)
    for capability in capabilities:
        # The sequence above is unique and contains only merge facts.
        require(len(values) == (len(MERGE_FACTS) if capability == "repo.merge" else 0))


def _grant(row: dict) -> None:
    exact(row, "capability projects machines conditions")
    capability = enum(row["capability"], CAPABILITIES - ROOT_ONLY)
    _selectors(row["projects"], project, wildcard=capability != "repo.merge")
    _selectors(row["machines"], device)
    _conditions(row["conditions"], [capability])


def _tap(row: dict) -> None:
    exact(row, "capabilities projects machines conditions")
    sequence(row["capabilities"], lambda value: enum(value, CAPABILITIES), 17, minimum=1)
    _selectors(row["projects"], project)
    _selectors(row["machines"], device)
    _conditions(row["conditions"], row["capabilities"])


def _revocation(row: dict) -> None:
    exact(row, "kind id effective_at")
    enum(row["kind"], {"certificate", "subject_key"})
    digest(row["id"])
    timestamp(row["effective_at"])


def revocations(rows: object) -> None:
    sequence(rows, _revocation, 1024, order=lambda row: (row["kind"], row["id"]))


def _policy(row: dict) -> None:
    exact(row, "version policy_id revision issued_at expires_at previous_policy_digest defaults budgets "
          "grants require_tap revocations")
    oid(row["policy_id"])
    integer(row["revision"], 1)
    require((row["revision"] == 1) == (row["previous_policy_digest"] is None))
    if row["revision"] != 1:
        digest(row["previous_policy_digest"])
    interval(row["issued_at"], row["expires_at"])
    defaults = exact(row["defaults"], " ".join(DEFAULTS))
    require(all(type(value) is bool for value in defaults.values()))
    require(not any(defaults[key] for key in DEFAULTS[2:]))
    budgets = exact(row["budgets"], "max_daily_assignments max_daily_observed_tokens max_tree_observed_tokens max_usd_per_day")
    for key, value in budgets.items():
        if key == "max_usd_per_day":
            require(integer(value) == 0)
        else:
            integer(value, 1)
    sequence(row["grants"], _grant, 256, order=canonical)
    sequence(row["require_tap"], _tap, 16, order=canonical)
    revocations(row["revocations"])


def _recovery(row: dict) -> None:
    exact(row, "version operation_id issued_at expires_at current_root_key_id replacement_root_public_key "
          "replacement_root_key_id replacement_not_before replacement_not_after action")
    oid(row["operation_id"])
    digest(row["current_root_key_id"])
    require(row["replacement_root_key_id"] == sha(binary(row["replacement_root_public_key"], 32)))
    require(row["action"] == "replace_operator_root")
    require(row["expires_at"] is not None and row["replacement_not_after"] is not None)
    within(interval(row["issued_at"], row["expires_at"]),
           interval(row["replacement_not_before"], row["replacement_not_after"]))


_VALIDATORS = {"certificate": _certificate, "envelope": envelope_tbs, "policy": _policy, "recovery": _recovery}


def signed(kind: str, value: bytes | Mapping[str, object]) -> dict:
    row = exact(decode(value), "tbs signature")
    require(len(canonical(row)) <= _CAPS[kind], "object_too_large")
    require(type(row["tbs"]) is dict and integer(row["tbs"].get("version")) == 1)
    _VALIDATORS[kind](row["tbs"])
    binary(row["signature"], 64)
    return row


def bundle(value: bytes | Mapping[str, object]) -> dict:
    row = exact(decode(value), "version operator_root recovery_root policy")
    require(len(canonical(row)) <= 2 << 20, "object_too_large")
    require(integer(row["version"]) == 1)
    root(row["operator_root"], "operator_root")
    root(row["recovery_root"], "recovery_root")
    require(row["operator_root"]["key_id"] != row["recovery_root"]["key_id"])
    signed("policy", row["policy"])
    return row
