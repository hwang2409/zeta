"""The closed `mesh.device_joins.v1` file: registry, join records, owner projections, and tombstones.

Pure validation and digests only. `join_owner` is the sole writer; every lock
reads the whole file once and validates it here before any decision.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from ..storage_format import ACCEPTED_KEY_SETS
from . import join_facts as join
from . import root_authorization as r
from . import wire as w

FILE = "device_joins.v1.json"
LOCK = "device_joins.lock"
MAX_BYTES = 2 << 20
RECORD_BYTES = 32 << 10
# r22-C.2 enrolled-entry cap. A max-grammar entry is 1,152 bytes; r26 sets the final value here, only here.
ENTRY_BYTES = 1 << 10
TOMBSTONE_BYTES = 1 << 10
RESERVATIONS, ENROLLED, SLOTS, JOINS, ACTIVE, TOMBSTONES = 8, 256, 256, 40, 8, 256
ATTEMPT = timedelta(minutes=10)
PRESENTATION_RETENTION = timedelta(minutes=20)
_CLASSES = {"dedicated_node", "development_workstation", "restricted_workstation"}
_GRANT = ("version operation_id reservation_id reservation_revision operator_root_key_id invite_id "
          "front_door_certificate_id device_class join_profile_id policy_id policy_revision policy_digest "
          "policy_facts_digest issued_at expires_at")
_GRANT_COPIES = ("operation_id reservation_id reservation_revision operator_root_key_id device_class join_profile_id "
                 "policy_id policy_revision policy_digest policy_facts_digest")
_RESERVATION = ("operation_id reservation_id operator_root_key_id device_class join_profile_id policy_id "
                "policy_revision policy_digest policy_facts_digest reservation_revision grant_tbs grant_tbs_digest "
                "grant grant_digest state bound_key_ids created_at expires_at")
_ENTRY = ("device_id join_id join_authorization_id subject_key_id key_generation certificate_id relay_machine_id "
          "relay_credential_generation device_class join_profile_id certificate_capabilities scope_digest state "
          "enrolled_at rotated_at last_operation_id")
# r25: `device_certificate_tbs` is the authority's bound join certificate TBS (public data, set once at bind).
_RECORD = ("version operation_kind operation_id join_id device_id reservation_id revision state failure "
           "staged_device_subject_key_id staged_pairing_device_key_id staged_key_generation "
           "previous_device_subject_key_id previous_key_generation previous_device_certificate_id csr_submission "
           "authorization authorization_digest effect bundle_digest node_manifest_digest policy_id policy_revision "
           "policy_digest authority_security_digest authority_generation recovery_generation "
           "front_door_certificate_id device_certificate_id device_certificate_tbs relay root_effect owner_result "
           "canary_digest ack_digest launcher_gate created_at updated_at expires_at completed_at "
           "completed_join_presentation_retained_until terminal_at")
_HEAD = ("policy_id policy_revision policy_digest authority_security_digest authority_generation recovery_generation "
         "front_door_certificate_id")
HEAD = tuple(_HEAD.split())
PROJECTION = ("version challenge_id capability operation_id effect_kind effect_id target target_digest payload_digest "
              "confirmation_facts effect_digest owner_revision state receipt_id consumed_at attempt_key canceled_at "
              "result_digest")
_TOMBSTONE = ("tombstone_id kind operation_kind operation_id join_id device_id authorization_digest key_ids "
              "key_generation final_authority_security_digest final_recovery_generation certificate_revocation_id "
              "relay_revocation_id final_revision terminal_at")
_AUTHORITY_STATES = {"reserved_unbound", "keys_bound", "awaiting_root", "complete"}
_TARGET_STATES = {"keys_published", "keys_bound", "awaiting_root", "authorization_verified", "relay_staged",
                  "authority_activated", "key_active_quarantined", "canary_pending", "ack_verified", "complete"}
_EXIT_STATES = {"cancellation_pending", "canceled", "expired", "invalidated", "quarantined", "revoked"}
_TERMINAL = {"canceled", "expired", "invalidated", "revoked"}
_FAILURES = {"head_changed", "old_generation_mismatch", "new_generation_mismatch", "receipt_mismatch",
             "scope_mismatch", "authorization_expired", "state_unavailable"}
# projection state -> (set fields, allowed record states)
_PROJECTION_STATES = {
    "awaiting_authorization": ((), {"awaiting_root", "expired", "invalidated"}),
    "authorized": (("receipt_id",), {"awaiting_root", "expired", "invalidated"}),
    "consuming": (("receipt_id", "consumed_at", "attempt_key"), {"awaiting_root"}),
    "complete": (("receipt_id", "consumed_at", "attempt_key", "result_digest"), {"complete", "invalidated", "revoked"}),
    "canceled": (("canceled_at",), {"cancellation_pending", "canceled"}),
    "canceled_after_authorization": (("receipt_id", "canceled_at"), {"cancellation_pending", "canceled"}),
}
_OPTIONAL = ("receipt_id", "consumed_at", "attempt_key", "canceled_at", "result_digest")


def _hex32(value: object) -> str:
    return w.pattern(value, r"[0-9a-f]{32}")


def _operation(value: object) -> str:
    return w.pattern(value, r"device-join:[0-9a-f]{32}")


def _maybe(value: object, check) -> object:
    return None if value is None else check(value)


def _sized(value: object, limit: int) -> None:
    w.require(len(w.canonical(value)) <= limit, "authority_capacity")


def reservation_id(row: dict) -> str:
    return w.sha(b"zeta.mesh.device-reservation.v1\0" + w.canonical(
        {key: row[key] for key in ("operator_root_key_id", "operation_id", "device_class", "policy_facts_digest")}))


def grant_tbs_digest(tbs: dict) -> str:
    return w.sha(b"zeta.mesh.device-reservation-grant-tbs.v1\0" + w.canonical(tbs))


def grant_digest(grant: dict) -> str:
    return w.sha(b"zeta.mesh.device-reservation-grant-digest.v1\0" + w.canonical(grant))


def scope_digest(scope: dict) -> str:
    return w.sha(b"zeta.mesh.device-scope.v1\0" + w.canonical(scope))


def tombstone_id(tombstone: dict) -> str:
    body = {key: value for key, value in tombstone.items() if key != "tombstone_id"}
    return w.sha(b"zeta.mesh.device-join-tombstone.v1\0" + w.canonical(body))


def attempt_key(projection: dict) -> str:
    return w.sha(b"zeta.mesh.root-effect-attempt.v1\0" + w.canonical(
        [projection["effect_kind"], projection["effect_id"], projection["operation_id"]]))


def join_scope(facts: dict, join_profile_id: str) -> dict:
    return {"join_profile_id": join_profile_id, **{key: facts[key] for key in (
        "device_class", "certificate_capabilities", "manifest_project_ids", "manifest_launcher_ids",
        "manifest_profile_ids", "relay_origin", "relay_capabilities")}}


def _reservation(key: str, row: object) -> dict:
    w.exact(row, _RESERVATION)
    w.require(_operation(row["operation_id"]) == key)
    for name in ("reservation_id", "operator_root_key_id", "policy_digest", "policy_facts_digest",
                 "grant_tbs_digest"):
        w.digest(row[name])
    w.enum(row["device_class"], _CLASSES)
    w.oid(row["join_profile_id"])
    w.oid(row["policy_id"])
    w.integer(row["policy_revision"], 1)
    w.require(w.integer(row["reservation_revision"], 1) == 1 and row["reservation_id"] == reservation_id(row))
    start, stop = w.interval(row["created_at"], row["expires_at"])
    w.require(stop is not None and stop - start <= ATTEMPT)
    grant = w.exact(row["grant_tbs"], _GRANT)
    w.require(grant["version"] == 1 and grant["issued_at"] == row["created_at"]
              and grant["expires_at"] == row["expires_at"] and _hex32(grant["invite_id"])
              and w.digest(grant["front_door_certificate_id"])
              and all(grant[name] == row[name] for name in _GRANT_COPIES.split())
              and row["grant_tbs_digest"] == grant_tbs_digest(grant))
    if row["grant"] is None:
        w.require(row["grant_digest"] is None)
    else:
        signed = w.exact(row["grant"], "tbs signature")
        w.binary(signed["signature"], 64)
        w.require(signed["tbs"] == grant and row["grant_digest"] == grant_digest(signed))
    if w.enum(row["state"], {"reserved_unbound", "keys_bound"}) == "reserved_unbound":
        w.require(row["bound_key_ids"] is None)
    else:
        bound = w.exact(row["bound_key_ids"], "device_subject_key_id pairing_device_key_id")
        w.digest(bound["device_subject_key_id"])
        w.digest(bound["pairing_device_key_id"])
    return row


def _entry(key: str, row: object) -> dict:
    _sized(row, ENTRY_BYTES)
    w.exact(row, _ENTRY)
    w.require(w.device(row["device_id"]) == key)
    _hex32(row["join_id"])
    for name in ("join_authorization_id", "subject_key_id", "certificate_id", "scope_digest"):
        w.digest(row[name])
    w.integer(row["key_generation"], 1)
    # r25: the relay identity is recorded after first-join completion, both keys at once, and never changes.
    machine, generation = row["relay_machine_id"], row["relay_credential_generation"]
    w.require((machine is None) == (generation is None))
    if machine is not None:
        _hex32(machine)
        w.integer(generation, 1)
    w.enum(row["device_class"], _CLASSES)
    w.oid(row["join_profile_id"])
    w.sequence(row["certificate_capabilities"], lambda cap: w.enum(cap, {"peer.request", "status.publish"}), 2,
               minimum=1)
    w.enum(row["state"], {"enrolled", "revocation_pending"})
    w.timestamp(row["enrolled_at"])
    w.require(row["rotated_at"] is None)  # rotation is not admitted on this owner yet
    w.require(_operation(row["last_operation_id"]) == "device-join:" + row["join_id"])
    return row


def relay_ready(entry: dict) -> bool:
    """Null relay identity means not ready: a reader that needs it must fail closed."""
    return entry["relay_machine_id"] is not None


def _tombstone(row: object) -> dict:
    _sized(row, TOMBSTONE_BYTES)
    w.exact(row, _TOMBSTONE)
    w.enum(row["kind"], {"attempt_canceled", "attempt_expired", "attempt_invalidated", "installed", "rotated",
                         "revoked", "uninstalled"})
    w.require(row["operation_kind"] == "join" and _operation(row["operation_id"]) == "device-join:" + _hex32(row["join_id"]))
    w.device(row["device_id"])
    for name in ("authorization_digest", "certificate_revocation_id", "relay_revocation_id"):
        _maybe(row[name], w.digest)
    w.digest(row["final_authority_security_digest"])
    w.sequence(row["key_ids"], w.digest, 2, minimum=1)
    w.integer(row["key_generation"], 1)
    w.integer(row["final_recovery_generation"], 1)
    w.integer(row["final_revision"], 1)
    w.timestamp(row["terminal_at"])
    w.require(row["tombstone_id"] == tombstone_id(row))
    return row


def _projection(record: dict) -> None:
    projection, authorization = w.exact(record["root_effect"], PROJECTION), record["authorization"]
    w.require(authorization is not None and projection["version"] == 1)
    _hex32(projection["challenge_id"])
    w.require(projection["capability"] == join.JOIN and projection["effect_kind"] == join.EFFECT_KINDS[join.JOIN]
              and projection["operation_id"] == record["operation_id"]
              and projection["effect_id"] == authorization["join_authorization_id"]
              and projection["target"] == {"device_id": record["device_id"], "project_id": None, "session_id": None,
                                           "attention_id": None}
              and projection["confirmation_facts"] == authorization["confirmation_facts"]
              and projection["payload_digest"] == join.join_payload_digest(authorization)
              and projection["target_digest"] == join.join_target_digest({**projection,
                                                                          "target_source": authorization}),
              "effect_mismatch")
    from .root_effects import digest_effect

    w.require(projection["effect_digest"] == digest_effect(projection), "effect_mismatch")
    w.integer(projection["owner_revision"], 1)
    present, states = _PROJECTION_STATES[w.enum(projection["state"], _PROJECTION_STATES)]
    w.require(all((projection[name] is not None) == (name in present) for name in _OPTIONAL)
              and record["state"] in states)
    _maybe(projection["receipt_id"], w.digest)
    _maybe(projection["consumed_at"], w.timestamp)
    _maybe(projection["canceled_at"], w.timestamp)
    w.require(projection["attempt_key"] in {None, attempt_key(projection)})
    result = record["owner_result"]
    if projection["state"] == "complete":
        w.require(projection["result_digest"] == join.join_result_digest(result)
                  and result["operation_id"] == record["operation_id"] and result["effect_id"] == projection["effect_id"]
                  and result["device_id"] == record["device_id"]
                  and result["device_certificate_id"] == authorization["device_certificate_tbs_digest"]
                  and (result["outcome"] == "activated") == (record["state"] != "invalidated"))
    else:
        w.require(result is None)


def _bound(record: dict) -> None:
    """The authorization, its head tuple, and the r25 certificate TBS are bound together or not at all."""
    authorization, tbs = record["authorization"], record["device_certificate_tbs"]
    if authorization is None:
        w.require(tbs is None and record["authorization_digest"] is record["device_certificate_id"]
                  is record["node_manifest_digest"] is None and all(record[name] is None for name in HEAD))
        return
    join.authorization(authorization)
    facts = authorization["confirmation_facts"]
    w.require(record["authorization_digest"] == authorization["join_authorization_id"]
              and all(record[name] == authorization[name] for name in HEAD)
              and record["node_manifest_digest"] == authorization["node_manifest_digest"]
              and record["join_id"] == authorization["join_id"] and record["device_id"] == facts["device_id"]
              and record["staged_device_subject_key_id"] == facts["device_subject_key_id"], "join_authorization_mismatch")
    w.require(type(tbs) is dict, "join_authorization_mismatch")
    r.validate_tbs("certificate", tbs)
    w.require(w.object_digest("certificate", tbs) == authorization["device_certificate_tbs_digest"]
              == record["device_certificate_id"], "join_authorization_mismatch")


def _record(record: object, role: str, now: datetime) -> bool:
    """Validate one authority join record; returns whether it is non-terminal."""
    _sized(record, RECORD_BYTES)
    w.exact(record, _RECORD)
    w.require(w.integer(record["version"]) == 1 and w.integer(record["revision"], 1) >= 1)
    # Rotation records, target-role records, and their key-store seams arrive with their owners.
    w.require(record["operation_kind"] == "join" and role == "authority", "state_unavailable")
    w.require(_operation(record["operation_id"]) == "device-join:" + _hex32(record["join_id"]))
    w.device(record["device_id"])
    _maybe(record["reservation_id"], w.digest)
    state = w.enum(record["state"], _AUTHORITY_STATES | _EXIT_STATES)
    if state in {"quarantined", "invalidated", "expired"}:
        w.enum(record["failure"], _FAILURES)
    else:
        w.require(record["failure"] is None)
    staged = state != "reserved_unbound"
    w.require((record["staged_device_subject_key_id"] is not None) == staged
              and (record["staged_pairing_device_key_id"] is not None) == staged)
    _maybe(record["staged_device_subject_key_id"], w.digest)
    _maybe(record["staged_pairing_device_key_id"], w.digest)
    w.integer(record["staged_key_generation"], 1)
    w.require(all(record[name] is None for name in (
        "previous_device_subject_key_id", "previous_key_generation", "previous_device_certificate_id", "csr_submission",
        "effect", "bundle_digest", "relay", "canary_digest", "ack_digest")) and record["launcher_gate"] == "absent")
    _bound(record)
    if record["root_effect"] is None:
        w.require(state in {"reserved_unbound", "keys_bound", "canceled", "expired", "quarantined"}
                  and record["owner_result"] is None)
    else:
        _projection(record)
    created, updated = w.timestamp(record["created_at"]), w.timestamp(record["updated_at"])
    expires = w.timestamp(record["expires_at"])
    w.require(created <= updated and created <= expires and expires - created <= ATTEMPT)
    completed = record["completed_at"]
    activated = record["owner_result"] is not None and record["owner_result"]["outcome"] == "activated"
    w.require((completed is not None) == activated)
    if activated:
        w.require(record["completed_join_presentation_retained_until"]
                  == w.ts(w.timestamp(completed) + PRESENTATION_RETENTION))
    else:
        w.require(record["completed_join_presentation_retained_until"] is None)
    w.require((record["terminal_at"] is not None) == (state in _TERMINAL))
    _maybe(record["terminal_at"], w.timestamp)
    if state == "complete":
        return now < w.timestamp(record["completed_join_presentation_retained_until"])
    return state not in _TERMINAL


def validate(data: object, now: datetime) -> dict:
    """Closed validation of the whole file: shapes, caps, orders, and cross references."""
    w.require(type(data) is dict and data.keys() == ACCEPTED_KEY_SETS["mesh.device_joins.v1"])
    w.require(w.integer(data["version"]) == 1)
    role = w.enum(data["role"], {"authority", "target"})
    w.digest(data["operator_root_key_id"])
    w.integer(data["registry_revision"], 1)
    w.timestamp(data["updated_at"])
    reservations, enrolled = data["reservations"], data["enrolled"]
    w.require(type(reservations) is dict and type(enrolled) is dict)
    w.require(type(data["joins"]) is list and type(data["tombstones"]) is list)
    if role == "authority":
        w.require(len(reservations) <= RESERVATIONS and len(enrolled) <= ENROLLED
                  and len(reservations) + len(enrolled) <= SLOTS, "identity_capacity_exhausted")
    else:
        w.require(not reservations and len(enrolled) <= 1)
    for key, row in reservations.items():
        w.require(_reservation(key, row)["operator_root_key_id"] == data["operator_root_key_id"])
    for key, row in enrolled.items():
        _entry(key, row)
    w.require(len(data["joins"]) <= JOINS, "join_record_capacity")
    active, unique, challenges = 0, set(), set()
    for record in data["joins"]:
        live = _record(record, role, now)
        if live:
            active += 1
            invite = (reservations.get(record["operation_id"]) or {}).get("grant_tbs", {}).get("invite_id")
            for name, value in (("operation", record["operation_id"]), ("join", record["join_id"]),
                                ("invite", invite), ("device", record["device_id"]),
                                ("key", record["staged_device_subject_key_id"])):
                if value is not None:
                    w.require((name, value) not in unique)
                    unique.add((name, value))
        if record["root_effect"] is not None:
            w.require(record["root_effect"]["challenge_id"] not in challenges)
            challenges.add(record["root_effect"]["challenge_id"])
        _references(record, reservations, enrolled)
    w.require(active <= ACTIVE, "join_record_capacity")
    order = [(record["created_at"], record["operation_id"]) for record in data["joins"]]
    w.require(order == sorted(order) and len(set(order)) == len(order))
    w.require(len(data["tombstones"]) <= TOMBSTONES)
    stones = [(_tombstone(row)["terminal_at"], row["tombstone_id"]) for row in data["tombstones"]]
    w.require(stones == sorted(stones) and len(set(stones)) == len(stones))
    _sized(data, MAX_BYTES)
    return data


def _references(record: dict, reservations: dict, enrolled: dict) -> None:
    """A pre-completion record owns its reservation; an activated join owns its enrolled entry."""
    reservation = reservations.get(record["operation_id"])
    state = record["state"]
    if state in {"reserved_unbound", "keys_bound", "awaiting_root"}:
        w.require(reservation is not None and reservation["reservation_id"] == record["reservation_id"]
                  and (reservation["state"] == "reserved_unbound") == (state == "reserved_unbound"))
        if state != "reserved_unbound":
            w.require(reservation["bound_key_ids"]["device_subject_key_id"] == record["staged_device_subject_key_id"]
                      and reservation["bound_key_ids"]["pairing_device_key_id"]
                      == record["staged_pairing_device_key_id"])
        authorization = record["authorization"]
        if authorization is not None:
            grant = reservation["grant_tbs"]
            w.require(authorization["confirmation_facts"]["device_class"] == reservation["device_class"]
                      and (authorization["invite_id"], authorization["front_door_certificate_id"],
                           authorization["operator_root_key_id"])
                      == (grant["invite_id"], grant["front_door_certificate_id"], grant["operator_root_key_id"])
                      and all(authorization[name] == reservation[name]
                              for name in ("policy_id", "policy_revision", "policy_digest")),
                      "join_authorization_mismatch")
    entry = enrolled.get(record["device_id"])
    if record["completed_at"] is not None and state == "complete":
        w.require(reservation is None and entry is not None
                  and entry["last_operation_id"] == record["operation_id"]
                  and entry["certificate_id"] == record["device_certificate_id"]
                  and entry["join_authorization_id"] == record["authorization_digest"])
