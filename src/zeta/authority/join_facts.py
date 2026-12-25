"""Closed root-effect facts for the three device-join capabilities.

Pure validators and digests only: the join authorization J, its facts, the
join owner result, and their domain-separated digests. Owners live elsewhere.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from ..relay.address import valid_address
from . import wire as w

JOIN, ROTATE, PRESENT = "device.join.authorize", "device.rotate.authorize", "device.join.result.present"
JOIN_CAPABILITIES = frozenset({JOIN, ROTATE, PRESENT})
EFFECT_KINDS = {JOIN: "device_join_activation", ROTATE: "device_rotation_activation",
                PRESENT: "device_join_result_presentation"}
AUTHORIZATION_LIMIT = timedelta(minutes=10)
PRESENTATION_GENERATIONS = 3
_JOIN_FACTS = ("kind join_id device_id device_class device_subject_key_id certificate_capabilities policy_id "
               "policy_revision manifest_project_ids manifest_launcher_ids manifest_profile_ids relay_origin "
               "relay_capabilities pairing_transcript_digest authorization_expires_at")
_TARGET_FIELDS = ("device_id device_subject_key_id pairing_device_key_id device_certificate_id relay_address "
                  "relay_credential_generation device_key_generation")
_PRESENT_FACTS = ("kind presentation_id presentation_generation join_id original_operation_id original_effect_id "
                  "original_immutable_receipt_id original_consumed_receipt_digest original_result_digest "
                  "original_bundle_digest target_commit_nonce completed_join_presentation_retained_until "
                  "authority_security_digest policy_id policy_revision policy_digest authority_generation "
                  "recovery_generation front_door_certificate_id " + _TARGET_FIELDS)
_AUTHORIZATION = ("version join_authorization_id join_id invite_id csr_digest pairing_transcript_digest "
                  "operator_root_key_id recovery_generation authority_security_digest authority_generation policy_id "
                  "policy_revision policy_digest front_door_certificate_id device_certificate_tbs_digest "
                  "node_manifest_digest relay_restrictions confirmation_facts created_at authorization_expires_at")
_RELAY = "server machine_slug operation_id device_subject_key_id capabilities max_credential_generations not_after"
_RESULT = ("version kind outcome operation_id effect_id device_id device_certificate_id certificate_recorded_at "
           "failure")
_AUTHORIZATION_DIGESTS = ("join_authorization_id csr_digest pairing_transcript_digest operator_root_key_id "
                          "authority_security_digest policy_digest front_door_certificate_id "
                          "device_certificate_tbs_digest node_manifest_digest")
AUTHORIZATION_BYTES = 12 << 10
_DIGESTS = ("original_effect_id original_immutable_receipt_id original_consumed_receipt_digest "
            "original_result_digest original_bundle_digest device_subject_key_id pairing_device_key_id "
            "device_certificate_id authority_security_digest policy_digest front_door_certificate_id")


def _hex32(value: object) -> str:
    return w.pattern(value, r"[0-9a-f]{32}")


def _join(value: dict) -> None:
    w.exact(value, _JOIN_FACTS)
    _hex32(value["join_id"])
    w.device(value["device_id"])
    w.enum(value["device_class"], {"dedicated_node", "development_workstation", "restricted_workstation"})
    w.digest(value["device_subject_key_id"])
    w.digest(value["pairing_transcript_digest"])
    w.sequence(value["certificate_capabilities"], lambda cap: w.enum(cap, {"peer.request", "status.publish"}), 2,
               minimum=1)
    w.oid(value["policy_id"])
    w.integer(value["policy_revision"], 1)
    w.sequence(value["manifest_project_ids"], w.project, 32, minimum=1)
    w.sequence(value["manifest_launcher_ids"], w.oid, 64)
    w.sequence(value["manifest_profile_ids"], w.oid, 64)
    w.pattern(value["relay_origin"], r"https://[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?(?::[0-9]{1,5})?")
    w.sequence(value["relay_capabilities"],
               lambda cap: w.enum(cap, {"relay_authority_envelope_v1", "relay_join_canary_v1"}), 2, minimum=1)
    w.timestamp(value["authorization_expires_at"])


def _present(value: dict) -> None:
    w.exact(value, _PRESENT_FACTS)
    for key in _DIGESTS.split():
        w.digest(value[key])
    receipt = value["original_immutable_receipt_id"].removeprefix("sha256:")
    w.require(w.pattern(value["presentation_id"], r"join-result:[0-9a-f]{64}") == "join-result:" + receipt)
    generation = w.integer(value["presentation_generation"], 1)
    w.require(generation <= PRESENTATION_GENERATIONS)
    w.require(value["original_operation_id"] == "device-join:" + _hex32(value["join_id"]))
    w.device(value["device_id"])
    w.binary(value["target_commit_nonce"], 32)
    w.timestamp(value["completed_join_presentation_retained_until"])
    w.require(type(value["relay_address"]) is str and valid_address(value["relay_address"]))
    w.integer(value["relay_credential_generation"], 1)
    w.integer(value["device_key_generation"], 1)
    w.oid(value["policy_id"])
    w.integer(value["policy_revision"], 1)
    w.integer(value["authority_generation"], 1)
    w.integer(value["recovery_generation"], 1)


def confirmation_facts(capability: str, value: dict) -> None:
    if capability == JOIN:
        _join(value)
    elif capability == PRESENT:
        _present(value)
    else:
        # The rotation facts key set is not closed yet: refuse every object.
        raise w.AuthorityRefusal("rotation_facts_unavailable")


def binding(row: dict) -> None:
    """Exact operation, effect kind, and effect id relations for one bound join effect."""
    capability, facts = row["capability"], row["confirmation_facts"]
    w.require(row["effect_kind"] == EFFECT_KINDS[capability], "effect_mismatch")
    if capability == JOIN:
        w.require(row["operation_id"] == "device-join:" + facts["join_id"], "effect_mismatch")
        w.digest(row["effect_id"])
    else:
        w.require(capability == PRESENT, "rotation_facts_unavailable")
        w.require(row["effect_id"] == facts["presentation_id"]
                  and row["operation_id"] == f"{facts['presentation_id']}:{facts['presentation_generation']}",
                  "effect_mismatch")


def deadline(capability: str, facts: dict) -> datetime:
    """The signed bound a challenge window must fit inside."""
    key = "authorization_expires_at" if capability == JOIN else "completed_join_presentation_retained_until"
    return w.timestamp(facts[key])


def receipt_expiry(capability: str, tbs: dict) -> str:
    """`authorization_expires_at` of a receipt: the signed authorization bound, else the challenge expiry."""
    return tbs["confirmation_facts"]["authorization_expires_at"] if capability == JOIN else tbs["expires_at"]


def _projection(intent: dict) -> None:
    device = intent["confirmation_facts"]["device_id"]
    w.require(intent["target"] == {"device_id": device, "project_id": None, "session_id": None,
                                   "attention_id": None}, "effect_mismatch")


def join_target_digest(intent: dict) -> str:
    """SHA256("zeta.mesh.join-authorization-target.v1\\0" || C(J)) for the complete authorization J."""
    authorization = w.decode(intent["target_source"])
    _projection(intent)
    w.require(authorization.get("confirmation_facts") == intent["confirmation_facts"], "effect_mismatch")
    start, stop = w.interval(authorization.get("created_at"), authorization.get("authorization_expires_at"))
    w.require(stop is not None and stop - start <= AUTHORIZATION_LIMIT
              and authorization["authorization_expires_at"] == intent["confirmation_facts"]["authorization_expires_at"],
              "outside_validity")
    return w.sha(b"zeta.mesh.join-authorization-target.v1\0" + w.canonical(authorization))


def presentation_target_digest(intent: dict) -> str:
    """SHA256 under the r20 presentation-target domain over the seven bound target facts."""
    w.require("target_source" not in intent, "effect_mismatch")
    _projection(intent)
    facts = intent["confirmation_facts"]
    return w.sha(b"zeta.mesh.join-result-presentation-target.v1\0"
                 + w.canonical({key: facts[key] for key in _TARGET_FIELDS.split()}))


def join_authorization_id(authorization: dict) -> str:
    """SHA256 under the join-authorization-id domain over J0, the complete J without its id."""
    unsigned = {key: value for key, value in authorization.items() if key != "join_authorization_id"}
    return w.sha(b"zeta.mesh.join-authorization-id.v1\0" + w.canonical(unsigned))


def join_payload_digest(authorization: dict) -> str:
    return w.sha(b"zeta.mesh.join-authorization-payload.v1\0" + w.canonical(authorization))


def authorization(value: object) -> dict:
    """The closed complete join authorization J: shape, cross-field equalities, and its recomputed id."""
    w.require(type(value) is dict and len(w.canonical(value)) <= AUTHORIZATION_BYTES, "join_authorization_mismatch")
    w.exact(value, _AUTHORIZATION)
    w.require(w.integer(value["version"]) == 1)
    for key in _AUTHORIZATION_DIGESTS.split():
        w.digest(value[key])
    join_id = _hex32(value["join_id"])
    _hex32(value["invite_id"])
    w.integer(value["recovery_generation"], 1)
    w.integer(value["authority_generation"], 1)
    w.oid(value["policy_id"])
    w.integer(value["policy_revision"], 1)
    facts = value["confirmation_facts"]
    w.require(type(facts) is dict and facts.get("kind") == JOIN)
    _join(facts)
    relay = w.exact(value["relay_restrictions"], _RELAY)
    w.integer(relay["max_credential_generations"], 1)
    w.pattern(relay["machine_slug"], r"(?=.{1,32}$)[a-z0-9]+(?:-[a-z0-9]+)*")
    w.timestamp(relay["not_after"])
    start, stop = w.interval(value["created_at"], value["authorization_expires_at"])
    w.require(stop is not None and stop - start <= AUTHORIZATION_LIMIT, "outside_validity")
    # Every duplicated fact equals its one source; any drift is one typed refusal.
    w.require(facts["join_id"] == join_id
              and facts["pairing_transcript_digest"] == value["pairing_transcript_digest"]
              and (facts["policy_id"], facts["policy_revision"]) == (value["policy_id"], value["policy_revision"])
              and facts["authorization_expires_at"] == value["authorization_expires_at"]
              and relay["operation_id"] == "device-join:" + join_id
              and relay["device_subject_key_id"] == facts["device_subject_key_id"]
              and relay["server"] == facts["relay_origin"] and relay["capabilities"] == facts["relay_capabilities"]
              and value["join_authorization_id"] == join_authorization_id(value), "join_authorization_mismatch")
    return value


def not_before(source: object) -> datetime:
    """J.created_at: the join certificate's not_before and the earliest moment J may be bound or reserved."""
    return w.timestamp(source["created_at"])


def join_owner_result(value: object) -> dict:
    """The closed `device_join_owner_result.v1`: activated with a recorded certificate, or refused with a failure."""
    w.exact(value, _RESULT)
    w.require(w.integer(value["version"]) == 1 and value["kind"] == EFFECT_KINDS[JOIN])
    w.pattern(value["operation_id"], r"device-join:[0-9a-f]{32}")
    w.digest(value["effect_id"])
    w.device(value["device_id"])
    w.digest(value["device_certificate_id"])
    if w.enum(value["outcome"], {"activated", "refused"}) == "activated":
        w.timestamp(value["certificate_recorded_at"])
        w.require(value["failure"] is None)
    else:
        w.require(value["certificate_recorded_at"] is None)
        w.enum(value["failure"], {"head_changed", "authorization_expired"})
    return value


def join_result_digest(result: dict) -> str:
    """SHA256 under the join owner-result domain; the coordinator and the owner store this one value."""
    return w.sha(b"zeta.mesh.device-join-owner-result.v1\0" + w.canonical(join_owner_result(result)))
