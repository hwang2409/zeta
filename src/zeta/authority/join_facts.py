"""Closed root-effect facts for the three device-join capabilities.

Pure validators and digests only. No owner is registered here: an owner and
its registration arrive with its closed durable row and its domain effect.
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
    w.sequence(value["manifest_project_ids"], w.project, 64)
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
    w.integer(value["authority_generation"])
    w.integer(value["recovery_generation"])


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
