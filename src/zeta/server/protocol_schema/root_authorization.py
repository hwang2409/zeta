"""Closed root authorization results and event hints."""

from .shapes import INTEGER, STRING, _enum, _nullable, _object, _ref


def _pattern(value):
    return {"type": "string", "pattern": f"^{value}$"}


def _array(items, minimum, maximum):
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum, "uniqueItems": True}


def _tag(key, value, **fields):
    return _object({key: {"const": value}, **fields}, closed=True)


_OID = _pattern(r"[A-Za-z0-9_:-]{1,128}")
_DEVICE = _pattern(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_COMMIT = _pattern("(?:[0-9a-f]{40}|[0-9a-f]{64})")
_POSITIVE = {**INTEGER, "minimum": 1, "maximum": 2**63 - 1}
_NONNEGATIVE = {**_POSITIVE, "minimum": 0}

_GRANT = {"oneOf": [
    _tag("kind", kind, provider=_enum("anthropic", "codex"),
         scopes=_array(_pattern(r"[a-z0-9][a-z0-9._:/-]{0,127}"), 1, 32), **{slot: _OID})
    for kind, slot in (("provider_oauth", "account_slot"), ("api_credential", "credential_slot"))
] + [
    _tag("kind", "os_permission", target_device_id=_DEVICE,
         bundle_id=_pattern(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
         permissions=_array(_enum("accessibility", "automation", "camera", "full_disk_access", "location",
                                  "microphone", "notifications", "screen_recording"), 1, 8)),
    _tag("kind", "passkey_enrollment", target_device_id=_DEVICE,
         rp_id=_pattern(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+"),
         purpose=_enum("account_login", "device_join", "operator_root")),
]}
_FACTS = {
    "deploy.production": {"environment": _OID, "revision": _OID, "rollback": {"oneOf": [
        _tag("mode", "revision", revision=_OID), _tag("mode", "unavailable", revision={"type": "null"}),
    ]}},
    "storage.advance": {"homes": _array(_object({"device_id": _DEVICE, "home_id": _OID}, closed=True), 1, 32),
                        "from_epoch": _NONNEGATIVE, "to_epoch": _POSITIVE},
    "data.delete": {"resource": _object({"kind": _OID, "id": _OID}, closed=True), "count": _POSITIVE},
    "repo.force_push": {"repo": _OID, "ref": _pattern(r"refs/heads/[A-Za-z0-9_./-]{1,117}"),
                        "old": _COMMIT, "new": _COMMIT},
    "spend.raise": {"vendor": _OID, "amount": _object({"currency": _pattern("[A-Z]{3}"),
                                                       "minor_units": _POSITIVE}, closed=True)},
    "feature.first_port": {"revision": _COMMIT},
    "credential.grant": {"grant": _GRANT},
}
_STATE = _enum("pending", "authorized", "consumed", "complete", "canceled", "canceled_after_authorization",
               "expired", "security_invalidated", "effect_mismatch")
CHALLENGE_ID = _pattern("[0-9a-f]{32}")
_REVISION = _POSITIVE
_RECEIPT = _nullable(_pattern("sha256:[0-9a-f]{64}"))


_FACT_DEFS = {f"RootFacts.{cap}": _tag("kind", cap, **facts) for cap, facts in _FACTS.items()}


def row(**fields):
    return {"oneOf": [
        _tag("capability", cap, challenge_id=CHALLENGE_ID, device_id=_DEVICE,
             project_id=_nullable(_pattern(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")),
             confirmation_facts=_ref(f"RootFacts.{cap}"), **fields)
        for cap in _FACTS
    ]}


def result(**fields):
    return row(challenge_revision=_REVISION, expires_at=STRING, receipt_id=_RECEIPT, state=_STATE, **fields)


_UNAVAILABLE = _tag("availability", "unavailable", code={"const": "authority_unavailable"})
PROJECTION = {"oneOf": [_tag("availability", "available", rows=_array(_ref("RootAuthorizationRow"), 0, 256)),
                        _UNAVAILABLE]}
DEFS = {**_FACT_DEFS, "RootAuthorizationRow": result(), "RootAuthorizationProjection": PROJECTION,
        "RootAuthorizationRequired": row(expires_at=STRING, state={"const": "pending"}),
        "RootAuthorizationChanged": row(state=_STATE, receipt_id=_RECEIPT),
        "RootAuthorizationAvailabilityChanged": {"oneOf": [
            _tag("availability", "available", code={"type": "null"}), _UNAVAILABLE,
        ]}}
