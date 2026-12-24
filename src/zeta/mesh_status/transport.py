"""Own the disposition of authenticated status deliveries, not ordinary inbox rows."""

from enum import StrEnum

from ..authority import wire as w
from ..authority.policy import StatusRejected
from ..core.session import read_session_metadata_locked
from . import schema, store
from .receiver import MeshStatusReceiver, authenticated_ingress

TITLE = "zeta.mesh.status.v1"


class StatusImportDisposition(StrEnum):
    NOT_STATUS = "not_status"
    COMMIT = "commit"
    TERMINAL_REJECT = "terminal_reject"
    TRANSIENT_RETRY = "transient_retry"


def consume_status(inbox, join, session, project, message) -> StatusImportDisposition:
    result = StatusImportDisposition
    if (message.kind, message.title) != ("info", TITLE):
        return result.NOT_STATUS
    try:
        epoch = inbox.observed_epoch
        if not store.enabled(epoch) or message.authority_envelope is not None or len(message.body) > schema.MAX_WRAPPER:
            return result.TERMINAL_REJECT
        try:
            body = message.body.encode("utf-8")
        except UnicodeError:
            return result.TERMINAL_REJECT
        if len(body) > schema.MAX_WRAPPER or message.to != join.address or message.to_session_id != session:
            return result.TERMINAL_REJECT
        home = inbox.registry.root.parent
        metadata = read_session_metadata_locked(home / "sessions", session)
        if not (metadata.parent_session_id is None and metadata.project_id == project
                and message.from_address in metadata.relay_assignment_senders):
            return result.TERMINAL_REJECT
        ingress = authenticated_ingress(message.from_address, message.from_session_id, message.id, message.created_at)
        MeshStatusReceiver(home, epoch).import_relay(ingress, body)
    except StatusRejected:
        return result.TERMINAL_REJECT
    except Exception:  # noqa: BLE001 - uncertain local failures must never ack
        return result.TRANSIENT_RETRY
    return result.COMMIT


def admit_history_identity(history_days, utc_day, shells, candidate=None):
    """Stage today's header in a validated, tentative epoch-27 receiver value.

    Call under the status fence before any shell mutation (including removal).
    No separate counter or list: the history identity headers are admission.
    The caller publishes this value only with the accepted receiver replace.
    """
    identity_fields = ("mesh_id", "device_id", "orchestrator_id")

    def key(row):
        return tuple(row[field] for field in identity_fields)

    def header(row):
        return {field: row[field] for field in identity_fields} | {"cells": []}

    w.day(utc_day)
    existing = next((day for day in history_days if day["utc_day"] == utc_day), None)
    identities = list(existing["identities"]) if existing is not None else [header(shell) for shell in shells]
    if candidate is not None and not any(key(row) == key(candidate) for row in identities):
        if len(identities) >= 256:
            raise StatusRejected("history_identity_capacity")
        identities.append(header(candidate))
    identities.sort(key=key)
    staged = {"utc_day": utc_day, "identities": identities}
    return sorted([day for day in history_days if day is not existing] + [staged], key=lambda day: day["utc_day"])
