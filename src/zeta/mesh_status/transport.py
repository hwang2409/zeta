"""Own the disposition of authenticated status deliveries, not ordinary inbox rows."""

from enum import StrEnum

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


def gated_body(inbox, join, session, project, message, limit: int) -> bytes | None:
    """The body of an unsigned relay row from an allowed sender to this exact top-level session, else None."""
    if message.authority_envelope is not None or len(message.body) > limit:
        return None
    try:
        body = message.body.encode("utf-8")
    except UnicodeError:
        return None
    if len(body) > limit or message.to != join.address or message.to_session_id != session:
        return None
    metadata = read_session_metadata_locked(inbox.registry.root.parent / "sessions", session)
    if not (metadata.parent_session_id is None and metadata.project_id == project
            and message.from_address in metadata.relay_assignment_senders):
        return None
    return body


def consume_status(inbox, join, session, project, message) -> StatusImportDisposition:
    result = StatusImportDisposition
    if (message.kind, message.title) != ("info", TITLE):
        return result.NOT_STATUS
    try:
        epoch = inbox.observed_epoch
        if not store.enabled(epoch):
            return result.TERMINAL_REJECT
        body = gated_body(inbox, join, session, project, message, schema.MAX_WRAPPER)
        if body is None:
            return result.TERMINAL_REJECT
        ingress = authenticated_ingress(message.from_address, message.from_session_id, message.id, message.created_at)
        MeshStatusReceiver(inbox.registry.root.parent, epoch).import_relay(ingress, body)
    except StatusRejected:
        return result.TERMINAL_REJECT
    except Exception:  # noqa: BLE001 - uncertain local failures must never ack
        return result.TRANSIENT_RETRY
    return result.COMMIT
