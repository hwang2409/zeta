"""Carry status through the existing authenticated relay stream, not the inbox."""

from ..authority import wire as w
from ..core.session import SessionError, read_session_metadata_locked
from ..project_inbox import InboxError
from . import store
from .receiver import MeshStatusReceiver, authenticated_ingress

TITLE = "zeta.mesh.status.v1"


def consume_status(inbox, join, session, project, message):
    if (message.kind, message.title) != ("info", TITLE):
        return False
    epoch = inbox.observed_epoch
    if not store.enabled(epoch) or message.authority_envelope is not None:
        return True
    home = inbox.registry.root.parent
    try:
        metadata = read_session_metadata_locked(home / "sessions", session)
        if not (metadata.parent_session_id is None and metadata.project_id == project
                and message.from_address in metadata.relay_assignment_senders
                and message.to == join.address and message.to_session_id == session):
            return True
        ingress = authenticated_ingress(message.from_address, message.from_session_id, message.id, message.created_at)
        MeshStatusReceiver(home, epoch).import_relay(ingress, message.body.encode("utf-8"))
    except w.AuthorityRefusal as exc:
        if exc.code in {"invalid_status_fence", "recovery_waiting_for_expiry"}:
            raise InboxError("cannot commit mesh status") from None
    except (OSError, SessionError):
        raise InboxError("cannot commit mesh status") from None
    return True
