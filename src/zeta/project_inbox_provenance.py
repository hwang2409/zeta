"""Provenance projection for project inbox records."""

from __future__ import annotations

from typing import Any

from .authority import wire as w
from .authority.store import InboxReceipt
from .project_registry import ProjectRegistry
from .storage_format import StorageFeature, feature_enabled


def delegation_enabled(registry: ProjectRegistry) -> bool:
    return feature_enabled(
        registry.observed_storage_epoch, StorageFeature.INBOX_DELEGATION
    )


LAUNCHER_SENDER = "zeta-orchestrator"


def is_launcher_publication(record: dict[str, Any]) -> bool:
    sender = record.get("from")
    return isinstance(sender, dict) and sender.get("project") == LAUNCHER_SENDER


def is_trusted(record: dict[str, Any]) -> bool:
    """The one trust rule for every inbox surface: only provenance grants work.

    Local origin describes authorship, never permission to assign work.
    """
    return record.get("authority") == "trusted_assignment"


def decorate(
    record: dict[str, Any],
    receipts: dict[str, InboxReceipt],
    *, registry: ProjectRegistry,
) -> dict[str, Any]:
    if not delegation_enabled(registry):
        return dict(record, author="agent", authority="information") if record.get("origin") == "relay" else dict(record)
    author = "user" if record.get("origin") == "user" else "agent"
    result = dict(record, author=author, authority="information")
    receipt = receipts.get(record["id"])
    if receipt is not None and matches_receipt(record, receipt):
        author = "user" if receipt.authority in {"operator", "operator_originated"} else "agent"
        result.update(author=author, authority="trusted_assignment", **receipt.provenance())
    return result


def inbox_payload(record: dict[str, Any]) -> bytes:
    """Signed fields only: owner-generated ids, times and lifecycle are not wire inputs."""
    return w.canonical({key: record[key] for key in (
        "from", "to_project", "to_session", "kind", "title", "body", "in_reply_to",
    )})


def matches_receipt(record: dict[str, Any], receipt: InboxReceipt) -> bool:
    if receipt.effect_digest is not None:
        return (record.get("origin") == "relay"
                and (receipt.principal, receipt.authority) == ("front_door", "agent_delegated")
                and relay_effect_digest(record) == receipt.effect_digest)
    return record.get("origin") != "relay" and w.sha(inbox_payload(record)) == receipt.payload_digest


def relay_effect_digest(record: dict[str, Any]) -> str:
    effect = {key: record[key] for key in (
        "schema_version", "origin", "id", "relay_message_id", "from", "to_project",
        "to_session", "kind", "title", "body", "in_reply_to", "created_at",
    )}
    return w.sha(b"zeta.mesh.relay-inbox-effect.v1\0" + w.canonical(dict(effect, version=1)))[7:]
