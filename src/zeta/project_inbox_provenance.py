"""Provenance projection for project inbox records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .authority import wire as w
from .authority.store import InboxReceipt
from .core.session import read_session_metadata
from .core.session_files import SessionError
from .project_registry import ProjectRegistry
from .storage_format import StorageFeature, feature_enabled


def delegation_enabled(registry: ProjectRegistry) -> bool:
    return feature_enabled(
        registry.observed_storage_epoch, StorageFeature.INBOX_DELEGATION
    )


def is_trusted(record: dict[str, Any]) -> bool:
    """The one trust rule for every inbox surface: only provenance grants work.

    Local origin describes authorship, never permission to assign work.
    """
    return record.get("authority") == "trusted_assignment"


def decorate(
    project_id: str,
    record: dict[str, Any],
    sessions_root: Path,
    receipts: dict[str, InboxReceipt],
    *, show_origin: bool,
) -> dict[str, Any]:
    if record.get("origin") == "relay":
        enabled = False
        recipient = record.get("to_session")
        if type(recipient) is str and record.get("to_project") == project_id:
            try:
                metadata = read_session_metadata(sessions_root, recipient)
            except (SessionError, OSError):
                pass  # Missing, unsafe, or invalid metadata cannot grant authority.
            else:
                enabled = (
                    metadata.project_id == project_id
                    and metadata.parent_session_id is None
                    and metadata.relay_authority == "trusted_assignment"
                )
        return dict(record, author="agent", authority="trusted_assignment" if enabled else "information")
    if not show_origin:
        return dict(record)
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
    return w.sha(inbox_payload(record)) == receipt.payload_digest
