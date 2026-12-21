"""Provenance projection for project inbox records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .core.session import SessionLoopThreadLockError, read_session_metadata_locked
from .core.session_files import SessionError
from .project_registry import ProjectRegistry
from .storage_format import StorageFeature, feature_enabled


def delegation_enabled(registry: ProjectRegistry) -> bool:
    return feature_enabled(
        registry.observed_storage_epoch, StorageFeature.INBOX_DELEGATION
    )


def is_trusted(record: dict[str, Any]) -> bool:
    """The one trust rule for every inbox surface: only provenance grants work.

    Below the delegation epoch no record carries an authority, so every message
    is information there: local origin cannot tell a user from another agent.
    """
    return record.get("authority") == "trusted_assignment"


def decorate(
    registry: ProjectRegistry,
    project_id: str,
    record: dict[str, Any],
    delegations: set[tuple[str, str]],
    sessions_root: Path,
) -> dict[str, Any]:
    if record.get("origin") == "relay":
        enabled = False
        recipient = record.get("to_session")
        sender = record.get("from")
        sender_address = sender.get("project") if isinstance(sender, dict) else None
        if (
            feature_enabled(
                registry.observed_storage_epoch, StorageFeature.RELAY_ASSIGNMENT_SENDERS
            )
            and type(recipient) is str
            and record.get("to_project") == project_id
            and type(sender_address) is str
        ):
            try:
                metadata = read_session_metadata_locked(sessions_root, recipient)
            except SessionLoopThreadLockError:
                raise
            except (SessionError, OSError):
                pass  # Missing, unsafe, or invalid metadata cannot grant authority.
            else:
                enabled = (
                    metadata.project_id == project_id
                    and metadata.parent_session_id is None
                    and sender_address in metadata.relay_assignment_senders
                )
        return dict(record, author="agent", authority="trusted_assignment" if enabled else "information")
    if not delegation_enabled(registry):
        return dict(record)
    author = "user" if record.get("origin") == "user" else "agent"
    sender = record.get("from")
    source = sender.get("project") if isinstance(sender, dict) else None
    delegated = author == "agent" and isinstance(source, str) and (
        source, record.get("kind")
    ) in delegations
    result = dict(record)
    result["author"] = author
    result["authority"] = (
        "trusted_assignment" if author == "user" or delegated else "information"
    )
    return result
