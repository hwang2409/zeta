"""Delegation rules and provenance projection for project inbox records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .core.session import (
    SessionLoopThreadLockError,
    read_session_metadata,
    read_session_metadata_locked,
)
from .core.session_files import SessionError
from .project_registry import ProjectRegistry
from .storage_format import (
    StorageFeature,
    feature_enabled,
    reject_unknown_keys,
    require_closed_variant,
)


def delegation_enabled(registry: ProjectRegistry) -> bool:
    return feature_enabled(
        registry.observed_storage_epoch, StorageFeature.INBOX_DELEGATION
    )


def read_delegations(path: Path) -> set[tuple[str, str]]:
    from .project_inbox import InboxError

    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except FileNotFoundError:
        return set()
    except ValueError as exc:
        raise InboxError("invalid inbox delegations") from exc
    if not isinstance(value, dict) or set(value) != {"schema_version", "delegations"}:
        raise InboxError("invalid inbox delegations")
    if value["schema_version"] != 1 or not isinstance(value["delegations"], list):
        raise InboxError("invalid inbox delegations")
    result: set[tuple[str, str]] = set()
    for item in value["delegations"]:
        if not isinstance(item, dict):
            raise InboxError("invalid inbox delegations")
        try:
            reject_unknown_keys(item, "inbox_delegation")
        except ValueError as exc:
            raise InboxError("invalid inbox delegations") from exc
        source, kind = item.get("from_project"), item.get("kind")
        if not isinstance(source, str) or not isinstance(kind, str):
            raise InboxError("invalid inbox delegations")
        try:
            require_closed_variant("inbox.kind", kind)
        except ValueError as exc:
            raise InboxError("invalid inbox delegations") from exc
        result.add((source, kind))
    return result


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
    *,
    snapshot: bool = False,
) -> dict[str, Any]:
    """Project authority onto one record.

    A ``snapshot`` read takes no session metadata lock, so inspection creates no
    lock file; metadata is published whole, and this projection grants no runtime
    admission.
    """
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
                metadata = (
                    read_session_metadata(sessions_root, recipient)
                    if snapshot else read_session_metadata_locked(sessions_root, recipient)
                )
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
