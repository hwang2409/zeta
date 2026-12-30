"""Validators for stored session-retention records (arm, preview, history, reservation, manifest, state).

The accepted key sets and closed variants they check stay registered in ``storage_format``.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..storage_format import (
    StorageFormatError,
    reject_unknown_keys,
    require_closed_variant,
)


def _retention_text(value: object, name: str) -> str:
    if type(value) is not str or not value:
        raise StorageFormatError(f"invalid retention {name}")
    return value


def _retention_count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise StorageFormatError(f"invalid retention {name}")
    return value


def validate_retention_arm(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_arm")
    if payload.get("schema_version") != 1 or payload.get("gate_version") != 1:
        raise StorageFormatError("unsupported retention arm version")
    for name in ("armed_by_zeta_version", "armed_at", "preview_id"):
        _retention_text(payload.get(name), name)


def validate_retention_preview(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_preview")
    for name in ("preview_id", "cutoff", "created_at"):
        _retention_text(payload.get(name), name)
    days = _retention_count(payload.get("days"), "days")
    if days == 0:
        raise StorageFormatError("invalid retention days")
    roots = payload.get("root_ids")
    if type(roots) is not list or any(type(item) is not str or not item for item in roots):
        raise StorageFormatError("invalid retention root ids")
    if len(set(roots)) != len(roots):
        raise StorageFormatError("duplicate retention root id")
    if _retention_count(payload.get("count"), "count") != len(roots):
        raise StorageFormatError("retention preview count does not match roots")
    _retention_count(payload.get("bytes"), "bytes")


def validate_retention_history(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_history")
    _retention_text(payload.get("timestamp"), "timestamp")
    require_closed_variant("retention.mode", payload.get("mode"))
    days = payload.get("days")
    if type(days) is not int or not 0 <= days <= 3650:
        raise StorageFormatError("invalid retention days")
    for name in ("armed_by_zeta_version", "preview_id", "cutoff"):
        value = payload.get(name)
        if value is not None:
            _retention_text(value, name)
    roots = payload.get("root_ids")
    if type(roots) is not list or any(type(item) is not str or not item for item in roots):
        raise StorageFormatError("invalid retention root ids")
    if len(set(roots)) != len(roots):
        raise StorageFormatError("duplicate retention root id")
    if _retention_count(payload.get("count"), "count") != len(roots):
        raise StorageFormatError("retention history count does not match roots")
    for name in ("descendant_count", "bytes"):
        _retention_count(payload.get(name), name)
    for name in ("skip_counts", "progress_counts"):
        value = payload.get(name)
        if type(value) is not dict or any(
            type(key) is not str or type(item) is not int or item < 0
            for key, item in value.items()
        ):
            raise StorageFormatError(f"invalid retention {name}")
    errors = payload.get("errors")
    if type(errors) is not list or any(type(item) is not str or not item for item in errors):
        raise StorageFormatError("invalid retention errors")
    if type(payload.get("disable_pending")) is not bool:
        raise StorageFormatError("invalid retention disable_pending")


def validate_retention_reservation(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_reservation")
    if payload.get("schema_version") != 1:
        raise StorageFormatError("unsupported retention reservation version")
    for name in ("session_id", "transaction_id", "source_path", "trash_path"):
        _retention_text(payload.get(name), name)
    _retention_count(payload.get("device"), "device")
    _retention_count(payload.get("inode"), "inode")


def validate_retention_manifest(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_manifest")
    if payload.get("schema_version") != 1:
        raise StorageFormatError("unsupported retention manifest version")
    for name in ("session_id", "transaction_id"):
        _retention_text(payload.get(name), name)
    for name in ("device", "inode", "bytes", "generation"):
        _retention_count(payload.get(name), name)
    descendants = payload.get("descendants")
    if type(descendants) is not list or any(
        type(item) is not str or not item for item in descendants
    ):
        raise StorageFormatError("invalid retention descendants")
    if len(set(descendants)) != len(descendants):
        raise StorageFormatError("duplicate retention descendant")
    require_closed_variant("retention.manifest_stage", payload.get("stage"))


def validate_retention_state(payload: Mapping[str, object]) -> None:
    reject_unknown_keys(payload, "retention_state")
    for name in ("root_id", "cutoff", "walk_started_at", "lease_epoch"):
        _retention_text(payload.get(name), name)
    for name in ("device", "inode", "max_activity", "bytes", "entry_count", "start_generation"):
        _retention_count(payload.get(name), name)
    frontier = payload.get("frontier")
    if type(frontier) is not list or any(
        type(path) is not list
        or any(type(component) is not str or not component for component in path)
        for path in frontier
    ):
        raise StorageFormatError("invalid retention frontier")
    completed = payload.get("completed_directories")
    if type(completed) is not list or any(
        type(item) is not list
        or len(item) != 4
        or type(item[0]) is not str
        or any(type(value) is not int or value < 0 for value in item[1:])
        for item in completed
    ):
        raise StorageFormatError("invalid retention completed directories")
    descendants = payload.get("descendant_ids")
    if type(descendants) is not list or any(
        type(item) is not str or not item for item in descendants
    ):
        raise StorageFormatError("invalid retention descendant ids")
    cursor = payload.get("reference_cursor")
    references = payload.get("references")
    if type(cursor) is not dict or type(references) is not dict:
        raise StorageFormatError("invalid retention reference progress")
    require_closed_variant("retention.phase", payload.get("phase"))
    if "preview" not in payload:
        raise StorageFormatError("missing retention preview")
    preview = payload["preview"]
    if preview is not None:
        if type(preview) is not dict:
            raise StorageFormatError("invalid retention preview")
        validate_retention_preview(preview)
