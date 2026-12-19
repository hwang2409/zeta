"""Shared wire-prefix helpers for screenshot retention tests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any


def strip_cache_control(value: Any) -> Any:
    """Remove cache_control keys recursively before hashing wire prefixes."""
    if isinstance(value, dict):
        return {
            k: strip_cache_control(v)
            for k, v in value.items()
            if k != "cache_control"
        }
    if isinstance(value, list):
        return [strip_cache_control(item) for item in value]
    return value


def wire_messages_digest(wire_messages: Sequence[dict[str, Any]]) -> str:
    """Return a deterministic sha256 digest of wire messages without cache_control."""
    prefix = strip_cache_control(list(wire_messages))
    return hashlib.sha256(
        json.dumps(prefix, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def thinking_wire_prefix_hashes(payload: dict[str, Any]) -> dict[str, str]:
    """Map each sent thinking signature/redacted token to the sha256 of its wire prefix."""
    hashes: dict[str, str] = {}
    wire_messages = payload["messages"]
    for index, msg in enumerate(wire_messages):
        if msg["role"] != "assistant":
            continue
        content = msg["content"]
        if not isinstance(content, list):
            continue
        thinking_keys: list[str] = []
        for block in content:
            if block.get("type") == "thinking":
                thinking_keys.append(f"sig:{block['signature']}")
            elif block.get("type") == "redacted_thinking":
                thinking_keys.append(f"redacted:{block['data']}")
        if not thinking_keys:
            continue
        digest = wire_messages_digest(wire_messages[:index])
        for key in thinking_keys:
            hashes[key] = digest
    return hashes


def check_prefix_guard(
    payloads: Sequence[dict[str, Any]],
    *,
    generation_prefixes: dict[str, str] | None = None,
) -> list[str]:
    """Return violations where a thinking block's wire prefix changed across assemblies."""
    seen: dict[str, str] = dict(generation_prefixes or {})
    violations: list[str] = []
    for step, payload in enumerate(payloads):
        for key, digest in thinking_wire_prefix_hashes(payload).items():
            previous = seen.get(key)
            if previous is None:
                seen[key] = digest
            elif previous != digest:
                violations.append(
                    f"step {step}: thinking block {key} prefix changed ({previous[:12]} -> {digest[:12]})"
                )
    return violations
