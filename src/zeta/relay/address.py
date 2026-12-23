"""Relay address syntax shared by storage and the HTTP client."""

from __future__ import annotations

import re
from collections.abc import Sequence

SLUG = re.compile(r"(?=.{1,32}$)[a-z0-9]+(?:-[a-z0-9]+)*")
_PROJECT = re.compile(r"(?!\.{1,2}$)[a-zA-Z0-9_.-]{1,128}")
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,32}")
MAX_RELAY_ASSIGNMENT_SENDERS = 64


def valid_address(value: str) -> bool:
    parts = value.split("/")
    return len(parts) == 3 and all(
        regex.fullmatch(part) for regex, part in zip((SLUG, _PROJECT, _NAME), parts)
    )


def canonical_relay_assignment_senders(
    value: object, *, require_sorted: bool = False
) -> tuple[str, ...]:
    """Validate and canonicalize an exact relay assignment sender set."""
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, Sequence):
        raise ValueError("relay_assignment_senders must be a sequence of relay addresses")  # noqa: TRY004
    if len(value) > MAX_RELAY_ASSIGNMENT_SENDERS:
        raise ValueError(
            f"relay_assignment_senders accepts at most {MAX_RELAY_ASSIGNMENT_SENDERS} addresses"
        )
    seen: set[str] = set()
    items: list[str] = []
    for item in value:
        if type(item) is not str or not valid_address(item):
            raise ValueError(f"invalid relay sender address: {item!r}")
        if item in seen:
            raise ValueError(f"duplicate relay sender address: {item}")
        seen.add(item)
        items.append(item)
    canonical = tuple(sorted(items))
    if require_sorted and tuple(items) != canonical:
        raise ValueError("relay_assignment_senders must be in ascending order")
    return canonical


def format_relay_assignment_senders(senders: Sequence[str]) -> str:
    return ", ".join(senders) if senders else "none"
