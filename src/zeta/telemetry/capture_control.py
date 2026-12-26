"""Closed, bounded safe control grammar shared by the sender and receiver."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from .owner import SessionOwner, owner_from_storage_key

CONTROL_COUNTER_MAX = 2**63 - 1
CONTROL_SEQUENCE_MAX = 2**64 - 1
CONTROL_BANK_SIZE = 4096
CONTROL_ENTRY_BYTES = 256
CONTROL_FRAME_BYTES = CONTROL_BANK_SIZE * (CONTROL_ENTRY_BYTES + 1) + 4096
DAY_NS = 86_400 * 10**9
INIT_NS = 300 * 10**9

TERMINALS = frozenset({
    "admission_timeout", "available", "body_changed", "cancelled", "capacity_refused", "connection_lost",
    "content_invalid", "owner_deleted", "owner_replaced", "queue_full", "receiver_unavailable",
    "redacted_conflict", "source_absent", "source_replaced", "stopping", "transform_integrity_failed",
    "transform_mismatch", "unsupported_format",
})
# Observation kinds of the owned-content store. One discriminated table keeps liveness
# queries and deletion in one index; each ordered part/output is its own observation.
KINDS = frozenset({
    "logical_call", "logical_call_part", "provider_attempt", "attempt_output",
    "tool", "acp", "effect", "decision", "version",
})
COUNTERS = (TERMINALS - {"available"}) | {"control_history_lost", "control_outcome_unknown", "facts_open_handle_limit", "facts_record_limit"}
_IDENTITY = re.compile(r"[0-9a-f]{32}")
_SAFE_ID = re.compile(r"[a-zA-Z0-9_-]{1,128}")


class ControlRefused(ValueError):
    """A bounded wire refusal; it is never an acknowledgement."""


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def fields(value: object, *names: str) -> dict:
    if not isinstance(value, dict) or value.keys() != set(names):
        raise ControlRefused("control_invalid")
    return value


def identity(value: object) -> str:
    if not isinstance(value, str) or not _IDENTITY.fullmatch(value):
        raise ControlRefused("control_invalid")
    return value


def integer(value: object, maximum: int, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ControlRefused("control_invalid")
    return value


@dataclass(frozen=True, slots=True)
class Terminal:
    session: str
    owner: str
    attempt: str
    status: str

    def wire(self) -> dict[str, str]:
        return {"session": self.session, "owner": self.owner, "attempt": self.attempt, "status": self.status}

    @classmethod
    def parse(cls, raw: object) -> Terminal:
        row = fields(raw, "session", "owner", "attempt", "status")
        if (
            not all(isinstance(value, str) for value in row.values())
            or not _SAFE_ID.fullmatch(row["attempt"])
            or row["status"] not in TERMINALS
            or not _IDENTITY.fullmatch(row["owner"])
            or len(canonical(row)) > CONTROL_ENTRY_BYTES
        ):
            raise ControlRefused("control_invalid")
        try:
            owner = owner_from_storage_key(row["session"], row["owner"])
        except ValueError:
            raise ControlRefused("control_invalid") from None
        if isinstance(owner, SessionOwner) and not _SAFE_ID.fullmatch(row["session"]):
            raise ControlRefused("control_invalid")
        return cls(row["session"], row["owner"], row["attempt"], row["status"])


@dataclass(frozen=True, slots=True)
class Batch:
    incarnation: str
    seq: int
    final: bool
    entries: tuple[Terminal, ...]
    counters: tuple[tuple[str, int], ...]

    def wire(self) -> dict:
        return {
            "incarnation": self.incarnation, "seq": self.seq, "final": self.final,
            "entries": [entry.wire() for entry in self.entries],
            "saturated_counters": {key: {"count": count, "saturated": count == CONTROL_COUNTER_MAX}
                                   for key, count in self.counters},
        }

    @property
    def safe_hash(self) -> bytes:
        return hashlib.sha256(canonical(self.wire())).digest()

    @classmethod
    def parse(cls, value: object) -> Batch:
        raw = fields(value, "incarnation", "seq", "final", "entries", "saturated_counters")
        incarnation = identity(raw["incarnation"])
        seq = integer(raw["seq"], CONTROL_SEQUENCE_MAX, 1)
        entries, final, counters = raw["entries"], raw["final"], raw["saturated_counters"]
        if (type(final) is not bool or not isinstance(entries, list) or len(entries) > CONTROL_BANK_SIZE
                or not isinstance(counters, dict) or not counters.keys() <= COUNTERS):
            raise ControlRefused("control_invalid")
        normalized = []
        for key, counter in sorted(counters.items()):
            row = fields(counter, "count", "saturated")
            count = integer(row["count"], CONTROL_COUNTER_MAX, 1)
            if row["saturated"] is not (count == CONTROL_COUNTER_MAX):
                raise ControlRefused("control_invalid")
            normalized.append((key, count))
        return cls(incarnation, seq, final, tuple(map(Terminal.parse, entries)), tuple(normalized))
