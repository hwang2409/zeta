"""Scalar operation detail contract shared by the serve and TUI adapters."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypedDict

from ...read_page import InvalidParams, Key, Resume, resume
from ..facts import token

_SCHEMA = "telemetry_session_detail.v1"
_HEX_ID = re.compile(r"[0-9a-f]{32}")
_SELECTORS = {"turn_id", "parent_operation_id"}
_PAGE_KEYS = _SELECTORS | {"cursor", "limit"}
_ORDER = (Key("operation_sequence", int), Key("operation_id", str))
_SQLITE_MAX = 2**63 - 1


class OperationNotFound(LookupError):
    def __init__(self, operation_id: str) -> None:
        super().__init__(operation_id)
        self.operation_id = operation_id


class FactDetail(TypedDict):
    ordinal: int
    kind: str
    subtype: str
    offset_ns: int
    value: dict[str, object]


class OperationDetail(TypedDict):
    operation_id: str
    operation_sequence: int
    operation_kind: str
    parent_operation_id: str | None
    turn_id: str | None
    turn_number: int | None
    started_ns: int
    terminal_kind: str | None
    fact_completeness: Literal["open", "complete", "telemetry_loss", "process_loss"]
    order_state: str
    facts: list[FactDetail]


class SessionDetailPage(TypedDict):
    schema: Literal["telemetry_session_detail.v1"]
    session_id: str
    owner_state: Literal["live", "deleted"]
    as_of_sequence: int | None
    items: list[OperationDetail]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class _Query:
    session_id: str
    operation_id: str | None
    turn_id: str | None
    parent_operation_id: str | None
    limit: int
    cursor: Resume


def _id(value: object) -> str:
    if not isinstance(value, str) or not _HEX_ID.fullmatch(value):
        raise InvalidParams("invalid session or operation id")
    return value


def _parse(params: Mapping[str, object]) -> _Query:
    if not set(params) <= ({"session_id", "operation_id"} | _PAGE_KEYS):
        raise InvalidParams("unknown detail params")
    session = _id(params.get("session_id"))
    direct = _id(params["operation_id"]) if "operation_id" in params else None
    if direct is not None and params.keys() & _PAGE_KEYS or _SELECTORS <= params.keys():
        raise InvalidParams("choose an operation or one page filter")
    for key in params.keys() & _SELECTORS:
        try:
            token(params[key])
        except ValueError:
            raise InvalidParams("invalid detail filter") from None
    limit = params.get("limit", 25)
    if type(limit) is not int or not 1 <= limit <= 100:
        raise InvalidParams("invalid detail limit")
    turn, parent = params.get("turn_id"), params.get("parent_operation_id")
    raw = params.get("cursor")
    if "cursor" in params and not isinstance(raw, str):
        raise InvalidParams("invalid cursor")
    try:
        # The first pin is the snapshot ceiling; the second is the owner fingerprint as an integer.
        cursor = resume(raw, (_SCHEMA, session, turn, parent), (0, 0), _ORDER)
    except RecursionError:
        raise InvalidParams("invalid cursor") from None
    if cursor.position is not None:
        ceiling, fingerprint = cursor.pinned
        sequence, operation_id = cursor.position
        _id(operation_id)
        if not (0 < sequence <= ceiling <= _SQLITE_MAX and 0 < cursor.emitted <= ceiling and fingerprint < 2**256):
            raise InvalidParams("invalid cursor")
    return _Query(session, direct, turn, parent, limit, cursor)
