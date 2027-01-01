"""The operator retirement vocabulary of project inbox rows.

An operator-retired row is terminal without a consumer: it stays in ``done`` as
the replay fence for its id, so a retry with the same id is never delivered
again. This leaf imports nothing from the inbox owner at run time, so the owner, the
sent ledger, the scanner, and the replies module can share it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..storage_format import CLOSED_VARIANTS

if TYPE_CHECKING:
    from ..project_inbox import ProjectInbox

DISPOSITIONS = frozenset(str(value) for value in CLOSED_VARIANTS["inbox.disposition"])


def retired_label(value: str) -> str:
    return "discarded" if value == "discarded" else "retired"


def disposition(record: Mapping[str, Any]) -> str | None:
    """The operator disposition of a retired row, or None for an ordinary row."""
    value = record.get("disposition")
    return value if isinstance(value, str) else None


def logical_buckets(result: dict[str, list[dict[str, Any]]]) -> None:
    """A retired row whose move to done was interrupted is already logically done."""
    staged = [record for record in result["new"] if disposition(record) is not None]
    if staged:
        result["new"] = [record for record in result["new"] if disposition(record) is None]
        result["done"].extend(staged)


def retired_match(
    inbox: ProjectInbox, dirs: tuple[int, int, int, int, int, int], message_id: str,
    record: dict[str, Any],
) -> str | None:
    """The disposition when ``message_id`` names a retired row with this content.

    The caller holds the target inbox authority. A different message under the
    same id still raises the inbox's conflict error.
    """
    name = f"{message_id}.json"
    for directory_fd in dirs[:3]:
        try:
            existing = inbox._read_record(directory_fd, name, dirs[3])
        except FileNotFoundError:
            continue
        value = disposition(existing)
        if value is not None:
            inbox._check_duplicate(existing, record)
        return value
    return None


__all__ = ["DISPOSITIONS", "disposition", "logical_buckets", "retired_label", "retired_match"]
