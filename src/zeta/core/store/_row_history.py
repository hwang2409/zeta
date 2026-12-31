"""Recent-row history lookup keys and owner-thread accessors."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from ...protocol.types import (
    ASSISTANT_RESPONSE_ABORTED,
    ASSISTANT_RESPONSE_COMPLETED,
    ASSISTANT_RESPONSE_FAILED,
    ASSISTANT_RESPONSE_STATE,
    FAILED_TURN_ERROR,
    FAILED_TURN_MARKER,
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    assistant_text,
    is_passive_harness_message,
    is_visible_harness_notice,
)
from ...storage_format import reject_unknown_keys
from ._async_writes import _AppendTurnEndCommand, _AppendWakeStartCommand
from ._client_delivery import CLIENT_DELIVERY_METADATA
from ._validation import AGENT_COMPLETION_NOTIFICATION_KIND, FLEET_NOTIFICATION_KIND

if TYPE_CHECKING:
    from ..checkpoints import ConversationEntry
    from ._history_index import IndexedHistoryPage
    from ._store import ConversationStore


# The newest rows a lookup can see; older rows are unknown, not absent.
RECENT_ROW_WINDOW = 1024


WAKE_START = "wake_start"
WATCH_RECEIPT = "watch_receipt"  # Projected history type; never stored.
NOTIFICATION_MARKERS = frozenset({"notification_ack", "notification_tui_presented"})
# Read-time keys a history page adds to an entry's data; never stored.
_DERIVED_KEYS = ("_accepted_message", "_settled", "_notification")


def _is_committed_watch_input(entry_type: str, data: Mapping[str, object]) -> bool:
    return entry_type == "message" and "watch_input" in data


def project_history_entry(entry: ConversationEntry) -> ConversationEntry:
    """Replace a validated watch singleton with its one public history card.

    The commit owns the receipt. Ack/presentation markers stay delivery facts;
    only real notification rows can move their card to a settling marker.
    """
    if not _is_committed_watch_input(entry.type, entry.data):
        return entry
    from ...agent.turn_limit import project_notification_data

    return replace(entry, type=WATCH_RECEIPT, data=project_notification_data(entry.data["watch_input"]))


def history_for_new_session(
    physical_prefix: Sequence[ConversationEntry], *, branch_ids: set[str],
    fleet_notification_ids: set[str],
) -> Iterable[ConversationEntry]:
    """Copy a branch prefix at its original source coordinates, not its delivery journal."""
    from ...context_eviction.notification_lanes import (
        inherited_notification_history,
        inherited_notification_sources,
        is_notification_receipt,
    )
    from ._delivery_fold import staged_notification_ids
    from .eviction_view import eviction_view_items, stored_eviction_view
    from .notification_context import _ROW as CONTEXT_REGISTRATION_ROW
    from .notification_context import STAGED_CONTEXT
    from .notification_context.history import discussion_message

    # Settlement makes history only on the receiving lineage. A sibling ACK
    # retires the fleet send but does not make an abandoned stage into input.
    acked = {
        entry.data["notification_id"] for entry in physical_prefix
        if entry.id in branch_ids and entry.type == "notification_ack"
    }
    registered_children = {
        entry.data["work"]["id"] for entry in physical_prefix
        if entry.type == CONTEXT_REGISTRATION_ROW and entry.data["work"]["kind"] == "child_run"
    }
    pending_child_completions = {
        entry.id for entry in physical_prefix
        if entry.type == "notification" and entry.id not in acked
        and entry.data.get("kind") == AGENT_COMPLETION_NOTIFICATION_KIND
        and entry.data.get("child_instance_id") in registered_children
    }
    omitted_notifications = fleet_notification_ids | pending_child_completions
    source_markers: list[ConversationEntry] = []
    copied_markers: list[ConversationEntry] = []
    retained_receipt_seqs: list[int] = []
    for entry in physical_prefix:
        message = entry.data["message"] if entry.type == "message" else None
        metadata = message.get("metadata", {}) if message is not None else {}
        ids = staged_notification_ids(metadata)
        fleet = not fleet_notification_ids.isdisjoint(ids)
        receipt = fleet or STAGED_CONTEXT in metadata
        excluded = (
            entry.id not in branch_ids or entry.id in omitted_notifications
            # Windows and registrations belong to the source root.
            or entry.type in {"session_tree_budget_window_event", CONTEXT_REGISTRATION_ROW}
            or (entry.type in NOTIFICATION_MARKERS and entry.data["notification_id"] in omitted_notifications)
            or (receipt and not acked.issuperset(ids))
        )
        if excluded:
            # Retain exact coordinates for branch links and compaction ranges.
            entry = replace(entry, type="warning", data={"message": "Source row omitted from discussion"})
        elif message is not None and receipt:
            entry = replace(entry, data={**entry.data, "message": discussion_message(message, fleet=fleet)})
        elif entry.type == "compaction" and entry.data.get("kind") == "evict":
            # An eviction view can embed the original provider messages. Apply
            # the same projection there, including items inherited from a delta.
            # A notification pack keeps its text; its rebuild sources stay behind.
            source_markers.append(entry)
            if (view := eviction_view_items(entry, source_markers)) is not None:
                decoded = [Message.from_dict(item["message"]) for item in view]
                # Packing covers receipts from its first selected row through the
                # marker end, except raw receipts still projected directly and
                # receipts already represented by an older inherited notice.
                represented = inherited_notification_sources(decoded)
                represented.update(
                    item["seq"] for item in view
                    if staged_notification_ids(item["message"].get("metadata", {}))
                )
                projected = []
                changed = False
                for item, projected_message in zip(view, decoded, strict=True):
                    message = item["message"]
                    if is_notification_receipt(projected_message):
                        start = bisect_left(retained_receipt_seqs, item["seq"])
                        end = bisect_right(retained_receipt_seqs, entry.data["source_seq_end"])
                        copy = inherited_notification_history(projected_message, (
                            seq for seq in retained_receipt_seqs[start:end] if seq not in represented
                        )).to_dict()
                    else:
                        ids = staged_notification_ids(message.get("metadata", {}))
                        copy = discussion_message(message, fleet=not fleet_notification_ids.isdisjoint(ids))
                    changed |= copy is not message
                    projected.append({**item, "message": copy})
                if changed:
                    data = dict(entry.data)
                    if "view_zlib" in data:
                        stored = stored_eviction_view(projected, data["replaces"], copied_markers)
                        data.pop("view_base", None)
                        data["view_zlib"] = stored.view_zlib
                        if stored.view_base is not None:
                            data["view_base"] = stored.view_base
                    else:
                        data["view"] = projected
                    entry = replace(entry, data=data)
            copied_markers.append(entry)
        elif ids:
            retained_receipt_seqs.append(entry.seq)
        yield entry


def starts_next_group(entry_type: str, data: Mapping[str, object]) -> bool:
    if _is_committed_watch_input(entry_type, data):
        return True
    if entry_type == "message":
        from .notification_context import STAGED_CONTEXT

        message = data.get("message")
        return isinstance(message, dict) and not (
            is_passive_harness_message(message)
            and not is_visible_harness_notice(message)
            and STAGED_CONTEXT not in message.get("metadata", {})
        )
    return entry_type == "notification" or (
        entry_type == "warning" and data.get("kind") in ("transcript_recovery", WAKE_START)
    )


def belongs_in_history(entry_type: str, data: Mapping[str, object]) -> bool:
    return starts_next_group(entry_type, data) or entry_type in {
        "client_delivery", "approval_resolution", "approval_history", "turn_end",
        "session_tree_budget_window_event", *NOTIFICATION_MARKERS,
    }


def settling_marker_ids(markers: Iterable[tuple[str, str, str]]) -> dict[str, str]:
    """Map each settled notification id to the marker row id its card shows at.

    ``markers`` is ``(type, notification_id, marker_id)`` in branch order. The
    rule matches the TUI rebuild: the first presentation marker, else the first ack.
    """
    acked: dict[str, str] = {}
    presented: dict[str, str] = {}
    for entry_type, notification_id, marker_id in markers:
        target = presented if entry_type == "notification_tui_presented" else acked
        target.setdefault(notification_id, marker_id)
    return {**acked, **presented}


# The partial index and its lookup must spell this filter the same way, so
# SQLite proves the query implies the index's WHERE clause.
_MARKER_ROWS = (
    "type IN ('notification_ack','notification_tui_presented') AND history_group IS NOT NULL"
)
_MARKER_KEY = "json_extract(data,'$.notification_id')"


def _settling_for(connection: sqlite3.Connection, ids: Sequence[str]) -> dict[str, str]:
    """``settling_marker_ids`` over the active branch for ``ids``; one index probe each."""
    return settling_marker_ids(connection.execute(
        f"SELECT type,{_MARKER_KEY},id FROM entries INDEXED BY entries_notification_marker "
        f"WHERE {_MARKER_ROWS} AND {_MARKER_KEY} IN ({','.join('?' for _ in ids)}) "
        "ORDER BY seq",
        tuple(ids),
    ).fetchall())


def _card_data(connection: sqlite3.Connection, ids: Sequence[str]) -> dict[str, str]:
    """Resolve active-branch cards, including fleet admissions on other branches."""
    if not ids:
        return {}
    return dict(connection.execute(
        # Unary plus keeps the planner on the unique id index, not a type scan.
        "SELECT id,data FROM entries WHERE +type='notification' "
        "AND (+history_group IS NOT NULL OR json_extract(data,'$.kind')=?) "
        f"AND id IN ({','.join('?' for _ in ids)})",
        (FLEET_NOTIFICATION_KIND, *ids),
    ).fetchall())


def ack_targets_pending(connection: sqlite3.Connection, ids: Sequence[str]) -> bool:
    """A new ack needs an active card and no earlier active ack (presentation is OK)."""
    return (
        len(_card_data(connection, ids)) == len(ids)
        and not connection.execute(
            f"SELECT 1 FROM entries INDEXED BY entries_notification_marker "
            f"WHERE {_MARKER_ROWS} AND +type='notification_ack' "
            f"AND {_MARKER_KEY} IN ({','.join('?' for _ in ids)}) LIMIT 1",
            tuple(ids),
        ).fetchone()
    )


def settle_notifications(
    connection: sqlite3.Connection, groups: tuple[tuple[ConversationEntry, ...], ...]
) -> tuple[tuple[ConversationEntry, ...], ...]:
    """Mark settled notification rows and attach each card to its settling marker."""
    entries = [entry for group in groups for entry in group]
    wanted = {
        entry.id if entry.type == "notification" else entry.data["notification_id"]
        for entry in entries
        if entry.type == "notification" or entry.type in NOTIFICATION_MARKERS
    }
    if not wanted:
        return groups
    settling = _settling_for(connection, tuple(wanted))
    shown_at = {marker_id: notification_id for notification_id, marker_id in settling.items()}
    stored = _card_data(connection, tuple({shown_at[e.id] for e in entries if e.id in shown_at}))

    def settled(entry: ConversationEntry) -> ConversationEntry:
        if entry.type == "notification" and entry.id in settling:
            return replace(entry, data={**entry.data, "_settled": True})
        if (notification_id := shown_at.get(entry.id)) in stored:
            return replace(
                entry, data={**entry.data, "_notification": json.loads(stored[notification_id])}
            )
        return entry

    return tuple(tuple(settled(entry) for entry in group) for group in groups)


def is_user_dependency(entry: ConversationEntry) -> bool:
    """The resident twin of ``HistoryIndex.user_dependency``'s row filter."""
    message = entry.data["message"]
    metadata = message.get("metadata") or {}
    return message.get("role") == "user" and metadata.get("zeta.origin") != "harness_nudge"


def tool_call_in(entry: ConversationEntry, call_id: str) -> Mapping[str, object] | None:
    """The last tool call ``call_id`` in a history message, as the index finds it."""
    content = entry.data["message"].get("content")
    if not belongs_in_history(entry.type, entry.data) or not isinstance(content, list):
        return None
    for block in reversed(content):
        call = block.get("tool_call") if isinstance(block, Mapping) else None
        if isinstance(call, Mapping) and block.get("type") == "tool_use" and call.get("id") == call_id:
            return call
    return None


def overlay_resident_entries(
    store: ConversationStore, page: IndexedHistoryPage
) -> IndexedHistoryPage:
    def resident_entry(entry: ConversationEntry) -> ConversationEntry:
        if entry.seq > len(store._resident_rows.rows):
            return entry
        resident = store.entry(store._resident_rows.rows[entry.seq - 1])
        if resident.id != entry.id:
            return entry
        derived = {key: entry.data[key] for key in _DERIVED_KEYS if key in entry.data}
        return replace(resident, data={**resident.data, **derived}) if derived else resident

    groups = tuple(
        tuple(resident_entry(entry) for entry in group)
        for group in page.groups
    )
    return replace(page, groups=groups)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """The ``message`` row carrying ``tool_result.tool_call_id``."""

    tool_call_id: str


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """The ``message`` row listing ``request_id`` in ``approval_requests``."""

    request_id: str


@dataclass(frozen=True, slots=True)
class ApprovalResolution:
    """The ``approval_resolution`` row for a store request id."""

    request_id: str


@dataclass(frozen=True, slots=True)
class ApprovalHistory:
    """The delegated ``approval_history`` row; request and end share the wire id."""

    event: Literal["approval_request", "approval_end"]
    wire_request_id: str


@dataclass(frozen=True, slots=True)
class DeliveredMessage:
    """The ``message`` row tagged with a client ``delivery_id``."""

    delivery_id: str


@dataclass(frozen=True, slots=True)
class AssistantResponseAfter:
    """The first completed, aborted, or failed assistant reply after ``seq``."""

    seq: int


@dataclass(frozen=True, slots=True)
class UserTurnMessageAfter:
    """The first user-role message with ``origin`` after ``seq``."""

    seq: int
    origin: MessageOrigin


type RecentRowKey = (
    ToolResult
    | ApprovalRequest
    | ApprovalResolution
    | ApprovalHistory
    | DeliveredMessage
    | AssistantResponseAfter
    | UserTurnMessageAfter
)


def _metadata(message: Mapping[str, Any]) -> Mapping[str, Any]:
    return message.get("metadata") or {}


def _predicate(key: RecentRowKey) -> tuple[str, Callable[[dict[str, Any]], bool]]:
    """Return the row type and a raw ``entry.data`` test; never decodes a Message."""
    match key:
        case ToolResult(tool_call_id):
            return "message", lambda data: (
                (data["message"].get("tool_result") or {}).get("tool_call_id")
                == tool_call_id
            )
        case ApprovalResolution(request_id):
            return "approval_resolution", lambda data: (
                data.get("request_id") == request_id
            )
        case ApprovalHistory(event, wire_request_id):
            return "approval_history", lambda data: (
                data.get("request_id") == wire_request_id and data.get("event") == event
            )
        case DeliveredMessage(delivery_id):
            return "message", lambda data: (
                _metadata(data["message"]).get(CLIENT_DELIVERY_METADATA) == delivery_id
            )
        case AssistantResponseAfter():
            return "message", _is_assistant_response
        case UserTurnMessageAfter(_seq, origin):
            return "message", lambda data: (
                data["message"].get("role") == "user"
                and _metadata(data["message"]).get(MESSAGE_ORIGIN_METADATA)
                == origin.value
            )
    raise TypeError(f"unknown recent row key: {key!r}")


def _is_assistant_response(data: dict[str, Any]) -> bool:
    message = data["message"]
    if message.get("role") != "assistant":
        return False
    metadata = _metadata(message)
    return metadata.get(ASSISTANT_RESPONSE_STATE) in {
        ASSISTANT_RESPONSE_COMPLETED,
        ASSISTANT_RESPONSE_ABORTED,
        ASSISTANT_RESPONSE_FAILED,
    } and not metadata.get("compaction_summary")


TurnEndReason = Literal["completed", "user_stop", "error", "disconnect"]
_TURN_END_REASONS = {"completed", "user_stop", "error", "disconnect"}
_TURN_ID = re.compile(r"[0-9a-f]{32}").fullmatch


def validate_turn_end_data(data: Mapping[str, object]) -> None:
    reject_unknown_keys(data, "turn_history")
    turn_id = data.get("turn_id")
    if (
        not isinstance(turn_id, str)
        or _TURN_ID(turn_id) is None
        or data.get("reason") not in _TURN_END_REASONS
    ):
        raise ValueError("invalid turn end")


def wake_turn_start_data(entry: ConversationEntry) -> dict[str, Any] | None:
    if entry.type == "warning" and entry.data.get("kind") == WAKE_START:
        return {"turn": 1, "cause": entry.data["cause"], "turn_id": entry.id}
    return None


class TurnHistoryMixin:
    async def append_wake_start_async(
        self: ConversationStore, cause: list[dict[str, Any]],
    ) -> ConversationEntry:
        # A warning row is transcript-only; it does not add a model message.
        return await self._commit_storage_command(_AppendWakeStartCommand(
            data={"kind": WAKE_START, "message": "turn started by a wake", "cause": cause},
        ))

    def last_turn_end(self: ConversationStore) -> ConversationEntry | None:
        entry = self._delivery_fold.last_turn_end
        return self._snapshot_entry(entry) if entry is not None else None

    async def append_turn_end_async(
        self: ConversationStore, turn_id: str, reason: TurnEndReason,
        *, inbox_message_ids: tuple[str, ...] = (),
    ) -> None:
        data = {"turn_id": turn_id, "reason": reason}
        validate_turn_end_data(data)
        await self._commit_storage_command(_AppendTurnEndCommand(
            data=data, inbox_message_ids=inbox_message_ids if reason == "completed" else (),
        ))


class RecentRowsMixin:
    """Owner-thread, I/O-free reads over the newest resident rows."""

    _reset_generation = 0

    def recent_row_floor(self: ConversationStore) -> int:
        """Return the lowest seq a lookup can see."""
        self._assert_owner_thread()
        return max(1, len(self._resident_rows.rows) - RECENT_ROW_WINDOW + 1)

    def recent_row_seq(self: ConversationStore, key: RecentRowKey) -> int | None:
        """Return the seq of the row ``key`` names, or None when not visible.

        Most keys name the newest match. ``*After`` keys name the first match
        after their seq, and return None when rows after it are below the floor.
        """
        floor = self.recent_row_floor()
        if type(key) is ApprovalRequest:
            for ref in reversed(self._resident_rows.rows[floor - 1 :]):
                entry = self.entry(ref)
                if entry.type != "message":
                    continue
                if any(
                    request.get("request_id") == key.request_id
                    for request in entry.data.get("approval_requests", ())
                ):
                    return entry.seq
            return None
        refs = self._resident_rows.rows
        row_type, test = _predicate(key)
        if type(key) in (AssistantResponseAfter, UserTurnMessageAfter):
            if key.seq + 1 < floor:
                return None
            # seq == index + 1, so index key.seq is the first row after key.seq.
            indexes = range(max(key.seq, 0), len(refs))
        else:
            indexes = range(len(refs) - 1, floor - 2, -1)
        for index in indexes:
            entry = self.entry(refs[index])
            if entry.type == row_type and test(entry.data):
                return entry.seq
        return None

    def row_id_at(self: ConversationStore, seq: int) -> str | None:
        """Return the stable entry id at ``seq`` while it is visible."""
        floor = self.recent_row_floor()
        if not floor <= seq <= len(self._resident_rows.rows):
            return None
        return self._resident_rows.rows[seq - 1].id

    def reset_generation(self: ConversationStore) -> int:
        """Count installs that replaced resident rows instead of extending them.

        The count can over-count: an async commit that installs after a pure
        external append also counts. Treat a change as "rows may be renumbered,
        rebuild", never as proof; use ``row_id_at`` for an exact check.
        """
        self._assert_owner_thread()
        return self._reset_generation


def create_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS message_search ("
        "entry_seq INTEGER NOT NULL, entry_id TEXT NOT NULL, "
        "unit_ordinal INTEGER NOT NULL, text TEXT NOT NULL, "
        "PRIMARY KEY(entry_seq,unit_ordinal))"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS entries_notification_marker "
        f"ON entries({_MARKER_KEY},seq) WHERE {_MARKER_ROWS}"
    )


def searchable_units(
    entry_type: str, data: Mapping[str, object]
) -> tuple[str, ...]:
    """Return the visible search text for each unit painted by root replay."""

    if _is_committed_watch_input(entry_type, data):
        return ()  # Do not index the private model singleton.
    if entry_type == "message":
        try:
            message = Message.from_dict(data["message"])
        except (KeyError, TypeError, ValueError):
            return ()
        if is_passive_harness_message(message):
            text = assistant_text(message)
            return (text,) if text else ()
        if message.role is MessageRole.USER:
            text = assistant_text(message)
            return (text,) if text else ()
        if message.role is MessageRole.ASSISTANT:
            units = [text] if (text := assistant_text(message)) else []
            if message.metadata.get(FAILED_TURN_MARKER):
                error = message.metadata.get(FAILED_TURN_ERROR)
                if isinstance(error, Mapping):
                    units.append(" ".join(str(value) for value in error.values()))
                else:
                    units.append("provider failure")
            return tuple(units)
        if message.role is MessageRole.TOOL_RESULT and message.tool_result is not None:
            return (str(message.tool_result.content),)
        return ()
    if entry_type == "checkpoint":
        return (f"checkpoint '{data.get('label', '')}' at seq",)
    if entry_type == "fork":
        label = data.get("label", data.get("name", ""))
        return (f"forked {label} seq {data.get('from_seq', '')}",)
    if entry_type == "compaction":
        return (
            (
                "compaction marker entries "
                f"{data.get('source_seq_start', '')} {data.get('source_seq_end', '')}"
            ),
        )
    if entry_type == "turn_end":
        reason = data.get("reason")
        text = {
            "user_stop": "turn stopped by the user",
            "error": "turn ended with an error",
            "disconnect": "turn ended when the controller disconnected",
        }.get(reason)
        return (text,) if text is not None else ()
    if entry_type == "warning" and data.get("kind") == "transcript_recovery":
        return (
            (
                "transcript recovered preserved corrupt bytes in quarantine "
                f"{data.get('quarantine_id', '')}"
            ),
        )
    if entry_type == "notification":
        text = "\n".join(
            value
            for key in ("title", "message", "body", "summary", "question")
            if isinstance((value := data.get(key)), str)
        )
        return (text,) if text else ()
    return ()


def write_text(
    connection: sqlite3.Connection,
    seq: int,
    entry_id: str,
    entry_type: str,
    data: Mapping[str, object],
) -> None:
    for unit_ordinal, text in enumerate(searchable_units(entry_type, data)):
        connection.execute(
            "INSERT INTO message_search(entry_seq,entry_id,unit_ordinal,text) "
            "VALUES(?,?,?,?)",
            (seq, entry_id, unit_ordinal, text.casefold()),
        )


def search(
    connection: sqlite3.Connection,
    query: str,
    limit: int,
    cancel: threading.Event | None = None,
) -> tuple[tuple[str, int], ...]:
    needle = query.casefold()
    cursor = connection.execute(
        "SELECT s.entry_id,s.unit_ordinal,s.text FROM message_search s "
        "JOIN entries e ON e.seq=s.entry_seq "
        "WHERE e.tui_group IS NOT NULL "
        "ORDER BY s.entry_seq DESC,s.unit_ordinal DESC"
    )
    matches: list[tuple[str, int]] = []
    while rows := cursor.fetchmany(256):
        if cancel is not None and cancel.is_set():
            break
        for entry_id, unit_ordinal, text in rows:
            if needle in text:
                matches.append((entry_id, unit_ordinal))
                if len(matches) >= limit:
                    return tuple(matches)
    return tuple(matches)


def history_index_suffix_start(
    stored: Mapping[str, object],
    expected: Mapping[str, object],
    rows: Sequence[object],
    *,
    schema_version: int,
    row: Callable[[object], tuple[int, str, str | None, str, str, str]],
    digest_entry: Callable[[bytes, object], bytes],
) -> int | None:
    if stored.get("schema_version") != schema_version or any(
        stored.get(key) != expected.get(key)
        for key in ("st_dev", "st_ino", "repair_generation")
    ):
        return None
    stored_boundary = stored.get("byte_boundary")
    expected_boundary = expected.get("byte_boundary")
    if (
        not isinstance(stored_boundary, int)
        or not isinstance(expected_boundary, int)
        or stored_boundary > expected_boundary
    ):
        return None
    start = stored.get("last_seq")
    if not isinstance(start, int) or not 0 <= start <= len(rows):
        return None
    boundary = rows[start - 1] if start else None
    if stored.get("last_id") != (row(boundary)[1] if boundary else None):
        return None
    if stored.get("last_parent") != (row(boundary)[2] if boundary else None):
        return None
    digest_hex = stored.get("prefix_digest")
    if not isinstance(digest_hex, str):
        return None
    try:
        digest = bytes.fromhex(digest_hex)
    except ValueError:
        return None
    suffix = rows[start:]
    if not suffix:
        return None
    parent_id = stored.get("last_id")
    for entry in suffix:
        projected = row(entry)
        if projected[2] != parent_id:
            return None
        parent_id = projected[1]
        digest = digest_entry(digest, entry)
    return start if digest.hex() == expected.get("prefix_digest") else None


def project_history_entries(
    entries: tuple[object, ...],
    total: int,
    tui_total: int,
    *,
    data: Callable[[object], Mapping[str, object]],
    belongs: Callable[[str, Mapping[str, object]], bool],
    starts: Callable[[str, Mapping[str, object]], bool],
) -> tuple[list[tuple[object, int | None, int]], int, int]:
    projected: list[tuple[object, int | None, int]] = []
    for entry in entries:
        entry_data = data(entry)
        group = total if belongs(entry.type, entry_data) else None
        projected.append((entry, group, tui_total))
        tui_total += 1
        if starts(entry.type, entry_data):
            total += 1
    return projected, total, tui_total

def nested_anchors(
    connection: sqlite3.Connection, groups: tuple[tuple[ConversationEntry, ...], ...]
) -> frozenset[str]:
    from ..checkpoints import ConversationEntry
    from ..context_parts.code_audit import nested_approval_anchors, nested_call_data

    anchors: set[str] = set()
    for group in groups:
        for entry in group:
            call_id = entry.data.get("request_id") if entry.type == "approval_resolution" else None
            if entry.type == "message":
                result = entry.data["message"].get("tool_result")
                if isinstance(result, dict):
                    call_id = result.get("tool_call_id")
            if not isinstance(call_id, str):
                continue
            parent = call_id.rpartition(":code:")[0]
            if not parent or call_id in anchors or not nested_call_data(call_id, parent):
                continue
            # The request and outer call can precede this page. Read only their
            # indexed rows rather than loading the preceding transcript.
            rows = connection.execute(
                "SELECT e.seq,e.id,e.parent_id,e.lane,e.type,e.data "
                "FROM active_approval_requests a JOIN entries e ON e.id=a.request_entry_id "
                "WHERE a.request_id=? AND e.seq<? "
                "UNION SELECT e.seq,e.id,e.parent_id,e.lane,e.type,e.data "
                "FROM message_tool_calls t JOIN entries e ON e.seq=t.entry_seq "
                "WHERE t.call_id=? AND e.history_group IS NOT NULL AND e.seq<? "
                "ORDER BY 1", (call_id, entry.seq, parent, entry.seq),
            )
            anchors.update(nested_approval_anchors(tuple(
                ConversationEntry(seq, eid, pid, lane, kind, json.loads(data))
                for seq, eid, pid, lane, kind, data in rows
            )))
    return frozenset(anchors)
