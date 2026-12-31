"""The model-only view of delivered notifications and its reuse grammar."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..core.checkpoints import ConversationEntry, ConversationIntegrityError
from ..core.store._rows import NotificationEvidence
from ..protocol.types import Message, MessageRole, TextContent
from .receipt_constructors import eviction_notice

RECENT_SETTLED_LANES = 16
LANE_RECEIPT_MAX_CHARS = 640
UNRESOLVED_RECEIPT_MAX_CHARS = 768
NOTIFICATION_BUNDLE_VERSION = 1
_VERSION = "zeta.notification_bundle"
_COUNT = "zeta.notification_unresolved_count"
_INHERITED_SOURCES = "zeta.inherited_notification_sources"
_PREFIX = "@zeta-unresolved/1 "


@dataclass(frozen=True, slots=True)
class UnresolvedToken:
    kind: str
    digest: str

    def prefix(self) -> str:
        return f"{_PREFIX}{self.kind} {self.digest}"


def unresolved_token(kind: str, row_id: str, handle: str, question_id: str | None = None) -> UnresolvedToken:
    """Hash full durable identity; the result is only a marker freshness key."""
    canonical = json.dumps(
        ["zeta.notification.unresolved", NOTIFICATION_BUNDLE_VERSION, kind, row_id, handle, question_id],
        ensure_ascii=True, separators=(",", ":"),
    )
    return UnresolvedToken(kind, hashlib.sha256(canonical.encode("ascii")).hexdigest())


@dataclass(frozen=True, slots=True)
class BundleIdentities:
    unresolved: tuple[UnresolvedToken, ...] = ()


@dataclass(frozen=True, slots=True)
class PendingQuestionSnapshot:
    recovery_generation: int
    lifecycle_generation: int
    pending_ids: frozenset[tuple[str, str]]
    recovery_ready: bool = True


def current_unresolved_tokens(
    evidence: tuple[NotificationEvidence, ...],
    questions: tuple[tuple[str, str, str], ...],
) -> frozenset[UnresolvedToken]:
    return frozenset([
        *(unresolved_token(e.kind.removeprefix("child_"), e.notification_id, e.child_instance_id)
          for e in evidence),
        *(unresolved_token("question", row_id, handle, question_id)
          for row_id, handle, question_id in questions),
    ])


@dataclass(frozen=True, slots=True)
class RawNotificationSource:
    source_seq: int
    message: Message
    notifications: tuple[ConversationEntry, ...]


@dataclass(frozen=True, slots=True)
class NotificationLaneCandidate:
    records: tuple[tuple[int, Message], ...]
    settled_chars: int = 0
    source_count: int = 0
    item_count: int = 0
    packed: bool = False


def is_notification_receipt(message: Message) -> bool:
    return message.metadata.get("eviction_receipt") == "notification"


def is_inherited_notification_history(message: Message) -> bool:
    return (
        message.metadata.get("zeta_event") == "eviction_receipt"
        and isinstance(message.metadata.get(_INHERITED_SOURCES), list)
    )


def inherited_notification_sources(messages: Iterable[Message]) -> set[int]:
    """Coordinates already represented by inert history, not delivery authority."""
    return {
        seq for message in messages if is_inherited_notification_history(message)
        for seq in message.metadata[_INHERITED_SOURCES] if type(seq) is int
    }


def inherited_notification_history(message: Message, represented_seqs: Iterable[int]) -> Message:
    """Copy what the source model saw, without a rebuild contract."""
    text, = (block.text for block in message.content if isinstance(block, TextContent))
    notice = eviction_notice(text)
    return Message(notice.role, notice.content, metadata={
        **notice.metadata, "context_evicted": True, _INHERITED_SOURCES: list(represented_seqs),
    })


def _parse_line(line: str) -> UnresolvedToken:
    machine, separator, detail = line.partition("\t")
    if len(line) >= UNRESOLVED_RECEIPT_MAX_CHARS or not separator or "\t" in detail:
        raise ValueError("invalid unresolved line")
    match = re.fullmatch(r"@zeta-unresolved/1 (question|hold|stall) ([0-9a-f]{64})", machine)
    if match is None:
        raise ValueError("invalid unresolved identity")
    return UnresolvedToken(*match.groups())


def parse_bundle(message: Message) -> BundleIdentities | None:
    """Verify once on preparation, including a declared zero; None forces rebuild."""
    metadata = message.metadata
    count = metadata.get(_COUNT)
    if type(metadata.get(_VERSION)) is not int or metadata[_VERSION] != NOTIFICATION_BUNDLE_VERSION:
        return None
    if type(count) is not int or count < 0 or len(message.content) != 1:
        return None
    content = message.content[0]
    if not isinstance(content, TextContent) or message.role is not MessageRole.SYSTEM:
        return None
    try:
        unresolved = tuple(
            _parse_line(line) for line in content.text.split("\n") if "@zeta-unresolved/" in line
        )
    except ValueError:
        return None
    if len(unresolved) != count or len({token.digest for token in unresolved}) != count:
        return None
    return BundleIdentities(unresolved)


def plan_bounded_reuse(
    bundle: BundleIdentities | None,
    current_tokens: frozenset[UnresolvedToken],
) -> bool:
    return bundle is not None and all(token in current_tokens for token in bundle.unresolved)


def _field(data: Mapping, key: str, limit: int) -> str:
    return " ".join(str(data.get(key) or "").replace("@zeta-unresolved/", "@zeta-unresolved /").split())[:limit]


def _kind(row: ConversationEntry) -> str:
    return row.data.get("kind", "agent_completion")


def _unresolved(row, pending, latest) -> UnresolvedToken | None:
    kind = _kind(row)
    handle = row.data.get("child_instance_id")
    question_id = row.data.get("question_id")
    if kind == "child_question" and (handle, question_id) in pending:
        return unresolved_token("question", row.id, handle, question_id)
    if kind in ("child_hold", "child_stall") and handle and latest.get(handle) == row.id:
        return unresolved_token(kind.removeprefix("child_"), row.id, handle)
    return None


def _detail(row: ConversationEntry) -> str:
    fields = [
        f"{key}={value}" for key, limit in (
            ("description", 100), ("reason", 32), ("until", 32), ("current_step", 64),
            ("question", 180), ("options", 140), ("report_status", 12), ("verdict", 16),
            ("head_sha", 40), ("exit_code", 10), ("text", 180),
        ) if (value := _field(row.data, key, limit))
    ]
    return " ".join(fields)


def _counts(counts: Counter[str]) -> str:
    return " ".join(f"{key}={value}" for key, value in sorted(counts.items()))


def _identity_line(identity: UnresolvedToken, row: ConversationEntry) -> str:
    prefix = identity.prefix() + "\t"
    limit = UNRESOLVED_RECEIPT_MAX_CHARS - 1 - len(prefix)
    preview = " ".join(
        f"{key}={value}" for key in ("child_instance_id", "question_id")
        if (value := _field(row.data, key, 110))
    )
    return prefix + f"{preview} {_detail(row)}"[:limit]


def _settled_lines(lanes: dict[str, list[ConversationEntry]]) -> list[str]:
    ranked = list(reversed(lanes.items()))
    lines = []
    overflow: Counter[str] = Counter()
    for index, (_, rows) in enumerate(ranked):
        counts = Counter(_kind(row) for row in rows)
        counts.update(f"status:{row.data['status']}" for row in rows if row.data.get("status"))
        if index >= RECENT_SETTLED_LANES:
            overflow.update(counts)
            continue
        last = rows[-1]
        abnormal = next((r for r in reversed(rows) if r.data.get("status") in ("error", "canceled")), None)
        preview = _field(last.data, "child_instance_id", 100)
        header = f"[notification lane {preview}] {_counts(counts)} | agent_output {preview}"
        detail = _detail(last if abnormal is None else abnormal)
        lines.append((header + " | " + detail)[:LANE_RECEIPT_MAX_CHARS - 1])
    if overflow:
        lines.append(f"[notification overflow lanes={len(ranked) - RECENT_SETTLED_LANES}] {_counts(overflow)}")
    return lines


def notification_lane_candidate(
    records: Sequence[tuple[int, Message]],
    *,
    sources: Sequence[RawNotificationSource],
    pending_question_ids: frozenset[tuple[str, str]],
    latest: tuple[NotificationEvidence, ...],
    allows: Callable[[int], bool],
    inbox_done: frozenset[tuple[str, str]],
) -> NotificationLaneCandidate:
    """Rebuild from delivery rows, using complete compact evidence only for lifecycle."""
    represented = inherited_notification_sources(message for _, message in records)
    selected = [source for source in sources if source.source_seq not in represented and allows(source.source_seq)]
    replaced = {source.source_seq for source in selected}
    prior = [seq for seq, message in records if is_notification_receipt(message)]
    if not selected:
        if prior:
            raise ConversationIntegrityError("no active raw source for notification receipt")
        return NotificationLaneCandidate(tuple(records))
    if any(seq not in replaced for seq in prior):
        raise ConversationIntegrityError("notification receipt anchor has no raw source")
    evidence = {item.child_instance_id: item.notification_id for item in latest}
    lanes: dict[str, list[ConversationEntry]] = {}
    unresolved: dict[UnresolvedToken, str] = {}
    nonlane = []
    unknown = []
    seen: set[str] = set()
    for source in selected:
        for row in source.notifications:
            if row.id in seen:
                continue
            seen.add(row.id)
            if identity := _unresolved(row, pending_question_ids, evidence):
                unresolved[identity] = _identity_line(identity, row)
            elif handle := row.data.get("child_instance_id"):
                lane = lanes.pop(handle, [])
                lane.append(row)
                lanes[handle] = lane
            elif _kind(row) == "project_inbox" and not all(
                (row.data["project_id"], item) in inbox_done for item in row.data["message_ids"]
            ):
                unknown.append(
                    f"[project inbox: settlement unknown] recall_history seq_start={row.seq}, seq_end={row.seq}"
                )
            else:
                nonlane.append(row)
    settled = _settled_lines(lanes)
    if nonlane:
        counts = _counts(Counter(_kind(row) for row in nonlane))
        settled.append(f"[notification nonlane] {counts} | {_detail(nonlane[-1])}"[:LANE_RECEIPT_MAX_CHARS - 1])
    if any(len(line) >= LANE_RECEIPT_MAX_CHARS for line in settled):
        raise ConversationIntegrityError("notification counters exceed receipt limit")
    anchor = selected[0].source_seq
    packed = Message(
        MessageRole.SYSTEM,
        [TextContent("\n".join([*settled, *unresolved.values(), *unknown]))],
        metadata={
            "context_evicted": True,
            "eviction_receipt": "notification",
            _VERSION: NOTIFICATION_BUNDLE_VERSION,
            _COUNT: len(unresolved),
        },
    )
    # A coordinate is not an ownership claim. Replace only live raw receipts
    # and the prior pack that represents them, never inherited notices.
    retained = [
        (seq, message) for seq, message in records
        if not is_notification_receipt(message)
        and (seq not in replaced or message.metadata.get("zeta_event") != "agent_notifications")
    ]
    retained.append((anchor, packed))
    retained.sort(key=lambda pair: pair[0])
    return NotificationLaneCandidate(tuple(retained), sum(len(line) + 1 for line in settled), len(selected), len(seen), True)
