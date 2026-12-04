"""Deterministic context eviction and exact hidden-history recall."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ..core.store import ConversationEntry, ConversationStore
from ..protocol.types import (
    Message,
    MessageRole,
    RedactedThinkingContent,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from ._fact_floor import validate_fact_floor
from .receipt_constructors import (
    REASONING_KIND,
    _assistant_receipt,
    _collapsed_assistant_receipt,
    _generic_result_receipt,
    _notification_receipt_from_fields,
    _one_line,
    _semantic_result_receipt,
    _structured_result_receipt,
    _tool_call_receipt,
    reasoning_marker,
)
from .receipt_constructors import (
    RECEIPT_KIND_METADATA as RECEIPT_KIND_METADATA,
)
from .token_estimates import estimated_text_tokens, estimated_tokens  # noqa: F401
from .tool_exchange_fold import fold_consumed_tool_exchanges

EVICTION_KIND = "evict"
TARGET_RATIO = 0.55
HYSTERESIS_RATIO = 0.15
WORKFLOW_MESSAGE_LIMIT = 4
BASH_CALL_TAIL = 20
NOTIFICATION_TAIL = 3
RECALL_DEFAULT_MAX_CHARS = 8_000
RECALL_HARD_MAX_CHARS = 20_000
RECALL_NO_RANGE_MATCH = "No compacted messages in that range on the active branch."
RECALL_NO_QUERY_MATCH = "No matching compacted messages on the active branch."
_REDERIVABLE_TOOLS = frozenset(
    {
        "read",
        "bash",
        "search",
        "grep",
        "glob",
        "list",
        "find",
        "websearch",
        "fetch",
        "mcp_discover",
        "agent_status",
    }
)
_LOAD_BEARING = re.compile(
    r"(^\s*#{1,6}\s)|\b(must|never|required|normative|deprecated|todo|incident|contract|guarantee|authoritative|first-seen|root cause)\b|do not",
    re.IGNORECASE,
)
_LOAD_BEARING_HEADER = re.compile(r"^\s*#{1,6}\s", re.MULTILINE)
_LOAD_BEARING_KEYWORDS = (
    "must",
    "never",
    "required",
    "normative",
    "deprecated",
    "todo",
    "incident",
    "contract",
    "guarantee",
    "authoritative",
    "first-seen",
    "root cause",
    "do not",
)
_ERROR_LINE = re.compile(r"error|fatal|failed", re.IGNORECASE)
_BG_TASK_STARTED = re.compile(r"\bstarted background task ([^\s()]+)")


@dataclass(frozen=True, slots=True)
class EvictionResult:
    """One deterministic replacement view and its accounting."""

    messages: list[Message]
    items_evicted: int
    tokens_before: int
    tokens_after: int
    reached_target: bool
    source_seqs: tuple[int, ...] = field(default=(), compare=False)


def normalize_evicted_tool_result(message: Message) -> Message:
    """Drop legacy display-only copies from a persisted eviction receipt."""
    result = message.tool_result
    if (
        result is None
        or not message.metadata.get("context_evicted")
        or "eviction_content_digest" not in message.metadata
    ):
        return message
    return Message(
        message.role,
        tool_result=ToolResult(
            result.tool_call_id,
            result.content,
            is_error=result.is_error,
            content_blocks=result.content_blocks,
            is_canceled=result.is_canceled,
        ),
        metadata=message.metadata,
    )


@dataclass(frozen=True, slots=True)
class _EvictionEligibility:
    """The single old-versus-protected classification for one eviction pass."""

    evictable_source_seqs: frozenset[int]

    def allows(self, source_seq: int) -> bool:
        return source_seq in self.evictable_source_seqs


def evict_messages(
    records: Sequence[tuple[int, Message]],
    *,
    fixed_tokens: int,
    target_tokens: int,
    token_counter: Callable[[Message], int] | None = None,
    unconsumed_source_seqs: Collection[int] = (),
    source_messages: Mapping[int, Message] | None = None,
) -> EvictionResult:
    return _evict_deterministic(
        records,
        fixed_tokens=fixed_tokens,
        target_tokens=target_tokens,
        token_counter=token_counter or estimated_tokens,
        unconsumed_source_seqs=unconsumed_source_seqs,
        source_messages=source_messages,
    )


def _evict_deterministic(
    records: Sequence[tuple[int, Message]],
    *,
    fixed_tokens: int,
    target_tokens: int,
    token_counter: Callable[[Message], int] = estimated_tokens,
    unconsumed_source_seqs: Collection[int] = (),
    source_messages: Mapping[int, Message] | None = None,
) -> EvictionResult:
    """Replace old re-derivable results with bounded semantic digests.

    ``unconsumed_source_seqs`` identifies tool results and notifications stored
    after the latest persisted assistant response. The module protects their
    required call records and adds its other workflow protections once, before
    any transformation.
    """

    token_cache: dict[int, tuple[Message, int]] = {}
    base_token_counter = token_counter

    def cached_token_counter(message: Message) -> int:
        key = id(message)
        cached = token_cache.get(key)
        if cached is not None and cached[0] is message:
            return cached[1]
        count = base_token_counter(message)
        token_cache[key] = (message, count)
        return count

    token_counter = cached_token_counter
    messages = [message for _, message in records]
    message_tokens = [token_counter(message) for message in messages]
    before = fixed_tokens + sum(message_tokens)
    records_mutated = False
    changed: set[int] = set()
    eligibility = _eviction_eligibility(records, unconsumed_source_seqs)
    if source_messages is not None:
        records, regenerated = _evict_persisted_records(
            records, source_messages, token_counter, eligibility
        )
        if regenerated:
            messages = [message for _, message in records]
            changed.update(regenerated)
            records_mutated = True
    from .range_receipts import range_receipt_candidate

    range_candidate = range_receipt_candidate(
        records,
        allows=eligibility.allows,
        is_smaller=lambda originals, candidates: _strictly_smaller(
            sum(token_counter(message) for _, message in originals),
            sum(map(token_counter, candidates)),
        ),
    )
    if range_candidate.coalesced_source_seqs:
        records = range_candidate.records
        messages = [message for _, message in records]
        changed.update(range_candidate.coalesced_source_seqs)
        eligibility = _eviction_eligibility(records, unconsumed_source_seqs)
        records_mutated = True

    calls = _tool_calls(messages)
    call_indexes = _call_indexes(messages)
    if records_mutated:
        message_tokens = [token_counter(message) for message in messages]
    running_total = fixed_tokens + sum(message_tokens)

    def replace_many(replacements: Sequence[tuple[int, Message]]) -> bool:
        nonlocal running_total
        indexes = [index for index, _ in replacements]
        candidates = [replacement for _, replacement in replacements]
        replacement_tokens = [token_counter(message) for message in candidates]
        original_tokens = sum(message_tokens[index] for index in indexes)
        replacement_total = sum(replacement_tokens)
        if not _strictly_smaller(original_tokens, replacement_total):
            return False
        running_total += replacement_total - original_tokens
        for index, replacement, replacement_count in zip(
            indexes, candidates, replacement_tokens, strict=True
        ):
            message_tokens[index] = replacement_count
            messages[index] = replacement
            changed.add(records[index][0])
        return True

    def replace(index: int, replacement: Message) -> bool:
        nonlocal running_total
        replacement_count = token_counter(replacement)
        original_count = message_tokens[index]
        if not _strictly_smaller(original_count, replacement_count):
            return False
        running_total += replacement_count - original_count
        message_tokens[index] = replacement_count
        messages[index] = replacement
        changed.add(records[index][0])
        return True

    def target_reached() -> bool:
        return running_total <= target_tokens

    def finish(reached: bool) -> EvictionResult:
        return _result(records, messages, changed, before, running_total, reached)

    for index, (seq, _) in enumerate(records):
        message = messages[index]
        if (
            not eligibility.allows(seq)
            or message.metadata.get("context_evicted")
            or not any(isinstance(block, ToolUseContent) for block in message.content)
        ):
            continue
        replace(index, _tool_call_receipt(message, seq))
        if target_reached():
            return finish(True)

    read_counts = _collapse_repeated_reads(
        records,
        messages,
        calls,
        call_indexes,
        changed,
        eligibility,
        replace_many,
    )

    def digest_results(*, failed: bool) -> EvictionResult | None:
        for index, (seq, _) in enumerate(records):
            message = messages[index]
            result = message.tool_result
            call = calls.get(result.tool_call_id) if result is not None else None
            if (
                not eligibility.allows(seq)
                or result is None
                or call is None
                or call.name not in _REDERIVABLE_TOOLS
                or bool(result.is_error or result.is_canceled) is not failed
                or message.metadata.get("context_evicted")
            ):
                continue
            path = _read_path(call)
            content_digest = _content_digest(result.content)
            count = read_counts.get((path, content_digest), 1) if read_counts else 1
            replace(
                index,
                _digest_result(
                    message,
                    call,
                    seq,
                    read_count=count,
                    content_digest=content_digest,
                ),
            )
            if target_reached():
                return finish(True)
        return None

    reached = digest_results(failed=False)
    if reached is not None:
        return reached

    for index, (seq, _) in enumerate(records):
        message = messages[index]
        if (
            not eligibility.allows(seq)
            or message.role is not MessageRole.ASSISTANT
            or not any(
                isinstance(block, (ThinkingContent, RedactedThinkingContent))
                for block in message.content
            )
        ):
            continue
        content = [
            block
            for block in message.content
            if not isinstance(block, (ThinkingContent, RedactedThinkingContent))
        ]
        replacement = (
            _assistant_receipt(seq, REASONING_KIND, role=message.role)
            if not content and message.tool_result is None
            else Message(
                message.role,
                [*content, TextContent(reasoning_marker(seq))],
                tool_result=message.tool_result,
                metadata={"context_evicted": True, "source_seq": seq},
            )
        )
        replace(index, replacement)
        if target_reached():
            return finish(True)

    for index, (seq, _) in enumerate(records):
        message = messages[index]
        if (
            not eligibility.allows(seq)
            or message.role is not MessageRole.ASSISTANT
            or message.tool_result is not None
            or any(isinstance(block, ToolUseContent) for block in message.content)
            or message.metadata.get("context_evicted")
        ):
            continue
        replace(index, _assistant_receipt(seq, "assistant text"))
        if target_reached():
            return finish(True)

    reached = digest_results(failed=True)
    if reached is not None:
        return reached

    for index, (seq, _) in enumerate(records):
        message = messages[index]
        if not eligibility.allows(seq) or not _is_notification_message(message):
            continue
        replace(index, _notification_receipt(message, seq))
        if target_reached():
            return finish(True)

    for index, (seq, _) in enumerate(records):
        message = messages[index]
        result = message.tool_result
        call = calls.get(result.tool_call_id) if result is not None else None
        if (
            not eligibility.allows(seq)
            or result is None
            or call is None
            or message.metadata.get("context_evicted")
            or call.name not in {"agent", "agent_output", "task_output"}
        ):
            continue
        replace(index, _orchestration_result_receipt(message, call, seq))
        if target_reached():
            return finish(True)

    for index, (seq, _) in enumerate(records):
        message = messages[index]
        result = message.tool_result
        call = calls.get(result.tool_call_id) if result is not None else None
        if (
            not eligibility.allows(seq)
            or result is None
            or call is None
            or message.metadata.get("context_evicted")
            or call.name not in {"inbox", "project", "recall_history", "run_background"}
        ):
            continue
        replacement = _workflow_result_receipt(message, call, seq)
        replace(index, replacement)
        if target_reached():
            return finish(True)

    for index, (seq, _) in enumerate(records):
        message = messages[index]
        result = message.tool_result
        call = calls.get(result.tool_call_id) if result is not None else None
        if (
            not eligibility.allows(seq)
            or result is None
            or call is None
            or message.metadata.get("context_evicted")
        ):
            continue
        replace(index, _generic_result_receipt(message, call, seq))
        if target_reached():
            return finish(True)

    if source_messages is not None:
        # Normal per-row eviction can finish a group that persisted regeneration
        # intentionally retained; give the range pass the updated receipt rows.
        records = list(zip((seq for seq, _ in records), messages, strict=True))
        range_candidate = range_receipt_candidate(
            records,
            allows=eligibility.allows,
            is_smaller=lambda originals, candidates: _strictly_smaller(
                sum(token_counter(message) for _, message in originals),
                sum(map(token_counter, candidates)),
            ),
            )
        if range_candidate.coalesced_source_seqs:
            records = range_candidate.records
            messages = [message for _, message in records]
            changed.update(range_candidate.coalesced_source_seqs)
            running_total = fixed_tokens + sum(map(token_counter, messages))

    if source_messages is not None and running_total > target_tokens:
        # The global fold is only a fallback after ordinary eviction remains over target.
        from .range_receipts import range_receipt_candidate

        records = list(zip((seq for seq, _ in records), messages, strict=True))
        ready_source_seqs = set()
        coarse_candidate = range_receipt_candidate(
            records,
            allows=lambda seq: eligibility.allows(seq) and seq not in ready_source_seqs,
            coarse=True,
            is_smaller=lambda originals, candidates: _strictly_smaller(
                sum(token_counter(message) for _, message in originals),
                sum(map(token_counter, candidates)),
            ),
            )
        if coarse_candidate.coalesced_source_seqs:
            records = coarse_candidate.records
            messages = [message for _, message in records]
            changed.update(coarse_candidate.coalesced_source_seqs)
            running_total = fixed_tokens + sum(map(token_counter, messages))

    if source_messages is not None and running_total > target_tokens:
        records = list(zip((seq for seq, _ in records), messages, strict=True))
        folded, folded_seqs = fold_consumed_tool_exchanges(
            records,
            allows=eligibility.allows,
            token_counter=token_counter,
            target_tokens=max(0, target_tokens - fixed_tokens),
        )
        if folded_seqs:
            records = folded
            messages = [message for _, message in records]
            changed.update(folded_seqs)
            running_total = fixed_tokens + sum(map(token_counter, messages))

    return finish(target_reached())


def _evict_persisted_records(
    records: Sequence[tuple[int, Message]],
    source_messages: Mapping[int, Message],
    token_counter: Callable[[Message], int],
    eligibility: _EvictionEligibility,
) -> tuple[list[tuple[int, Message]], set[int]]:
    """Evict eligible persisted rows again from their active-branch sources."""
    from . import receipt_constructors as rc
    from .range_receipts import _is_receipt_kind

    source_calls = _tool_calls(source_messages.values())

    def current_receipt(seq: int, message: Message) -> bool:
        marker = message.metadata.get(rc.RECEIPT_KIND_METADATA)
        result = message.tool_result
        tool_name = None
        if result is not None and (call := source_calls.get(result.tool_call_id)):
            tool_name = call.name
        return (
            isinstance(marker, str)
            and marker != "range"
            and _is_receipt_kind(message, seq, marker, tool_name=tool_name)
        )

    source_records = [
        (seq, message if current_receipt(seq, message) else source_messages[seq])
        for seq, message in records
        if seq in source_messages and not message.metadata.get("eviction_range")
    ]
    if not source_records:
        return list(records), set()
    protected = {seq for seq, _ in records if not eligibility.allows(seq)}
    generated = evict_messages(
        source_records,
        fixed_tokens=0,
        target_tokens=0,
        token_counter=token_counter,
        unconsumed_source_seqs=protected,
    )
    generated_by_seq = dict(zip(generated.source_seqs, generated.messages, strict=True))
    output = list(records)
    regenerated: set[int] = set()
    for index, (seq, message) in enumerate(records):
        if eligibility.allows(seq) and not message.metadata.get(
            rc.RECEIPT_KIND_METADATA
        ) and (replacement := rc._persisted_reasoning_receipt(message, seq, token_counter)):
            output[index] = (seq, replacement)
            regenerated.add(seq)
    result_indexes: dict[str, list[int]] = defaultdict(list)
    for index, (_, message) in enumerate(records):
        if message.tool_result is not None:
            result_indexes[message.tool_result.tool_call_id].append(index)
    def is_current(index: int) -> bool:
        return current_receipt(*output[index])

    def can_regenerate(index: int) -> bool:
        seq, message = output[index]
        replacement = generated_by_seq.get(seq)
        return (
            eligibility.allows(seq)
            and not message.metadata.get("eviction_view_invalid")
            and not is_current(index)
            and replacement is not None
            and replacement.metadata.get(RECEIPT_KIND_METADATA)
        )
    blocked: set[int] = set()
    for call_index, (seq, message) in enumerate(records):
        call_ids = [
            block.tool_call.id
            for block in message.content
            if isinstance(block, ToolUseContent)
        ]
        if not call_ids:
            continue
        indexes = [call_index]
        for call_id in call_ids:
            indexes.extend(result_indexes.get(call_id, ()))
        # Keep every member out of the per-row fallback. Upgrade stale members
        # only when the complete exchange is current or source-regenerable.
        blocked.update(indexes)
        if not any(can_regenerate(index) for index in indexes) or not all(
            is_current(index) or can_regenerate(index) for index in indexes
        ):
            continue
        original_tokens = sum(token_counter(output[index][1]) for index in indexes)
        replacement_tokens = sum(
            token_counter(
                generated_by_seq[output[index][0]]
                if can_regenerate(index)
                else output[index][1]
            )
            for index in indexes
        )
        if _strictly_smaller(original_tokens, replacement_tokens):
            for index in indexes:
                if not can_regenerate(index):
                    continue
                source_seq = records[index][0]
                output[index] = (source_seq, generated_by_seq[source_seq])
                regenerated.add(source_seq)
    for index, (seq, message) in enumerate(records):
        if index in blocked:
            continue
        if can_regenerate(index):
            replacement = generated_by_seq[seq]
            if _strictly_smaller(token_counter(message), token_counter(replacement)):
                output[index] = (seq, replacement)
                regenerated.add(seq)
    return output, regenerated


def valid_eviction_view(
    entry: ConversationEntry, active_source_seqs: Collection[int]
) -> bool:
    """Accept only ordered source rows from earlier on the active branch."""

    view = entry.data.get("view")
    if not isinstance(view, list) or not all(
        isinstance(item, Mapping) for item in view
    ):
        return False
    seqs = [item.get("seq") for item in view]
    if not (
        all(type(seq) is int for seq in seqs)
        and seqs == sorted(set(seqs))
        and all(
            entry.data["source_seq_start"] <= seq <= entry.data["source_seq_end"]
            and seq in active_source_seqs
            and seq < entry.seq
            for seq in seqs
        )
    ):
        return False
    tool_call_ids: set[str] = set()
    orphan_result = False
    for item in view:
        message_data = item.get("message")
        if not isinstance(message_data, Mapping):
            return False
        if message_data.get("role") == MessageRole.ASSISTANT.value:
            content = message_data.get("content", [])
            if isinstance(content, list):
                tool_call_ids.update(
                    block["tool_call"]["id"]
                    for block in content
                    if isinstance(block, Mapping)
                    and block.get("type") == "tool_use"
                    and isinstance(block.get("tool_call"), Mapping)
                    and isinstance(block["tool_call"].get("id"), str)
                )
        elif message_data.get("role") == MessageRole.TOOL_RESULT.value:
            result = message_data.get("tool_result")
            if (
                isinstance(result, Mapping)
                and result.get("tool_call_id") not in tool_call_ids
            ):
                orphan_result = True
    return not orphan_result


def invalid_eviction_markers(
    markers: Sequence[ConversationEntry], active_source_seqs: Collection[int]
) -> tuple[list[ConversationEntry], list[ConversationEntry]]:
    """Separate invalid views from valid views with invalid fact floors."""

    invalid_floors = [
        marker
        for marker in markers
        if valid_eviction_view(marker, active_source_seqs)
        and marker.data.get("fact_floor") is not None
        and not validate_fact_floor(marker.data["fact_floor"])
    ]
    invalid = [
        marker
        for marker in markers
        if not valid_eviction_view(marker, active_source_seqs)
        or marker in invalid_floors
    ]
    return invalid, invalid_floors


def eviction_view(
    records: Sequence[tuple[int, Message]], result: EvictionResult
) -> list[dict[str, object]]:
    """Serialize an eviction result for durable replay."""

    source_seqs = result.source_seqs or tuple(seq for seq, _ in records)
    return [
        {"seq": seq, "message": message.to_dict()}
        for seq, message in zip(source_seqs, result.messages, strict=True)
    ]


def active_compacted_ranges(
    entries: Sequence[ConversationEntry],
) -> list[tuple[int, int]]:
    """Return effective hidden ranges for an already-active branch."""

    markers = [entry for entry in entries if entry.type == "compaction"]
    superseded = {
        marker_id for marker in markers for marker_id in marker.data.get("replaces", [])
    }
    return [
        (marker.data["source_seq_start"], marker.data["source_seq_end"])
        for marker in markers
        if marker.id not in superseded
    ]


def recall_history(
    store: ConversationStore,
    *,
    query: str | None = None,
    seq_start: int | None = None,
    seq_end: int | None = None,
    offset: int = 0,
    max_chars: int = RECALL_DEFAULT_MAX_CHARS,
) -> str:
    """Read exact hidden messages from the active branch without mutation."""

    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    max_chars = min(max_chars, RECALL_HARD_MAX_CHARS)
    branch = tuple(store.stream_rows(store.branch_refs()))
    ranges = active_compacted_ranges(branch)
    hidden = [
        entry
        for entry in branch
        if entry.type == "message" and _covered(entry.seq, ranges)
    ]
    if seq_start is not None or seq_end is not None:
        if type(seq_start) is not int or type(seq_end) is not int:
            raise ValueError("seq_start and seq_end must be provided together")
        if seq_start < 1 or seq_end < seq_start:
            raise ValueError("invalid sequence range")
        selected = [entry for entry in hidden if seq_start <= entry.seq <= seq_end]
        if not selected:
            return RECALL_NO_RANGE_MATCH
        return _render_range(
            selected,
            offset=offset,
            max_chars=max_chars,
            requested_start=seq_start,
            requested_end=seq_end,
        )
    if query is None or not query.strip():
        raise ValueError("provide query or both seq_start and seq_end")
    folded = query.casefold().strip()
    tokens = re.findall(r"\w+", folded)
    matches: list[tuple[int, int, str]] = []
    for entry in hidden:
        rendered = _render_entry(entry)
        # Search the unescaped text so non-ASCII queries (CJK, emoji, accents)
        # match; the returned snippet keeps the stable escaped rendering.
        searchable = _searchable_entry(entry).casefold()
        score = (10 if folded in searchable else 0) + sum(
            searchable.count(token) for token in tokens
        )
        if score:
            snippet = rendered if len(rendered) <= 400 else f"{rendered[:397]}..."
            matches.append((score, entry.seq, snippet))
    matches.sort(key=lambda item: (-item[0], item[1]))
    body = "\n".join(item[2] for item in matches[:20])
    if not body:
        body = RECALL_NO_QUERY_MATCH
    return _bounded_with_hint(body, max_chars, "refine the query for more matches")


def _eviction_eligibility(
    records: Sequence[tuple[int, Message]],
    unconsumed_source_seqs: Collection[int],
) -> _EvictionEligibility:
    """Classify all records once so transformations cannot infer consumption."""

    protected = {
        seq for seq, message in records if message.metadata.get("eviction_view_invalid")
    }
    protected.update(unconsumed_source_seqs)
    unconsumed_result_ids = {
        result.tool_call_id
        for seq, message in records
        if seq in protected and (result := message.tool_result) is not None
    }
    completed_call_ids = {
        result.tool_call_id
        for _, message in records
        if (result := message.tool_result) is not None
    }
    notification_seqs: list[int] = []
    bash_call_seqs: list[int] = []
    for seq, message in records:
        if _is_notification_message(message):
            notification_seqs.append(seq)
        for block in _tool_uses(message):
            call = block.tool_call
            if call.id in unconsumed_result_ids:
                protected.add(seq)
            if call.name == "agent" and call.id not in completed_call_ids:
                protected.add(seq)
            if call.name == "bash":
                bash_call_seqs.append(seq)
    protected.update(notification_seqs[-NOTIFICATION_TAIL:])
    protected.update(bash_call_seqs[-BASH_CALL_TAIL:])
    return _EvictionEligibility(
        frozenset(seq for seq, _ in records if seq not in protected)
    )


def _collapse_repeated_reads(
    records: Sequence[tuple[int, Message]],
    messages: list[Message],
    calls: Mapping[str, ToolCall],
    call_indexes: Mapping[str, int],
    changed: set[int],
    eligibility: _EvictionEligibility,
    replace_many: Callable[[Sequence[tuple[int, Message]]], bool] | None = None,
) -> dict[tuple[str | None, str], int]:
    groups: dict[tuple[str, str], list[tuple[int, str, int]]] = defaultdict(list)
    for result_index, (seq, message) in enumerate(records):
        result = message.tool_result
        call = calls.get(result.tool_call_id) if result is not None else None
        path = _read_path(call)
        if (
            not eligibility.allows(seq)
            or call is None
            or call.name != "read"
            or result is None
            or path is None
        ):
            continue
        digest = str(
            message.metadata.get("eviction_content_digest")
            or _content_digest(result.content)
        )
        groups[(path, digest)].append((result_index, result.tool_call_id, seq))

    counts: dict[tuple[str | None, str], int] = {}
    for (path, digest), occurrences in groups.items():
        newest = occurrences[-1]
        collapsed_count = 1
        for result_index, call_id, seq in occurrences[:-1]:
            call_index = call_indexes.get(call_id)
            if (
                call_index is None
                or not eligibility.allows(records[call_index][0])
                or len(_tool_uses(messages[call_index])) != 1
            ):
                continue
            replacements = (
                (
                    call_index,
                    _collapsed_assistant_receipt(
                        records[call_index][0], newest[2], older_read=True
                    ),
                ),
                (
                    result_index,
                    _collapsed_assistant_receipt(seq, newest[2], older_read=False),
                ),
            )
            if replace_many is not None:
                collapsed_count += int(replace_many(replacements))
            else:
                for replacement_index, replacement in replacements:
                    messages[replacement_index] = replacement
                    changed.add(replacement_index)
                collapsed_count += 1
        counts[(path, digest)] = collapsed_count
    return counts


def _digest_result(
    message: Message,
    call: ToolCall,
    seq: int,
    *,
    read_count: int,
    content_digest: str | None = None,
) -> Message:
    result = message.tool_result
    if result is None:
        return message
    if call.name == "read":
        digest = _read_digest(call, result.content, read_count)
    elif call.name == "bash":
        digest = _bash_digest(call, result)
    else:
        digest = _search_digest(call, result.content)
    return _semantic_result_receipt(
        role=message.role,
        tool_name=call.name,
        tool_call_id=result.tool_call_id,
        seq=seq,
        digest=digest,
        content_digest=(
            content_digest
            if content_digest is not None
            else _content_digest(result.content)
        ),
        is_error=result.is_error,
        is_canceled=result.is_canceled,
        metadata=message.metadata,
    )


def _orchestration_result_receipt(
    message: Message, call: ToolCall, seq: int
) -> Message:
    result = message.tool_result
    if result is None:
        return message
    structured = result.structured_content or {}
    status = structured.get("status")
    if not isinstance(status, str):
        status = (
            "canceled"
            if result.is_canceled
            else "error"
            if result.is_error
            else "success"
        )
    payload: dict[str, object] = {
        "tool": call.name,
        "call": result.tool_call_id,
        "status": _one_line(status),
    }
    for key in ("child_instance_id", "task_id", "handle"):
        value = structured.get(key, call.arguments.get(key))
        if compact := _one_line(value):
            payload[key] = compact
    description = structured.get("description", call.arguments.get("description"))
    if compact_description := _one_line(description):
        payload["description"] = compact_description
    payload.update(
        original_chars=len(result.content),
        sha256=_content_digest(result.content)[:16],
    )
    return _structured_result_receipt(
        role=message.role,
        receipt_kind="orchestration",
        tool_name=call.name,
        tool_call_id=result.tool_call_id,
        seq=seq,
        payload=payload,
        content_digest=_content_digest(result.content),
        is_error=result.is_error,
        is_canceled=result.is_canceled,
        metadata=message.metadata,
    )


def _workflow_result_receipt(message: Message, call: ToolCall, seq: int) -> Message:
    result = message.tool_result
    if result is None:
        return message
    structured = result.structured_content or {}
    if call.name == "inbox":
        payload = _inbox_receipt_payload(call, structured)
    elif call.name == "project":
        payload = _project_receipt_payload(call, structured)
    elif call.name == "recall_history":
        payload = _recall_receipt_payload(call, result.content)
    else:
        payload = _background_receipt_payload(call, structured, result)
    return _structured_result_receipt(
        role=message.role,
        receipt_kind="workflow",
        tool_name=call.name,
        tool_call_id=result.tool_call_id,
        seq=seq,
        payload=payload,
        content_digest=_content_digest(result.content),
        is_error=result.is_error,
        is_canceled=result.is_canceled,
        metadata=message.metadata,
    )


def _inbox_receipt_payload(
    call: ToolCall, structured: Mapping[str, object]
) -> dict[str, object]:
    action = _one_line(call.arguments.get("action")) or "unknown"
    payload: dict[str, object] = {"action": action}
    if action == "send":
        if target := _one_line(call.arguments.get("project")):
            payload["target_project"] = target
        if message_id := _one_line(structured.get("id")):
            payload["id"] = message_id
        return payload
    if action == "projects":
        raw_projects = structured.get("projects")
        projects = (
            [item for item in raw_projects if isinstance(item, Mapping)]
            if isinstance(raw_projects, list)
            else []
        )
        payload["projects"] = [
            {
                key: compact
                for key in ("id", "name", "scope")
                if (compact := _one_line(project.get(key)))
            }
            for project in projects[:WORKFLOW_MESSAGE_LIMIT]
        ]
        if len(projects) > WORKFLOW_MESSAGE_LIMIT:
            payload["omitted_projects"] = len(projects) - WORKFLOW_MESSAGE_LIMIT
        return payload

    raw_message = structured.get("message")
    raw_messages = structured.get("messages")
    if isinstance(raw_message, Mapping):
        messages: list[Mapping[str, object]] = [raw_message]
    elif isinstance(raw_messages, list):
        messages = [item for item in raw_messages if isinstance(item, Mapping)]
    else:
        messages = []
    if (
        not messages
        and action in {"claim", "done"}
        and (message_id := _one_line(call.arguments.get("id")))
    ):
        messages = [{"id": message_id}]
    summaries: list[dict[str, object]] = []
    default_status = _one_line(structured.get("status"))
    for raw in messages[:WORKFLOW_MESSAGE_LIMIT]:
        status = _one_line(raw.get("status")) or (
            "done"
            if raw.get("done_at") is not None or action == "done"
            else "claimed"
            if raw.get("claimer_session") is not None or action == "claim"
            else default_status or "new"
        )
        summary: dict[str, object] = {
            "id": _one_line(raw.get("id")),
            "kind": _one_line(raw.get("kind")),
            "title": _one_line(raw.get("title"), limit=80),
            "status": status,
            "claimed": status in {"claimed", "done"}
            or raw.get("claimer_session") is not None,
            "done": status == "done" or raw.get("done_at") is not None,
        }
        sender = raw.get("from")
        if isinstance(sender, Mapping):
            if project := _one_line(sender.get("project")):
                summary["from_project"] = project
            if session := _one_line(sender.get("session")):
                summary["from_session"] = session
        if outcome := _one_line(raw.get("outcome"), limit=120):
            summary["outcome"] = outcome
        summaries.append(summary)
    payload["messages"] = summaries
    if len(messages) > WORKFLOW_MESSAGE_LIMIT:
        payload["omitted_messages"] = len(messages) - WORKFLOW_MESSAGE_LIMIT
    return payload


def _project_receipt_payload(
    call: ToolCall, structured: Mapping[str, object]
) -> dict[str, object]:
    payload: dict[str, object] = {
        "action": _one_line(call.arguments.get("action")) or "inspect"
    }
    project = structured.get("project")
    if isinstance(project, Mapping):
        if project_id := _one_line(project.get("project_id")):
            payload["project_id"] = project_id
        if name := _one_line(project.get("name")):
            payload["project_name"] = name
    sections = sorted(key for key in structured if key != "project")
    payload["sections"] = sections
    memory = structured.get("memory")
    if isinstance(memory, Mapping):
        payload["files"] = sorted(_one_line(name) for name in memory)[:16]
    return payload


def _recall_receipt_payload(call: ToolCall, content: str) -> dict[str, object]:
    arguments = call.arguments
    payload: dict[str, object] = {
        "action": "query" if arguments.get("query") is not None else "range",
        "result_chars": len(content),
    }
    for key in ("seq_start", "seq_end", "offset", "max_chars"):
        value = arguments.get(key)
        if type(value) is int:
            payload[key] = value
    if query := _one_line(arguments.get("query")):
        payload["query"] = query
    return payload


def _background_receipt_payload(
    call: ToolCall, structured: Mapping[str, object], result: ToolResult
) -> dict[str, object]:
    running = structured.get("running")
    status = (
        "canceled"
        if result.is_canceled
        else "error"
        if result.is_error
        else "running"
        if running is True
        else "started"
    )
    payload: dict[str, object] = {
        "command": _one_line(call.arguments.get("command"), limit=120),
        "status": status,
    }
    task_id = _one_line(structured.get("task_id"))
    if not task_id:
        match = _BG_TASK_STARTED.search(result.content)
        task_id = _one_line(match.group(1)) if match is not None else ""
    if task_id:
        payload["task_id"] = task_id
    return payload


def _is_notification_message(message: Message) -> bool:
    return message.metadata.get("zeta_event") == "agent_notifications" and isinstance(
        message.metadata.get("notifications"), list
    )


def _notification_receipt(message: Message, seq: int) -> Message:
    notifications = message.metadata["notifications"]
    summaries: list[dict[str, object]] = []
    for raw in notifications:
        if not isinstance(raw, Mapping):
            continue
        summary: dict[str, object] = {
            "kind": _one_line(raw.get("kind", "agent_completion"))
        }
        for key in (
            "child_instance_id",
            "task_id",
            "status",
            "report_status",
            "head_sha",
            "verdict",
        ):
            if compact := _one_line(raw.get(key)):
                summary[key] = compact
        finish_summary = raw.get("summary")
        if isinstance(finish_summary, str):
            compact_summary = " ".join(finish_summary.split())
            if len(compact_summary) <= 160:
                summary["summary"] = compact_summary
            else:
                summary["summary_sha256"] = _content_digest(finish_summary)[:16]
        exit_code = raw.get("exit_code")
        if type(exit_code) is int:
            summary["exit_code"] = exit_code
        description = raw.get("description", raw.get("headline", raw.get("command")))
        if compact_description := _one_line(description):
            summary["description"] = compact_description
        summaries.append(summary)
    encoded = json.dumps(message.to_dict(), sort_keys=True, separators=(",", ":"))
    content_digest = _content_digest(encoded)
    payload = {
        "notifications": summaries,
        "original_chars": len(encoded),
        "sha256": content_digest[:16],
    }
    return _notification_receipt_from_fields(
        role=message.role,
        seq=seq,
        payload=payload,
        content_digest=content_digest,
    )


def _read_digest(call: ToolCall, content: str, read_count: int) -> str:
    path = _read_path(call) or "unknown path"
    lines = content.splitlines()
    selected = _selected_lines(lines, content=content)
    count = f"; read {read_count} times" if read_count > 1 else ""
    excerpt = " | ".join(selected) or "(empty file)"
    return f"read {path}; {len(lines)} lines{count}; {excerpt}"


def _bash_digest(call: ToolCall, result: ToolResult) -> str:
    command = str(call.arguments.get("command", call.arguments.get("cmd", "")))
    content = result.content
    lines = content.splitlines()
    lower = content.lower()
    errors: list[str] = []
    if "error" in lower or "fatal" in lower or "failed" in lower:
        for line in lines:
            if _ERROR_LINE.search(line):
                errors.append(line)
                if len(errors) >= 3:
                    break
    excerpt = (
        " | ".join(
            _unique(
                [*errors, *_selected_lines(lines, content=content, lower=lower), *lines[-4:]]
            )
        )
        or "(no output)"
    )
    status = "error" if result.is_error or result.is_canceled else "success"
    return f"command={command[:120]!r}; status={status}; tail={excerpt}"


def _search_digest(call: ToolCall, content: str) -> str:
    subject = ", ".join(
        f"{key}={value}"
        for key, value in sorted(call.arguments.items())
        if key in {"query", "path", "glob", "pattern", "url"}
    )
    lines = content.splitlines()
    excerpt = " | ".join(_selected_lines(lines, content=content)) or "(no matches)"
    return f"{subject or 'result'}; {len(lines)} lines; {excerpt}"


def _has_load_bearing_candidate(content: str, lower: str | None = None) -> bool:
    if "#" in content and _LOAD_BEARING_HEADER.search(content):
        return True
    low = content.lower() if lower is None else lower
    return any(keyword in low for keyword in _LOAD_BEARING_KEYWORDS)


def _selected_lines(
    lines: Sequence[str], *, content: str | None = None, lower: str | None = None
) -> list[str]:
    if content is not None and not _has_load_bearing_candidate(content, lower):
        important: list[str] = []
    else:
        important = [line.strip() for line in lines if _LOAD_BEARING.search(line)]
    edges = [line.strip() for line in [*lines[:2], *lines[-2:]] if line.strip()]
    return _unique([*important, *edges])


def _strictly_smaller(original_tokens: int, candidate_tokens: int) -> bool:
    return candidate_tokens < original_tokens


def _result(
    records: Sequence[tuple[int, Message]],
    messages: list[Message],
    changed: set[int],
    before: int,
    after: int,
    reached: bool,
) -> EvictionResult:
    return EvictionResult(
        messages,
        len(changed),
        before,
        after,
        reached,
        tuple(seq for seq, _ in records),
    )


def _tool_calls(messages: Sequence[Message]) -> dict[str, ToolCall]:
    return {
        block.tool_call.id: block.tool_call
        for message in messages
        for block in message.content
        if isinstance(block, ToolUseContent)
    }


def _call_indexes(messages: Sequence[Message]) -> dict[str, int]:
    return {
        block.tool_call.id: index
        for index, message in enumerate(messages)
        for block in message.content
        if isinstance(block, ToolUseContent)
    }


def _tool_uses(message: Message) -> list[ToolUseContent]:
    return [block for block in message.content if isinstance(block, ToolUseContent)]


def _read_path(call: ToolCall | None) -> str | None:
    if call is None:
        return None
    path = call.arguments.get("path")
    return path if isinstance(path, str) and path else None


def _content_digest(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _covered(seq: int, ranges: Iterable[tuple[int, int]]) -> bool:
    return any(start <= seq <= end for start, end in ranges)


def _render_entry(entry: ConversationEntry) -> str:
    message = Message.from_dict(entry.data["message"])
    encoded = json.dumps(message.to_dict(), sort_keys=True, separators=(",", ":"))
    return f"seq {entry.seq}: {encoded}"


def _searchable_entry(entry: ConversationEntry) -> str:
    message = Message.from_dict(entry.data["message"])
    return json.dumps(
        message.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _render_range(
    entries: Sequence[ConversationEntry],
    *,
    offset: int,
    max_chars: int,
    requested_start: int,
    requested_end: int,
) -> str:
    rendered = "\n".join(_render_entry(entry) for entry in entries)
    if offset >= len(rendered):
        return "[end of range]"
    content = rendered[offset : offset + max_chars]
    next_offset = offset + len(content)
    if next_offset == len(rendered):
        return f"{content}\n[end of range]"
    return (
        f"{content}\n[truncated; continue with seq_start={requested_start}, "
        f"seq_end={requested_end}, offset={next_offset}]"
    )


def _bounded_with_hint(value: str, max_chars: int, hint: str) -> str:
    if len(value) <= max_chars:
        return value
    suffix = f"\n[truncated; {hint}]"
    if len(suffix) >= max_chars:
        return suffix[:max_chars]
    return value[: max_chars - len(suffix)] + suffix
