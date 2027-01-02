"""Small input-time slash-command dispatcher."""

from __future__ import annotations

import copy
import os
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from ..model_input import ModelInputEnvelope
from ..models.catalog import ModelPricing, openai_model_metadata, openai_model_pricing
from ..protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEventType,
    TextContent,
)
from ..runtime.project_registry_state import ProjectRegistryState
from ..skills import SkillCatalog
from . import session_tree_budget as _budget
from .checkpoints import active_branch
from .commands.custom_commands import (
    CustomCommand,
    load_custom_commands,
)
from .commands.permissions import PermissionsInput, PermissionsResult, run_permissions
from .commands.slash_registry import (
    ServeSlash,
    SlashCommand,
    SlashCommandRegistry,
    SlashLock,
    SlashSurface,
    always,
    delegate,
    never,
)
from .commands.upgrade import register_upgrade
from .project_context import discover_project_root, project_instructions_command
from .store import ConversationEntry
from .store._rows import TranscriptRows, compaction_tokens_saved


class UsageCounterSource(Protocol):
    """Cumulative usage counters exposed by the context assembler."""

    uncached_input_tokens_this_session: int
    output_tokens_this_session: int
    cache_read_input_tokens_this_session: int
    cache_creation_input_tokens_this_session: int


@dataclass(frozen=True, slots=True)
class UsageSnapshot:
    """One completed turn's token usage."""

    turn: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    model: str | None = None
    estimated_cost_usd: float | None = None

    @property
    def cache_total(self) -> int:
        return (
            self.input_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )

    @property
    def cache_hit_rate(self) -> float | None:
        if self.cache_total == 0:
            return None
        return self.cache_read_input_tokens / self.cache_total * 100


class UsageTracker:
    """Keep bounded usage deltas at real turn boundaries."""

    def __init__(self, source: UsageCounterSource, provider: str | None = None) -> None:
        self.source = source
        self.provider = provider
        self._baseline = self._counters()
        self._cost_baseline = self._baseline
        self._history: deque[UsageSnapshot] = deque(maxlen=8)
        self._cost_by_model: dict[str, UsageSnapshot] = {}
        self._completed_turns = 0

    @property
    def history(self) -> tuple[UsageSnapshot, ...]:
        return tuple(self._history)

    @property
    def cost_by_model(self) -> tuple[UsageSnapshot, ...]:
        return tuple(self._cost_by_model.values())

    def record(self, event_type: StreamEventType, model: str) -> None:
        current = self._counters()
        self._record_cost_delta(current, model)
        if event_type is StreamEventType.COMPACTION_END:
            self._baseline = current
        elif event_type is StreamEventType.TURN_END:
            self._completed_turns += 1
            snapshot = usage_delta(
                current, self._baseline, self._completed_turns, model
            )
            self._history.append(snapshot)
            self._baseline = current

    def record_compaction(self, model: str) -> None:
        """Record direct compaction usage without adding a trend snapshot."""
        current = self._counters()
        self._record_cost_delta(current, model)
        self._baseline = current

    def _record_cost_delta(self, current: Mapping[str, int], model: str) -> None:
        snapshot = usage_delta(current, self._cost_baseline, 0, model)
        self._cost_baseline = dict(current)
        if snapshot.cache_total or snapshot.output_tokens:
            if self.provider is not None:
                snapshot = replace(
                    snapshot,
                    estimated_cost_usd=_snapshot_cost(self.provider, snapshot),
                )
            self._accumulate_cost(snapshot)
    def _accumulate_cost(self, snapshot: UsageSnapshot) -> None:
        if snapshot.model is None:
            return
        previous = self._cost_by_model.get(snapshot.model)
        if previous is None:
            self._cost_by_model[snapshot.model] = snapshot
            return
        self._cost_by_model[snapshot.model] = UsageSnapshot(
            turn=previous.turn,
            input_tokens=previous.input_tokens + snapshot.input_tokens,
            output_tokens=previous.output_tokens + snapshot.output_tokens,
            cache_read_input_tokens=(
                previous.cache_read_input_tokens + snapshot.cache_read_input_tokens
            ),
            cache_creation_input_tokens=(
                previous.cache_creation_input_tokens
                + snapshot.cache_creation_input_tokens
            ),
            model=snapshot.model,
            estimated_cost_usd=(
                previous.estimated_cost_usd + snapshot.estimated_cost_usd
                if previous.estimated_cost_usd is not None
                and snapshot.estimated_cost_usd is not None
                else None
            ),
        )
    def _counters(self) -> dict[str, int]:
        return {
            "input_tokens": self.source.uncached_input_tokens_this_session,
            "output_tokens": self.source.output_tokens_this_session,
            "cache_read_input_tokens": self.source.cache_read_input_tokens_this_session,
            "cache_creation_input_tokens": self.source.cache_creation_input_tokens_this_session,
        }


@dataclass(frozen=True, slots=True)
class CompactionSummary:
    """Display data for one durable compaction marker."""

    turn: int
    entries_folded: int
    tokens_saved: int


# Unknown models remain valid and show no cost estimate. Prices are standard
# USD per million tokens. Claude cache-write estimates use the 1-hour TTL;
# server-tool 5-minute writes may make the estimate slightly high.
UNPRICED_MODEL_IDS: dict[str, frozenset[str]] = {
    "claude": frozenset(),
    "codex": frozenset({"gpt-reserve"}),
    "ollama": frozenset({"qwen3:4b", "qwen3:4b-instruct"}),
}

MODEL_PRICES: dict[str, dict[str, ModelPricing | None]] = {
    "claude": {
        "claude-fable-5": ModelPricing(10.0, 50.0, 1.0, 20.0),
        "claude-haiku-4-5-20251001": ModelPricing(1.0, 5.0, 0.1, 2.0),
        "claude-opus-4-6": ModelPricing(5.0, 25.0, 0.5, 10.0),
        "claude-opus-4-5": ModelPricing(5.0, 25.0, 0.5, 10.0),
        "claude-opus-4-7": ModelPricing(5.0, 25.0, 0.5, 10.0),
        "claude-opus-4-8": ModelPricing(5.0, 25.0, 0.5, 10.0),
        "claude-opus-5": ModelPricing(5.0, 25.0, 0.5, 10.0),
        "claude-opus-5-5": ModelPricing(4.0, 20.0, 0.2, 8.0),
        "claude-sonnet-4-5-20250929": ModelPricing(3.0, 15.0, 0.3, 6.0),
        "claude-sonnet-4-6": ModelPricing(3.0, 15.0, 0.3, 6.0),
        "claude-sonnet-5": ModelPricing(2.0, 10.0, 0.2, 4.0),
        "claude-haiku-4-5": ModelPricing(1.0, 5.0, 0.1, 2.0),
    },
    "codex": {
        "codex-auto-review": ModelPricing(2.5, 15.0, 0.25, 0.0),
        "gpt-5.4-mini": ModelPricing(0.75, 4.5, 0.075, 0.0),
        "gpt-5.5": ModelPricing(5.0, 30.0, 0.5, 0.0),
        "gpt-5.6-sol": ModelPricing(4.0, 20.0, 0.4, 0.0),
        "gpt-5.6-terra": ModelPricing(2.0, 12.0, 0.2, 0.0),
        "gpt-5.6-luna": ModelPricing(0.2, 1.2, 0.02, 0.0),
        "gpt-5.4": ModelPricing(2.5, 15.0, 0.25, 0.0),
        "gpt-reserve": None,
    },
    "ollama": {"qwen3:4b": None, "qwen3:4b-instruct": None},
}

MODEL_CONTEXT_WINDOWS: dict[str, dict[str, int | None]] = {
    "claude": {
        "claude-fable-5": 1_000_000,
        "claude-haiku-4-5-20251001": 200_000,
        "claude-opus-4-5": 200_000,
        "claude-opus-4-6": 1_000_000,
        "claude-opus-4-7": 1_000_000,
        "claude-opus-4-8": 1_000_000,
        "claude-opus-5": 1_000_000,
        "claude-opus-5-5": 1_000_000,
        "claude-sonnet-4-5-20250929": 200_000,
        "claude-sonnet-4-6": 1_000_000,
        "claude-sonnet-5": 1_000_000,
        "claude-haiku-4-5": 200_000,
    },
    "codex": {
        "codex-auto-review": 1_050_000,
        "gpt-5.4-mini": 400_000,
        "gpt-5.5": 1_050_000,
        "gpt-5.6-sol": 1_050_000,
        "gpt-5.6-terra": 1_050_000,
        "gpt-5.6-luna": 1_050_000,
        "gpt-5.4": 1_050_000,
        "gpt-reserve": None,
    },
    "ollama": {"qwen3:4b": 40_960, "qwen3:4b-instruct": 32_768},
}

# Used when a model has no published window: remote providers retain the
# historical session default, while local Ollama models get a conservative cap.
DEFAULT_TOKEN_BUDGET = 200_000
DEFAULT_OLLAMA_TOKEN_BUDGET = 8_192

INIT_PROMPT = """Explore this repository with your existing tools. Inspect its build files, layout, test commands, and project conventions.

Write or improve AGENTS.md at the repository root. If AGENTS.md exists, read it first and improve or extend it. Do not overwrite useful guidance. If only CLAUDE.md exists, use it as source material and produce AGENTS.md.

Keep the file concise. Record useful commands, an architecture map, and project conventions. Do not add generic boilerplate. Zeta loads AGENTS.md files from the repository root through the current directory, with deeper nested files taking precedence. Place folder-specific guidance in nested AGENTS.md files when warranted."""


def context_window(provider: str, model: str) -> int | None:
    """Return a model's published context window, or None when unknown."""
    if provider == "openai":
        return openai_model_metadata(model).window
    return MODEL_CONTEXT_WINDOWS.get(provider, {}).get(model)


def budget_for_model(provider: str, model: str) -> int:
    """Return the compaction budget to use for one model."""
    window = context_window(provider, model)
    if window is not None:
        return window
    if provider == "ollama":
        return DEFAULT_OLLAMA_TOKEN_BUDGET
    return DEFAULT_TOKEN_BUDGET


def effective_budget_for_model(provider: str, model: str, budget: int) -> int:
    """Return the one budget used by persistence, compaction, and transport."""
    window = context_window(provider, model)
    if provider in {"ollama", "openai"} and window is not None:
        return min(budget, window)
    return budget


def resolve_session_budget(
    stored_budget: int,
    stored_pin: bool,
    provider: str,
    model: str,
    override: int | None,
    *, openai_window: int | None = None,
) -> tuple[int, bool]:
    """Choose a session's effective budget and whether the choice is pinned.

    An explicit --token-budget pins the requested value so later model changes
    do not increase it. Ollama and OpenAI sessions cap it to the model's window.
    """
    if override is not None and override > 0:
        budget, pinned = override, True
    elif stored_pin:
        budget, pinned = stored_budget, True
    else:
        budget, pinned = openai_window or budget_for_model(provider, model), False
    if openai_window is not None:
        return min(budget, openai_window), pinned
    return effective_budget_for_model(provider, model, budget), pinned


def context_fill_percent(
    token_count: int | None,
    model_window: int | None,
) -> int | None:
    """Return a bounded, whole-number context fill percentage."""
    if token_count is None or model_window is None or model_window <= 0:
        return None
    return max(0, min(100, round(token_count * 100 / model_window)))


def render_context_gauge(
    token_count: int | None,
    model_window: int | None,
    *,
    width: int = 20,
) -> str:
    """Render a bounded text gauge, including its percentage."""

    width = max(1, width)
    percent = context_fill_percent(token_count, model_window)
    if percent is None:
        return f"[{'?' * width}] unknown"
    filled = width if percent == 100 else round(width * percent / 100)
    return f"[{'#' * filled}{'-' * (width - filled)}] {percent}%"


def compaction_row_text(marker: ConversationEntry) -> str | None:
    """The one row a compaction marker shows: live, after /compact, and on reload.

    A marker that saved no tokens shows no row (None): it changed nothing the user can see.
    """

    row = f"compacted entries {marker.data['source_seq_start']}–{marker.data['source_seq_end']}"
    saved = compaction_tokens_saved(marker)
    if saved == 0:
        return None
    return row if saved is None else f"{row} · {saved} tokens saved"


def compaction_summary(
    marker: ConversationEntry,
    entries: Sequence[ConversationEntry],
    token_counter: Callable[[Message], int],
    turn: int,
) -> CompactionSummary:
    """Build display data from one durable compaction marker."""

    evicted = (marker.data.get("telemetry") or {}).get("items_evicted")
    saved = compaction_tokens_saved(marker)
    if type(evicted) is int and saved is not None:
        # An eviction marker replaces the whole earlier view, so its source
        # range says nothing about this step. Its own accounting does.
        return CompactionSummary(turn=turn, entries_folded=evicted, tokens_saved=saved)
    source_messages, entries_folded = _compaction_source(marker, entries)
    marker_message, summary = _compaction_replacements(marker)
    source_tokens = sum(token_counter(message) for message in source_messages)
    return CompactionSummary(
        turn=turn,
        entries_folded=entries_folded,
        tokens_saved=max(
            0,
            source_tokens - token_counter(marker_message) - token_counter(summary),
        ),
    )


def _compaction_source(
    marker: ConversationEntry,
    entries: Sequence[ConversationEntry],
) -> tuple[list[Message], int]:
    start = marker.data["source_seq_start"]
    end = marker.data["source_seq_end"]
    replaces = marker.data.get("replaces", [])
    by_id = {entry.id: entry for entry in entries}
    source_messages: list[Message] = []
    entries_folded = 0
    consumed: set[str] = set()
    replaced_ranges: list[tuple[int, int]] = []
    for entry_id in replaces:
        entry = by_id.get(entry_id)
        if entry is None:
            continue
        consumed.add(entry.id)
        if entry.type == "message":
            source_messages.append(Message.from_dict(entry.data["message"]))
            entries_folded += 1
        elif entry.type == "compaction":
            source_messages.extend(_compaction_replacements(entry))
            replaced_ranges.append(
                (entry.data["source_seq_start"], entry.data["source_seq_end"])
            )
    for entry in entries:
        if entry.type != "message" or entry.id in consumed:
            continue
        if not (start <= entry.seq <= end):
            continue
        if any(lo <= entry.seq <= hi for lo, hi in replaced_ranges):
            continue
        if not _is_folded_message(entry):
            continue
        source_messages.append(Message.from_dict(entry.data["message"]))
        entries_folded += 1
    return source_messages, entries_folded


def _compaction_replacements(
    marker: ConversationEntry,
) -> tuple[Message, Message]:
    start = marker.data["source_seq_start"]
    end = marker.data["source_seq_end"]
    metadata = {
        "source_seq_start": start,
        "source_seq_end": end,
    }
    marker_message = Message(
        MessageRole.COMPACTION,
        [TextContent(f"[compaction marker: entries {start}–{end}]")],
        metadata=metadata,
    )
    summary = Message(
        MessageRole.ASSISTANT,
        [TextContent(marker.data["summary"])],
        metadata={"compaction_summary": True, **metadata},
    )
    return marker_message, summary


def _is_folded_message(entry: ConversationEntry) -> bool:
    """Return whether a message is source content, not a compaction replacement."""

    message = Message.from_dict(entry.data["message"])
    return message.role is not MessageRole.COMPACTION and not message.metadata.get(
        "compaction_summary"
    )


def usage_delta(
    current: Mapping[str, int],
    previous: Mapping[str, int],
    turn: int,
    model: str,
) -> UsageSnapshot:
    """Build one turn snapshot from cumulative counter deltas."""

    def delta(name: str) -> int:
        return max(0, current.get(name, 0) - previous.get(name, 0))

    return UsageSnapshot(
        turn=turn,
        model=model,
        input_tokens=delta("input_tokens"),
        output_tokens=delta("output_tokens"),
        cache_read_input_tokens=delta("cache_read_input_tokens"),
        cache_creation_input_tokens=delta("cache_creation_input_tokens"),
    )


LONG_CONTEXT_INPUT_THRESHOLD = 272_000
LONG_CONTEXT_MODELS = frozenset(
    {
        "codex-auto-review",
        "gpt-5.4",
        "gpt-5.5",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
    }
)


def _model_pricing(provider: str, model: str) -> ModelPricing | None:
    return openai_model_pricing(model) if provider == "openai" else MODEL_PRICES.get(provider, {}).get(model)


def _snapshot_cost(provider: str, snapshot: UsageSnapshot) -> float | None:
    if snapshot.model is None:
        return None
    pricing = _model_pricing(provider, snapshot.model)
    if pricing is None:
        return None
    multiplier = (
        provider == "codex"
        and snapshot.model in LONG_CONTEXT_MODELS
        and snapshot.cache_total > LONG_CONTEXT_INPUT_THRESHOLD
    )
    input_multiplier = 2.0 if multiplier else 1.0
    output_multiplier = 1.5 if multiplier else 1.0
    return (
        snapshot.input_tokens * pricing.input * input_multiplier
        + snapshot.cache_read_input_tokens * pricing.cache_read * input_multiplier
        + snapshot.cache_creation_input_tokens * (pricing.cache_write or 0)
        + snapshot.output_tokens * pricing.output * output_multiplier
    ) / 1_000_000


def compaction_history(
    entries: Sequence[ConversationEntry],
    token_counter: Callable[[Message], int],
) -> tuple[CompactionSummary, ...]:
    """Convert durable compaction markers into ordered display data."""

    markers = [entry for entry in entries if entry.type == "compaction"]
    return tuple(
        compaction_summary(
            marker,
            entries,
            token_counter,
            max(
                1,
                sum(
                    entry.type == "message"
                    and Message.from_dict(entry.data["message"]).role
                    is MessageRole.USER
                    for entry in entries
                    if entry.seq <= marker.seq
                ),
            ),
        )
        for marker in markers
    )


@dataclass(frozen=True, slots=True)
class SlashStatus:
    """Read-only session values rendered by ``/status``."""

    session_id: str
    provider: str
    model: str
    retained_tail: int
    tokens_used_this_session: int
    tokens_in_current_context: int | None
    compaction_marker_count: int
    pending_approvals: tuple[str, ...]
    profile: str | None = None
    model_class: str | None = None
    checkpoint_count: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    uncached_input_tokens: int = 0
    output_tokens_this_session: int = 0
    child_cache_read_input_tokens: int = 0
    child_cache_creation_input_tokens: int = 0
    child_uncached_input_tokens: int = 0
    child_output_tokens_this_session: int = 0
    context_files: tuple[str, ...] = ()
    vim_mode: bool = True
    plan_mode: bool = False
    hooks: tuple[str, ...] = ()
    todo_counts: tuple[int, int, int, int] | None = None
    usage_history: tuple[UsageSnapshot, ...] = ()
    usage_cost_by_model: tuple[UsageSnapshot, ...] = ()
    compaction_history: tuple[CompactionSummary, ...] = ()
    model_window: int | None = None
    mcp_summary: str = "mcp: 0 mounted, 0 failed"
    automatic_memory: str = "off"
    idle_compaction: str = "off"
    transcript_index_failure: str | None = None
    project_context_health: str | None = None
    relay_status: str | None = None
    relay_assignment_senders: tuple[str, ...] = ()
    explicit_finish: bool = False
    connection_setup_counts: tuple[Mapping[str, object], ...] = ()
    max_agent_depth: int = 3
    unavailable_accounts: tuple[str, ...] = ()
    enforce_approvals: bool = False
    approval_mode: str = "ask"
    otel_status: str = "off"
    otel_receiver: str | None = None
    otel_live: Mapping[str, Any] | None = None
    codex_proxy_configured: bool | None = None
    parent_status: bool = False
    session_tree_budget: _budget.BudgetSnapshot | _budget.BudgetWindowSnapshot | None = None


@dataclass(frozen=True, slots=True)
class SlashStatusSnapshot:
    """Loop-owned status values plus append-only transcript references."""

    base: SlashStatus
    transcript_entries: tuple[ConversationEntry, ...] | TranscriptRows
    token_counter: Callable[[Message], int]
    status_projection: tuple[int, int, tuple[CompactionSummary, ...]] | None = None
    telemetry_home: Path | None = None


def build_slash_status(snapshot: SlashStatusSnapshot) -> SlashStatus:
    """Finish the shared projection, including transcript-sized work."""

    if snapshot.status_projection is not None:
        marker_count, checkpoint_count, history = snapshot.status_projection
        return replace(
            snapshot.base,
            compaction_marker_count=marker_count,
            checkpoint_count=checkpoint_count,
            compaction_history=history,
        )
    source = snapshot.transcript_entries
    rows = source.read() if isinstance(source, TranscriptRows) else source
    entries = copy.deepcopy(active_branch(rows))
    return replace(
        snapshot.base,
        compaction_marker_count=sum(entry.type == "compaction" for entry in entries),
        checkpoint_count=sum(entry.type == "checkpoint" for entry in entries),
        compaction_history=compaction_history(entries, snapshot.token_counter),
    )


class _TelemetryWork(Protocol):
    """Prepared telemetry work for the slash worker thread."""

    def run(self) -> object: ...


class SlashSession(Protocol):
    plan_mode: bool
    active: bool
    pending_approvals: object

    def set_plan_mode(self, enabled: bool) -> Awaitable[None] | None: ...

    def invalidate_prompt(self) -> None: ...

    def plan_mode_background_blocker(self) -> str | None: ...

    @property
    def slash_lock(self) -> SlashLock: ...

    def slash_status_input(self, args: str) -> tuple[bool, SlashStatusSnapshot]: ...

    def open_status_card(self, status: SlashStatus) -> None: ...

    def prepare_slash_telemetry(self, args: str) -> _TelemetryWork: ...

    def publish_slash_telemetry(self, output: object) -> str: ...

    async def slash_mcp(self, args: str) -> str | ModelInputEnvelope: ...

    async def slash_approve(self, args: str) -> str: ...

    async def slash_always(self, args: str) -> str: ...

    async def slash_deny(self, args: str) -> str: ...

    async def slash_accounts(self, args: str) -> str: ...

    def slash_restart(self, args: str) -> str: ...

    def prepare_slash_permissions(self, args: str) -> PermissionsInput: ...

    def publish_slash_permissions(self, result: PermissionsResult) -> str: ...

    async def slash_mcp_prompt(self, name: str, arguments: dict[str, str]) -> str: ...

    def slash_model(self, args: str) -> str: ...

    def slash_vim(self, args: str) -> str: ...

    def slash_plan(self, args: str) -> str | ModelInputEnvelope: ...

    def slash_implement(self, args: str) -> str | ModelInputEnvelope: ...

    def slash_paste(self, args: str) -> str | Awaitable[str]: ...

    async def slash_compact(self) -> str: ...

    async def slash_refresh(self, args: str) -> str: ...

    async def slash_checkpoint(self, args: str) -> str: ...

    def slash_fork(self, args: str) -> str | Awaitable[str]: ...

    def slash_tree(self, args: str) -> str | Awaitable[str]: ...

    def slash_runs(self, args: str) -> str | Awaitable[str]: ...

    def slash_tasks(self, args: str) -> str: ...

    def slash_decisions(self, args: str) -> str | Awaitable[str]: ...

    def slash_send(self, args: str) -> str | Awaitable[str]: ...

    async def slash_remote(self, args: str) -> str: ...

    async def slash_detach(self, args: str) -> str: ...

    def slash_tools(self, args: str) -> str: ...

    async def slash_undo(self, args: str) -> str: ...

    async def slash_redo(self, args: str) -> str: ...

    def slash_new(self, args: str) -> str: ...

    def slash_name(self, args: str) -> str: ...

    def slash_project(self, args: str) -> str: ...

    def slash_memory(self, args: str) -> str | Awaitable[str]: ...

    def slash_repair_transcript(self, args: str) -> str | Awaitable[str]: ...

    async def slash_pin(self, args: str) -> str: ...

    async def slash_unpin(self, args: str) -> str: ...

    async def slash_retention(self, args: str) -> str: ...

    def slash_inbox(self, args: str) -> str: ...

    async def slash_brief(self, args: str) -> str: ...

    async def slash_relay_authority(self, args: str) -> str: ...

    async def slash_resident_budget(self, args: str) -> str: ...

    async def slash_resident_health(self, args: str) -> str: ...
    async def slash_fleet(self, args: str) -> str: ...

    def slash_theme(self, args: str) -> str: ...

    async def slash_exec_macro(self, command: CustomCommand, args: str) -> str: ...


def _display_health_value(key: str, value: Any) -> str:
    from datetime import UTC, datetime

    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "true" if value else "false"
    if key == "uptime_ns" or key.endswith("_age_ns"):
        return f"{value / 1e9:.2f} s"
    if key == "raw_retained_ns":
        return f"{value / 3.6e12:.2f} h"
    if key.endswith("_ns"):
        return datetime.fromtimestamp(value / 1e9, UTC).isoformat(timespec="seconds")
    return str(value)


def _format_observation_counts(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return [f"  {row['kind']} {row['outcome']}/{row['reason']}: {row['count']}" for row in rows] or [
        "  observations: none recorded"
    ]


def _display_volume_stat(value: Any) -> str:
    return "unavailable" if value is None else str(value)


def _format_volume_retained(label: str, comp: Mapping[str, Any]) -> str:
    return (
        f"  {label}: start={_display_volume_stat(comp.get('start'))} "
        f"end={_display_volume_stat(comp.get('end'))} "
        f"peak={_display_volume_stat(comp.get('peak'))} "
        f"net change={_display_volume_stat(comp.get('net_change'))} "
        f"peak excursion={_display_volume_stat(comp.get('peak_excursion'))}"
    )


def _format_volume_7d(volume: Mapping[str, Any] | None) -> list[str]:
    if volume is None:
        return ["  volume 7d: unavailable"]
    window_start = _display_health_value("window_start_ns", volume.get("window_start_ns"))
    window_end = _display_health_value("window_end_ns", volume.get("window_end_ns"))
    last_sample = _display_health_value("last_sample_ns", volume.get("last_sample_ns"))
    first_full = _display_health_value(
        "first_fully_covered_hour_ns", volume.get("first_fully_covered_hour_ns"),
    )
    summary = volume["summary"]
    acc = summary["accepted_observations"]
    uniq = summary["new_unique_blob_bytes"]
    canon = summary["canonical_bytes"]
    comp = summary["logical_compressed_bytes"]
    wire = summary["wire_bytes"]
    lines = [
        (
            f"  volume 7d state: {volume['state']} "
            f"(covered {volume['covered_days']}/7 days, {volume['covered_hours']}/168 hours; "
            f"uncovered {volume['uncovered_days']} days, {volume['uncovered_hours']} hours)"
        ),
        f"  volume 7d window: {window_start} .. {window_end}",
        f"  volume 7d last sample: {last_sample}",
        f"  volume 7d first full hour: {first_full}",
        (
            f"  volume 7d accepted observations: total={acc['total']} "
            f"low={_display_volume_stat(acc['low'])} "
            f"p50={_display_volume_stat(acc['p50'])} "
            f"p95={_display_volume_stat(acc['p95'])}"
        ),
        (
            f"  volume 7d canonical bytes: known={canon['known_bytes']} "
            f"({canon['known_observations']} known, {canon['unknown_observations']} unknown) "
            f"low={_display_volume_stat(canon['low'])} "
            f"p50={_display_volume_stat(canon['p50'])} "
            f"p95={_display_volume_stat(canon['p95'])}"
        ),
        (
            f"  volume 7d logical compressed bytes: known={comp['known_bytes']} "
            f"({comp['known_observations']} known, {comp['unknown_observations']} unknown) "
            f"low={_display_volume_stat(comp['low'])} "
            f"p50={_display_volume_stat(comp['p50'])} "
            f"p95={_display_volume_stat(comp['p95'])}"
        ),
        (
            f"  volume 7d new unique blob bytes: total={uniq['total']} "
            f"low={_display_volume_stat(uniq['low'])} "
            f"p50={_display_volume_stat(uniq['p50'])} "
            f"p95={_display_volume_stat(uniq['p95'])}"
        ),
        (
            f"  volume 7d wire bytes: known={wire['known_bytes']} "
            f"({wire['known_observations']} known, {wire['unknown_observations']} unknown) "
            f"low={_display_volume_stat(wire['low'])} "
            f"p50={_display_volume_stat(wire['p50'])} "
            f"p95={_display_volume_stat(wire['p95'])}"
        ),
    ]
    retained = volume["retained"]
    for name in ("db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes", "used_bytes"):
        lines.append(_format_volume_retained(f"volume 7d retained {name.replace('_', ' ')}", retained[name]))
    partial = volume["current_partial"]
    if partial is None:
        lines.append("  volume 7d current partial: unavailable")
        return lines
    p_content = partial["content"]
    through = _display_health_value("covered_through_ns", partial["covered_through_ns"])
    lines.append(
        f"  volume 7d current partial: through {through} ({partial['covered_hours']}h covered), "
        f"accepted={p_content['accepted_observations']}, "
        f"canonical={p_content['canonical_bytes_known']} "
        f"({p_content['canonical_observations_known']} known, {p_content['canonical_observations_unknown']} unknown), "
        f"compressed={p_content['logical_compressed_bytes_known']} "
        f"({p_content['compressed_observations_known']} known, {p_content['compressed_observations_unknown']} unknown), "
        f"unique={p_content['new_unique_blob_bytes']}, "
        f"wire={p_content['known_wire_bytes']} "
        f"({p_content['wire_observations_known']} known, {p_content['wire_observations_unknown']} unknown)"
    )
    lines.append(
        _format_volume_retained(
            "volume 7d current partial retained used bytes", partial["retained"]["used_bytes"],
        )
    )
    return lines


def _format_health_section(section: str, values: Mapping[str, Any] | None, *, prefix: str = "otel") -> list[str]:
    heading = f"{prefix} {section} health:"
    if values is None:
        return [f"{heading} unavailable"]
    lines = [heading]
    for key, value in values.items():
        if key == "observations":
            lines.extend(_format_observation_counts(value))
        elif key == "volume_7d":
            lines.extend(_format_volume_7d(value))
        else:
            label = key.removesuffix("_ns").replace("_", " ")
            if key == "capacity_warning" and value is None and values.get("capacity_state") is not None:
                display = "none"
            else:
                display = _display_health_value(key, value)
            lines.append(f"  {label}: {display}")
    return lines


def _format_otel_health(live: Mapping[str, Any] | None, *, parent: bool = False) -> list[str]:
    if live is None:
        return []
    prefix = "parent otel" if parent else "otel"
    last_export = _display_health_value("last_export_ns", live["last_export_ns"])
    return [
        f"{prefix} receiver state: {live['receiver'] or 'unavailable'}",
        f"{prefix} last export: {live['last_export'] or 'unavailable'} · {last_export}",
        *(
            line
            for section, values in live["health"].items()
            for line in _format_health_section(section, values, prefix=prefix)
        ),
    ]


def _format_status(status: SlashStatus) -> str:
    context_tokens = (
        str(status.tokens_in_current_context)
        if status.tokens_in_current_context is not None
        else "unknown"
    )
    pending = ", ".join(status.pending_approvals) or "none"
    cache_read = status.cache_read_input_tokens + status.child_cache_read_input_tokens
    cache_write = (
        status.cache_creation_input_tokens + status.child_cache_creation_input_tokens
    )
    uncached = status.uncached_input_tokens + status.child_uncached_input_tokens
    cache_total = cache_read + cache_write + uncached
    child_total = (
        status.child_cache_read_input_tokens
        + status.child_cache_creation_input_tokens
        + status.child_uncached_input_tokens
    )
    child_tokens = child_total + status.child_output_tokens_this_session
    cache_hit_rate = (
        "n/a" if cache_total == 0 else f"{cache_read / cache_total * 100:.1f}%"
    )
    child_hit_rate = (
        "n/a"
        if child_total == 0
        else f"{status.child_cache_read_input_tokens / child_total * 100:.1f}%"
    )
    cost_text = _format_estimated_cost(status)
    trend = status.usage_history[-8:]
    trend_text = (
        " ".join(
            f"{snapshot.turn}:{snapshot.cache_hit_rate:.0f}%"
            if snapshot.cache_hit_rate is not None
            else f"{snapshot.turn}:n/a"
            for snapshot in trend
        )
        or "none"
    )
    context_gauge = render_context_gauge(
        status.tokens_in_current_context,
        status.model_window,
    )
    window_text = (
        f"{status.tokens_in_current_context} / {status.model_window}"
        if status.tokens_in_current_context is not None
        and status.model_window is not None
        else "unknown"
    )
    proxy = status.codex_proxy_configured
    proxy_label = "parent codex_proxy" if status.parent_status else "codex_proxy"
    proxy_text = "configured; absolute path, SHA-256, exact version, explicit account; restart required" if proxy else "not configured"
    lines = [
        *(() if proxy is None else (f"{proxy_label}: {proxy_text}",)),
        f"session_id: {status.session_id}",
        f"provider: {status.provider}",
        f"model: {status.model}",
        *(() if status.profile is None else (f"profile: {status.profile}",)),
        *(() if status.model_class is None else (f"model_class: {status.model_class}",)),
        f"otel: {status.otel_status}",
        *(() if status.otel_receiver is None else (f"otel receiver: {status.otel_receiver}",)),
        "completion_client_setups: "
        + (
            ", ".join(
                f"{item['provider']}/{item['model']}={item['count']}"
                for item in status.connection_setup_counts
            )
            or "none"
        ),
        f"vim_mode: {'on' if status.vim_mode else 'off'}",
        f"plan_mode: {'on' if status.plan_mode else 'off'}",
        f"explicit_finish: {'on' if status.explicit_finish else 'off'}",
        f"max_agent_depth: {status.max_agent_depth}",
        f"retained_tail: {status.retained_tail}",
        f"tokens_used_this_session: {status.tokens_used_this_session + child_tokens}",
        f"tokens_in_current_context: {context_tokens}",
        f"compaction_marker_count: {status.compaction_marker_count}",
        f"checkpoint_count: {status.checkpoint_count}",
        "unavailable_accounts: " + (", ".join(status.unavailable_accounts) or "none"),
        f"approval_mode: {status.approval_mode}",
        f"approval_policy_lock: {'on' if status.enforce_approvals else 'off'}",
        f"live_pending_approvals: {len(status.pending_approvals)} ({pending})",
        status.mcp_summary,
        "usage:",
        f"  input_tokens: {uncached}",
        f"  output_tokens: {status.output_tokens_this_session + status.child_output_tokens_this_session}",
        f"  cache_read_tokens: {cache_read}",
        f"  cache_write_tokens: {cache_write}",
        f"  cache_hit_rate: {cache_hit_rate}",
        *(() if not child_tokens else (
            f"  child_cache_read_tokens: {status.child_cache_read_input_tokens}",
            f"  child_cache_write_tokens: {status.child_cache_creation_input_tokens}",
            f"  child_uncached_input_tokens: {status.child_uncached_input_tokens}",
            f"  child_output_tokens: {status.child_output_tokens_this_session}",
            f"  child_cache_hit_rate: {child_hit_rate}",
        )),
        f"  cache_hit_trend: {trend_text}{' (parent turns only)' if child_tokens else ''}",
        f"  estimated_cost_usd: {cost_text}{' (parent only)' if child_tokens else ''}",
        "context:",
        f"  window: {window_text}",
        f"  fill: {context_gauge}",
        "compaction_history:",
    ]
    lines.extend(
        f"  turn {item.turn}: {item.entries_folded} entries, "
        f"{item.tokens_saved} tokens saved"
        for item in status.compaction_history
    )
    if not status.compaction_history:
        lines.append("  none")
    lines.extend(
        [
            "context_files: " + (", ".join(status.context_files) or "none"),
            "hooks: " + (", ".join(status.hooks) or "none"),
            "automatic_memory: " + status.automatic_memory,
            "idle_compaction: " + status.idle_compaction,
            "transcript_index_failure: " + (status.transcript_index_failure or "none"),
            f"project_context_health: {status.project_context_health or 'healthy'}",
        ]
    )
    if status.relay_status is not None:
        lines.append(f"relay: {status.relay_status}")
    lines.append("relay_assignment_senders: " + (", ".join(status.relay_assignment_senders) or "none"))
    if status.todo_counts is not None:
        pending, in_progress, completed, canceled = status.todo_counts
        lines.append(
            "todo: "
            f"pending={pending}, in_progress={in_progress}, completed={completed}, "
            f"canceled={canceled}"
        )
    lines.extend(_format_otel_health(status.otel_live, parent=status.parent_status))
    if (budget := status.session_tree_budget) is not None:
        lines.extend(_budget.format_budget_status_lines(budget, parent_status=status.parent_status))
    return "\n".join(lines)


def _format_estimated_cost(status: SlashStatus) -> str:
    """Estimate cost only when each turn has a known model and rate."""

    usage = status.usage_cost_by_model or status.usage_history
    if not usage:
        if _model_pricing(status.provider, status.model) is None:
            return f"unavailable (unknown model: {status.model})"
        return "unavailable (model attribution unavailable)"
    if status.usage_cost_by_model and all(
        snapshot.estimated_cost_usd is not None
        for snapshot in status.usage_cost_by_model
    ):
        total = sum(
            snapshot.estimated_cost_usd or 0.0
            for snapshot in status.usage_cost_by_model
        )
        return f"${total:.6f}"
    total = 0.0
    for snapshot in usage:
        if snapshot.model is None:
            return "unavailable (model attribution unavailable)"
        pricing = _model_pricing(status.provider, snapshot.model)
        if pricing is None:
            return f"unavailable (unknown model: {snapshot.model})"
        if snapshot.cache_creation_input_tokens and pricing.cache_write is None:
            return f"unavailable (cache-write price unavailable for model: {snapshot.model})"
        total += _snapshot_cost(status.provider, snapshot) or 0.0
    return f"${total:.6f}"


def _prepare_status(
    session: SlashSession, args: str
) -> tuple[bool, SlashStatusSnapshot]:
    return session.slash_status_input(args)


def _build_status(inputs: tuple[bool, SlashStatusSnapshot]) -> tuple[bool, SlashStatus]:
    card, snapshot = inputs
    status = build_slash_status(snapshot)
    if snapshot.telemetry_home is not None and status.otel_live is not None:
        from ..telemetry.health import freeze_live
        from ..telemetry.receiver.reader import tui_health

        status = replace(status, otel_live=freeze_live(tui_health(snapshot.telemetry_home, status.otel_live)))
    return card, status


def _publish_status(session: SlashSession, output: tuple[bool, SlashStatus]) -> str:
    card, status = output
    if card:
        session.open_status_card(status)
        return ""
    return _format_status(status)


def _prepare_telemetry(session: SlashSession, args: str) -> _TelemetryWork:
    return session.prepare_slash_telemetry(args)


def _run_telemetry(inputs: _TelemetryWork) -> object:
    return inputs.run()


def _publish_telemetry(session: SlashSession, output: object) -> str:
    return session.publish_slash_telemetry(output)


def _run_init(
    _session: SlashSession, args: str, project_root: Path | None
) -> str | ModelInputEnvelope:
    if args.strip():
        return "init unchanged: /init does not accept arguments"
    if project_root is None:
        return "init error: not inside a project"
    return ModelInputEnvelope(INIT_PROMPT, "/init", MessageOrigin.SLASH_EXPANSION)


async def _run_compact(session: SlashSession, args: str) -> str:
    del args
    return await session.slash_compact()


def _run_keys(_session: SlashSession, _args: str) -> str:
    return """ctrl+r search prompt history
ctrl+f find transcript messages
ctrl+up/down jump between user messages
pageup/pagedown scroll transcript · end jump to the bottom
click a card header to fold or open it · ctrl+x ctrl+o the lowest card on screen
ctrl+x ctrl+w open all cards, or fold all when all are open
enter send · while a turn runs: enter queues, shift+enter steers
ctrl+j or alt+enter insert newline
shift+enter needs a terminal that reports it; in tmux: set -s extended-keys on
esc cancel popup · tab toggle finder preview"""


def _has_args(args: str) -> bool:
    return bool(args.strip())


def _no_args(args: str) -> bool:
    return not args.strip()


def _memory_mutates(args: str) -> bool:
    action = args.strip()
    return action == "undo" or action.startswith(
        ("retry ", "undo ", "accept ", "resolve ")
    )


def _memory_read_only(args: str) -> bool:
    action = args.strip()
    return action in {"", "retry", "log"} or action.startswith("log ")


def _vim_mutates(args: str) -> bool:
    return args.strip().lower() in {"on", "off", "toggle"}


def _project_mutates(args: str) -> bool:
    return args.strip() == "init"


def _mcp_mutates(args: str) -> bool:
    return args.strip().partition(" ")[0] in {
        "add",
        "remove",
        "enable",
        "disable",
        "trust",
        "untrust",
        "auth",
        "logout",
        "reconnect",
    }


def _decisions_mutates(args: str) -> bool:
    return args.strip() not in {"", "action", "fyi", "closed"}


def create_slash_registry(
    *,
    zeta_home: str | Path | None = None,
    project_dir: str | Path | None = None,
    project_eligible: bool | None = None,
    skill_catalog: SkillCatalog,
    project_registry_state: ProjectRegistryState | None = None,
    surface: SlashSurface = SlashSurface.TUI,
    include_tui_only: bool = False,
) -> SlashCommandRegistry:
    """Register shared builtins before custom commands and skills."""

    effective_home = zeta_home or os.environ.get("ZETA_HOME")
    registry = SlashCommandRegistry(surface)
    private_project_root = (
        Path(project_dir).expanduser().resolve()
        if project_dir is not None
        else discover_project_root(Path.cwd())
    )
    project_root = None if project_eligible is False else private_project_root
    _register_builtins(
        registry, effective_home, private_project_root, project_root,
        project_registry_state, include_tui_only,
    )
    _register_custom_commands(registry, effective_home, project_dir or Path.cwd())
    registry.register_skills(skill_catalog)
    return registry


def home_slash_registry(home: Path) -> SlashCommandRegistry:
    """Register built-in and home commands only, with no active project."""
    registry = SlashCommandRegistry(SlashSurface.SERVE)
    _register_builtins(registry, home, home, None, None, False)
    _register_custom_commands(registry, home, None)
    return registry


def _register_builtins(
    registry: SlashCommandRegistry,
    effective_home: str | Path | None,
    private_project_root: Path,
    project_root: Path | None,
    project_registry_state: ProjectRegistryState | None,
    include_tui_only: bool,
) -> None:
    # shortcut: until the worker migration (PR 2) these run on the loop as
    # before; each later moves to SlashCommand.worker or keeps a loop reason.
    pending = "runs on the loop until its worker migration"
    loop_owned = "changes loop-owned session or UI state"
    native = "awaits native async work owned by the loop"
    registry.register(
        SlashCommand.worker(
            "status",
            _prepare_status,
            _build_status,
            _publish_status,
            "show session status",
            serve=ServeSlash(mutates=never, runs_while_busy=_no_args),
        )
    )
    register_upgrade(registry, effective_home)
    safe = SlashCommand.loop_safe
    registry.register(safe("keys", _run_keys, "show keyboard shortcuts", reason=pending))
    registry.register(
        safe(
            "mcp",
            delegate("slash_mcp", strip=True),
            "show MCP server status",
            serve=ServeSlash(mutates=_mcp_mutates, runs_while_busy=never),
            reason=native,
        )
    )
    registry.register(
        safe(
            "model",
            delegate("slash_model", strip=True),
            "pick a model or switch to one: /model [name]",
            serve=ServeSlash(mutates=_has_args, runs_while_busy=_no_args),
            reason=loop_owned,
        )
    )
    registry.register(
        safe(
            "vim",
            delegate("slash_vim", strip=True),
            "show or change vim mode",
            serve=ServeSlash(mutates=_vim_mutates, runs_while_busy=_no_args),
            reason=loop_owned,
        )
    )
    registry.register(
        safe(
            "plan",
            delegate("slash_plan", strip=True),
            "show or change plan mode",
            serve=ServeSlash(),
            reason=loop_owned,
        )
    )
    registry.register(
        safe(
            "implement",
            delegate("slash_implement", strip=True),
            "implement the proposed plan",
            serve=ServeSlash(),
            reason=loop_owned,
        )
    )

    async def instruction_handler(session: SlashSession, args: str) -> str:
        return await project_instructions_command(
            session,
            args,
            private_project_root,
            Path(effective_home).expanduser().resolve() if effective_home else None,
            project_registry_state,
        )

    registry.register(
        safe(
            "project-instructions",
            instruction_handler,
            "open or create private project instructions in your editor",
            serve=ServeSlash(),
            reason=native,
        )
    )
    registry.register(
        safe(
            "init",
            lambda session, args: _run_init(session, args, project_root),
            "generate or improve project instructions",
            serve=ServeSlash(),
            reason=pending,
        )
    )
    registry.register(
        safe("paste", delegate("slash_paste"), "paste an image", reason=native)
    )
    registry.register(
        safe(
            "compact",
            _run_compact,
            "compact the context",
            serve=ServeSlash(mutates=always),
            reason=native,
        )
    )
    registry.register(safe(
        "refresh", delegate("slash_refresh"), "reload skills and agent profiles", serve=ServeSlash(), reason=native,
    ))
    for name, method, description, reason in (
        ("checkpoint", "slash_checkpoint", "save a checkpoint", native),
        ("fork", "slash_fork", "fork from a prior user message or checkpoint", native),
        ("tree", "slash_tree", "list branches or switch to one", native),
        ("tools", "slash_tools", "list tools or trust project tools", pending),
        ("undo", "slash_undo", "restore the previous workspace snapshot", native),
        ("redo", "slash_redo", "restore the next workspace snapshot", native),
        ("new", "slash_new", "start a fresh session in this window", loop_owned),
        ("name", "slash_name", "name the current session for the picker", loop_owned),
    ):
        registry.register(safe(name, delegate(method), description, reason=reason))
    registry.register(safe(
        "project", delegate("slash_project"), "show or initialize the current project",
        serve=ServeSlash(mutates=_project_mutates, runs_while_busy=_no_args), reason=native))
    registry.register(safe(
        "inbox", delegate("slash_inbox"),
        "list this project's inbox or send a message: /inbox send [--in-reply-to <attention-id>] <project> <kind> <title> -- <body>",
        serve=ServeSlash(mutates=never, runs_while_busy=_no_args), reason=native))
    registry.register(
        safe(
            "relay-authority",
            delegate("slash_relay_authority"),
            "show, set, or clear trusted relay assignment senders: /relay-authority [set <address>...|clear]",
            serve=ServeSlash(mutates=_has_args, runs_while_busy=_no_args, required_feature="relay_assignment_senders_v1"),
            reason=native,
        )
    )
    registry.register(safe(
        "resident-budget", delegate("slash_resident_budget"),
        "show or enable the resident assignment budget: /resident-budget [enable [no-assignment-ceiling] [no-token-ceiling]]",
        serve=ServeSlash(mutates=_has_args, runs_while_busy=_no_args, required_feature="resident_health_v1"),
        reason=native,
    ))
    registry.register(safe(
        "resident-health", delegate("slash_resident_health"),
        "inspect resident session health: /resident-health <full-session-id>",
        serve=ServeSlash(mutates=never, runs_while_busy=always, required_feature="resident_health_v1"),
        reason=native,
    ))
    registry.register(safe(
        "fleet", delegate("slash_fleet"), "list active fleet roots: /fleet [list [cursor]]; send in TUI: /fleet send <session-id>[@<activation-id>] <text>",
        serve=ServeSlash(mutates=never, runs_while_busy=always, required_feature="fleet_read_v1"), reason=native))
    registry.register(
        safe(
            "memory",
            delegate("slash_memory"),
            "show, retry, or undo automatic memory updates",
            serve=ServeSlash(
                mutates=_memory_mutates, runs_while_busy=_memory_read_only
            ),
            reason=native,
        )
    )
    registry.register(safe(
        "repair-transcript", delegate("slash_repair_transcript"),
        "repair one corrupt transcript: /repair-transcript <session> confirm", serve=ServeSlash(mutates=always), reason=native))
    registry.register(safe("brief", delegate("slash_brief"), "show this session's children, their progress, and open attention; no model call",
                           serve=ServeSlash(mutates=never, runs_while_busy=always), reason=native))
    for name, method, description, reason in (
        ("theme", "slash_theme", "list themes or switch the active theme", pending),
        ("runs", "slash_runs", "list live agent runs", pending),
        ("tasks", "slash_tasks", "inspect background processes", loop_owned),
        ("watch", "slash_watch", "register, list or cancel watches for this view", loop_owned),
        ("role", "slash_role", "list this project's roles, or take one over: /role [<name>]", loop_owned),
        ("lane", "slash_lane", "list or steer managed lanes: /lane [hold, release, retry, skip or queue <lane> ...]", loop_owned),
    ):
        registry.register(safe(name, delegate(method), description, reason=reason))
    for name, method, description in (
        ("pin", "slash_pin", "pin the attached root session"),
        ("unpin", "slash_unpin", "unpin the attached root session"),
    ):
        registry.register(
            safe(
                name,
                delegate(method, strip=True),
                description,
                serve=ServeSlash(mutates=always, runs_while_busy=_no_args),
                reason=native,
            )
        )
    registry.register(
        safe(
            "retention",
            delegate("slash_retention", strip=True),
            "show or change session retention: /retention [arm|disarm]",
            serve=ServeSlash(mutates=lambda args: args.strip() in {"arm", "disarm"}, runs_while_busy=_no_args),
            reason=native,
        )
    )
    registry.register(
        safe(
            "decisions",
            delegate("slash_decisions"),
            "read, reply, dismiss, or batch-reply to attention items; /decisions closed lists items a reply closed",
            serve=ServeSlash(mutates=_decisions_mutates, runs_while_busy=lambda args: not _decisions_mutates(args)),
            reason=native,
        )
    )
    registry.register(safe(
        "usage", delegate("slash_usage"), "retained token usage: /usage [fleet] [--since 7d] [--by session|model|project]",
        serve=ServeSlash(mutates=never, runs_while_busy=always, required_feature="usage_read_v1"),
        reason="awaits its bounded read on the slash lock's off-loop reader"))
    registry.register(safe("send", delegate("slash_send"), "send a follow-up to a run: /send <id> <message>", reason=native))
    if include_tui_only:
        registry.register(
            safe("remote", delegate("slash_remote"), "attach to a remote session", reason=native)
        )
        registry.register(safe(
            "devices", delegate("slash_devices"), "web devices: /devices [list | revoke <device_id> | allow <device_id>]",
            reason="awaits its devices-file work on the slash lock's off-loop reader",
        ))
        registry.register(
            safe("detach", delegate("slash_detach"), "return to the local session", reason=loop_owned)
        )
        registry.register(
            safe(
                "steer",
                delegate("slash_steer"),
                "steer the running turn with the oldest queued message",
                reason=native,
            )
        )
        registry.register(
            SlashCommand.worker(
                "telemetry",
                _prepare_telemetry,
                _run_telemetry,
                _publish_telemetry,
                "inspect retained scalar telemetry operations for this source root",
            )
        )
    registry.register(
        safe(
            "help",
            lambda _session, _args: registry.help_text(),
            "list commands",
            serve=ServeSlash(mutates=never, runs_while_busy=_no_args),
            reason=pending,
        )
    )
    approval = "completes a pending approval decision; never waits for input"
    registry.register(
        safe("approve", delegate("slash_approve"), "/approve [key]", reason=approval)
    )
    registry.register(
        safe(
            "always",
            delegate("slash_always"),
            "/always [key] — allow this tool/action for the running session",
            reason=approval,
        )
    )
    registry.register(
        safe("deny", delegate("slash_deny"), "/deny [key]", reason=approval)
    )
    registry.register(
        safe(
            "accounts",
            delegate("slash_accounts"),
            "list, switch, or label accounts",
            serve=ServeSlash(mutates=_has_args, runs_while_busy=_no_args),
            reason=native,
        )
    )
    registry.register(
        safe(
            "restart",
            delegate("slash_restart"),
            "restart this session from the local checkout (reinstall after pyproject changes)",
            reason=loop_owned,
        )
    )
    registry.register(
        SlashCommand.worker(
            "permissions",
            lambda session, args: session.prepare_slash_permissions(args),
            run_permissions,
            lambda session, result: session.publish_slash_permissions(result),
            "show rules and home default; /permissions default <mode>; /permissions revoke <grant>; /permissions clear",
        )
    )


def _register_custom_commands(
    registry: SlashCommandRegistry,
    home: str | Path | None,
    project_dir: str | Path | None,
) -> None:
    result = load_custom_commands(home=home, project_dir=project_dir)
    registry._notices.extend(result.notices)
    for command in result.commands:
        registry.register_custom(command)
