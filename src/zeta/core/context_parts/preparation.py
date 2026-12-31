"""One-shot asynchronous context preparation."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
from threading import Lock
from time import perf_counter
from types import MappingProxyType
from typing import Protocol

from ...context_accounting import cooperative_call
from ...context_eviction.notification_lanes import RawNotificationSource
from ...protocol.types import Message
from ..checkpoints import ConversationIntegrityError
from ..store import ConversationEntry, ConversationStore
from ..store._rows import (
    MessageFacts,
    NotificationEvidence,
    NotificationHistorySnapshot,
    RowRef,
    TranscriptRows,
)
from .eviction_sources import CallRows, EvictionSources
from .markers import ProjectionCache
from .types import _AssemblyPreparation

PreparationKey = tuple[str | None, bool, int, str, int]
Prepared = tuple[tuple[ConversationEntry, ...], _AssemblyPreparation]

logger = logging.getLogger(__name__)
_executor: ThreadPoolExecutor | None = None
_executor_lock = Lock()


def _preparation_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            # ThreadPoolExecutor joins its workers at interpreter shutdown.
            _executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="zeta-context")
        return _executor


async def _run_preparation_job[T](
    session_id: str, phase: str, job: Callable[[], T]
) -> T:
    executor = _preparation_executor()
    context = copy_context()
    submitted = perf_counter()
    started: float | None = None

    def log_timing(start: float | None, outcome: str) -> None:
        now = perf_counter()
        queue_ms = ((now if start is None else start) - submitted) * 1000
        run_ms = 0.0 if start is None else (now - start) * 1000
        logger.log(
            logging.WARNING if max(queue_ms, run_ms) >= 1000 else logging.DEBUG,
            "context preparation %s %s session=%s queue_ms=%.1f run_ms=%.1f",
            phase, outcome, session_id, queue_ms, run_ms,
        )

    def run() -> T:
        nonlocal started
        started = perf_counter()
        try:
            return context.run(job)
        finally:
            log_timing(started, "ended")

    try:
        return await asyncio.get_running_loop().run_in_executor(executor, run)
    except asyncio.CancelledError:
        log_timing(started, "await cancelled")
        raise


class PrepareAssembly(Protocol):
    def __call__(
        self,
        branch: Sequence[ConversationEntry],
        *,
        active_source_seqs: frozenset[int],
        pinned_source_seqs: Mapping[str, int | None],
        force: bool,
        assembly_budget: int,
        system_append: str,
        system_prompt: Message,
        sources: EvictionSources,
    ) -> _AssemblyPreparation: ...


class ContextPreparation:
    """Own one cancellable, stale-head-checked assembly preparation."""

    def __init__(
        self,
        store: ConversationStore,
        prepare: PrepareAssembly,
        estimator_budget: Callable[[], int],
        prompt_state: Callable[[], tuple[int, Message]],
    ) -> None:
        self._store = store
        self._prepare = prepare
        self._estimator_budget = estimator_budget
        self._prompt_state = prompt_state
        self._prepared: tuple[PreparationKey, Prepared] | None = None
        # Context rows decoded by the last load, by row-ref identity. Reusing them
        # keeps entry objects stable across turns, so identity-keyed token counts
        # hit for rows the store does not keep resident (old markers after resume).
        self._loaded: dict[int, tuple[object, ConversationEntry]] = {}
        # Provider messages projected from those stable entries, so a request
        # decodes only rows the last projection did not see.
        self.projections = ProjectionCache()
        # A marker's pinned seq depends only on the marker and its ancestors.
        self._pinned_seqs: dict[int, tuple[ConversationEntry, int | None]] = {}
        # Tool call ids of the eviction source rows, so a forced eviction reads
        # only the rows it rebuilds from once every row was seen.
        self._call_rows: CallRows = {}

    @staticmethod
    def key(
        branch_id: str | None,
        *,
        force: bool,
        assembly_budget: int,
        system_append: str,
        prompt_generation: int,
    ) -> PreparationKey:
        return branch_id, force, assembly_budget, system_append, prompt_generation

    def budget(self, reserved_estimator_tokens: int) -> int:
        """Return the assembly budget: what admission allows, less the reserve."""
        if reserved_estimator_tokens < 0:
            raise ValueError("reserved estimator tokens must be non-negative")
        return max(1, self._estimator_budget() - reserved_estimator_tokens)

    async def prepare_and_take(
        self,
        *,
        force: bool,
        reserved_estimator_tokens: int,
        system_append: str,
    ) -> tuple[tuple[ConversationEntry, ...], _AssemblyPreparation]:
        while True:
            assembly_budget = self.budget(reserved_estimator_tokens)
            prompt_generation, _ = self._prompt_state()
            key = self.key(
                self._store.active_branch_head_id(),
                force=force,
                assembly_budget=assembly_budget,
                system_append=system_append,
                prompt_generation=prompt_generation,
            )
            prepared = self.take(key)
            if prepared is not None:
                return prepared
            await self.prepare(
                force=force,
                reserved_estimator_tokens=reserved_estimator_tokens,
                system_append=system_append,
            )

    async def prepare(
        self,
        *,
        force: bool,
        reserved_estimator_tokens: int,
        system_append: str,
    ) -> bool:
        self.discard()
        try:
            while True:
                assembly_budget = self.budget(reserved_estimator_tokens)
                branch_id = self._store.active_branch_head_id()
                prompt_generation, system_prompt = self._prompt_state()
                refs = self._store.context_refs()
                branch, loaded = await _run_preparation_job(
                    self._store.session_id,
                    "load rows",
                    partial(self._load_rows, refs, self._loaded),
                )
                if self._store.active_branch_head_id() != branch_id:
                    continue
                # Copy: the store returns its live set. Views are read off the loop.
                active_source_seqs = frozenset(self._store.context_source_seqs())
                markers = tuple(row for row in branch if row.type == "compaction")
                pinned_source_seqs = self._pinned_source_seqs(markers)
                self._loaded = loaded
                sources = self._sources(refs, loaded, force=force)
                preparation = await _run_preparation_job(
                    self._store.session_id,
                    "account context",
                    partial(
                        cooperative_call,
                        self._prepare,
                        branch,
                        active_source_seqs=active_source_seqs,
                        pinned_source_seqs=pinned_source_seqs,
                        force=force,
                        assembly_budget=assembly_budget,
                        system_append=system_append,
                        system_prompt=system_prompt,
                        sources=sources,
                    ),
                )
                await asyncio.sleep(0)
                current_budget = self.budget(reserved_estimator_tokens)
                if (
                    self._store.active_branch_head_id() == branch_id
                    and current_budget == assembly_budget
                    and self._prompt_state()[0] == prompt_generation
                ):
                    key = self.key(
                        branch_id,
                        force=force,
                        assembly_budget=assembly_budget,
                        system_append=system_append,
                        prompt_generation=prompt_generation,
                    )
                    self._prepared = (key, (tuple(branch), preparation))
                    return preparation.should_compact
        except asyncio.CancelledError:
            self.discard()
            raise

    def _sources(
        self,
        refs: Sequence[RowRef],
        loaded: dict[int, tuple[object, ConversationEntry]],
        *,
        force: bool,
    ) -> EvictionSources:
        """Rows an eviction may rebuild receipts from: every branch message
        row when forced, else the loaded context rows."""
        branch = self._store.branch_refs()
        # Keep the call ids of live branch rows only. A cancelled plan's thread
        # can still insert into the last index, so read it by key, never iterate
        # it; each plan writes into the index of its own sources.
        known = self._call_rows
        self._call_rows = call_rows = {
            id(ref): hit
            for ref in branch
            if (hit := known.get(id(ref))) is not None and hit[0] is ref
        }
        return EvictionSources(
            branch if force else refs,
            loaded,
            self.projections,
            call_rows,
            self._store.stream_rows,
        )

    async def notification_history(
        self, snapshot: NotificationHistorySnapshot,
    ) -> tuple[
        tuple[RawNotificationSource, ...],
        tuple[NotificationEvidence, ...],
        frozenset[tuple[str, str]],
        bool,
    ]:
        return await _run_preparation_job(
            self._store.session_id, "load notification sources",
            partial(self._load_notification_history, snapshot),
        )

    @staticmethod
    def _load_notification_history(
        snapshot: NotificationHistorySnapshot,
    ) -> tuple[
        tuple[RawNotificationSource, ...],
        tuple[NotificationEvidence, ...],
        frozenset[tuple[str, str]],
        bool,
    ]:
        sources = []
        notifications = {}
        latest = {}
        inbox_calls = set()
        inbox_done = set()
        for ref in snapshot.branch.refs:
            if ref.type == "notification":
                notifications[ref.id] = ref
                if (evidence := NotificationEvidence.from_ref(ref)) is not None:
                    latest[evidence.child_instance_id] = evidence
            elif isinstance(facts := ref.facts, MessageFacts):
                inbox_calls.update(facts.inbox_done_calls)
                if facts.inbox_done_result is not None:
                    call, project, message_id = facts.inbox_done_result
                    if call in inbox_calls:
                        inbox_done.add((project, message_id))
                ids = facts.agent_notification_ids
                if ids and snapshot.fleet_ids.isdisjoint(ids):
                    joined = tuple(notifications.get(item) for item in ids)
                    if any(item is None for item in joined):
                        raise ConversationIntegrityError("notification receipt has no active raw item")
                    sources.append((ref, joined))
                elif ids:
                    # Provider history counts a fleet stage only on the lineage
                    # that delivered it; its raw row is root-owned.
                    joined = tuple(snapshot.settled_fleet.get(item) for item in ids)
                    if all(item is not None for item in joined):
                        sources.append((ref, joined))
        selected = {item.id: item for source, items in sources for item in (source, *items)}
        decoded = {
            entry.id: entry for entry in TranscriptRows(
                snapshot.branch.path, tuple(selected.values()), snapshot.branch.source_identity,
            ).read()
        }
        raw_sources = tuple(
            RawNotificationSource(ref.seq, Message.from_dict(decoded[ref.id].data["message"]),
                                  tuple(decoded[item.id] for item in joined))
            for ref, joined in sources
        )
        has_question_sources = any(
            row.data.get("kind") == "child_question"
            for source in raw_sources
            for row in source.notifications
        )
        return raw_sources, tuple(latest.values()), frozenset(inbox_done), has_question_sources

    def _load_rows(
        self, refs: Sequence[object], loaded: dict[int, tuple[object, ConversationEntry]]
    ) -> tuple[tuple[ConversationEntry, ...], dict[int, tuple[object, ConversationEntry]]]:
        """Decode only refs the last load did not decode; refs are immutable rows."""
        missing = [
            ref for ref in refs
            if (hit := loaded.get(id(ref))) is None or hit[0] is not ref
        ]
        # list() runs the stream to its end, where it checks the row generation.
        decoded = dict(zip(map(id, missing), list(self._store.stream_rows(missing))))
        branch = tuple(
            decoded[id(ref)] if id(ref) in decoded else loaded[id(ref)][1]
            for ref in refs
        )
        return branch, {id(ref): (ref, entry) for ref, entry in zip(refs, branch)}

    def _pinned_source_seqs(
        self, markers: Sequence[ConversationEntry]
    ) -> Mapping[str, int | None]:
        known = self._pinned_seqs
        current: dict[int, tuple[ConversationEntry, int | None]] = {}
        # A replaced marker (a delta base) is never projected.
        replaced = {marker_id for marker in markers for marker_id in marker.data.get("replaces", ())}
        for marker in markers:
            if marker.data.get("pinned_message") is None or marker.id in replaced:
                continue
            hit = known.get(id(marker))
            current[id(marker)] = (
                hit if hit is not None and hit[0] is marker
                else (marker, self._store.pinned_source_seq(marker))
            )
        self._pinned_seqs = current
        return MappingProxyType({marker.id: seq for marker, seq in current.values()})

    def take(self, key: PreparationKey) -> Prepared | None:
        prepared = self._prepared
        self._prepared = None
        if prepared is None or prepared[0] != key:
            return None
        branch, preparation = prepared[1]
        if self._store.active_branch_head_id() != (branch[-1].id if branch else None):
            return None
        if self._prompt_state()[0] != key[-1]:
            return None
        return branch, preparation

    def discard(self) -> None:
        self._prepared = None

    invalidate = discard
