"""One coalescing worker for automatic project-memory reconciliation."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import os
import tempfile
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..context_eviction import estimated_text_tokens
from ..core.checkpoints import (
    CONVERSATION_ENTRY_TYPES,
    ConversationIntegrityError,
    load_session_json,
)
from ..core.fsio import write_all
from ..core.store import ConversationStore
from ..core.transcript_recovery import resume_memory_review
from ..oauth import ProviderLoginRequiredError
from ..project_errors import UnsupportedMemoryFormatError
from ..project_registry import ProjectRegistry, ProjectRegistryError
from ..protocol.types import (
    ASSISTANT_RESPONSE_COMPLETED,
    MESSAGE_ORIGIN_METADATA,
    MessageOrigin,
)
from ..providers.completion import CompletionRetryBudget
from ..storage_format import StorageFeature, WriterLease, feature_enabled, open_writer
from .entry_reconciler import (
    EntryReconciliationConflict,
    EntryReconciliationFailure,
    reconcile_entry_range,
)
from .profiles import early_update_debounce_seconds, early_update_max_wait_seconds
from .provider import report_provider_holds
from .reconciler import (
    ReconciliationError,
    ReconciliationResponse,
    RequestTooLargeError,
    Transcript,
    parse_proposal,
    prepare_request,
    project_transcript_row,
)
from .reconciliation_state import (
    MAX_SCHEDULED_ATTEMPTS,
    ReconciliationFailure,
    ReconciliationOutcome,
    ReconciliationState,
    ReconciliationWork,
    TerminalReceipt,
)

InvokeResult = str | ReconciliationResponse
Invoke = Callable[
    [str, CompletionRetryBudget], InvokeResult | Awaitable[InvokeResult]
]
Notice = Callable[[str], None]
Clock = Callable[[], float]
IdleWait = Callable[[asyncio.Event, float], Awaitable[None]]


async def _wait_for_idle(wake: asyncio.Event, timeout: float) -> None:
    await asyncio.wait_for(wake.wait(), timeout=timeout)


_MAX_TRANSCRIPT_CHUNK_BYTES = 96 * 1024
_ROW_SEEK_BLOCK_BYTES = 64 * 1024
_MAX_REQUEST_BYTES = 64 * 1024
_REPAIR_PROMPT_BYTES = 1024
_MAX_FAILURE_LOG_BYTES = 64 * 1024
_LOG = logging.getLogger(__name__)
# resume catches up only this much recent transcript; older backlog gets a skip receipt
_CATCH_UP_WINDOW_TOKENS = 200_000
# shortcut: raw transcript bytes per extraction call, a rough figure for the skip receipt
_SKIPPED_BYTES_PER_CALL = 28 * 1024


def _failure_summary(error: Exception) -> str:
    if isinstance(
        error, (ReconciliationError, UnsupportedMemoryFormatError, _TranscriptScanError)
    ):
        return str(error)
    return type(error).__name__


def _log_diagnostic_failure(write: asyncio.Future[None]) -> None:
    if not write.cancelled() and (error := write.exception()) is not None:
        _LOG.warning("memory diagnostics row was not written: %s", type(error).__name__)


class _ConcurrentMemoryUpdate(Exception):
    """Signal that a pending range must remain queued for a later retry."""


class _TranscriptScanError(ValueError):
    """A completed transcript row is not safe evidence for memory."""


@dataclass(frozen=True, slots=True)
class AutoMemoryConfig:
    """Resolved automatic-memory settings for one session."""

    enabled: bool = True
    model: str = "gpt-5.6-luna"
    provider: str = "codex"
    token_threshold: int = 50_000
    idle_seconds: float = 600.0
    cas_retries: int = 3
    minimum_interval: float = 1.0
    shutdown_grace_seconds: float = 2.5
    retry_backoff_seconds: float = 60.0
    early_trigger_debounce_seconds: float | None = None
    early_trigger_max_wait_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.token_threshold < 1:
            raise ValueError("memory token threshold must be positive")
        if self.idle_seconds <= 0:
            raise ValueError("memory idle seconds must be positive")
        if self.cas_retries < 1:
            raise ValueError("memory CAS retries must be positive")
        if self.minimum_interval < 0:
            raise ValueError("memory minimum interval cannot be negative")
        if self.shutdown_grace_seconds < 0:
            raise ValueError("memory shutdown grace cannot be negative")
        if self.retry_backoff_seconds < 0:
            raise ValueError("memory retry backoff cannot be negative")
        if (
            self.early_trigger_debounce_seconds is not None
            and self.early_trigger_debounce_seconds < 0
        ):
            raise ValueError("memory early-trigger debounce cannot be negative")
        if (
            self.early_trigger_max_wait_seconds is not None
            and self.early_trigger_max_wait_seconds <= 0
        ):
            raise ValueError("memory early-trigger maximum wait must be positive")


@dataclass(frozen=True, slots=True)
class _TranscriptEvidence:
    identity: tuple[int, int]
    size: int
    offset: int
    prefix_tail: bytes


@dataclass(frozen=True, slots=True)
class _TranscriptCursor:
    evidence: _TranscriptEvidence
    latest_seq: int
    tokens: int


@dataclass(slots=True)
class _PendingRange:
    start: int
    end: int
    reasons: set[str]
    key: str | None = None


class AutoMemoryReconciler:
    """Own all idle, growth, and eviction scheduling for one session."""

    def __init__(
        self,
        *,
        registry: ProjectRegistry,
        project_id: str,
        session_id: str,
        session_dir: Path,
        invoke: Invoke,
        config: AutoMemoryConfig | None = None,
        notice: Notice | None = None,
        clock: Clock = time.monotonic,
        idle_wait: IdleWait = _wait_for_idle,
        retry_clock: Clock = time.time,
        storage_lease: WriterLease | None = None,
        credential_generation: Callable[[], object] = lambda: None,
    ) -> None:
        self.registry = registry
        self.project_id = project_id
        self.session_id = session_id
        self.session_dir = Path(session_dir)
        self.invoke = invoke
        self.config = config or AutoMemoryConfig()
        self.notice = notice
        self._clock = clock
        self._idle_wait = idle_wait
        self._retry_clock = retry_clock
        self._credential_generation = credential_generation
        self.position_path = self.session_dir / "memory-reconcile.json"
        self.failure_log_path = self.session_dir / "memory-reconcile-errors.jsonl"
        self._storage_lease = storage_lease or open_writer(registry.root.parent)
        self.state = ReconciliationState(
            self.position_path,
            project_id=project_id,
            session_id=session_id,
            diagnostics_path=registry.root.parent
            / "logs"
            / "memory-reconciliation.jsonl",
            storage_lease=self._storage_lease,
        )
        self._pending: list[_PendingRange] = []
        self._wake = asyncio.Event()
        self._drained = asyncio.Event()
        self._drained.set()
        self._worker_task: asyncio.Task[None] | None = None
        # (memory state generation, format-2 profile or None) from the last read
        self._profile: tuple[object, str | None] | None = None
        self._closing = False
        # set while the memory provider needs a login; see _login_gate_closed
        self._login_pause: str | None = None
        self._login_pause_announced = False
        self._login_retry_at = 0.0
        self._login_credential: object = None
        self._provider_calls = 0
        # a resume skip moved the cursor, but nothing was extracted yet
        self._skip_only = False
        self._busy = False
        self._in_flight: tuple[int, int] | None = None
        self._activity_generation = 0
        self._seen_activity_generation = 0
        self._idle_deadline: float | None = None
        self._early_deadline: float | None = None
        self._early_window_started_at: float | None = None
        self._early_pending_end: int | None = None
        self._last_request_finished = 0.0
        self._conflict_retries = 0
        self._resume_catch_up = False
        self._retry_attempts_in_cycle: dict[str, int] = {}
        self._transcript_cursor: _TranscriptCursor | None = None
        self._transcript_scan_error: str | None = None
        self._transcript_scan_error_seq: int | None = None
        self._recovery_generation = self.state.generation
        self._recovery_cutoff = self.state.recovery_cutoff
        self._paused_for_recovery = self.state.paused_for_recovery
        self._resume_catch_up = self._recovery_cutoff is not None and not self._paused_for_recovery
        self._latest_seq = 0
        self._last_progress = retry_clock()
        self._stall: str | None = None
        self._provider_hold: str | None = None
        self._stall_events = 0

    @property
    def last_reconciled_seq(self) -> int:
        return self.state.seq

    @property
    def last_failure(self) -> ReconciliationFailure | None:
        return self.state.last_failure

    @property
    def scanner_failure(self) -> tuple[int, str] | None:
        return self.state.scanner_failure

    @property
    def automatic_memory_status(self) -> str:
        broken = self.state.broken
        if broken is not None:
            return broken.status_line()
        scanner_failure = self.scanner_failure
        if scanner_failure is not None:
            seq, cause = scanner_failure
            return (
                "automatic project-memory reconciliation blocked: "
                f"{cause} (seq {seq}); reconciliation will resume only after "
                "the transcript is readable."
            )
        parts = []
        if self._login_pause is not None:
            parts.append(
                f"paused: {self._login_pause}; log in with "
                f"`zeta accounts login {self.config.provider} <name>`"
            )
        stall = self._provider_hold or self._stall
        if stall is not None:
            parts.append(f"stalled: {stall}")
        never = self.last_reconciled_seq == 0 or self._skip_only
        rows = self.state.unreconciled_rows(self._latest_seq)
        quiet = self._retry_clock() - self._last_progress
        if rows and (parts or never or quiet >= self.config.idle_seconds):
            since = datetime.fromtimestamp(self._last_progress, UTC)
            parts.append(f"behind: {rows} rows since {since.isoformat(timespec='seconds')}")
        elif rows:
            parts.append(f"pending: {rows} rows")
        failure = self.last_failure
        if failure is not None:
            parts.append(failure.status_line())
        if never and not parts:
            parts.append("behind: no reconcile yet")
        return "; ".join(parts) or "healthy"

    def terminal_receipts(self) -> tuple[TerminalReceipt, ...]:
        """Return durable terminal receipts for this session."""
        return self.state.terminal_receipts()

    def retry_terminal(self, key: str) -> bool:
        """Re-queue one terminal receipt for this session."""
        if self.state.broken is not None or self.scanner_failure is not None:
            return False
        self._login_retry_at = 0.0
        queued = self.state.retry_terminal(key, now=self._retry_clock())
        if queued and not self._closing:
            self._begin_work_cycle()
            self._wake.set()
            self._drained.clear()
            self._ensure_worker()
        return queued

    async def recovery_committed(
        self,
        *,
        quarantine_id: str,
        retained_last_sequence: int,
        memory_review_required: bool,
    ) -> None:
        """Apply a repaired transcript only on this reconciler's owner loop."""
        if not feature_enabled(
            self._storage_lease.observed_epoch, StorageFeature.TRANSCRIPT_REPAIR
        ):
            raise ProjectRegistryError("memory writes are unavailable before the writer epoch")
        generation = self.state.generation + 1
        await asyncio.to_thread(
            self.state.reset_for_recovery,
            generation=generation,
            retained_last_sequence=retained_last_sequence,
            quarantine_id=quarantine_id,
            paused=memory_review_required,
        )
        self._recovery_generation = generation
        self._recovery_cutoff = retained_last_sequence
        self._transcript_cursor = None
        self._pending.clear()
        self._resume_catch_up = not memory_review_required
        self._paused_for_recovery = memory_review_required
        if not memory_review_required:
            self._wake.set()
            self._drained.clear()
            self._ensure_worker()

    async def resume_recovery(
        self, root_session_id: str, quarantine_id: str
    ) -> str:
        """Commit one recovery review, then resume scanning from its cutoff."""
        if root_session_id != self.session_id:
            return "memory recovery: unavailable for this session"
        if not feature_enabled(
            self._storage_lease.observed_epoch, StorageFeature.TRANSCRIPT_REPAIR
        ):
            raise ProjectRegistryError("memory writes are unavailable before the writer epoch")

        def resume() -> int:
            with ConversationStore(
                self.session_dir.parent,
                session_id=self.session_id,
                cwd=self.session_dir,
                _storage_lease=self._storage_lease,
                _owner_surface="recovery",
                _recovery_owner=True,
            ) as store, store._append_lock():
                return resume_memory_review(
                    store.directory_fd, quarantine_id
                ).cutoff_sequence

        retained_last_sequence = await asyncio.to_thread(resume)
        await asyncio.to_thread(self.state.resume_recovery, quarantine_id)
        self._recovery_cutoff = retained_last_sequence
        self._paused_for_recovery = False
        self._resume_catch_up = True
        if not self._closing:
            self._drained.clear()
            self._ensure_worker()
            self._wake.set()
        return "memory recovery resumed"

    def activity(self, seq: int | None = None) -> None:
        """Report a transcript append after it has been durably persisted."""
        if (
            not self.config.enabled
            or self._closing
            or self._paused_for_recovery
            or self.state.broken is not None
            or (seq is not None and self._recovery_cutoff is not None and seq <= self._recovery_cutoff)
        ):
            return
        # the worker reads the authoritative durable sequence itself.
        if seq is not None:
            self._latest_seq = max(self._latest_seq, seq)
        if self._login_gate_closed():
            return
        self._begin_work_cycle()
        self._activity_generation += 1
        self._idle_deadline = self._clock() + self.config.idle_seconds
        self._ensure_worker()
        self._drained.clear()
        self._wake.set()

    def before_eviction(self, seq_start: int, seq_end: int) -> None:
        """Queue every sequence in the exact range that will leave context."""
        if (
            not self.config.enabled
            or self._closing
            or self.state.broken is not None
            or seq_end < seq_start
            or self._login_gate_closed()
        ):
            return
        self._begin_work_cycle()
        self._add_pending(seq_start, seq_end, "eviction")
        self._ensure_worker()
        self._drained.clear()
        self._wake.set()

    async def drain(self) -> None:
        """Wait until all work currently caused by activity has settled."""
        if not self.config.enabled or self.state.broken is not None or self._login_gate_closed():
            return
        self._begin_work_cycle()
        self._ensure_worker()
        self._wake.set()
        worker = self._worker_task
        stall_events = self._stall_events
        # a stopped worker, or one that stalls or is held during this drain, settles nothing more.
        while (
            worker is not None
            and not worker.done()
            and self._stall_events == stall_events
        ) and (
            self._busy
            or self._pending
            or self._resume_catch_up
            or self._early_pending_end is not None
            or bool(self._ready_retries())
            or self._seen_activity_generation < self._activity_generation
        ):
            self._drained.clear()
            await self._drained.wait()

    async def close(self) -> None:
        """Stop without starting provider work and bound any in-flight request."""
        self._closing = True
        self.notice = None
        self._wake.set()
        task = self._worker_task
        if task is None:
            await asyncio.to_thread(self._storage_lease.close)
            return
        done, _ = await asyncio.wait({task}, timeout=self.config.shutdown_grace_seconds)
        if done:
            await asyncio.gather(task, return_exceptions=True)
        else:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await asyncio.to_thread(self._storage_lease.close)

    def catch_up(self) -> None:
        """Queue durable transcript content left behind by an earlier shutdown."""
        if (
            not self.config.enabled
            or self._closing
            or self.state.broken is not None
            or self._login_gate_closed()
        ):
            return
        self._begin_work_cycle()
        self._resume_catch_up = True
        self._drained.clear()
        self._wake.set()

    def _begin_work_cycle(self) -> None:
        if self._drained.is_set() and not self._busy and not self._pending:
            self._retry_attempts_in_cycle.clear()

    def _ready_retries(self) -> tuple[ReconciliationWork, ...]:
        if self.state.broken is not None or self.scanner_failure is not None:
            return ()
        return tuple(
            work
            for work in self.state.ready_retries(self._retry_clock())
            if self._retry_attempts_in_cycle.get(work.key, 0) < MAX_SCHEDULED_ATTEMPTS
        )

    def _ensure_worker(self) -> None:
        if self.state.broken is not None:
            return
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker())
            self._worker_task.add_done_callback(lambda _task: self._drained.set())

    def _add_pending(self, start: int, end: int, *reasons: str) -> None:
        if self.state.broken is not None or self.state.scanner_failure is not None:
            return
        for uncovered_start, uncovered_end in self.state.uncovered_ranges(
            start, end, in_flight=self._in_flight
        ):
            merged = _PendingRange(uncovered_start, uncovered_end, set(reasons))
            remaining: list[_PendingRange] = []
            for item in self._pending:
                if item.key is not None or (
                    item.end + 1 < merged.start or merged.end + 1 < item.start
                ):
                    remaining.append(item)
                    continue
                merged.start = min(merged.start, item.start)
                merged.end = max(merged.end, item.end)
                merged.reasons.update(item.reasons)
            remaining.append(merged)
            self._pending = sorted(remaining, key=lambda item: item.start)

    def _queue_ready_retries(self) -> None:
        if self.state.broken is not None or self.scanner_failure is not None:
            return
        queued = {item.key for item in self._pending if item.key is not None}
        for work in self._ready_retries():
            if work.key in queued:
                continue
            self._pending.append(
                _PendingRange(
                    work.seq_start,
                    work.seq_end,
                    {work.reason, "scheduled-retry"},
                    key=work.key,
                )
            )
        self._pending.sort(key=lambda item: item.start)

    async def _scan_state(self) -> tuple[int, int, int]:
        result = await asyncio.to_thread(self._transcript_state)
        self._latest_seq = max(self._latest_seq, result[0])
        if self._transcript_scan_error is not None:
            failure = await asyncio.to_thread(
                self.state.record_scanner_failure,
                seq=self._transcript_scan_error_seq or self.last_reconciled_seq + 1,
                cause=self._transcript_scan_error,
                occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            if failure is not None:
                await asyncio.to_thread(self._append_failure_log, failure)
                self._publish_failure_notice()
        else:
            await asyncio.to_thread(self.state.clear_scanner_failure)
        return result

    async def _worker(self) -> None:
        while True:
            try:
                stop = await self._worker_iteration()
                self._stall = None
                if stop:
                    return
            except Exception as exc:  # noqa: BLE001 - one failed step must not end memory for the session
                await self._record_stall(type(exc).__name__)
                if self._closing:
                    return
                self._wake.clear()
                try:
                    await self._idle_wait(self._wake, self.config.idle_seconds)
                except TimeoutError:
                    pass

    async def _record_stall(self, error_type: str) -> None:
        cause = f"{error_type} while scheduling"
        self._stall_events += 1
        if cause == self._stall:
            # the same stall again: the status already shows it
            self._drained.set()
            return
        self._stall = cause
        await asyncio.to_thread(
            self.state.record_stall,
            stall_code="scheduling_error",
            detail=error_type,
            occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        if self.notice is not None and not self._closing:
            self.notice(f"automatic project-memory reconciliation stalled: {self._stall}")
        self._drained.set()

    def _provider_held(self, text: str | None) -> None:
        """Show a provider hold until it ends; the provider wakes it at the reset."""
        self._provider_hold = None if text is None else f"provider held: {text}"
        if self._provider_hold is None:
            return
        self._stall_events += 1
        self._drained.set()
        # one diagnostics row per hold notice, written off the event loop
        write = asyncio.get_running_loop().run_in_executor(
            None,
            functools.partial(
                self.state.record_stall,
                stall_code="provider_hold",
                detail=self.config.provider,
                occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )
        write.add_done_callback(_log_diagnostic_failure)
        if self.notice is not None and not self._closing:
            self.notice(f"automatic project-memory reconciliation stalled: {self._provider_hold}")

    async def _worker_iteration(self) -> bool:
        """Run one scheduling step; return True when the worker must stop."""
        if self._closing:
            self._drained.set()
            return True
        self._queue_ready_retries()
        if (
            self._early_pending_end is not None
            and self._early_deadline is not None
            and self._clock() >= self._early_deadline
        ):
            self._add_pending(
                self.last_reconciled_seq + 1,
                self._early_pending_end,
                "direct-user-turn",
            )
            self._early_pending_end = None
            self._early_deadline = None
            self._early_window_started_at = None
        if self._resume_catch_up:
            latest_seq, _, transcript_tokens = await self._scan_state()
            if latest_seq > self.last_reconciled_seq:
                await asyncio.to_thread(self._skip_stale_backlog, transcript_tokens)
                # queued retries and evictions must not extract rows the skip closed
                cursor = self.last_reconciled_seq
                self._pending = [
                    _PendingRange(max(item.start, cursor + 1), item.end, item.reasons, item.key)
                    for item in self._pending
                    if item.end > cursor and (item.key is None or item.start > cursor)
                ]
                self._add_pending(cursor + 1, latest_seq, "resume")
            self._resume_catch_up = False
        generation = self._activity_generation
        if generation != self._seen_activity_generation:
            (
                latest_seq,
                _transcript_bytes,
                transcript_tokens,
            ) = await self._scan_state()
            self._seen_activity_generation = generation
            growth = max(0, transcript_tokens - self.state.covered_tokens)
            if growth >= self.config.token_threshold:
                self._add_pending(
                    self.last_reconciled_seq + 1, latest_seq, "tokens"
                )
            early_turn = await asyncio.to_thread(
                self._completed_direct_user_turn, latest_seq
            )
            if early_turn is not None:
                completion_seq, debounce_seconds, max_wait_seconds = early_turn
                consumed = await asyncio.to_thread(
                    self.state.consume_early_trigger, completion_seq
                )
                if consumed:
                    self._early_pending_end = max(
                        self._early_pending_end or 0, completion_seq
                    )
                    now = self._clock()
                    if self._early_window_started_at is None:
                        self._early_window_started_at = now
                    self._early_deadline = min(
                        now + debounce_seconds,
                        self._early_window_started_at + max_wait_seconds,
                    )
        if self._pending:
            item = self._pending.pop(0)
            # before_eviction can fire during the interval sleep or mid-request;
            # the item covers its range.
            self._in_flight = (item.start, item.end)
            if item.key is not None:
                self._retry_attempts_in_cycle[item.key] = (
                    self._retry_attempts_in_cycle.get(item.key, 0) + 1
                )
            delay = self.config.minimum_interval - (
                self._clock() - self._last_request_finished
            )
            if delay > 0:
                await asyncio.sleep(delay)
            if self._closing:
                self._in_flight = None
                self._add_pending(item.start, item.end, *item.reasons)
                self._drained.set()
                return True
            self._busy = True
            provider_calls = self._provider_calls
            try:
                try:
                    with report_provider_holds(self._provider_held):
                        await self._reconcile_range(item)
                finally:
                    self._in_flight = None
                self._conflict_retries = 0
                self._stall = None
                if self._provider_calls != provider_calls:
                    self._login_pause = None
                    self._login_pause_announced = False
                    self._skip_only = False
                self._last_progress = self._retry_clock()
            except ProviderLoginRequiredError:
                self._pause_for_login()
                if not self._login_pause_announced:
                    self._login_pause_announced = True
                    await asyncio.to_thread(
                        self.state.record_pause,
                        provider=self.config.provider,
                        occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
                    )
                    if self.notice is not None:
                        self.notice(
                            "automatic project-memory reconciliation paused: "
                            f"{self._login_pause}. Run `zeta accounts login "
                            f"{self.config.provider} <name>`, set `[memory] model` "
                            "in settings.toml to a model on a logged-in provider, or set "
                            "`[memory] auto = false`. Reconciliation resumes on its own after "
                            "`zeta accounts login`; until then it retries at most once per "
                            f"{self.config.retry_backoff_seconds:g} s."
                        )
                return True
            except _ConcurrentMemoryUpdate:
                self._conflict_retries += 1
                if not self._closing:
                    if item.key is None:
                        self._add_pending(item.start, item.end, *item.reasons)
                    else:
                        self._pending.append(item)
                        self._pending.sort(key=lambda pending: pending.start)
                    # Each conflict costs paid model calls, so persistent contention
                    # backs off to the failure-retry pace; the capped exponent keeps
                    # the delay finite however long the contention lasts.
                    await asyncio.sleep(
                        min(
                            0.05 * 2 ** min(self._conflict_retries - 1, 16),
                            self.config.retry_backoff_seconds,
                        )
                    )
            except _TranscriptScanError:
                await self._scan_state()
            except Exception as exc:  # noqa: BLE001 - isolate background work
                failure = await asyncio.to_thread(
                    self.state.record_failure,
                    seq_start=item.start,
                    seq_end=item.end,
                    validation_summary=_failure_summary(exc),
                    reason="+".join(sorted(item.reasons)),
                    usage={},
                    retry_backoff_seconds=self.config.retry_backoff_seconds,
                    now=self._retry_clock(),
                    occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
                )
                await asyncio.to_thread(self._append_failure_log, failure)
                self._publish_failure_notice()
            finally:
                self._busy = False
                self._last_request_finished = self._clock()
                self._idle_deadline = self._clock() + self.config.idle_seconds
                if self._login_pause is not None:
                    self._drained.set()
            return False
        self._drained.set()
        if self._closing:
            return True
        self._wake.clear()
        if self._activity_generation != self._seen_activity_generation:
            return False
        timeout = None
        if self._idle_deadline is not None:
            timeout = max(0.0, self._idle_deadline - self._clock())
        if self._early_deadline is not None:
            early_timeout = max(0.0, self._early_deadline - self._clock())
            timeout = (
                early_timeout if timeout is None else min(timeout, early_timeout)
            )
        exhausted_retry_keys = frozenset(
            key
            for key, attempts in self._retry_attempts_in_cycle.items()
            if attempts >= MAX_SCHEDULED_ATTEMPTS
        )
        retry_after = self.state.next_retry_after(exclude=exhausted_retry_keys)
        if retry_after is not None:
            retry_timeout = max(0.0, retry_after - self._retry_clock())
            timeout = (
                retry_timeout if timeout is None else min(timeout, retry_timeout)
            )
        try:
            await self._idle_wait(self._wake, timeout)
        except TimeoutError:
            now = self._clock()
            if self._idle_deadline is not None and now >= self._idle_deadline:
                latest_seq, _, _ = await self._scan_state()
                if latest_seq > self.last_reconciled_seq:
                    self._add_pending(
                        self.last_reconciled_seq + 1, latest_seq, "idle"
                    )
                    self._drained.clear()
                self._idle_deadline = now + self.config.idle_seconds
        return False

    async def _reconcile_range(self, item: _PendingRange) -> None:
        cursor = item.start
        # the one read position for this item: each chunk resumes where the last ended.
        after = self.state.position_before(cursor)
        reason = "+".join(sorted(item.reasons))
        retry_outcomes: list[ReconciliationOutcome] = []
        while cursor <= item.end:
            if self._closing:
                return
            rows, positions, scanned_end = await asyncio.to_thread(
                self._transcript_chunk, cursor, item.end, after
            )
            if self._transcript_scan_error is not None:
                raise _TranscriptScanError(self._transcript_scan_error)
            if not rows:
                if scanned_end < cursor:
                    break
                end_offset, end_tokens = positions[scanned_end]
                if item.key is not None:
                    retry_outcomes.append(
                        ReconciliationOutcome(
                            seq_start=cursor,
                            seq_end=scanned_end,
                            end_offset=end_offset,
                            end_tokens=end_tokens,
                            usage={},
                        )
                    )
                else:
                    await asyncio.to_thread(
                        self.state.record_success,
                        seq_start=cursor,
                        seq_end=scanned_end,
                        reason=reason,
                        end_offset=end_offset,
                        end_tokens=end_tokens,
                    )
                cursor = scanned_end + 1
                after = (scanned_end, end_offset, end_tokens)
                continue
            raw_transcript = Transcript(self.session_id, tuple(rows))
            first_seq = int(raw_transcript.rows[0]["seq"])
            entries = 0
            selected_start = first_seq
            selected_end = first_seq
            failure: Exception | None = None
            terminal_failure = False
            usage: dict[str, int] = {}
            for attempt in range(self.config.cas_retries):
                try:
                    today = datetime.now(UTC).date()
                    try:
                        snapshot = await asyncio.to_thread(
                            self.registry.memory_snapshot, self.project_id
                        )
                    except UnsupportedMemoryFormatError:
                        try:
                            entry_result = await reconcile_entry_range(
                                registry=self.registry,
                                project_id=self.project_id,
                                transcript=raw_transcript,
                                reconciliation_key=self.state.reconciliation_key,
                                invoke=self._call_provider,
                                cas_retries=self.config.cas_retries,
                                as_of=today,
                                now=datetime.now(UTC)
                                .isoformat(timespec="microseconds")
                                .replace("+00:00", "Z"),
                            )
                        except EntryReconciliationConflict as exc:
                            raise _ConcurrentMemoryUpdate from exc
                        except EntryReconciliationFailure as exc:
                            usage = dict(exc.usage)
                            raise
                        selected_start = entry_result.seq_start
                        selected_end = entry_result.seq_end
                        usage = dict(entry_result.usage)
                        entries = len(entry_result.changed_entry_ids)
                        if entry_result.rejected_groups and not entries:
                            reasons = Counter(
                                group.split(": ", 1)[1][:240]
                                if ": " in group
                                else group[:240]
                                for group in entry_result.rejected_groups
                            )
                            await asyncio.to_thread(
                                self._append_diagnostic_record,
                                {
                                    "kind": "rejected_only",
                                    "occurred_at": datetime.now(UTC).isoformat(
                                        timespec="seconds"
                                    ),
                                    "seq_start": selected_start,
                                    "seq_end": selected_end,
                                    "rejected_groups": len(
                                        entry_result.rejected_groups
                                    ),
                                    "reasons": dict(sorted(reasons.items())),
                                },
                            )
                        break
                    request = prepare_request(
                        raw_transcript,
                        snapshot.contents,
                        as_of=today,
                        max_bytes=_MAX_REQUEST_BYTES - _REPAIR_PROMPT_BYTES,
                    )
                    if not request.transcript.rows:
                        return
                    selected_start = int(request.transcript.rows[0]["seq"])
                    selected_end = int(request.transcript.rows[-1]["seq"])
                    budget = CompletionRetryBudget()
                    try:
                        raw_text, first_usage = await self._invoke_request(
                            request.prompt, budget
                        )
                        usage = self._sum_usage(usage, first_usage)
                        proposal = parse_proposal(
                            raw_text,
                            expected_digest=snapshot.digest,
                            transcript=request.transcript,
                            as_of=today,
                        )
                    except RequestTooLargeError:
                        raise
                    except ReconciliationError as first_error:
                        repair_prompt = self._repair_prompt(request.prompt, first_error)
                        raw_text, repair_usage = await self._invoke_request(
                            repair_prompt, budget
                        )
                        usage = self._sum_usage(usage, repair_usage)
                        proposal = parse_proposal(
                            raw_text,
                            expected_digest=snapshot.digest,
                            transcript=request.transcript,
                            as_of=today,
                        )
                    updates = {
                        replacement.name: replacement.content
                        for replacement in proposal.replacements
                    }
                    if not updates:
                        break
                    provenance = {
                        "session_id": self.session_id,
                        "seq_start": selected_start,
                        "seq_end": selected_end,
                        "model": self.config.model,
                        "usage": usage,
                    }
                    try:
                        result = await asyncio.to_thread(
                            self.registry.compare_and_swap_memory,
                            self.project_id,
                            expected_digest=proposal.base_digest,
                            updates=updates,
                            provenance=provenance,
                        )
                        entries = len(updates) if result.changed else 0
                    except ProjectRegistryError as exc:
                        if "digest mismatch" in str(exc):
                            if attempt + 1 < self.config.cas_retries:
                                continue
                            raise _ConcurrentMemoryUpdate from exc
                        raise ReconciliationError(
                            "project memory update failed"
                        ) from exc
                    break
                except (ProviderLoginRequiredError, _ConcurrentMemoryUpdate):
                    raise
                except Exception as unit_error:  # noqa: BLE001 - durable failure receipt
                    failure = unit_error
                    terminal_failure = isinstance(unit_error, RequestTooLargeError)
                    break
            else:
                raise _ConcurrentMemoryUpdate

            # outcomes start at `cursor`: rows before `selected_start` were filtered out.
            end_offset, end_tokens = positions[selected_end]
            if failure is not None:
                summary = _failure_summary(failure)
                if item.key is not None:
                    retry_outcomes.append(
                        ReconciliationOutcome(
                            seq_start=cursor,
                            seq_end=selected_end,
                            end_offset=end_offset,
                            end_tokens=end_tokens,
                            usage=usage,
                            validation_summary=summary,
                            terminal=terminal_failure,
                        )
                    )
                else:
                    recorded = await asyncio.to_thread(
                        self.state.record_failure,
                        seq_start=cursor,
                        seq_end=selected_end,
                        validation_summary=summary,
                        reason=reason,
                        usage=usage,
                        retry_backoff_seconds=self.config.retry_backoff_seconds,
                        now=self._retry_clock(),
                        occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
                        end_offset=end_offset,
                        end_tokens=end_tokens,
                        terminal=terminal_failure,
                    )
                    await asyncio.to_thread(self._append_failure_log, recorded)
                    self._publish_failure_notice()
            else:
                if item.key is not None:
                    retry_outcomes.append(
                        ReconciliationOutcome(
                            seq_start=cursor,
                            seq_end=selected_end,
                            end_offset=end_offset,
                            end_tokens=end_tokens,
                            usage=usage,
                            entries=entries,
                        )
                    )
                else:
                    await asyncio.to_thread(
                        self.state.record_success,
                        seq_start=cursor,
                        seq_end=selected_end,
                        reason=reason,
                        end_offset=end_offset,
                        end_tokens=end_tokens,
                        usage=usage,
                        entries=entries,
                        occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
                    )
            cursor = selected_end + 1
            after = (selected_end, end_offset, end_tokens)

        if item.key is not None and retry_outcomes:
            failures = await asyncio.to_thread(
                self.state.record_retry_outcomes,
                item.key,
                tuple(retry_outcomes),
                reason=reason,
                retry_backoff_seconds=self.config.retry_backoff_seconds,
                now=self._retry_clock(),
                occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            for failure in failures:
                await asyncio.to_thread(self._append_failure_log, failure)
            if failures:
                self._publish_failure_notice()

    def _call_provider(
        self, prompt: str, budget: CompletionRetryBudget
    ) -> InvokeResult | Awaitable[InvokeResult]:
        """Count every provider call; a login pause clears only after a counted success."""
        self._provider_calls += 1
        try:
            inspect.signature(self.invoke).bind(prompt, budget)
        except TypeError:
            return self.invoke(prompt)  # type: ignore[call-arg]
        return self.invoke(prompt, budget)

    async def _invoke_request(
        self, prompt: str, budget: CompletionRetryBudget
    ) -> tuple[str, dict[str, int]]:
        if self._closing:
            raise asyncio.CancelledError
        raw = self._call_provider(prompt, budget)
        if inspect.isawaitable(raw):
            # test-contract: seam provider completion owns its request deadlines
            raw = await raw
        if isinstance(raw, ReconciliationResponse):
            return raw.text, dict(raw.usage)
        return raw, {}

    @staticmethod
    def _sum_usage(total: dict[str, int], addition: dict[str, int]) -> dict[str, int]:
        result = dict(total)
        for key, value in addition.items():
            if type(value) is int and value >= 0:
                result[key] = result.get(key, 0) + value
        return result

    @staticmethod
    def _repair_prompt(prompt: str, error: ReconciliationError) -> str:
        message = str(error).replace("\n", " ")[:240]
        return (
            f"Your prior response failed validation: {message}. "
            "Return a corrected JSON object. Cite only top-level seq values shown "
            f"in Completed transcript rows.\n{prompt}"
        )

    def _pause_for_login(self) -> None:
        provider = self.config.provider
        self._login_pause = (
            f"model {self.config.model} uses provider {provider}, but {provider} is not logged in"
        )
        self._login_retry_at = self._retry_clock() + self.config.retry_backoff_seconds
        self._login_credential = self._credential_generation()
        self._pending.clear()
        self._resume_catch_up = False
        self._early_pending_end = None
        self._early_deadline = None
        self._early_window_started_at = None

    def _login_gate_closed(self) -> bool:
        """While paused for login, open for one attempt per backoff, or at once after a re-login."""
        return (
            self._login_pause is not None
            and self._retry_clock() < self._login_retry_at
            and self._credential_generation() == self._login_credential
        )

    def _publish_failure_notice(self) -> None:
        if self.notice is not None and not self._closing:
            status = self.automatic_memory_status
            self.notice(
                status
                if self.scanner_failure is not None
                else f"memory update failed: {status}"
            )

    def _append_failure_log(self, failure: ReconciliationFailure) -> None:
        self._append_diagnostic_record(
            {
                "occurred_at": failure.occurred_at,
                "message": failure.message,
                "seq_start": failure.seq_start,
                "seq_end": failure.seq_end,
                "terminal": failure.terminal,
            }
        )

    def _append_diagnostic_record(self, record: dict[str, object]) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True).encode() + b"\n"
        try:
            previous = self.failure_log_path.read_bytes()
        except FileNotFoundError:
            previous = b""
        records = (previous + line).splitlines(keepends=True)
        payload = b""
        for line_record in reversed(records):
            if payload and len(line_record) + len(payload) > _MAX_FAILURE_LOG_BYTES:
                break
            payload = line_record + payload
        fd, temporary = tempfile.mkstemp(
            prefix=".memory-reconcile-errors-", dir=self.session_dir
        )
        try:
            os.fchmod(fd, 0o600)
            write_all(fd, payload)
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(temporary, self.failure_log_path)
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def _memory_profile(self) -> str | None:
        """Return the format-2 memory profile, or None for any other format."""
        transactions = self.registry.memory_transactions
        generation = transactions.state_generation(self.project_id)
        # the full snapshot read costs ~20 ms; re-read the profile only after memory changes.
        if self._profile is None or self._profile[0] != generation:
            try:
                projection = transactions.read(self.project_id)
                profile = (
                    projection.snapshot.state.schema.profile
                    if projection.format == 2
                    else None
                )
            except UnsupportedMemoryFormatError:
                profile = None
            self._profile = (generation, profile)
        return self._profile[1]

    def _completed_direct_user_turn(
        self, latest_seq: int
    ) -> tuple[int, float, float] | None:
        """Return the newest unseen completed turn and its profile delays."""
        profile = self._memory_profile()
        if profile is None:
            return None
        debounce = self.config.early_trigger_debounce_seconds
        if debounce is None:
            debounce = early_update_debounce_seconds(profile)
        max_wait = self.config.early_trigger_max_wait_seconds
        if max_wait is None:
            max_wait = early_update_max_wait_seconds(profile)
        if debounce is None or max_wait is None:
            return None
        path = self.session_dir / "conversation.jsonl"
        try:
            with path.open("rb") as handle:
                size = handle.seek(0, os.SEEK_END)
                start = max(0, size - _MAX_TRANSCRIPT_CHUNK_BYTES)
                handle.seek(start)
                if start:
                    handle.readline()
                lines = handle.readlines()
            rows = [json.loads(line) for line in lines if line.strip()]
        except (OSError, json.JSONDecodeError):
            return None
        direct_user_pending = False
        newest_completion = 0
        for row in rows:
            if (
                not isinstance(row, dict)
                or row.get("type") != "message"
                or type(row.get("seq")) is not int
                or int(row["seq"]) > latest_seq
            ):
                continue
            message_data = row.get("data")
            message = (
                message_data.get("message") if isinstance(message_data, dict) else None
            )
            if not isinstance(message, dict):
                continue
            metadata = message.get("metadata")
            if (
                message.get("role") == "user"
                and message.get("tool_result") is None
                and isinstance(metadata, dict)
                and metadata.get(MESSAGE_ORIGIN_METADATA) == MessageOrigin.USER
            ):
                direct_user_pending = True
                continue
            if (
                direct_user_pending
                and message.get("role") == "assistant"
                and isinstance(metadata, dict)
                and metadata.get("response_state") == ASSISTANT_RESPONSE_COMPLETED
            ):
                newest_completion = int(row["seq"])
                direct_user_pending = False
        if newest_completion <= self.state.early_trigger_seq:
            return None
        return newest_completion, debounce, max_wait

    @staticmethod
    def _transcript_evidence(
        handle: object, identity: tuple[int, int], size: int, offset: int
    ) -> _TranscriptEvidence:
        assert offset <= size
        prefix_start = max(0, offset - 64)
        handle.seek(prefix_start)
        return _TranscriptEvidence(
            identity, size, offset, handle.read(offset - prefix_start)
        )

    @classmethod
    def _valid_transcript_evidence(
        cls,
        handle: object,
        stat: os.stat_result,
        evidence: _TranscriptEvidence | None,
    ) -> bool:
        if evidence is None or evidence.offset > stat.st_size:
            return False
        identity = (stat.st_dev, stat.st_ino)
        current = cls._transcript_evidence(
            handle, identity, stat.st_size, evidence.offset
        )
        return (
            current.identity == evidence.identity
            and current.prefix_tail == evidence.prefix_tail
        )

    @staticmethod
    def _row_seq(raw: bytes) -> int | None:
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        seq = value.get("seq") if isinstance(value, dict) else None
        return seq if type(seq) is int else None

    @staticmethod
    def _parse_transcript_row(raw: bytes) -> dict[str, object]:
        try:
            value = load_session_json(raw)
        except ConversationIntegrityError as exc:
            raise _TranscriptScanError("malformed conversation row") from exc
        if not isinstance(value, dict):
            raise _TranscriptScanError("conversation row is not an object")
        entry_type = value.get("type")
        if entry_type == "header":
            header = value.get("data")
            if (
                not isinstance(header, dict)
                or header.get("schema") != "zeta.conversation.v1"
            ):
                raise _TranscriptScanError("unsupported conversation header")
        elif entry_type not in CONVERSATION_ENTRY_TYPES:
            raise _TranscriptScanError("unsupported conversation entry type")
        return value

    def _transcript_state(self) -> tuple[int, int, int]:
        path = self.session_dir / "conversation.jsonl"
        try:
            with path.open("rb") as handle:
                stat = os.fstat(handle.fileno())
                cursor = self._transcript_cursor
                incremental = cursor is not None and self._valid_transcript_evidence(
                    handle, stat, cursor.evidence
                )
                if incremental and cursor is not None:
                    latest = cursor.latest_seq
                    tokens = cursor.tokens
                    offset = cursor.evidence.offset
                    handle.seek(offset)
                else:
                    latest = 0
                    tokens = 0
                    offset = 0
                    handle.seek(0)
                self._transcript_scan_error = None
                self._transcript_scan_error_seq = None
                for raw in handle:
                    if not raw.endswith(b"\n"):
                        break
                    try:
                        value = self._parse_transcript_row(raw)
                    except _TranscriptScanError as exc:
                        self._transcript_scan_error = str(exc)
                        self._transcript_scan_error_seq = (
                            self._row_seq(raw) or latest + 1
                        )
                        break
                    offset = handle.tell()
                    seq = value.get("seq") if isinstance(value, dict) else None
                    if type(seq) is int:
                        latest = max(latest, seq)
                        tokens += estimated_text_tokens(raw.decode("utf-8"))
                identity = (stat.st_dev, stat.st_ino)
                evidence = self._transcript_evidence(
                    handle, identity, stat.st_size, offset
                )
                self._transcript_cursor = _TranscriptCursor(evidence, latest, tokens)
                return latest, offset, tokens
        except FileNotFoundError:
            self._transcript_cursor = None
            return 0, 0, 0

    def _skip_stale_backlog(self, transcript_tokens: int) -> None:
        """Close unreconciled rows older than the catch-up window with a skip receipt."""
        window_start = transcript_tokens - _CATCH_UP_WINDOW_TOKENS
        covered = self.state.covered_ranges()
        skip_end: tuple[int, int, int] | None = None
        skipped_rows = skipped_bytes = tokens = 0
        try:
            with (self.session_dir / "conversation.jsonl").open("rb") as handle:
                for raw in handle:
                    if not raw.endswith(b"\n") or tokens >= window_start:
                        break
                    seq = self._row_seq(raw)
                    if seq is None:
                        continue
                    tokens += estimated_text_tokens(raw.decode("utf-8"))
                    skip_end = (seq, handle.tell(), tokens)
                    while covered and covered[0][1] < seq:
                        covered.pop(0)
                    if seq > self.state.seq and not (covered and covered[0][0] <= seq):
                        skipped_rows += 1
                        skipped_bytes += len(raw)
        except FileNotFoundError:
            return
        if skip_end is None or skip_end[0] <= self.state.seq or not skipped_rows:
            return
        seq_end, end_offset, end_tokens = skip_end
        seq_start = self.state.seq + 1
        self._skip_only = self._skip_only or self.state.seq == 0
        self.state.record_skip(
            seq_start=seq_start,
            seq_end=seq_end,
            end_offset=end_offset,
            end_tokens=end_tokens,
            summary=(
                f"skipped on resume: {skipped_rows} unextracted rows in seq "
                f"{seq_start}-{seq_end} were older than the "
                f"{_CATCH_UP_WINDOW_TOKENS}-token catch-up window"
            ),
            estimated_calls=-(-skipped_bytes // _SKIPPED_BYTES_PER_CALL),
            occurred_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )

    @classmethod
    def _row_ends_at(
        cls, handle: object, stat: os.stat_result, seq: int, offset: int
    ) -> bool:
        """Return whether the row of `seq` ends exactly at byte `offset`."""
        if offset > stat.st_size:
            return False
        handle.seek(offset - 1)
        if handle.read(1) != b"\n":
            return False
        row_start = offset - 1
        blocks: list[bytes] = []
        while row_start > 0:
            block = min(_ROW_SEEK_BLOCK_BYTES, row_start)
            handle.seek(row_start - block)
            data = handle.read(block)
            newline = data.rfind(b"\n")
            if newline >= 0:
                blocks.append(data[newline + 1 :])
                break
            blocks.append(data)
            row_start -= block
        return cls._row_seq(b"".join(reversed(blocks))) == seq

    def _transcript_chunk(
        self, start: int, end: int, after: tuple[int, int, int]
    ) -> tuple[list[dict[str, object]], dict[int, tuple[int, int]], int]:
        """Return projected rows and positions at each selectable end and the scan end.

        `after` is `(seq, end_offset, end_tokens)` of a row below `start`; the read
        resumes there when that row still ends at that offset, else at byte zero.
        """
        path = self.session_dir / "conversation.jsonl"
        rows: list[dict[str, object]] = []
        positions: dict[int, tuple[int, int]] = {}
        size = tokens = 0
        scanned_end = start - 1
        scanned_position = (0, 0)
        try:
            with path.open("rb") as handle:
                stat = os.fstat(handle.fileno())
                after_seq, after_offset, after_tokens = after
                if (
                    after_offset > 0
                    and after_seq < start
                    and self._row_ends_at(handle, stat, after_seq, after_offset)
                ):
                    handle.seek(after_offset)
                    tokens = after_tokens
                    scanned_end = after_seq
                else:
                    handle.seek(0)
                for raw in handle:
                    if not raw.endswith(b"\n"):
                        break
                    try:
                        value = self._parse_transcript_row(raw)
                    except _TranscriptScanError as exc:
                        self._transcript_scan_error = str(exc)
                        self._transcript_scan_error_seq = (
                            self._row_seq(raw) or scanned_end + 1
                        )
                        break
                    offset = handle.tell()
                    seq = value.get("seq") if isinstance(value, dict) else None
                    if type(seq) is not int:
                        continue
                    tokens += estimated_text_tokens(raw.decode("utf-8"))
                    if seq < start:
                        continue
                    if seq > end:
                        break
                    projected = project_transcript_row(value)
                    if projected is not None:
                        projected_size = len(
                            json.dumps(projected, ensure_ascii=False).encode("utf-8")
                        )
                        if rows and size + projected_size > _MAX_TRANSCRIPT_CHUNK_BYTES:
                            break
                        rows.append(projected)
                        positions[seq] = (offset, tokens)
                        size += projected_size
                    scanned_end = seq
                    scanned_position = (offset, tokens)
        except FileNotFoundError:
            pass
        if scanned_end >= start:
            positions[scanned_end] = scanned_position
        return rows, positions, scanned_end
