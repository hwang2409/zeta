"""Own one provider completion from attempt creation through cleanup."""

from __future__ import annotations

import asyncio
import errno
import math
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import partial, wraps
from typing import Any, Protocol, runtime_checkable

import httpx

from ..core.abort import AbortSignal
from ..core.checkpoints import ConversationEntry
from ..core.http_privacy import response_from_error
from ..core.session_tree_budget import (
    AttemptLease,
    BudgetUsageError,
    TurnLease,
    observed_tokens,
)
from ..core.thread_call import run_must_complete_thread_call
from ..oauth import ProviderLoginRequiredError
from ..protocol.types import (
    Message,
    StreamEvent,
    StreamEventType,
    ToolSchema,
    ToolUseContent,
)
from ..runtime._async_close import is_control_exception, merge_exception
from ..telemetry.fact_versions import decision
from ..telemetry.facts import (
    Decision,
    DecisionFact,
    Kind,
    LinkFact,
    Operation,
    OperationOutcome,
    PhaseFact,
    Result,
    RetryReason,
    RetryStage,
    open_provider_code,
)
from ..telemetry.final_body import current_logical_call, use_logical_call
from .must_complete_close import (
    DeadlineClock,
    MonotonicDeadlineClock,
    MustCompleteClose,
    task_is_cancelling,
)
from .rate_limit_hold import (
    RATE_LIMIT_CREDENTIAL_POLL_SECONDS,
    RATE_LIMIT_PROBE_SECONDS,
    HeldAttempts,
    credential_fingerprint,
    is_rate_limit_hold,
    rate_limit_hold_text,
    retry_after_seconds,
    subscription_limit_wait,
)

MAX_PROVIDER_ATTEMPTS = 5
MAX_PROVIDER_RETRY_SECONDS = 60.0
MAX_PROVIDER_RETRY_DELAY_SECONDS = 30.0
MAX_ACCOUNT_LOCK_ATTEMPTS = 5
MAX_ACCOUNT_LOCK_RETRY_SECONDS = 120.0
TRANSPORT_IDLE_SECONDS = 90.0
MAX_STALL_RETRIES = 2
MAX_INVALID_REQUEST_RETRIES = 1
MODEL_PROGRESS_IDLE_SECONDS = 15 * 60.0
_RETRYABLE_STATUS_CODES = {
    408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529
}
_TERMINAL_ERROR_CODES = {
    "auth_error",
    "authentication_error",
    "context_length_exceeded",
    "permission_denied",
    "permission_error",
}


class CompletionClock(DeadlineClock, Protocol):
    def call_at(self, deadline: float, callback: Callable[[], None]) -> Callable[[], None]: ...


class ResetPolicy(Enum):
    ALLOW_ASSISTANT_RESET = auto()
    NO_RESET = auto()


class TransportActivity(Enum):
    TRANSPORT_ONLY = auto()
    MODEL_PROGRESS = auto()


@dataclass(frozen=True, slots=True)
class AttemptSignal:
    activity: TransportActivity
    event: StreamEvent | None = None



def _first_provider_error(*errors: BaseException | None) -> BaseException | None:
    for error in errors:
        current = error
        while isinstance(current, BaseException):
            if not is_control_exception(current):
                return current
            current = current.__cause__
    return None


def select_completion_outcome(
    primary: BaseException | None,
    producer: BaseException | None,
    cleanup: BaseException,
) -> BaseException:
    """Select the visible outcome while preserving provider failure causes."""
    selected = merge_exception(primary, cleanup)
    if is_control_exception(selected):
        provider_error = _first_provider_error(producer, cleanup, primary)
        if provider_error is not None:
            selected.__cause__ = provider_error
            selected.__context__ = provider_error
    return selected


@dataclass(frozen=True, slots=True)
class RetryPlan:
    attempt: int
    reason: str
    delay: float
    is_stall: bool = False
    is_account_lock: bool = False
    is_rate_limit_hold: bool = False
    retry_after: float | None = None
    subscription_limit: Any = None


@dataclass(slots=True)
class CompletionRetryBudget:
    """Bound all attempts for related completion requests."""

    attempts: int = 0
    max_attempts: int = MAX_PROVIDER_ATTEMPTS
    retry_wait_seconds: float = 0.0
    original_error: Any | None = None
    first_failure_retryable: bool = False
    first_failure_code: str = "provider_error"
    first_failure_at: float | None = None
    failure_elapsed: float = 0.0
    exhausted: bool = False
    max_stall_retries: int = MAX_STALL_RETRIES
    stall_retries: int = 0
    max_invalid_request_retries: int = MAX_INVALID_REQUEST_RETRIES
    invalid_request_retries: int = 0
    excluded_stall_seconds: float = 0.0
    records: list[dict[str, object]] = field(default_factory=list)
    attempt_records: list[dict[str, object]] = field(default_factory=list)
    started_at: float | None = None
    account_lock_attempts: int = 0
    account_lock_started_at: float | None = None
    account_lock_exclusion_started_at: float | None = None
    excluded_account_lock_seconds: float = 0.0
    attempt_started_at: float | None = None
    committed: bool = False
    # False: a subscription limit ends the turn instead of holding it (root notification turns)
    hold_subscription_limit: bool = True
    # False: a long rate limit ends the turn as exhausted and records its Retry-After here
    hold_rate_limit: bool = True
    refused_retry_after: float | None = None
    # the current hold episode, until the attempt answers, another plan follows, or a writer takes it
    held: HeldAttempts | None = None
    # the one record each hold reason keeps in ``records``: hold probes are outside the attempt bound
    hold_record_index: dict[str, int] = field(default_factory=dict)

    def take_held(self) -> HeldAttempts | None:
        """Return the hold episode for one durable record and forget it."""
        held, self.held = self.held, None
        return held

    def _attempt_limit_reached(self) -> bool:
        # lock waits have their own bound in _plan_account_lock
        return self.attempts - self.account_lock_attempts >= self.max_attempts

    def start_attempt(
        self,
        owner: str,
        now: float,
        *,
        is_stall: bool = False,
        is_rate_limit_hold: bool = False,
    ) -> bool:
        del is_stall
        if is_rate_limit_hold:
            self.attempt_started_at = now
            self.attempt_records.append(
                {"attempt": self.attempts, "owner": owner, "probe": True}
            )
            return True
        if self._attempt_limit_reached():
            self.exhausted = True
            self.records.append({"decision": "budget-exhausted"})
            return False
        self.attempts += 1
        self.attempt_started_at = now
        self.attempt_records.append({"attempt": self.attempts, "owner": owner})
        return True

    def plan(
        self,
        source: BaseException | object,
        now: float,
        *,
        event_data: Mapping[str, Any] | None = None,
    ) -> RetryPlan | None:
        first_failure = self.original_error is None
        retryable = retryable_provider_error(source, event_data)
        if first_failure:
            self.original_error = source
            self.first_failure_retryable = retryable
            self.first_failure_at = now
            code = getattr(source, "code", None)
            if code in ("server_error", "timeout", "transport_error", "http_error", "stream_error", "account_lock_timeout"):
                self.first_failure_code = code
        assert self.first_failure_at is not None
        self.failure_elapsed = max(0.0, now - self.first_failure_at)
        limit = getattr(source, "subscription_limit", None)
        if limit is not None and not self.exhausted and self.hold_subscription_limit:
            wait = subscription_limit_wait(limit.hold_until.timestamp(), time.time())
            return RetryPlan(
                attempt=self.attempts,
                reason="subscription_limit",
                delay=wait,
                is_rate_limit_hold=True,
                retry_after=wait,
                subscription_limit=limit,
            )
        if self.exhausted or not retryable:
            return None
        is_account_lock = getattr(source, "code", None) == "account_lock_timeout"
        if is_account_lock:
            return self._plan_account_lock(source, now, event_data)
        if self.started_at is None:
            self.started_at = now
            self.excluded_stall_seconds = 0.0
            self.excluded_account_lock_seconds = 0.0
            self.account_lock_exclusion_started_at = None
        elif self.account_lock_exclusion_started_at is not None:
            self.excluded_account_lock_seconds += (
                now - self.account_lock_exclusion_started_at
            )
            self.account_lock_exclusion_started_at = None
        generic_attempts = self.attempts - self.account_lock_attempts
        explicit_retry_after = retry_after_seconds(source, event_data)
        if self._attempt_limit_reached():
            self.exhausted = True
            self.records.append({"decision": "budget-exhausted"})
            return None
        delay = retry_wait_seconds(source, generic_attempts, event_data)
        is_stall = bool(getattr(source, "is_stall", False))
        stall_seconds = getattr(source, "stall_seconds", 0.0)
        has_stall_duration = isinstance(stall_seconds, (int, float)) and stall_seconds > 0
        if is_stall:
            if has_stall_duration and not first_failure:
                self.excluded_stall_seconds += float(stall_seconds)
            if self.stall_retries >= self.max_stall_retries:
                self.exhausted = True
                self.records.append({"decision": "budget-exhausted"})
                return None
            self.stall_retries += 1
        if getattr(source, "retry_reason", None) == "invalid_request_error":
            # A provider-side pre-output stream error gets one retry, then stays terminal.
            if self.invalid_request_retries >= self.max_invalid_request_retries:
                self.exhausted = True
                self.records.append({"decision": "budget-exhausted"})
                return None
            self.invalid_request_retries += 1
        assert self.started_at is not None
        elapsed = (
            now
            - self.started_at
            - self.excluded_stall_seconds
            - self.excluded_account_lock_seconds
        )
        if (
            is_rate_limit_hold(source, explicit_retry_after)
            and elapsed + delay > MAX_PROVIDER_RETRY_SECONDS
        ):
            if self.hold_rate_limit:
                return RetryPlan(
                    attempt=self.attempts,
                    reason=retry_reason(source),
                    delay=min(delay, RATE_LIMIT_PROBE_SECONDS),
                    is_rate_limit_hold=True,
                    retry_after=explicit_retry_after,
                )
            # refused: the exhausted branch below has the same condition and ends the turn
            self.refused_retry_after = explicit_retry_after
        if (not is_stall or has_stall_duration) and elapsed + delay > MAX_PROVIDER_RETRY_SECONDS:
            self.exhausted = True
            record: dict[str, object] = {"decision": "budget-exhausted"}
            if explicit_retry_after is not None:
                record["retry_after"] = explicit_retry_after
            self.records.append(record)
            return None
        return RetryPlan(
            attempt=self.attempts + 1,
            reason=retry_reason(source),
            delay=delay,
            is_stall=is_stall,
        )

    def _plan_account_lock(
        self,
        source: BaseException | object,
        now: float,
        event_data: Mapping[str, Any] | None,
    ) -> RetryPlan | None:
        if self.account_lock_exclusion_started_at is None:
            self.account_lock_exclusion_started_at = self.attempt_started_at or now
        if self.account_lock_started_at is None:
            self.account_lock_started_at = self.account_lock_exclusion_started_at
        self.account_lock_attempts += 1
        delay = retry_wait_seconds(source, self.account_lock_attempts, event_data)
        elapsed = now - self.account_lock_started_at
        if (
            self.account_lock_attempts >= MAX_ACCOUNT_LOCK_ATTEMPTS
            or elapsed + delay > MAX_ACCOUNT_LOCK_RETRY_SECONDS
        ):
            self.exhausted = True
            self.records.append({"decision": "budget-exhausted"})
            return None
        return RetryPlan(
            attempt=self.attempts + 1,
            reason=retry_reason(source),
            delay=delay,
            is_account_lock=True,
        )

    def record_retry(self, plan: RetryPlan) -> None:
        self.retry_wait_seconds += plan.delay
        record: dict[str, object] = {
            "attempt": plan.attempt,
            "reason": plan.reason,
            "delay": plan.delay,
            "decision": "retried",
        }
        # a hold can probe for days: its latest probe replaces the reason's one record
        index = self.hold_record_index.get(plan.reason) if plan.is_rate_limit_hold else None
        if index is not None:
            self.records[index] = record
            return
        if plan.is_rate_limit_hold:
            self.hold_record_index[plan.reason] = len(self.records)
        self.records.append(record)


@dataclass(frozen=True, slots=True)
class CompletionControl:
    abort: AbortSignal | None
    reset: ResetPolicy
    budget: CompletionRetryBudget
    task_deadline: float | None
    # the session's account identity; a change ends a rate-limit hold at once
    account_generation: Callable[[], object] | None = None
    # records a subscription limit and returns the user's recovery suggestion, if any
    account_limit: Callable[[object], Awaitable[dict[str, object] | None]] | None = None
    session_tree_turn: TurnLease | None = None


class ProviderAttempt(Protocol):
    def __aiter__(self) -> ProviderAttempt: ...

    async def __anext__(self) -> AttemptSignal: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class AuthCapableProviderAttempt(ProviderAttempt, Protocol):
    async def refresh_auth(self) -> str: ...


_ACTIVITY_REPORTER: ContextVar[Callable[[TransportActivity], None] | None] = (
    ContextVar("provider_activity_reporter", default=None)
)


_FRAMING_REPORTER: ContextVar[Callable[[Callable[[], Awaitable[None]]], None] | None] = (
    ContextVar("provider_framing_reporter", default=None)
)


def offer_response_framing(drain: Callable[[], Awaitable[None]]) -> bool:
    """Offer the remainder of a validated response to its completion owner."""
    reporter = _FRAMING_REPORTER.get()
    if reporter is None:
        return False
    reporter(drain)
    return True


def report_transport_activity(
    activity: TransportActivity = TransportActivity.TRANSPORT_ONLY,
) -> None:
    reporter = _ACTIVITY_REPORTER.get()
    if reporter is not None:
        reporter(activity)


def report_provider_record(event_type: str) -> None:
    activity = (
        TransportActivity.TRANSPORT_ONLY
        if event_type
        in {"keepalive", "ping", "response.in_progress", "response.metadata"}
        else TransportActivity.MODEL_PROGRESS
    )
    report_transport_activity(activity)


def is_completion_sentinel(event: StreamEvent) -> bool:
    """Return whether ``event`` ends a completion; a truncated end is a salvage."""
    return (
        event.type is StreamEventType.MESSAGE_END
        and event.data.get("truncated") is not True
    )


@dataclass(slots=True)
class _AttemptUsage:
    latest: Mapping[str, Any] | None = None
    # Preserve the ledger's missing/invalid usage outcome on successful turns
    # without letting a bad report erase chargeable usage on failure.
    success_usage_error: Mapping[str, Any] | None = None
    # Read-side fallback; the safety-bound reader can observe a losing record.
    read_observed: Mapping[str, Any] | None = None


_ATTEMPT_USAGE: ContextVar[_AttemptUsage | None] = ContextVar("provider_attempt_usage", default=None)


def report_attempt_usage(usage: Mapping[str, Any], *, terminal: bool = False) -> None:
    """Capture the latest complete normalized counts before the decoder suspends."""
    snapshot = _ATTEMPT_USAGE.get()
    if snapshot is None:
        return
    if "input_tokens" in usage and "output_tokens" in usage:
        try:
            observed_tokens(usage)
        except BudgetUsageError:
            snapshot.success_usage_error = dict(usage)
        else:
            snapshot.latest = dict(usage)
            snapshot.success_usage_error = None
    elif terminal and snapshot.latest is None and snapshot.success_usage_error is None:
        # A successful completion must have a complete observation.
        snapshot.success_usage_error = {}


_ATTEMPT_END = object()
_TRANSPORT_SIGNAL = AttemptSignal(TransportActivity.TRANSPORT_ONLY)
# Bound the model-expiry fallback even for a huge prequeued wire run.
_MAX_EXPIRED_WIRE_REPLAYS = 16


@dataclass(slots=True)
class _WireMarker:
    replays: int = 0


# how long an attempt close may run before its owner stops it; below the
# lease drain bound, so a stuck close releases its borrow before the lease
# close names it.
ATTEMPT_CLOSE_BOUND = 20.0


class IteratorProviderAttempt:
    """Expose decoder activity and output through one owned attempt handle."""

    def __init__(self, source: AsyncIterator[StreamEvent]) -> None:
        self._source = source
        self._usage: _AttemptUsage | None = None
        self._close = MustCompleteClose("provider attempt", ATTEMPT_CLOSE_BOUND)
        self._producer: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[AttemptSignal | BaseException | object] = (
            asyncio.Queue()
        )
        self._resume = asyncio.Event()
        self._resume.set()
        self._resume_after_event = False
        self._transport_pending: _WireMarker | None = None
        self._coalesce_wire = True
        self._wire_replays = 0
        self._accept_activity = True
        self._producer_error: BaseException | None = None
        self._error_delivered = False
        self._framing_drain: Callable[[], Awaitable[None]] | None = None
        self._drain_on_close = False

    def __aiter__(self) -> IteratorProviderAttempt:
        return self

    def _report(self, activity: TransportActivity) -> None:
        if not self._accept_activity:
            return
        if not self._coalesce_wire:
            self._queue.put_nowait(AttemptSignal(activity))
        elif activity is TransportActivity.TRANSPORT_ONLY:
            # One marker for adjacent wire activity. Keep its order relative to
            # model progress and output, and allow another once it is consumed.
            if (pending := self._transport_pending) is None:
                self._transport_pending = pending = _WireMarker()
                self._queue.put_nowait(pending)
            elif pending.replays < _MAX_EXPIRED_WIRE_REPLAYS:
                pending.replays += 1
        else:
            self._transport_pending = None
            self._queue.put_nowait(AttemptSignal(activity))

    async def _produce(self) -> None:
        try:
            while True:
                # test-contract: seam the owner cancels the attempt producer
                await self._resume.wait()
                self._resume.clear()
                event = await self._source.__anext__()
                self._transport_pending = None
                await self._queue.put(
                    AttemptSignal(TransportActivity.MODEL_PROGRESS, event)
                )
        except BaseException as error:  # forward control exceptions too
            if isinstance(error, GeneratorExit) and not self._in_producer_task():
                # the task was destroyed pending because its owner dropped the
                # attempt unclosed: nobody reads the queue, and a close never waits.
                raise
            self._producer_error = error
            self._accept_activity = False
            await self._queue.put(error)
        await self._queue.put(_ATTEMPT_END)

    def _in_producer_task(self) -> bool:
        try:
            return asyncio.current_task() is self._producer
        except RuntimeError:  # a garbage-collected close runs with no loop
            return False

    def _offer_framing(self, drain: Callable[[], Awaitable[None]]) -> None:
        self._framing_drain = drain

    def accept_framing(self) -> bool:
        self._drain_on_close = self._framing_drain is not None
        return self._drain_on_close

    async def __anext__(self) -> AttemptSignal:
        if self._producer is None:
            # the reporter lives only in the producer's own context, so no
            # exit path (not even a garbage-collected close) has to reset it.
            context = copy_context()
            context.run(_ACTIVITY_REPORTER.set, self._report)
            context.run(_ATTEMPT_USAGE.set, self._usage)
            context.run(_FRAMING_REPORTER.set, self._offer_framing)
            self._producer = asyncio.create_task(self._produce(), context=context)
        if self._resume_after_event:
            self._resume_after_event = False
            self._resume.set()
        return self._deliver(await self._queue.get())

    async def read_during_model_expiry(self, replays: int) -> AttemptSignal:
        if replays:
            return _TRANSPORT_SIGNAL
        # Wire arriving after this grace starts is not allowed to extend it.
        # test-contract: seam the expired model timer bounds the grace read
        item = await self._queue.get()
        return self._deliver(item)

    def _deliver(self, item: AttemptSignal | BaseException | object) -> AttemptSignal:
        if item is _ATTEMPT_END:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            self._error_delivered = True
            raise item
        if isinstance(item, _WireMarker):
            if item is self._transport_pending:
                self._transport_pending = None
            self._wire_replays = item.replays
            return _TRANSPORT_SIGNAL
        assert isinstance(item, AttemptSignal)
        if item.event is not None:
            self._resume_after_event = True
        return item

    async def aclose(self) -> None:
        # the close runs as one owned task: a cancelled caller (task deadline,
        # client disconnect, server close) cannot stop it before the source
        # closes and releases what it holds (an HTTP lease borrow); it only
        # tells the close not to wait on slow transport closes.
        self._accept_activity = False
        self._close.start(self._close_source)
        if task_is_cancelling():
            self._close.abort()
        try:
            await self._close.wait()
        except asyncio.CancelledError:
            self._close.abort()
            raise

    async def _close_source(self) -> None:
        producer = self._producer
        if producer is not None:
            if producer.cancel():
                await _drain_cancelled(producer)
                # this close cancelled the producer; a bare cancellation is not
                # a source outcome (a chained one still carries the source error).
                if (
                    isinstance(self._producer_error, asyncio.CancelledError)
                    and self._producer_error.__cause__ is None
                ):
                    self._producer_error = None
            else:
                # test-contract: seam producer completion must drain fully
                await asyncio.gather(producer, return_exceptions=True)
        close = getattr(self._source, "aclose", None)
        if close is not None:
            try:
                # test-contract: seam the owner abort or bound ends this source close
                try:
                    if self._drain_on_close and self._framing_drain is not None:
                        await self._framing_drain()
                finally:
                    self._framing_drain = None
                    await close()
            except asyncio.CancelledError as error:
                if self._producer_error is not None:
                    raise error from self._producer_error
                raise
        if self._undelivered_error is not None:
            raise self._undelivered_error

    @property
    def _undelivered_error(self) -> BaseException | None:
        error = self._producer_error
        if error is None or self._error_delivered:
            return None
        if isinstance(error, asyncio.CancelledError) and error.__cause__ is None:
            return None
        return error


async def _drain_cancelled(producer: asyncio.Task[None]) -> None:
    """Wait for a cancelled producer to unwind; an owner abort does not skip it."""
    try:
        # test-contract: seam producer cancellation must drain fully
        await asyncio.gather(producer, return_exceptions=True)
    except asyncio.CancelledError:
        # abort: the gather passed the cancellation on to the producer, and the
        # close keeps waiting for it to release what it holds. this wait is not
        # bounded here: the owner's terminal bound cancels it and stops waiting.
        # test-contract: seam the owner bound ends this drain
        await asyncio.gather(producer, return_exceptions=True)


class AuthIteratorProviderAttempt(IteratorProviderAttempt):
    def __init__(
        self,
        source: AsyncIterator[StreamEvent],
        refresh: Callable[[], Awaitable[str]],
        map_error: Callable[[BaseException], BaseException] | None = None,
    ) -> None:
        super().__init__(source)
        self._refresh = refresh
        self._map_error = map_error

    async def __anext__(self) -> AttemptSignal:
        try:
            return await super().__anext__()
        except BaseException as error:
            if self._map_error is None:
                raise
            mapped = self._map_error(error)
            if mapped is error:
                raise
            raise mapped from error

    async def refresh_auth(self) -> str:
        return await self._refresh()


class _MethodAdapter:
    def __init__(self, backend: object, method: Callable[..., AsyncIterator[StreamEvent]]) -> None:
        self._backend = backend
        self._method = method
        self.provider = str(getattr(backend, "provider", "scripted"))

    def create_attempt(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        token: str | None = None,
    ) -> ProviderAttempt:
        del token
        return IteratorProviderAttempt(self._method(self._backend, messages, tool_schemas))


def owned_completion(method: Callable[..., AsyncIterator[StreamEvent]]) -> Callable[..., CompletionRun]:
    """Adapt a simple scripted decoder without giving it completion policy."""

    @wraps(method)
    def wrapper(
        backend: object,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        return complete(
            _MethodAdapter(backend, method),
            messages,
            tool_schemas,
            control=control,
            clock=getattr(backend, "_completion_clock", None),
            wait=getattr(backend, "_completion_wait", None),
        )

    return wrapper


class ProviderAdapter(Protocol):
    provider: str

    def create_attempt(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        token: str | None = None,
    ) -> ProviderAttempt:
        """Leased decoders run in an IteratorProviderAttempt and report usage there."""
        ...


class PrematureCompletionError(RuntimeError):
    provider_error = False
    retryable = True
    retry_reason = "stream_error"
    code = "stream_error"


class CompletionCleanupError(RuntimeError):
    """Closing a successful provider attempt failed."""

    provider_error = True  # the provider stream failed to close; not a local harness failure


class ProviderAccountSwitched(Exception):
    """The session switched accounts during a hold; redispatch through the new backend."""


class TaskDeadlineExceeded(TimeoutError):
    """The enclosing finish-gate task deadline expired."""


class ProviderStallError(RuntimeError):
    retryable = True
    retry_reason = "stream_stall"
    is_stall = True

    def __init__(self, kind: str, seconds: float) -> None:
        super().__init__(f"provider {kind} stalled for {seconds:.0f}s")
        self.code = "timeout"
        self.stall_seconds = seconds


_ABANDONED = object()


def commit_assistant(completion: CompletionRun, entry: ConversationEntry, child_run_id: str | None) -> None:
    """Commit the completion and offer the append result, never a reconstructed link."""
    completion.commit()
    if isinstance(completion, CompletionRun):
        completion._link_transcript(entry, child_run_id)


class CompletionRun(AsyncIterator[StreamEvent]):
    """Public handle for one owner-managed completion."""

    def __init__(
        self,
        adapter: ProviderAdapter,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        control: CompletionControl,
        *,
        clock: CompletionClock | None = None,
        wait: Callable[[float], Awaitable[None]] | None = None,
        transport_idle: float = TRANSPORT_IDLE_SECONDS,
        model_idle: float = MODEL_PROGRESS_IDLE_SECONDS,
    ) -> None:
        self._adapter = adapter
        self._messages = messages
        self._tool_schemas = tool_schemas
        self._control = control
        self._clock = clock or MonotonicDeadlineClock()
        self._wait = wait or asyncio.sleep
        self._transport_idle = transport_idle
        self._model_idle = model_idle
        self._attempt: ProviderAttempt | None = None
        self._lease: AttemptLease | None = None
        self._usage: _AttemptUsage | None = None
        self._token: str | None = None
        self._refreshed = False
        self._committed = False
        self._emitted = False
        self._closed = False
        self._turn_retired = False
        self._terminal_delivered = False
        self._attempt_salvaged = False
        self._pending: deque[StreamEvent] = deque()
        self._pending_retry: RetryPlan | None = None
        self._transport_deadline: float | None = None
        self._model_deadline = 0.0
        self._last_model_progress: float | None = None
        self._maximum_progress_gap = 0.0
        self._retry_usage: dict[str, Any] | None = None
        self._rate_limit_hold = False
        self._rate_limit_state: object | None = None
        self._logical_call = current_logical_call()

    def __aiter__(self) -> CompletionRun:
        return self

    def commit(self) -> None:
        self._committed = True
        self._control.budget.committed = True

    def _link_transcript(self, entry: ConversationEntry, child_run_id: str | None) -> None:
        if self._logical_call is not None and self._logical_call.output is not None:
            self._logical_call.output.link_transcript(entry, child_run_id)

    async def __anext__(self) -> StreamEvent:
        while True:
            if self._pending:
                return self._pending.popleft()
            if self._terminal_delivered and not self._closed:
                await self._terminate()
            if self._closed:
                raise StopAsyncIteration
            if self._pending_retry is not None:
                plan = self._pending_retry
                self._pending_retry = None
                await self._wait_for_retry(plan)
                self._control.budget.record_retry(plan)
            if self._attempt is None and not await self._open_attempt():
                await self._terminate()
                raise RuntimeError("provider retry budget exhausted")
            assert self._attempt is not None
            try:
                signal = await self._read_progress(self._attempt)
            except StopAsyncIteration:
                if self._attempt_salvaged:
                    await self._terminate()
                    raise
                error = PrematureCompletionError(
                    "provider stream ended before completion"
                )
                retry = await self._retry_and_finish(error)
                if retry:
                    continue
                await self._terminate(error)
                raise error
            except BaseException as error:
                if isinstance(error, asyncio.CancelledError):
                    # the canceller owns the outcome: the finish gate's timeout_at
                    # turns its own cancel into TimeoutError, an outside cancel stays
                    self._fact(Decision.CANCEL, result=Result.CANCELLED)
                    await self._terminate(error)
                    raise
                context = getattr(error, "diagnostic_context", None)
                if isinstance(context, dict):
                    context["max_progress_gap_s"] = self._maximum_progress_gap
                retry = await self._retry_and_finish(error)
                if retry:
                    continue
                await self._terminate(error)
                raise
            now = self._clock.now()
            self._transport_deadline = now + self._transport_idle
            if self._model_deadline == float("inf"):
                self._model_deadline = now + self._model_idle
            if signal.activity is TransportActivity.MODEL_PROGRESS:
                if self._last_model_progress is not None:
                    self._maximum_progress_gap = max(
                        self._maximum_progress_gap,
                        now - self._last_model_progress,
                    )
                self._last_model_progress = now
                self._model_deadline = now + self._model_idle
            event = signal.event
            if event is None:
                continue
            if event.type is not StreamEventType.ERROR:
                # the provider answered: the hold, if any, is over
                self._control.budget.held = None
            # an untruncated MESSAGE_END is the provider completion sentinel:
            # never read another provider record after it. a
            # truncated one is a salvage: it stands only if the attempt then
            # ends cleanly; a later failure is planned like any other.
            terminal_event = is_completion_sentinel(event)
            if event.type is StreamEventType.MESSAGE_END:
                self._attempt_salvaged = not terminal_event
                usage = event.data.get("usage")
                if isinstance(usage, Mapping):
                    self._retry_usage = dict(usage)
            if event.type is StreamEventType.ERROR and event.error is not None:
                retry = await self._retry_and_finish(event.error, event.data)
                if retry:
                    continue
                await self._terminate(event.error)
            self._observe(event)
            if terminal_event:
                if (
                    (usage := self._usage) is not None
                    and usage.latest is None
                    and usage.read_observed is None
                    and usage.success_usage_error is None
                ):
                    event_usage = event.data.get("usage")
                    if (
                        isinstance(event_usage, Mapping)
                        and {"input_tokens", "output_tokens"} <= event_usage.keys()
                    ):
                        usage.read_observed = dict(event_usage)
                    else:
                        usage.success_usage_error = {}
                attempt = self._attempt
                if isinstance(attempt, IteratorProviderAttempt) and attempt.accept_framing():
                    # Return terminal output before touching the tail. The next pull
                    # (or explicit close) joins teardown before releasing the borrow.
                    self._terminal_delivered = True
                else:
                    await self._terminate()
            return event

    def _fact(self, trigger: Decision, *, result: Result = Result.SUCCESS,
              before: int | None = None, after: int | None = None,
              on_unavailable: Callable[[], None] | None = None) -> None:
        if (call := self._logical_call) is not None:
            decision(call.recorder, Kind.MODEL, trigger, result=result, before=before, after=after,
                     link=LinkFact('call', call.group_id), socket_path=call.socket_path, on_unavailable=on_unavailable)

    async def _open_attempt(self) -> bool:
        now = self._clock.now()
        if self._closed or not self._control.budget.start_attempt(
            self._adapter.provider,
            now,
            is_rate_limit_hold=self._rate_limit_hold,
        ):
            self._fact(Decision.RETRY_EXHAUSTED, result=Result.REFUSED, before=self._control.budget.attempts)
            return False
        turn = self._control.session_tree_turn
        try:
            if turn is not None:
                self._check_auth_replay_control()
                self._lease = await turn.admit_attempt()
                self._usage = _AttemptUsage()
                self._check_auth_replay_control()
            if (call := self._logical_call) is not None:
                self._fact(Decision.PROBE_OPENED if self._rate_limit_hold else Decision.ATTEMPT_OPENED,
                           before=self._control.budget.attempts, on_unavailable=call.open_budget_attempt())
            self._rate_limit_hold = False
            self._attempt_salvaged = False
            with use_logical_call(self._logical_call):
                attempt = self._adapter.create_attempt(
                    self._messages, self._tool_schemas, self._token
                )
                if isinstance(attempt, IteratorProviderAttempt):
                    attempt._usage = self._usage
                    attempt._coalesce_wire = self._control.task_deadline is None
                self._attempt = attempt
        except BaseException as error:
            await self._terminate(error)
            raise
        self._transport_deadline = None
        return True

    async def _read_progress(self, attempt: ProviderAttempt) -> AttemptSignal:
        signal = await self._read_signal(attempt)
        if (
            self._control.task_deadline is not None
            or signal.activity is not TransportActivity.TRANSPORT_ONLY
            or self._clock.now() < self._model_deadline
        ):
            return signal
        # The wire wake already satisfied the transport watchdog. The grace
        # arbitrates only against the still-expired model progress watchdog.
        stalled = ProviderStallError("model progress", self._model_idle)
        # The coalesced fast read cannot resolve a model-expiry tie. Replay
        # the queued wire wakes using the old arbitration, but do not grant
        # another window for wire arriving during grace.
        if isinstance(attempt, IteratorProviderAttempt):
            # Recreate the first reader's deferred handoff. Await a future,
            # not a bare yield: cancellation must wake the owner at the time
            # of the request rather than on a previously scheduled turn.
            loop = asyncio.get_running_loop()
            wake = loop.create_future()
            def complete_handoff() -> None:
                if not wake.done():
                    wake.set_result(None)

            handoff = loop.call_soon(complete_handoff)
            try:
                await wake
            finally:
                handoff.cancel()
            for replays in range(attempt._wire_replays, -1, -1):
                ready = await self._await_step(
                    attempt.read_during_model_expiry(replays),
                    deadline=self._model_deadline,
                    deadline_error=stalled,
                    deadline_wins_tie=False,
                )
                if ready.activity is not TransportActivity.TRANSPORT_ONLY:
                    return ready
        raise stalled

    async def _read_signal(self, attempt: ProviderAttempt) -> AttemptSignal:
        if self._transport_deadline is None:
            # The producer starts on first read, not when the attempt is admitted.
            now = self._clock.now()
            self._transport_deadline = now + self._transport_idle
            self._model_deadline = now + self._model_idle
        task_deadline = self._control.task_deadline
        deadline = min(
            self._transport_deadline,
            self._model_deadline,
            float("inf") if task_deadline is None else task_deadline,
        )
        with use_logical_call(self._logical_call):
            if task_deadline is not None:
                # A wire wake at model expiry can be followed by a read at
                # turn expiry. Re-arbitrate every read in that case, preserving
                # the old task race and queued wire order for the whole turn.
                turn_wins = task_deadline == deadline
                return await self._await_step(
                    self._read_turn_signal(attempt) if self._usage is not None else anext(attempt),
                    deadline=deadline,
                    deadline_error=(
                        TaskDeadlineExceeded("finish-gate task safety bound expired")
                        if turn_wins else self._idle_error()
                    ),
                    deadline_wins_tie=turn_wins,
                )
            loop = asyncio.get_running_loop()
            timeout = asyncio.timeout_at(None)
            deferred: asyncio.Handle | None = None

            def arm_cancel() -> None:
                nonlocal deferred
                deferred = loop.call_soon(timeout.reschedule, loop.time())

            def expire() -> None:
                nonlocal deferred
                # A timer wake, its completion callback, and arbitration
                # were separate turns in the old race. A ready read can win.
                deferred = loop.call_soon(arm_cancel)

            provider_timeout = None
            try:
                async with timeout:
                    disarm = self._clock.call_at(deadline, expire)
                    try:
                        # test-contract: seam the idle deadline bounds the queue read
                        return await anext(attempt)
                    except TimeoutError as error:
                        provider_timeout = error
                        raise
                    finally:
                        disarm()
                        if deferred is not None:
                            deferred.cancel()
            except TimeoutError as error:
                if error is provider_timeout or not timeout.expired():
                    raise

        # The base wait drained its losing reader before finishing the attempt.
        # Give already-scheduled producer and caller callbacks the same chance
        # to run before selecting the cleanup outcome.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        raise self._idle_error()

    def _idle_error(self) -> ProviderStallError:
        if self._model_deadline < self._transport_deadline:
            return ProviderStallError("model progress", self._model_idle)
        return ProviderStallError("transport", self._transport_idle)

    async def _read_turn_signal(self, attempt: ProviderAttempt) -> AttemptSignal:
        observation = self._usage
        assert observation is not None
        signal = await anext(attempt)
        # Match the old step task: observe the consumed record before the
        # timer can discard the step's result. This is not a decoder report.
        if (event := signal.event) is not None:
            usage = event.data.get("usage")
            if isinstance(usage, Mapping) and {"input_tokens", "output_tokens"} <= usage.keys():
                observation.read_observed = dict(usage)
            elif is_completion_sentinel(event) and observation.read_observed is None:
                observation.read_observed = {}
        return signal

    def _observe(self, event: StreamEvent) -> None:
        public_output = (
            event.message is not None
            or event.content is not None
            or event.delta is not None
            or event.tool_call is not None
        )
        completed_tool = event.data.get("tool_call_completed") is True
        if event.data.get("truncated") is not True:
            completed_tool = completed_tool or (
                event.tool_call is not None and "tool_call_delta" not in event.data
            )
            completed_tool = completed_tool or isinstance(event.content, ToolUseContent)
            completed_tool = completed_tool or (
                event.message is not None
                and any(
                    isinstance(block, ToolUseContent) for block in event.message.content
                )
            )
        self._emitted = self._emitted or public_output
        if completed_tool or (
            public_output and self._control.reset is ResetPolicy.NO_RESET
        ):
            self.commit()

    async def _retry_and_finish(
        self,
        error: BaseException | object,
        event_data: Mapping[str, Any] | None = None,
    ) -> bool:
        if self._is_unauthorized(error):
            return await self._retry_unauthorized(error)
        try:
            if not await self._retry_allowed(error):
                self._control.budget.held = None  # this error ends the run: no hold continues
                return False
            return await self._retry(error, event_data)
        finally:
            await self._finish_attempt(error)

    async def _retry_unauthorized(self, error: object) -> bool:
        try:
            try:
                if (
                    not await self._retry_allowed(error)
                    or self._refreshed
                    or self._control.budget._attempt_limit_reached()
                    or not isinstance(self._attempt, AuthCapableProviderAttempt)
                ):
                    return False
                # A turn abort must not interrupt refresh after the provider rotates the token.
                self._token = await self._await_step(
                    self._attempt.refresh_auth(),
                    deadline=self._control.task_deadline,
                    deadline_error=TaskDeadlineExceeded(
                        "finish-gate task safety bound expired"
                    ),
                )
                self._refreshed = True
                self._check_auth_replay_control()
            finally:
                await self._finish_attempt(error)
            self._check_auth_replay_control()
            # Admission must succeed before the reset discards visible output.
            if not await self._open_attempt():
                return False
            self._retry_usage = None
            self._reset_emitted_output()
            return True
        except BaseException as exc:
            await self._terminate(exc)
            raise

    def _check_auth_replay_control(self) -> None:
        deadline = self._control.task_deadline
        if deadline is not None and self._clock.now() >= deadline:
            raise TaskDeadlineExceeded("finish-gate task safety bound expired")
        if self._control.abort and self._control.abort.is_set():
            raise asyncio.CancelledError

    async def _retry_allowed(self, error: object) -> bool:
        if self._committed or self._control.budget.committed:
            self._control.budget.records.append(
                {
                    "decision": "skipped-after-output",
                    "reason": "tool_call_completed",
                }
            )
            await self._record_failure_decision(error, will_retry=False)
            return False
        if self._control.abort and self._control.abort.is_set():
            await self._record_failure_decision(error, will_retry=False)
            return False
        if self._emitted and self._control.reset is ResetPolicy.NO_RESET:
            await self._record_failure_decision(error, will_retry=False)
            return False
        return True

    async def _retry(
        self,
        error: BaseException | object,
        event_data: Mapping[str, Any] | None = None,
    ) -> bool:
        retryable = retryable_provider_error(error, event_data)
        plan = self._control.budget.plan(
            error, self._clock.now(), event_data=event_data
        )
        if plan is not None and (selected := self._observe_retry(plan, RetryStage.SELECTED)) is not None:
            selected.finish(OperationOutcome(Kind.MODEL, Result.SUCCESS))
        await self._record_failure_decision(error, will_retry=plan is not None)
        budget = self._control.budget
        budget.held = HeldAttempts.after(budget.held, plan, error, time.time())
        if plan is None:
            if self._control.budget.exhausted:
                self._fact(Decision.RETRY_EXHAUSTED, result=Result.REFUSED, before=self._control.budget.attempts)
            if retryable:
                record_exhausted = getattr(
                    self._adapter, "_record_retry_exhausted", None
                )
                if record_exhausted is not None:
                    record_exhausted(
                        error,
                        max(0, self._control.budget.attempts - 1),
                    )
            return False
        notice = self._retry_notice(plan, error)
        if self._retry_usage is not None:
            notice.data["usage"] = self._retry_usage
            self._retry_usage = None
        self._pending.append(notice)
        self._reset_emitted_output()
        if plan.subscription_limit is not None and self._control.account_limit is not None:
            # a suggestion only: the runtime never switches accounts by itself
            suggestion = await self._control.account_limit(error)
            if suggestion is not None:
                self._pending.append(StreamEvent(StreamEventType.ACCOUNT_LIMIT, data=suggestion))
        self._pending_retry = plan
        self._rate_limit_hold = plan.is_rate_limit_hold
        if plan.is_rate_limit_hold:
            self._rate_limit_state = self._hold_generation()
        return True

    def _reset_emitted_output(self) -> None:
        if self._emitted:
            if self._logical_call is not None:
                self._logical_call.note_assistant_reset()
                self._fact(Decision.RESET)
            self._pending.append(StreamEvent(StreamEventType.ASSISTANT_RESET))
            self._emitted = False

    def _hold_generation(self) -> tuple[object, object]:
        account = self._control.account_generation
        return (
            credential_fingerprint(getattr(self._adapter, "token_store", None)),
            account() if account is not None else None,
        )

    def _observe_retry(self, plan: RetryPlan, stage: RetryStage):
        call = self._logical_call
        operation = call.recorder.begin_operation(Operation(Kind.MODEL), socket_path=call.socket_path) if call else None
        if operation is not None:
            operation.link(LinkFact('call', call.group_id))
            trigger = Decision.HOLD if plan.is_rate_limit_hold else Decision.STALL if plan.is_stall else Decision.RETRY
            try:
                reason = RetryReason(plan.reason)
            except ValueError:
                reason = RetryReason.OTHER
            milliseconds = plan.delay * 1000
            if math.isfinite(milliseconds) and 0 <= milliseconds <= 2**31 - 1:
                operation.decision(DecisionFact(
                    trigger, retry_reason=reason, delay_ms=round(milliseconds), retry_stage=stage,
                    provider_code=open_provider_code(plan.reason) if reason is RetryReason.OTHER else None,
                ))
        return operation

    async def _wait_for_retry(self, plan: RetryPlan) -> None:
        operation = self._observe_retry(plan, RetryStage.WAIT)
        if operation is not None:
            start = operation.offset_ns()
        result = Result.SUCCESS
        try:
            if self._rate_limit_hold:
                await self._wait_for_rate_limit_hold(plan.delay)
            else:
                await self._wait_step(plan.delay)
        except BaseException as exc:
            result = Result.CANCELLED if isinstance(exc, asyncio.CancelledError) else Result.FAILED
            raise
        finally:
            if operation is not None:
                operation.phase(PhaseFact('wait', start, operation.offset_ns()))
                operation.finish(OperationOutcome(Kind.MODEL, result))

    async def _wait_for_rate_limit_hold(self, delay: float) -> None:
        """Wait out a hold; a re-login wakes it, an account switch ends this run."""

        initial = self._rate_limit_state
        assert isinstance(initial, tuple)
        remaining = delay
        while remaining > 0:
            step = min(remaining, RATE_LIMIT_CREDENTIAL_POLL_SECONDS)
            await self._wait_step(step)
            credential, account = self._hold_generation()
            if account != initial[1]:
                # this adapter belongs to the old account; the caller redispatches
                self._closed = True
                self._fact(Decision.ACCOUNT_SWITCH)
                raise ProviderAccountSwitched("session account changed during rate-limit hold")
            if credential != initial[0]:
                # a re-login replaces any token this run refreshed before the hold
                self._token = None
                self._refreshed = False
                self._fact(Decision.RESUME)
                return
            remaining -= step
        self._fact(Decision.HOLD_OUTWAITED)

    async def _wait_step(self, delay: float) -> None:
        await self._await_step(
            self._wait(delay),
            deadline=self._control.task_deadline,
            deadline_error=TaskDeadlineExceeded(
                "finish-gate task safety bound expired"
            ),
            abort=self._control.abort,
        )

    async def _await_step(
        self,
        step: Awaitable[Any],
        *,
        deadline: float | None,
        deadline_error: BaseException,
        abort: AbortSignal | None = None,
        deadline_wins_tie: bool = True,
    ) -> Any:
        if deadline is None and abort is None:
            # test-contract: seam caller cancellation directly owns this step
            return await step
        timer_task = (
            asyncio.create_task(self._clock.wait_until(deadline))
            if deadline is not None
            else None
        )
        step_task = asyncio.ensure_future(step)
        # test-contract: seam the abort signal bounds this owner wait
        abort_task = asyncio.create_task(abort.wait()) if abort is not None else None
        tasks = tuple(
            task for task in (step_task, timer_task, abort_task) if task is not None
        )
        try:
            # test-contract: seam timer or abort bounds the owned step tasks
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if timer_task is not None and timer_task in done and (
                deadline_wins_tie or step_task not in done
            ):
                raise deadline_error
            if abort_task is not None and abort_task in done:
                raise asyncio.CancelledError
            return step_task.result()
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            # test-contract: seam every losing step task must drain fully
            await self._drain_preserving_cancellation(*tasks)

    async def _record_failure_decision(self, error: object, *, will_retry: bool) -> None:
        if getattr(error, "stream_diagnostic", None) is None:
            return
        diagnostic = error.stream_diagnostic
        if isinstance(diagnostic, tuple) and len(diagnostic) == 4:
            error.stream_diagnostic = (*diagnostic[:3], self._control.budget.attempts)
        from .stream_diagnostics import StreamDiagnostics

        await run_must_complete_thread_call(partial(
            StreamDiagnostics.record_failure_decision,
            error,
            provider=self._adapter.provider,
            will_retry=will_retry,
        ))

    def _retry_notice(self, plan: RetryPlan, error: object) -> StreamEvent:
        if plan.is_rate_limit_hold:
            assert plan.retry_after is not None
            limit = plan.subscription_limit
            data: dict[str, Any] = {
                "kind": "provider_rate_limit_hold",
                "status_code": getattr(error, "status_code", None),
                "limit": "rate" if limit is None else "subscription",
                "delay": plan.delay,
                "retry_after": plan.retry_after,
                "until": time.time() + plan.retry_after,
                "provider": self._adapter.provider,
                "attempt": plan.attempt,
                "reason": plan.reason,
            }
            # without an account generation an account switch cannot wake the hold
            pinned = self._control.account_generation is None
            if limit is not None:
                data["until"] = limit.hold_until.timestamp()
                data["account"] = str(limit.account)
                # false: the provider gave no reset, so `until` is only the next check
                data["reset_known"] = limit.resets_at is not None
                data["text"] = f"{limit.account} {rate_limit_hold_text(data, pinned=pinned)}"
                if limit.detail:
                    data["text"] += f" ({limit.detail})"
                return StreamEvent(StreamEventType.RETRY, data=data, upstream_response=response_from_error(error))
            data["text"] = (
                f"{self._adapter.provider} {rate_limit_hold_text(data)} "
                f"(log in again{'' if pinned else ' or switch account'} to resume sooner)"
            )
            return StreamEvent(StreamEventType.RETRY, data=data, upstream_response=response_from_error(error))
        if plan.is_account_lock:
            return StreamEvent(
                StreamEventType.RETRY,
                data={
                    "text": (
                        "waiting for account lock; retrying in "
                        f"{format_retry_delay(plan.delay)}s"
                    ),
                    "kind": "account_lock_wait",
                    "attempt": plan.attempt,
                    "retry": self._control.budget.account_lock_attempts,
                    "delay": plan.delay,
                    "reason": plan.reason,
                },
            )
        if plan.is_stall:
            stall_attempt = self._control.budget.stall_retries
            return StreamEvent(
                StreamEventType.RETRY,
                data={
                    "text": (
                        "provider stalled, retrying "
                        f"({stall_attempt}/{self._control.budget.max_stall_retries})"
                        f" in {format_retry_delay(plan.delay)}s"
                    ),
                    "kind": "provider_stall",
                    "attempt": plan.attempt,
                    "reason": plan.reason,
                    "retry": stall_attempt,
                    "delay": plan.delay,
                    "is_stall": True,
                },
            )
        retry_text = (
            f"{retry_error_label(error)}, retry scheduled"
            if getattr(error, "retry_reason", None) == "stream_error"
            else (
                f"{retry_error_label(error)}, retrying in {plan.delay:g}s "
                f"(attempt {plan.attempt}/{MAX_PROVIDER_ATTEMPTS})"
            )
        )
        return StreamEvent(
            StreamEventType.RETRY,
            data={
                "text": retry_text,
                "kind": "provider_retry",
                "attempt": plan.attempt,
                "retry": plan.attempt - 1,
                "delay": plan.delay,
                "reason": plan.reason,
            },
        )

    @staticmethod
    async def _drain_preserving_cancellation(*tasks: asyncio.Future[Any]) -> None:
        drain = asyncio.gather(*tasks, return_exceptions=True)
        cancelled = False
        while not drain.done():
            try:
                # test-contract: seam cancellation cannot interrupt owner cleanup
                await asyncio.shield(drain)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError

    async def _finish_attempt(self, primary: BaseException | object | None = None) -> None:
        lease, self._lease = self._lease, None
        # Read the per-attempt observation after teardown, before settlement.
        # The producer cannot update a later attempt's observation.
        usage, self._usage = self._usage, None
        try:
            await self._finish_transport(primary)
        except BaseException as error:
            primary = error
            raise
        finally:
            if lease is not None:
                try:
                    settled_usage = None
                    if usage is not None:
                        settled_usage = usage.latest
                        if settled_usage is None:
                            settled_usage = usage.read_observed
                        if primary is None and usage.success_usage_error is not None:
                            settled_usage = usage.success_usage_error
                    await lease.settle(settled_usage)
                except BudgetUsageError:
                    # An invalid observation must not replace a provider failure
                    # or cancellation that already owns the outcome.
                    if primary is None:
                        raise

    async def _finish_transport(self, primary: BaseException | object | None) -> None:
        attempt, self._attempt = self._attempt, None
        if attempt is None:
            return
        try:
            await self._close_attempt(attempt)
        except BaseException as cleanup_error:
            primary_error = primary if isinstance(primary, BaseException) else None
            if isinstance(cleanup_error, TaskDeadlineExceeded) and not (
                primary_error is not None and is_control_exception(primary_error)
            ):
                # the task deadline is terminal and wins over any outcome
                # except the caller's own cancellation.
                raise cleanup_error from primary_error
            producer_error = getattr(attempt, "_producer_error", None)
            if (
                primary_error is None
                and isinstance(producer_error, BaseException)
                and is_control_exception(producer_error)
                and not is_control_exception(cleanup_error)
            ):
                asyncio.get_running_loop().call_exception_handler(
                    {
                        "message": "provider completion cleanup failed",
                        "exception": cleanup_error,
                        "provider": self._adapter.provider,
                    }
                )
                return
            if primary_error is None and primary is not None:
                if not is_control_exception(cleanup_error):
                    asyncio.get_running_loop().call_exception_handler(
                        {
                            "message": "provider completion cleanup failed",
                            "exception": cleanup_error,
                            "provider": self._adapter.provider,
                        }
                    )
                    return
                raise
            selected = select_completion_outcome(
                primary_error,
                producer_error if isinstance(producer_error, BaseException) else None,
                cleanup_error,
            )
            if primary_error is None and selected is cleanup_error and not is_control_exception(cleanup_error):
                raise CompletionCleanupError(str(cleanup_error)) from cleanup_error
            if selected is not cleanup_error and not is_control_exception(cleanup_error):
                asyncio.get_running_loop().call_exception_handler(
                    {
                        "message": "provider completion cleanup failed",
                        "exception": cleanup_error,
                        "provider": self._adapter.provider,
                    }
                )
            raise selected

    async def _close_attempt(self, attempt: ProviderAttempt) -> None:
        await self._await_step(
            attempt.aclose(),
            deadline=self._control.task_deadline,
            deadline_error=TaskDeadlineExceeded(
                "finish-gate task safety bound expired"
            ),
        )

    async def _terminate(self, primary: BaseException | object | None = None) -> None:
        self._closed = True
        try:
            await self._finish_attempt(primary)
        finally:
            if not self._turn_retired:
                self._turn_retired = True
                if (turn := self._control.session_tree_turn) is not None:
                    from ..core.session_tree_budget import BudgetError
                    with suppress(BudgetError):
                        await turn.retire()

    async def aclose(self) -> None:
        if self._closed and self._attempt is None and self._lease is None and self._turn_retired:
            return
        await self._terminate(None if self._terminal_delivered else _ABANDONED)

    @staticmethod
    def _is_unauthorized(error: object) -> bool:
        # a failed refresh already asks for a login; refreshing again cannot help
        return getattr(error, "status_code", None) == 401 and not isinstance(
            error, ProviderLoginRequiredError
        )


def complete(
    adapter: ProviderAdapter,
    messages: Sequence[Message],
    tool_schemas: Sequence[ToolSchema],
    *,
    control: CompletionControl,
    clock: CompletionClock | None = None,
    wait: Callable[[float], Awaitable[None]] | None = None,
    transport_idle: float = TRANSPORT_IDLE_SECONDS,
    max_stall_retries: int = MAX_STALL_RETRIES,
) -> CompletionRun:
    """Run one owned completion with the backend's configured stall limits."""
    control.budget.max_stall_retries = max_stall_retries
    return CompletionRun(
        adapter,
        messages,
        tool_schemas,
        control,
        clock=clock or getattr(adapter, "_completion_clock", None),
        wait=wait or getattr(adapter, "_completion_wait", None),
        transport_idle=transport_idle,
        # a silent stream must reach the user's transport limit, not stall earlier as "model progress"
        model_idle=max(MODEL_PROGRESS_IDLE_SECONDS, transport_idle),
    )


def transient_network_error(error: BaseException | object) -> bool:
    current = error if isinstance(error, BaseException) else None
    transient = False
    while current is not None:
        if isinstance(current, PermissionError) or (
            isinstance(current, OSError) and current.errno in {errno.EACCES, errno.EPERM}
        ):
            # a denied permission does not heal on retry, whatever wraps it.
            return False
        transient = transient or isinstance(
            current, (ConnectionError, TimeoutError, httpx.TransportError)
        )
        current = current.__cause__
    return transient


def retryable_provider_error(
    error: BaseException | object,
    event_data: Mapping[str, Any] | None = None,
) -> bool:
    status_code = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if getattr(error, "subscription_limit", None) is not None:
        return False
    if code in _TERMINAL_ERROR_CODES:
        return False
    if status_code == 402:
        return is_rate_limit_hold(error, retry_after_seconds(error, event_data))
    if type(status_code) is int and 400 <= status_code < 500 and status_code not in {408, 409, 425, 429}:
        return False
    return bool(
        code == "server_error"
        or status_code in _RETRYABLE_STATUS_CODES
        or getattr(error, "retryable", False)
        or getattr(error, "is_stall", False)
        or transient_network_error(error)
        or code in {"timeout", "transport_error"}
        or (
            code == "http_error"
            and isinstance(getattr(error, "message", None), str)
            and error.message.strip().lower() == "request failed"
        )
        or event_data
        and event_data.get("retryable") is True
    )

def retry_wait_seconds(
    error: BaseException | object,
    retry_number: int,
    event_data: Mapping[str, Any] | None = None,
) -> float:
    explicit_retry_after = retry_after_seconds(error, event_data)
    if explicit_retry_after is not None:
        return explicit_retry_after
    base = min(MAX_PROVIDER_RETRY_DELAY_SECONDS, float(2 ** (retry_number - 1)))
    return min(MAX_PROVIDER_RETRY_DELAY_SECONDS, random.uniform(base * 0.5, base * 1.5))


def retry_reason(error: BaseException | object) -> str:
    value = getattr(error, "retry_reason", None)
    if isinstance(value, str) and value:
        return value
    code = getattr(error, "code", None)
    if isinstance(code, str) and code:
        return code
    if getattr(error, "status_code", None) is not None:
        return "http_error"
    return "transport_error" if transient_network_error(error) else "backend_error"


def format_retry_delay(delay: float) -> str:
    return f"{delay:.1f}".rstrip("0").rstrip(".")


def retry_error_label(error: BaseException | object) -> str:
    status_code = getattr(error, "status_code", None)
    reason = getattr(error, "retry_reason", None)
    if status_code == 429 or reason == "rate_limit_error":
        return "429 rate limited"
    if status_code == 529 or reason == "overloaded_error":
        return "529 overloaded"
    if getattr(error, "retry_reason", None) == "stream_error":
        return "provider error (stream_error)"
    if getattr(error, "retry_reason", None) == "invalid_request_error":
        return "provider error (invalid_request_error)"
    if status_code is not None:
        return f"{status_code} server error"
    if transient_network_error(error):
        return "network error"
    if getattr(error, "retryable", False):
        return "provider overloaded"
    return "provider error"
