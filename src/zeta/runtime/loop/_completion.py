"""Turn-completion lifecycle helpers shared by the agent loop.

This module owns completion cleanup and both safe retry policies. Provider
retries are allowed only before the current user turn has committed assistant
state or dispatched a tool.
"""

from __future__ import annotations

import asyncio
import errno
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Self

import httpx

from ...accounts import account_provider
from ...models.catalog import provider_for_model
from ...protocol.types import (
    ContentBlock,
    ErrorInfo,
    Message,
    RedactedThinkingContent,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolUseContent,
)
from ...protocol.usage import provider_input_tokens
from ...providers.rate_limit_hold import local_stamp

if TYPE_CHECKING:
    from ...providers.completion import CompletionRetryBudget
    from ...telemetry import SpanHandle

MAX_ERROR_MESSAGE = 400


class ObservedCompletion:
    """Publish steering, then observe failures from the provider iterator only.

    A root session's subscription hold runs its failover here, after the hold notice
    and its ``account_limit`` and before the hold waits (again on each pool wake): a
    switch ends the hold at its first generation check.
    """

    def __init__(self, loop: Any = None) -> None:
        self.failure: Exception | None = None
        self._root_failover = getattr(loop, "root_failover", None)

    async def events(
        self,
        completion: AsyncIterator[StreamEvent],
        on_started: Callable[[], Awaitable[None]],
    ) -> AsyncIterator[StreamEvent]:
        await on_started()
        try:
            async for event in completion:
                yield event
                if (
                    self._root_failover is not None and _starts_deciding(event)
                    and (switched := await self._root_failover.on_hold(event.data.get("account"))) is not None
                ):
                    yield switched
        except Exception as exc:
            self.failure = exc
            raise

    def error_info(self, exc: Exception) -> ErrorInfo:
        return _error_info(exc, provider_error=getattr(exc, "provider_error", exc is self.failure))


def _starts_deciding(event: StreamEvent) -> bool:
    """A new subscription hold (its ``account_limit``, the hold's last event) or a pool wake in one."""
    if event.type is StreamEventType.ACCOUNT_LIMIT:
        return True
    data = event.data
    return (
        event.type is StreamEventType.RETRY and data.get("kind") == "provider_rate_limit_hold"
        and data.get("limit") == "subscription" and data.get("wake") == "pool"
    )


def _is_permission_error(error: BaseException) -> bool:
    return isinstance(error, PermissionError) or (
        isinstance(error, OSError) and error.errno in {errno.EACCES, errno.EPERM}
    )


def _exception_chain(error: BaseException) -> Iterator[BaseException]:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _classify_error(error: BaseException, *, provider_error: bool) -> str:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if _is_permission_error(current):
            return "permission_error"
        current = current.__cause__

    code = getattr(error, "code", None)
    if type(code) is str and code:
        return code

    for current in _exception_chain(error):
        if _is_permission_error(current):
            return "permission_error"
        if isinstance(current, TimeoutError):
            return "timeout" if current is error else "transport_error"
        if isinstance(current, (ConnectionError, httpx.TransportError)):
            return "transport_error"
        if isinstance(current, OSError):
            return "os_error"
    return "backend_error" if provider_error else "harness_error"


def _error_info(error: BaseException, *, provider_error: bool = False) -> ErrorInfo:
    """Normalize turn failures for the transcript."""

    code = _classify_error(error, provider_error=provider_error)
    try:
        message = str(error).strip()
    except Exception:  # noqa: BLE001 - malformed exception text is recoverable
        message = ""
    if not message:
        message = type(error).__name__
    if len(message) > MAX_ERROR_MESSAGE:
        message = f"{message[: MAX_ERROR_MESSAGE - 3]}..."
    return ErrorInfo(
        code,
        message,
        status_code=getattr(error, "status_code", None),
        provider_error=provider_error,
        # A locally raised connection exception is not a provider stream payload.
        local_connection_failure=isinstance(error, ConnectionError) and code == "transport_error",
    )


def _issuing_provider(message: Message) -> str | None:
    provider = message.metadata.get("account_provider")
    if provider is not None:
        return provider
    model = message.metadata.get("model")
    if not isinstance(model, str) or not model:
        return None
    try:
        provider = provider_for_model(model)
    except ValueError:
        return None
    return account_provider(provider) or provider


def account_safe_message(message: Message, provider: str, sequence: int) -> Message:
    """Remove reasoning blobs the active provider account cannot verify."""
    issuer = _issuing_provider(message)
    if issuer is not None and issuer != provider:
        # Only the issuing provider can read its signature or encrypted_content.
        content = [
            block
            for block in message.content
            if not isinstance(block, (ThinkingContent, RedactedThinkingContent))
        ]
    elif sequence and not (
        message.metadata.get("account_provider") == provider
        and message.metadata.get("account_switch_sequence") == sequence
    ):
        content = [
            ThinkingContent(block.text) if isinstance(block, ThinkingContent) else block
            for block in message.content
            if not isinstance(block, RedactedThinkingContent)
        ]
    else:
        return message
    return Message(
        message.role,
        content,
        tool_result=message.tool_result,
        metadata=message.metadata,
    )


async def subscription_limit_failure(
    account_context: Any,
    provider_error: ErrorInfo,
    source: object,
) -> tuple[ErrorInfo, StreamEvent | None]:
    if account_context is None:
        return provider_error, None
    limit_data = await account_context.subscription_limit_event(source)
    event = None if limit_data is None else StreamEvent(StreamEventType.ACCOUNT_LIMIT, data=limit_data)
    if limit_data is None:
        limit = getattr(source, "subscription_limit", None)
        if limit is None:
            return provider_error, None
        # the adapter classified a limit the session cannot record (a forced resume on another
        # provider): still a subscription limit, so a notification retry does not loop on it
        limit_data = limit.limit_event()
    error = replace(
        provider_error,
        code="subscription_limit",
        message=f"{limit_data['account']} reached its subscription limit; {_limit_reset_text(limit_data)}",
    )
    return error, event


def _limit_reset_text(limit_data: dict[str, object]) -> str:
    if limit_data.get("reset_known") is not False:
        return f"resets {limit_data['reset_local']}"
    detail = limit_data.get("detail")
    return "the provider gave no reset time" + (f" ({detail})" if detail else "")


def rate_limit_failure(
    account_context: Any, account: Any, source: BaseException | ErrorInfo, retry_after: float
) -> ErrorInfo:
    """Hold ``account`` for a refused rate-limit hold and report the refused error with its release time."""
    until = account_context.record_rate_limit(account, retry_after)
    error = (
        replace(source, provider_error=True)
        if isinstance(source, ErrorInfo)
        else _error_info(source, provider_error=True)
    )
    return replace(error, message=f"{account} is rate-limited; retry after {local_stamp(until)}")


def held_attempt_failure(
    budget: CompletionRetryBudget | None, account: object | None, *, ended: str = "stopped during the hold"
) -> ErrorInfo | None:
    """Take the budget's hold episode as the failed-turn record of its held attempts, or None.

    The message names the account, the attempt count and time span, how the hold ended,
    and the latest attempt's redacted provider error, which keeps its request id.
    """
    held = None if budget is None else budget.take_held()
    if held is None:
        return None
    source = held.source
    error = (
        replace(source, provider_error=True)
        if isinstance(source, ErrorInfo)
        else _error_info(source, provider_error=True)  # type: ignore[arg-type]
    )
    if held.reason == "subscription_limit":
        error = replace(error, code="subscription_limit")
    first = datetime.fromtimestamp(held.first_at, UTC)
    last = datetime.fromtimestamp(held.last_at, UTC)
    span = first.strftime("%Y-%m-%d %H:%M")
    if last != first:
        span += "–" + last.strftime("%H:%M" if last.date() == first.date() else "%Y-%m-%d %H:%M")
    who = held.account or account
    attempts = f"{held.count} held attempt{'' if held.count == 1 else 's'}"
    message = " · ".join(
        part for part in (
            None if who is None else str(who),
            f"{attempts}, {span} UTC, {ended}",
            error.message,
        ) if part
    )
    if len(message) > MAX_ERROR_MESSAGE:
        message = f"{message[: MAX_ERROR_MESSAGE - 3]}..."
    return replace(error, message=message)


def hold_probes(loop: Any) -> dict[str, Callable[[], object] | None]:
    """The ``CompletionControl`` probes a rate-limit hold stats on each poll.

    ``account_generation`` reads the session's backend and account identity: a
    change ends the hold. ``pool_wake`` (a child, or a root with failover) stats
    the account pool's wake stamp: a change hands the hold back to Deciding.
    """

    from ...accounts.pool import pool_wake_stamp

    context = getattr(loop, "account_context", None)
    home = getattr(getattr(context, "store", None), "home", None)
    return {
        "account_generation": lambda: (
            loop.backend,
            None if context is None else (context.active_provider, context.switch_sequence),
        ),
        "pool_wake": None if home is None or (
            loop.agent_instance_id is None and getattr(loop, "root_failover", None) is None
        ) else lambda: pool_wake_stamp(home),
    }


class ProviderRecoveryMixin:
    """Suspend a turn for provider recovery once its retry budget is spent."""

    @staticmethod
    def _can_recover_provider(owner, budget: CompletionRetryBudget | None) -> bool:
        return (
            owner is not None and owner.provider_recovery_enabled and budget is not None
            and budget.exhausted and budget.first_failure_retryable and not budget.committed
        )

    @staticmethod
    async def _suspend_for_provider(owner, budget: CompletionRetryBudget, *, reset: bool) -> AsyncIterator[StreamEvent]:
        if reset:
            yield StreamEvent(StreamEventType.ASSISTANT_RESET)
        await owner.provider_suspend(budget.first_failure_code, budget.failure_elapsed)


def task_is_cancelling() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


def ensure_context_reduced(current: int | None, previous: int | None) -> None:
    if current is not None and previous is not None and current >= previous:
        raise RuntimeError(
            "provider context overflow recovery could not reduce the prompt below "
            f"{previous} estimated tokens; raise --token-budget only if the provider "
            "limit also increased, or start a new session"
        )


def provider_prompt_tokens(error: BaseException | ErrorInfo | None) -> int | None:
    value = getattr(error, "provider_prompt_tokens", None)
    return value if type(value) is int and value >= 0 else None


def can_retry_context(
    error: ErrorInfo, retrying: bool, partial: list[ContentBlock], message: Message | None
) -> bool:
    return (
        error.code == "context_length_exceeded"
        and not retrying
        and not partial
        and message is None
    )


# (input, output, cache read, cache write); a cache count is None when the provider did not report it
type _Usage = tuple[int, int, int | None, int | None]
# the events the provider-liveness deadline counts as decoded model progress
_MODEL_PROGRESS = frozenset({StreamEventType.MESSAGE_START, StreamEventType.MESSAGE_UPDATE, StreamEventType.MESSAGE_END})


def _usage_tokens(usage: object) -> _Usage | None:
    """Normalized usage; input includes cache reads and writes, as GenAI counts them."""

    if not isinstance(usage, Mapping):
        return None
    cache_read, cache_write, output = (
        value if type(value := usage.get(key)) is int and value >= 0 else None
        for key in ("cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
    )
    return provider_input_tokens(usage) or 0, output or 0, cache_read, cache_write


def _add_usage(left: _Usage, right: _Usage) -> _Usage:
    def cache(a: int | None, b: int | None) -> int | None:
        return None if a is None and b is None else (a or 0) + (b or 0)

    return left[0] + right[0], left[1] + right[1], cache(left[2], right[2]), cache(left[3], right[3])


def _carries_model_output(event: StreamEvent) -> bool:
    blocks: Sequence[ContentBlock | None]
    if event.type is StreamEventType.MESSAGE_UPDATE:
        if event.delta or event.tool_call is not None:
            return True
        blocks = (event.content,)
    elif event.type is StreamEventType.MESSAGE_END and event.message is not None:
        blocks = event.message.content
    else:
        return False
    return any(
        (isinstance(block, (TextContent, ThinkingContent)) and block.text)
        or (isinstance(block, RedactedThinkingContent) and block.data)
        or isinstance(block, ToolUseContent)
        for block in blocks
    )


class InferenceObservation:
    """The one owner of a logical model call's span.

    ``start`` opens the span; leaving the ``with`` block ends it exactly once on
    every exit (return, continue, any ``BaseException``). An exception in flight
    is the span's error; otherwise ``error`` (an exception or an ERROR event's
    ``ErrorInfo``) is. Usage sums every attempt, because retries are one call.
    Time to first token is the span start to the call's first decoded model output.
    ``request_timing`` is the same call's timing for the assistant row's metadata.
    """

    def __init__(self) -> None:
        self._span: SpanHandle | None = None
        self.error: BaseException | ErrorInfo | None = None
        self._finished_usage: _Usage | None = None
        self._attempt_usage: _Usage | None = None
        self._model: str | None = None
        self._finish_reason: str | None = None
        self._started_ns = 0
        self._started_at: datetime | None = None
        self._ended_ns: int | None = None
        self._ttft_ns: int | None = None
        self._retries = 0

    def __enter__(self) -> Self:
        return self

    def start(self, span: SpanHandle) -> None:
        span.__enter__()
        self._span = span
        self._started_at = datetime.now(UTC)
        self._started_ns = time.monotonic_ns()

    def observe(self, event: StreamEvent) -> None:
        if self._span is None:
            return
        if self._ttft_ns is None and _carries_model_output(event):
            self._ttft_ns = time.monotonic_ns() - self._started_ns
        if event.type is StreamEventType.MESSAGE_START:
            model = event.data.get("model")
            if type(model) is str:
                self._model = model
        elif event.type is StreamEventType.MESSAGE_END:
            self._ended_ns = time.monotonic_ns()
            self._attempt_usage = _usage_tokens(event.data.get("usage")) or self._attempt_usage
            reason = event.data.get("stop_reason")
            if type(reason) is str:
                self._finish_reason = reason
        elif event.type is StreamEventType.RETRY and "reason" in event.data and event.data.get("wake") != "pool":
            # a pool wake re-emits the hold notice; it is no new attempt
            self._retries += 1
            delay = event.data.get("delay")
            self._span.retry(
                attempt=event.data.get("attempt", 0),
                reason=event.data["reason"],
                delay=round(delay * 1000) if isinstance(delay, (int, float)) else 0,
                after="retry_after" in event.data,
            )
            # the retry notice repeats the failed attempt's usage, so it replaces, never adds to, that attempt's MESSAGE_END
            failed = _usage_tokens(event.data.get("usage")) or self._attempt_usage
            if failed is not None:
                self._finished_usage = failed if self._finished_usage is None else _add_usage(self._finished_usage, failed)
            self._attempt_usage = None
            self._finish_reason = None
            self._ended_ns = None

    def request_timing(self) -> dict[str, object] | None:
        """Wall start, time to first token, and duration; None before dispatch.

        The duration ends at the last MESSAGE_END, or now when the call ended
        without one (an abort or a failure). Retries are part of the one call.
        """
        if self._started_at is None:
            return None
        ended_ns = self._ended_ns if self._ended_ns is not None else time.monotonic_ns()
        timing: dict[str, object] = {
            "started_at": self._started_at.isoformat(timespec="milliseconds"),
            "duration_ms": (ended_ns - self._started_ns) // 1_000_000,
        }
        if self._ttft_ns is not None:
            timing["ttft_ms"] = self._ttft_ns // 1_000_000
        return timing

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        span, self._span = self._span, None
        if span is None:
            return False
        try:
            parts = [part for part in (self._finished_usage, self._attempt_usage) if part is not None]
            if parts:
                usage = parts[0] if len(parts) == 1 else _add_usage(*parts)
                span.set_usage(
                    input_tokens=usage[0], output_tokens=usage[1], total_tokens=usage[0] + usage[1],
                    cache_read_tokens=usage[2], cache_write_tokens=usage[3],
                )
            span.set_response(finish_reason=self._finish_reason, model=self._model, ttft_ns=self._ttft_ns, retry_count=self._retries)
            if exc is None and isinstance(self.error, ErrorInfo):
                span.fail(self.error)
        finally:
            if exc is None and isinstance(self.error, BaseException):
                span.__exit__(type(self.error), self.error, None)
            else:
                span.__exit__(exc_type, exc, traceback)
        return False
