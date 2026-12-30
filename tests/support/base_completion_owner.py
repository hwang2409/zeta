"""Read, deadline and usage oracle from 0ec3c92d0 (no production callers)."""

import asyncio
from collections.abc import Awaitable, Mapping
from typing import Any

from zeta.core.abort import AbortSignal
from zeta.core.session_tree_budget import BudgetUsageError
from zeta.providers.completion import (
    CompletionRun,
    ProviderStallError,
    TaskDeadlineExceeded,
    is_completion_sentinel,
    use_logical_call,
)
from zeta.providers.stream_attempt import (
    AttemptSignal,
    IteratorProviderAttempt,
    ProviderAttempt,
    TransportActivity,
)


class BaseIteratorAttempt(IteratorProviderAttempt):
    def _report(self, activity: TransportActivity) -> None:
        self._queue.put_nowait(AttemptSignal(activity))


class BaseCompletionOwner(CompletionRun):
    _observed_usage: Mapping[str, Any] | None = None

    async def _read_progress(self, attempt: ProviderAttempt) -> AttemptSignal:
        return await self._read_signal(attempt)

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
        if task_deadline is not None and task_deadline <= min(
            self._transport_deadline, self._model_deadline
        ):
            deadline_error: BaseException = TaskDeadlineExceeded(
                "finish-gate task safety bound expired"
            )
        else:
            kind = (
                "model progress"
                if self._model_deadline < self._transport_deadline
                else "transport"
            )
            seconds = (
                self._model_idle
                if kind == "model progress"
                else self._transport_idle
            )
            deadline_error = ProviderStallError(kind, seconds)
        with use_logical_call(self._logical_call):
            return await self._await_step(
                self._read_observed_signal(attempt) if self._lease is not None else attempt.__anext__(),
                deadline=deadline,
                deadline_error=deadline_error,
                deadline_wins_tie=(
                    task_deadline is not None and task_deadline == deadline
                ),
            )

    async def _read_observed_signal(self, attempt: ProviderAttempt) -> AttemptSignal:
        signal = await anext(attempt)
        event = signal.event
        if event is not None:
            usage = event.data.get("usage")
            if isinstance(usage, Mapping) and {"input_tokens", "output_tokens"} <= usage.keys():
                self._observed_usage = dict(usage)
            elif is_completion_sentinel(event) and self._observed_usage is None:
                # A successful completion must have a complete observation.
                self._observed_usage = {}
        return signal

    async def _finish_attempt(self, primary: BaseException | object | None = None) -> None:
        lease, self._lease = self._lease, None
        usage, self._observed_usage = self._observed_usage, None
        try:
            await self._finish_transport(primary)
        except BaseException as error:
            primary = error
            raise
        finally:
            if lease is not None:
                try:
                    await lease.settle(usage)
                except BudgetUsageError:
                    # An invalid observation must not replace a provider failure
                    # or cancellation that already owns the outcome.
                    if primary is None:
                        raise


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
