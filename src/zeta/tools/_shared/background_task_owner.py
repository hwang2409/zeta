"""Single-owner lifecycle for one background process."""

from __future__ import annotations

import asyncio
import logging
import select
import signal
import time
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import IO, TYPE_CHECKING, Literal

from ...core.process.shell import ToolProcess
from ...core.thread_call import run_must_complete_thread_call
from . import process_output
from .background_log_writer import _OrderedLogWriter
from .background_task_types import (
    BackgroundTaskKillOutcome,
    BackgroundTaskNotice,
    StopPhase,
    _BackgroundRecord,
)

if TYPE_CHECKING:
    from .process import BackgroundTaskRegistry
    from .write_scope import SandboxRun

logger = logging.getLogger(__name__)

OUTPUT_CUTOFF_NOTE = (
    "background output was cut off because a process outside the task "
    "still held its output"
)
_NOTE_PRIORITY_ARCHIVE = 1
_NOTE_PRIORITY_CAUSE = 2


def _set_terminal_note(
    record: _BackgroundRecord, note: str | None, priority: int | None, *, frozen: bool = False,
) -> None:
    # Publication installs the already-composed durable note, not a new diagnostic.
    if frozen or record.note is None:
        record.note = note
        record.note_priority = priority
    elif note is not None and note not in record.note:
        priority = priority or _NOTE_PRIORITY_ARCHIVE
        existing_priority = record.note_priority or _NOTE_PRIORITY_ARCHIVE
        record.note = f"{note}; {record.note}" if priority > existing_priority else f"{record.note}; {note}"
        record.note_priority = max(existing_priority, priority)


@dataclass(frozen=True, slots=True)
class _StopClaim:
    cause: str
    phase: StopPhase
    tui_presented: bool


class _OwnerState(Enum):
    RUNNING = auto()
    DRAINING = auto()
    ARCHIVING = auto()
    PERSISTING_TERMINAL = auto()
    DURABLE_TERMINAL = auto()
    TERMINAL = auto()


class _BackgroundTaskOwner:
    """Own every terminal transition for one background task."""

    def __init__(
        self,
        registry: BackgroundTaskRegistry,
        record: _BackgroundRecord,
        *,
        process: ToolProcess | None = None,
        log_handle: IO[bytes] | None = None,
        sandbox_run: SandboxRun | None = None,
        sandbox_cwd: str = "",
    ) -> None:
        self.registry = registry
        # A child's task: its denials go into the log at exit, so output_tail shows them.
        self.sandbox_run = sandbox_run
        self.sandbox_cwd = sandbox_cwd
        self.record = record
        self.process = process
        self.log_handle = log_handle
        self.log_fd = log_handle.fileno() if log_handle is not None else None
        self.storage_lock = asyncio.Lock()
        self.state = _OwnerState.RUNNING if process is not None else _OwnerState.TERMINAL
        self.lifecycle: asyncio.Task[None] | None = None
        self._start_publication: asyncio.Future[bool] | None = None
        self._claim: _StopClaim | None = None
        self._stop_job: asyncio.Task[None] | None = None
        self._stop_requested = asyncio.Event()
        self.close_won = False
        self._close_drain_timeout: float | None = None
        self._output_cut_off = False
        self._archive_error: Exception | None = None
        self._failed_terminal: _BackgroundRecord | None = None
        self._finish_output_drain = asyncio.Event()
        self._output_done = asyncio.Event()
        self.terminal_durable = asyncio.Event()
        if not record.running:
            self.terminal_durable.set()

    def start(self) -> None:
        if self.process is None or self.lifecycle is not None:
            return
        self._start_publication = asyncio.get_running_loop().create_future()
        self.lifecycle = asyncio.create_task(self._run())

    def settle_start(self, *, published: bool) -> None:
        assert self._start_publication is not None
        self._start_publication.set_result(published)

    def interrupt_start(self) -> None:
        # Startup cleanup needs a reap, not a user-visible kill claim.
        self._request_stop()
        self._bound_reaped_drain()

    async def wait(self, timeout: float | None = None) -> None:
        lifecycle = self.lifecycle
        if lifecycle is None:
            return
        if timeout is not None:
            await asyncio.wait((lifecycle,), timeout=timeout)
        if timeout is None or lifecycle.done():
            # test-contract: durability the owner must finish its terminal commit
            await asyncio.shield(lifecycle)

    async def _run(self) -> None:
        process = self.process
        assert process is not None and process.stdout is not None
        writer = _OrderedLogWriter(self.log_handle) if self.log_handle is not None else None

        async def read_output() -> None:
            try:
                await self.registry._read_output(self.record, process.stdout, writer)
            finally:
                self._output_done.set()

        reader = asyncio.create_task(read_output())
        # This wrapper observes the process; cancelling it does not cancel reap.
        process_wait = asyncio.create_task(process.wait())
        stop_requested = asyncio.create_task(self._stop_requested.wait())
        cancelled = False

        def interrupt() -> None:
            nonlocal cancelled
            cancelled = True
            self.claim_stop("background task owner interrupted", "task_kill", False)
            self._bound_reaped_drain()

        try:
            if self.record.deadline is None:
                remaining = None
            else:
                remaining = max(0, self.record.deadline - time.monotonic())
            await asyncio.wait(
                (process_wait, stop_requested), timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            self.claim_expired_deadline()
        except asyncio.CancelledError:
            interrupt()
        finally:
            stop_requested.cancel()

        async def finish() -> None:
            nonlocal cancelled
            errors: list[Exception] = []
            diagnostics: list[str] = []
            self.state = _OwnerState.DRAINING
            assert self._start_publication is not None
            published = await self._start_publication
            try:
                if published and self._claim is not None:
                    try:
                        await self._persist_intent(self._claim)
                    except Exception as error:  # noqa: BLE001 — join stop and terminal before reporting
                        errors.append(error)
                if (stop_job := self._stop_job) is not None:
                    try:
                        await asyncio.shield(stop_job)
                    except OSError as error:
                        if process.returncode is None:
                            raise
                        diagnostics.append(f"background process wait failed: {error}")
                        errors.append(error)
                try:
                    await asyncio.shield(process_wait)
                except OSError as error:
                    if process.returncode is None:
                        raise
                    diagnostics.append(f"background process wait failed: {error}")
                drain_finished = asyncio.create_task(self._finish_output_drain.wait())
                try:
                    await asyncio.wait((reader, drain_finished), return_when=asyncio.FIRST_COMPLETED)
                    if drain_finished.done() and not reader.done():
                        reader.cancel()
                finally:
                    drain_finished.cancel()
                    await asyncio.gather(drain_finished, return_exceptions=True)
                # Reader failure does not make an observed exit disappear.
                result = (await asyncio.gather(reader, return_exceptions=True))[0]
                if isinstance(result, Exception):
                    errors.append(result)
                # Close may have scheduled a drain-only job after safe reap.
                if self._stop_job is not None and self._stop_job is not stop_job:
                    await asyncio.shield(self._stop_job)
            finally:
                if not process_wait.done():
                    process_wait.cancel()
                if not reader.done():
                    reader.cancel()
                await asyncio.gather(process_wait, reader, stop_requested, return_exceptions=True)
                await self.registry._close_stdin(self.record)
                try:
                    await self._append_denials(writer, process.returncode)
                except Exception:  # denial lines are diagnostics; the exit must still commit
                    logger.exception("failed to append sandbox denials for %s", self.record.task_id)
                try:
                    if writer is not None:
                        await writer.close()
                finally:
                    if not published:
                        self._close_log()
            if not published:
                if errors:
                    raise errors[0]
                return
            if self._output_cut_off:
                diagnostics.append(OUTPUT_CUTOFF_NOTE)
            if self.log_fd is not None:
                self.state = _OwnerState.ARCHIVING
                try:
                    await self._archive()
                except asyncio.CancelledError:
                    cancelled = True  # the archive worker already settled
                except Exception as error:
                    self._archive_error = error
                    diagnostics.append("background output archive failed; recovery will retry the retained log")
                    logger.exception("failed to archive background task output for %s", self.record.task_id)
            await self._finish_terminal(self._terminal_candidate(process.returncode, diagnostics))
            if errors:
                raise errors[0]
            if self._archive_error is not None:
                raise self._archive_error

        cleanup = asyncio.create_task(finish())
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                interrupt()
        cleanup.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _append_denials(self, writer: _OrderedLogWriter | None, exit_code: int | None) -> None:
        run, self.sandbox_run = self.sandbox_run, None
        if run is None:
            return
        output = bytes(self.record.output or b"").decode(errors="replace")
        denials, _nested = await run.finish(output, self.sandbox_cwd, exit_code)
        if lines := denials.log_lines():
            chunk = ("" if output.endswith("\n") or not output else "\n") + "\n".join(lines) + "\n"
            data = chunk.encode()
            if writer is not None:
                await writer.write(data)
            self.registry._append(self.record, data)

    async def _archive(self) -> None:
        async with self.storage_lock:
            if self.registry._archive is None or self.log_fd is None:
                raise RuntimeError("background output storage is unavailable")
            try:
                await run_must_complete_thread_call(
                    lambda: self.registry._archive.append(
                        self.record.task_id, self.log_fd, self.record.total_bytes
                    )
                )
            except asyncio.CancelledError:
                # The worker succeeded before deferred cancellation was raised.
                self.registry._archived_lengths[self.record.task_id] = self.record.total_bytes
                raise
            else:
                self.registry._archived_lengths[self.record.task_id] = self.record.total_bytes
            finally:
                self._close_log()

    def _close_log(self) -> None:
        if self.log_handle is not None:
            self.log_handle.close()
        self.log_handle = None
        self.log_fd = None

    def _terminal_candidate(self, exit_code: int | None, diagnostics: list[str]) -> _BackgroundRecord:
        candidate = replace(
            self.record,
            running=False,
            exit_code=exit_code,
            ended_at=time.monotonic(),
            process=None,
            receipt_pending=self.record.receipt_pending or self.record.notify_on_exit,
            terminal_phase=self.record.terminal_phase or "natural_exit",
        )
        if self._claim is not None:
            candidate.terminal_phase = self._claim.phase
            candidate.tui_presented = self._claim.tui_presented
            _set_terminal_note(candidate, self._claim.cause, _NOTE_PRIORITY_CAUSE)
        for note in diagnostics:
            _set_terminal_note(candidate, note, _NOTE_PRIORITY_ARCHIVE)
        return candidate

    async def _finish_terminal(self, candidate: _BackgroundRecord) -> None:
        try:
            await self._commit_terminal(candidate)
            if self.record.notify_on_exit and not self.registry._closing:
                await self.registry._notify_terminal_exit(self.record)
            self.state = _OwnerState.TERMINAL
        finally:
            self.registry._end_exit_delivery(self.record.task_id)

    async def _commit_terminal(self, candidate: _BackgroundRecord) -> None:
        async with self.registry._transition_lock:
            if not self.record.running:
                return
            self.state = _OwnerState.PERSISTING_TERMINAL
            rows = self._rows_with(candidate)
            attempts = 0
            while not self.terminal_durable.is_set():
                try:
                    notice = BackgroundTaskNotice(
                        process_output.task_exit_headline(
                            candidate.task_id,
                            candidate.exit_code,
                            candidate.command,
                            candidate.note,
                        ),
                        candidate.task_id,
                        candidate.terminal_phase or "natural_exit",
                        candidate.owner,
                    )
                    await self.registry._commit_transition(
                        rows,
                        lambda: self._publish_terminal(candidate),
                        notice,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    attempts += 1
                    if attempts >= 3:
                        if self.record.running:
                            self._failed_terminal = candidate
                        raise
                    # Keep the same terminal candidate. A failed write must not
                    # end the owner while the live record still says running.
                    await asyncio.sleep(0)
                    continue
                self._failed_terminal = None
                self.state = _OwnerState.DURABLE_TERMINAL
                self.terminal_durable.set()

    def _publish_terminal(self, candidate: _BackgroundRecord) -> None:
        if candidate.receipt_pending:
            # same step as running=False, so an observer never sees neither
            self.registry._begin_exit_delivery(candidate.task_id)
        self.record.running = candidate.running
        self.record.exit_code = candidate.exit_code
        self.record.ended_at = candidate.ended_at
        self.record.process = candidate.process
        self.record.receipt_pending = candidate.receipt_pending
        self.record.terminal_phase = candidate.terminal_phase
        _set_terminal_note(self.record, candidate.note, candidate.note_priority, frozen=True)
        self.record.tui_presented = candidate.tui_presented
        self.process = None

    def _request_stop(self) -> bool:
        process = self.process
        if self._stop_job is not None or process is None or process.returncode is not None:
            return False
        # No await or registry writer on the path from the winning request to TERM.
        self._stop_job = asyncio.create_task(self._stop(process))
        self._stop_requested.set()
        return True

    def claim_stop(self, cause: str, phase: StopPhase, tui_presented: bool) -> bool:
        if not self._request_stop():
            return False
        self._claim = _StopClaim(cause, phase, tui_presented)
        return True

    def claim_expired_deadline(self) -> None:
        if self.record.deadline is not None and time.monotonic() >= self.record.deadline:
            self.claim_stop(f"timed out after {self.record.timeout_seconds:g}s", "task_timeout", False)

    def claim_close(self, cause: str, phase: StopPhase, drain_timeout: float) -> None:
        lifecycle = self.lifecycle
        if self._failed_terminal is not None and lifecycle is not None and lifecycle.done():
            # Reap and archive already finished. Close retries publication of
            # the original outcome, even if the stop intent never reached disk.
            if not lifecycle.cancelled():
                lifecycle.exception()
            self.lifecycle = asyncio.create_task(self._finish_terminal(self._failed_terminal))
        elif self.claim_stop(cause, phase, False):
            self.close_won = True
            self._close_drain_timeout = drain_timeout
        else:
            self._bound_reaped_drain(drain_timeout)

    def _bound_reaped_drain(self, timeout: float | None = None) -> None:
        if self.process is not None and self.process.returncode is not None and self._stop_job is None:
            self._stop_job = asyncio.create_task(
                self.drain_output(self.registry.term_grace if timeout is None else timeout)
            )

    async def _stop(self, process: ToolProcess) -> None:
        try:
            if process.returncode is None:
                await self.registry._terminate_owned([process])
        finally:
            if process.returncode is not None:
                timeout = self._close_drain_timeout
                await self.drain_output(self.registry.term_grace if timeout is None else timeout)

    def _rows_with(self, candidate: _BackgroundRecord) -> tuple[dict[str, object], ...]:
        return self.registry._persistence_rows(tuple(
            candidate if item is self.record else item
            for item in self.registry._records.values()
        ))

    async def _persist_intent(self, claim: _StopClaim) -> None:
        async with self.registry._transition_lock:
            candidate = replace(self.record, terminal_phase=claim.phase, tui_presented=claim.tui_presented)
            _set_terminal_note(candidate, claim.cause, _NOTE_PRIORITY_CAUSE)

            def publish() -> None:
                self.record.terminal_phase = candidate.terminal_phase
                _set_terminal_note(self.record, claim.cause, _NOTE_PRIORITY_CAUSE)
                self.record.tui_presented = candidate.tui_presented
                if (sink := self.registry._committed_transition_sink) is not None:
                    sink(BackgroundTaskNotice(
                        "background task stopping: " + self.record.command,
                        self.record.task_id, "stopping", self.record.owner,
                    ))

            await self.registry._commit_transition(self._rows_with(candidate), publish, None)

    @property
    def was_killed(self) -> bool:
        return (
            self.record.terminal_phase in {"task_kill", "session_shutdown"}
            and self.record.exit_code in {-signal.SIGTERM, -signal.SIGKILL}
        )

    async def terminate(
        self,
        cause: str,
        phase: Literal["task_kill", "session_shutdown"],
        tui_presented: bool,
    ) -> BackgroundTaskKillOutcome:
        claimant = self.claim_stop(cause, phase, tui_presented)
        self._bound_reaped_drain()
        # test-contract: durability kill returns the committed terminal outcome
        await self.wait()
        killed = self.was_killed
        return BackgroundTaskKillOutcome(
            killed_by_this_call=claimant and killed,
            cause=self.record.note if killed else None,
            exit_code=self.record.exit_code,
            status="killed" if killed else "exited",
        )

    async def drain_output(self, timeout: float) -> None:
        """After the reap, wait for output EOF; cut off only output an outside process still holds."""
        for wait in (timeout, self.registry.term_grace):
            try:
                async with asyncio.timeout(wait):
                    await self._output_done.wait()
                return
            except TimeoutError:
                if self._output_held():
                    break
        self._finish_output_drain.set()
        if not self._output_done.is_set() and self._output_held():
            self._output_cut_off = True
        if (transport := self._output_transport()) is not None:
            transport.close()

    def _output_transport(self) -> asyncio.ReadTransport | None:
        stream = self.process.stdout if self.process is not None else None
        return getattr(stream, "_transport", None)

    def _output_held(self) -> bool:
        """True while a live process still holds the write end of the output pipe."""
        transport = self._output_transport()
        if transport is None or transport.is_closing():
            return False  # the reader already saw EOF
        poller = select.poll()
        poller.register(transport.get_extra_info("pipe"), select.POLLIN)
        # macOS and Linux report POLLHUP once every write end is closed, even with data queued.
        return not any(events & select.POLLHUP for _, events in poller.poll(0))

    async def wait_for_close(self) -> None:
        try:
            await self.wait()
        except Exception as error:
            # The archive error is already exposed by wait, the terminal note,
            # and its retained log. It does not make a durable receipt fail.
            if error is self._archive_error and self.terminal_durable.is_set():
                return
            raise

    async def wait_until_durable(self) -> None:
        # test-contract: durability close waits for the terminal commit
        durable = asyncio.create_task(self.terminal_durable.wait())
        lifecycle = self.lifecycle
        if lifecycle is None:
            # test-contract: durability close waits for the terminal commit
            await durable
            return
        # test-contract: durability close observes either commit or owner failure
        done, pending = await asyncio.wait(
            (durable, lifecycle), return_when=asyncio.FIRST_COMPLETED
        )
        if durable in done:
            durable.result()
            return
        for task in pending:
            task.cancel()
        # test-contract: durability canceled close gates are fully drained
        await asyncio.gather(*pending, return_exceptions=True)
        if not self.terminal_durable.is_set() and lifecycle in done:
            # Propagate the bounded terminal-write failure. Close must not
            # publish an aggregate success notice or release a receipt.
            if lifecycle.cancelled():
                if not self.terminal_durable.is_set():
                    raise RuntimeError("background task owner cancelled before terminal commit")
            else:
                lifecycle.result()
