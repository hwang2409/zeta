"""Process-group cleanup shared by shell tools."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from ...core.store import ConversationStore
    from .write_scope import ChildWriteScope

from ...core.delivery_tool_policy import (
    DELIVERY_POLICY_BOUNDS,
    PolicyRevision,
    read_policy_bounds,
)
from ...core.process.background_catalog import read_background_task_records
from ...core.process.shell import ToolProcess, create_tool_subprocess_shell
from ...core.process_env import subprocess_env as tool_subprocess_env
from ...core.session_files import (
    open_session_file,
    session_root,
    write_session_file,
)
from ...core.store import ConversationStoreClosedError
from ...core.thread_call import run_owned_thread_call
from ...protocol import TOOL_OUTPUT_MAX_BYTES
from ...storage_format import StorageFeature, WriterLease, feature_enabled
from .background_log_writer import _OrderedLogWriter
from .background_output_archive import _BackgroundOutputArchive
from .background_spawn import (
    BackgroundSpawnCleanupError,
    _terminate_processes,
    create_subprocess_shell_in_fd,
    spawn_background,
)
from .background_task_owner import _BackgroundTaskOwner
from .background_task_types import (
    UNSET_LIMIT,
    BackgroundTaskInfo,
    BackgroundTaskNotice,
    BackgroundTaskNoticeSinkValue,
    BackgroundTaskShutdownNotice,
    TaskExitInput,
    _BackgroundRecord,
    valid_max_output,
    validate_max_output,
    validate_timeout,
)
from .log_open import open_log_off_loop
from .process_output import OutputPage, command_headline, fit_output_page, output_tail

logger = logging.getLogger(__name__)


BACKGROUND_OUTPUT_LIMIT = 512 * 1024
BACKGROUND_OUTPUT_CALL_LIMIT = 32 * 1024
BACKGROUND_TERM_GRACE_SECONDS = 0.25
BACKGROUND_STDIN_LIMIT = 64 * 1024
BACKGROUND_STDIN_DRAIN_TIMEOUT = 1.0
BACKGROUND_OUTPUT_DRAIN_TIMEOUT = 0.25
class BackgroundTaskRegistry:
    """Own detached process groups and their bounded session output."""

    def __init__(
        self,
        *,
        session_dir: str | Path | None = None,
        directory_fd: int | None = None,
        output_limit: int = BACKGROUND_OUTPUT_LIMIT,
        call_limit: int = BACKGROUND_OUTPUT_CALL_LIMIT,
        term_grace: float = BACKGROUND_TERM_GRACE_SECONDS,
        stdin_drain_timeout: float = BACKGROUND_STDIN_DRAIN_TIMEOUT,
        notice_sink: Callable[[BackgroundTaskNoticeSinkValue], None] | None = None,
        notification_sink: Callable[[TaskExitInput], Awaitable[object]] | None = None,
        notification_exists: Callable[[str], bool] | None = None,
        command_niceness: int = 10,
        storage_lease: WriterLease | None = None,
        write_scope: ChildWriteScope | None = None,
    ) -> None:
        if type(output_limit) is not int or output_limit < 1:
            raise ValueError("output_limit must be a positive integer")
        if type(call_limit) is not int or call_limit < 1:
            raise ValueError("call_limit must be a positive integer")
        if term_grace <= 0:
            raise ValueError("term_grace must be positive")
        if stdin_drain_timeout <= 0:
            raise ValueError("stdin_drain_timeout must be positive")
        if type(command_niceness) is not int or not 0 <= command_niceness <= 19:
            raise ValueError("command_niceness must be an integer from 0 to 19")
        self.output_limit = output_limit
        self.call_limit = call_limit
        self.term_grace = term_grace
        self.stdin_drain_timeout = stdin_drain_timeout
        self.command_niceness = command_niceness
        # A child agent's tasks run in the child's OS write sandbox.
        self.write_scope = write_scope
        self._notice_sink = notice_sink
        self._committed_transition_sink: Callable[[BackgroundTaskNotice], None] | None = None
        self._notification_sink = notification_sink
        self._notification_exists = notification_exists or (lambda _task_id: False)
        self._pending_recovery: dict[str, TaskExitInput] = {}
        # in memory only: task exits whose delivery has not settled yet
        self._exit_deliveries: set[str] = set()
        # the one owner of exit-delivery persists; close joins these before releasing storage
        self._exit_delivery_tasks: dict[str, asyncio.Task[None]] = {}
        self._exit_delivery_settled_sink: Callable[[], None] | None = None
        self._records: dict[str, _BackgroundRecord] = {}
        self._owners: dict[str, _BackgroundTaskOwner] = {}
        self._session_dir: Path | None = None
        self._directory_fd: int | None = None
        self._storage_lease: WriterLease | None = None
        self._persistence_corrupt = False
        self._archive: _BackgroundOutputArchive | None = None
        self._archived_lengths: dict[str, int] = {}
        self._temporary_log_root: Path | None = None
        self._closing = False
        self._closed = False
        self._close_done: asyncio.Future[tuple[str, ...]] | None = None
        self._close_failure_generation = 0
        self._pending_starts: set[asyncio.Future[None]] = set()
        self._transition_lock = asyncio.Lock()
        self._task_start_generation = 0
        self._start_cleanup_error: BackgroundSpawnCleanupError | None = None
        self._shutdown_owners: tuple[_BackgroundTaskOwner, ...] = ()
        self._shutdown_killed: tuple[str, ...] = ()
        self._shutdown_cause: str | None = None
        self._shutdown_phase: Literal["task_kill", "session_shutdown"] = "session_shutdown"
        if session_dir is not None:
            if directory_fd is None:
                raise ValueError("session directory descriptor is required")
            if storage_lease is None:
                raise ValueError("stored-format writer lease is required")
            self.bind_session_dir(session_dir, directory_fd, storage_lease)
        else:
            self._temporary_log_root = Path(tempfile.mkdtemp(prefix="zeta-background-"))
            os.chmod(self._temporary_log_root, 0o700)
            temporary_fd = os.open(
                self._temporary_log_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
            self._bind_storage(self._temporary_log_root, temporary_fd)
            os.close(temporary_fd)

    @property
    def running_count(self) -> int:
        return sum(record.running for record in self._records.values())

    @property
    def task_start_generation(self) -> int:
        """Return the monotonic count of tasks that reached running state."""

        return self._task_start_generation

    def close_failure_generation(self) -> int:
        return self._close_failure_generation

    @property
    def records(self) -> tuple[_BackgroundRecord, ...]:
        return tuple(self._records.values())

    def snapshot(self) -> tuple[BackgroundTaskInfo, ...]:
        """Return an immutable, read-only view of every task in this session."""

        return tuple(
            BackgroundTaskInfo(
                task_id=record.task_id,
                command=record.command,
                pid=record.pid,
                owner=record.owner,
                running=record.running,
                exit_code=record.exit_code,
                note=record.note,
                terminal_phase=record.terminal_phase,
                started_at=record.started_at,
                ended_at=record.ended_at,
                output_bytes=record.total_bytes,
                output_lines=record.total_lines,
            )
            for record in self._records.values()
        )

    def set_notice_sink(
        self, sink: Callable[[BackgroundTaskNoticeSinkValue], None] | None
    ) -> None:
        self._notice_sink = sink

    def set_committed_transition_sink(
        self, sink: Callable[[BackgroundTaskNotice], None] | None
    ) -> None:
        """Attach an observer for transitions after their durable commit."""
        self._committed_transition_sink = sink

    def set_exit_delivery_settled_sink(self, sink: Callable[[], None] | None) -> None:
        """Attach an observer called each time an exit delivery settles, delivered
        or not; it may run on any thread."""
        self._exit_delivery_settled_sink = sink

    @property
    def exit_delivery_pending(self) -> bool:
        """A task exit is still being delivered; ending the session now would cut it."""
        return bool(self._exit_deliveries)

    def exit_delivery_pending_for(self, task_id: str) -> bool:
        """This task's exit notification is still being committed."""
        return task_id in self._exit_deliveries

    def _begin_exit_delivery(self, task_id: str) -> None:
        self._exit_deliveries.add(task_id)

    def _end_exit_delivery(self, task_id: str) -> None:
        if task_id not in self._exit_deliveries or task_id in self._exit_delivery_tasks:
            return
        self._exit_deliveries.discard(task_id)
        sink = self._exit_delivery_settled_sink
        if sink is not None:
            sink()

    def set_notification_exists(self, lookup: Callable[[str], bool]) -> None:
        self._notification_exists = lookup

    def set_notification_sink(
        self,
        sink: Callable[[TaskExitInput], Awaitable[object]] | None,
    ) -> tuple[TaskExitInput, ...]:
        self._notification_sink = sink
        if sink is None:
            return ()
        return tuple(self._pending_recovery.values())

    async def deliver_recovered_exit(self, item: TaskExitInput) -> None:
        """Deliver an exit recovered at restart; a delivered exit is not sent again."""
        if item.task_id in self._pending_recovery:
            await self._deliver_exit(item)

    def bind_session_dir(
        self,
        session_dir: str | Path,
        directory_fd: int,
        storage_lease: WriterLease | None = None,
    ) -> None:
        self._require_open()
        if storage_lease is None:
            raise ValueError("stored-format writer lease is required")
        if self._directory_fd is not None and self._temporary_log_root is None:
            if not os.path.samestat(
                os.fstat(self._directory_fd), os.fstat(directory_fd)
            ):
                raise ValueError("background task registry is already bound")
            return
        if self._records:
            raise ValueError(
                "cannot bind a registry after background tasks have started"
            )
        temporary_root = self._temporary_log_root
        self._close_storage()
        if temporary_root is not None:
            shutil.rmtree(temporary_root, ignore_errors=True)
            self._temporary_log_root = None
        retained_lease = storage_lease.retain()
        previous_lease = self._storage_lease
        self._storage_lease = retained_lease
        if previous_lease is not None:
            previous_lease.close()
        try:
            self._bind_storage(Path(session_dir), directory_fd)
            self._load_previous()
        except BaseException:
            self._close_storage()
            retained_lease.close()
            self._storage_lease = None
            raise

    def _bind_storage(self, directory: Path, directory_fd: int) -> None:
        self._session_dir = directory
        self._directory_fd = os.dup(directory_fd)
        self._release_directory = weakref.finalize(self, os.close, self._directory_fd)
        self._archive = _BackgroundOutputArchive(self._directory_fd)
        self._archived_lengths = self._archive.recover()

    def _open_task_log(self, task_id: str) -> IO[bytes]:
        if self._archive is None:
            raise RuntimeError("background output storage is unavailable")
        return os.fdopen(self._archive.open_task_log(task_id), "w+b", buffering=0)

    def open_log(self, path: str | Path) -> IO[bytes]:
        self._require_open()
        path = Path(path)
        directory = (
            nullcontext(self._directory_fd)
            if self._directory_fd is not None and path.parent == self._session_dir
            else session_root(path.parent, create=True)
        )
        with directory as directory_fd:
            fd = open_session_file(
                directory_fd,
                path.name,
                os.O_RDWR | os.O_CREAT | os.O_TRUNC,
            )
        return os.fdopen(fd, "w+b", buffering=0)

    async def start(
        self,
        command: str,
        cwd: str | Path,
        *,
        cwd_fd: int | None = None, log_path: str | Path | None = None,
        notify_on_exit: bool = True,
        owner: str = "run_background",
        environment: Mapping[str, str] | None = None,
        policy_bounds: tuple[PolicyRevision, ...] = (),
        timeout: object = UNSET_LIMIT,
        max_output: object = UNSET_LIMIT,
    ) -> tuple[str, int]:
        """Start a task, taking ownership of supplied cwd and log handles."""
        pending = asyncio.get_running_loop().create_future()
        try:
            self._require_open()
            if policy_bounds and (self._storage_lease is None or not feature_enabled(
                self._storage_lease.observed_epoch, StorageFeature.DELIVERY_TOOL_POLICY_DEFERRED
            )):
                raise ValueError("deferred delivery tool policy requires an advanced storage epoch")
            seconds = validate_timeout(timeout)
            page_limit = validate_max_output(max_output)
            self._pending_starts.add(pending)
            return await self._start(
                command,
                cwd,
                cwd_fd=cwd_fd,
                log_path=log_path,
                notify_on_exit=notify_on_exit,
                owner=owner,
                environment=environment,
                policy_bounds=policy_bounds,
                timeout=seconds,
                max_output=page_limit,
            )
        except BackgroundSpawnCleanupError as exc:
            self._start_cleanup_error = exc
            raise
        finally:
            self._pending_starts.discard(pending)
            pending.set_result(None)
            if cwd_fd is not None:
                os.close(cwd_fd)

    async def _start(
        self,
        command: str,
        cwd: str | Path,
        *,
        cwd_fd: int | None,
        log_path: str | Path | None,
        notify_on_exit: bool,
        owner: str,
        environment: Mapping[str, str] | None,
        policy_bounds: tuple[PolicyRevision, ...],
        timeout: float | None,
        max_output: int | None,
    ) -> tuple[str, int]:
        task_id = f"task-{uuid.uuid4().hex[:12]}"
        effective_log_path = (
            Path(log_path) if log_path is not None else self._default_log_path(task_id)
        )
        with ExitStack() as cleanup:
            opener = (
                (lambda: self._open_task_log(task_id))
                if log_path is None
                else (lambda: self.open_log(effective_log_path))
            )
            log_handle = await open_log_off_loop(opener)
            log_handle = cleanup.enter_context(log_handle)
            self._require_open()
            sandbox_run = None
            try:
                environment = await asyncio.to_thread(tool_subprocess_env, environment)
                if self.write_scope is not None:
                    self.write_scope.apply_env(environment)
                    sandbox_run = await self.write_scope.start_run()
                    if sandbox_run is not None:
                        cleanup.callback(sandbox_run.discard)
                spawn_kwargs = {
                    "stdin": asyncio.subprocess.PIPE,
                    "stdout": asyncio.subprocess.PIPE,
                    "stderr": asyncio.subprocess.STDOUT,
                    "env": environment,
                    "niceness": self.command_niceness,
                    "sandbox": sandbox_run.payload if sandbox_run is not None else None,
                }
                if cwd_fd is None:
                    spawn = create_tool_subprocess_shell(
                        command, cwd=cwd, **spawn_kwargs
                    )
                else:
                    spawn = create_subprocess_shell_in_fd(
                        command, cwd_fd, **spawn_kwargs
                    )
                process = await spawn_background(
                    spawn,
                    require_open=self._require_open,
                    term_grace=self.term_grace,
                    cleanup_timeout=self.term_grace + self.stdin_drain_timeout,
                )
            except OSError as exc:
                # run_background's failed tool result is the canonical receipt;
                # persisting task_exited would render the same failure twice.
                # Macro-owned starts have no equivalent tool card, so retain
                # their durable notification.
                if (
                    notify_on_exit
                    and owner != "run_background"
                    and self._notification_sink is not None
                ):
                    await self._notification_sink(
                        TaskExitInput(
                            task_id=task_id,
                            command=command_headline(command),
                            exit_code=None,
                            output_tail=f"could not execute command: {exc}",
                            log_path=str(effective_log_path),
                            owner=owner,
                            policy_bounds=policy_bounds,
                        )
                    )
                raise ValueError(f"could not execute command: {exc}") from exc
            started_at = time.monotonic()
            # The monitor owns the log after the process starts.
            cleanup.pop_all()
        record = _BackgroundRecord(
            task_id=task_id,
            command=command,
            pid=process.pid,
            process=process,
            stdin=process.stdin,
            stdin_lock=asyncio.Lock(),
            output=bytearray(),
            started_at=started_at,
            deadline=started_at + timeout if timeout is not None else None,
            timeout_seconds=timeout,
            max_output=max_output,
            log_path=str(effective_log_path),
            remove_log_on_archive=log_path is None,
            notify_on_exit=notify_on_exit,
            owner=owner,
            policy_bounds=policy_bounds,
        )
        # Runtime ownership starts before any wait for durable publication.
        # Close sees this owner immediately; readers and persistence see only _records.
        task_owner = _BackgroundTaskOwner(
            self, record, process=process, log_handle=log_handle, sandbox_run=sandbox_run, sandbox_cwd=str(cwd),
        )
        self._owners[task_id] = task_owner
        task_owner.start()
        try:
            await self._register_start(task_owner)
        except BaseException:
            task_owner.interrupt_start()
            published = task_id in self._records
            if not published:
                task_owner.settle_start(published=False)
            try:
                await self._finish_owned(task_owner.wait())
            finally:
                if not published:
                    del self._owners[task_id]
            raise
        return task_id, process.pid

    async def _register_start(self, owner: _BackgroundTaskOwner) -> None:
        record = owner.record
        async with self._transition_lock:
            rows = self._persistence_rows(
                (*self._records.values(), record),
                include_notify_task_id=record.task_id,
            )

            def publish() -> None:
                self._records[record.task_id] = record
                owner.settle_start(published=True)
                self._task_start_generation += 1

            await self._commit_transition(
                rows,
                publish,
                BackgroundTaskNotice(
                    f"background task {record.task_id} started: {command_headline(record.command)}",
                    record.task_id,
                    "started",
                    record.owner,
                ),
            )

    async def wait(self, task_id: str, timeout: float | None = None) -> dict[str, Any]:
        """Wait for one background process and return its terminal status."""
        record = self._record(task_id)
        owner = self._owners[task_id]
        try:
            # test-contract: durability task wait observes the committed terminal row
            await owner.wait(timeout)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling() or record.running:
                raise
        return self._status(record)

    async def output(self, task_id: str, since: int | None = None) -> dict[str, Any]:
        return (await self.output_page(task_id, since)).result

    async def output_page(
        self, task_id: str, since: int | None, *, text_budget: int | None = None,
    ) -> OutputPage:
        record = self._record(task_id)
        if since is not None and (type(since) is not int or since < 0):
            raise ValueError("since must be a nonnegative integer")
        total, running, exit_code, note = (
            record.total_bytes, record.running, record.exit_code, record.note,
        )
        start = min(since or 0, total)
        raw_limit = min(self.call_limit, record.max_output or self.call_limit, TOOL_OUTPUT_MAX_BYTES)
        size = min(total - start, raw_limit + 3)
        if start < record.base_cursor:
            available = await self._read_durable(record, start, size)
        else:
            offset = start - record.base_cursor
            available = bytes((record.output or b"")[offset : offset + size])
        return fit_output_page(
            available, task_id=task_id, start=start, total=total, running=running,
            exit_code=exit_code, note=note, raw_limit=raw_limit, text_budget=text_budget,
        )

    async def input(
        self,
        task_id: str,
        data: str = "",
        *,
        eof: bool = False,
    ) -> dict[str, Any]:
        """Write one bounded UTF-8 chunk to a live task, optionally closing EOF."""

        record = self._record(task_id)
        if type(data) is not str:
            raise ValueError("stdin data must be a string")
        encoded = data.encode("utf-8")
        if len(encoded) > BACKGROUND_STDIN_LIMIT:
            raise ValueError(
                f"stdin data exceeds the {BACKGROUND_STDIN_LIMIT}-byte limit"
            )
        if type(eof) is not bool:
            raise ValueError("eof must be a boolean")
        lock = record.stdin_lock
        if lock is None:
            raise ValueError("background task stdin is closed")
        async with lock:
            if not record.running:
                raise ValueError("background task is not running")
            if record.stdin_closed or record.stdin is None:
                if eof and not data:
                    return {
                        "task_id": task_id,
                        "bytes_written": 0,
                        "eof": True,
                        "status": "committed",
                        "retry": False,
                    }
                raise ValueError("background task stdin is closed")
            writer = record.stdin
            if encoded:
                writer.write(encoded)
                committed = await self._drain_stdin(writer)
                if not committed:
                    record.stdin_closed = True
                    record.stdin = None
                    await self._abort_stdin(writer)
                    return {
                        "task_id": task_id,
                        "bytes_written": len(encoded),
                        "eof": eof,
                        "status": "indeterminate",
                        "retry": False,
                    }
            if eof:
                record.stdin_closed = True
                record.stdin = None
                writer.close()
            return {
                "task_id": task_id,
                "bytes_written": len(encoded),
                "eof": eof,
                "status": "committed",
                "retry": False,
            }

    def begin_shutdown(
        self,
        cause: str = "session shutdown",
        *,
        phase: Literal["task_kill", "session_shutdown"] = "session_shutdown",
    ) -> None:
        """Mark cancellations caused by session teardown as shutdown kills."""
        if self._shutdown_cause is None:
            self._shutdown_cause = cause
            self._shutdown_phase = phase

    async def kill(
        self, task_id: str, *, cause: str, tui_presented: bool = False
    ) -> dict[str, Any]:
        self._record(task_id)
        outcome = await self._owners[task_id].terminate(
            self._shutdown_cause or cause,
            "task_kill",
            tui_presented,
        )
        result = self._status(self._record(task_id))
        result.update(
            killed_by_this_call=outcome.killed_by_this_call,
            cause=outcome.cause,
            status=outcome.status,
        )
        return result

    async def close(self) -> tuple[str, ...]:
        if self._closed:
            return ()
        done = self._close_done
        if done is None:
            # The first caller runs shutdown inline. A separately scheduled
            # task could be cancelled by event-loop teardown before its first
            # instruction; inline execution reaches the cancellation-safe
            # shutdown body without that gap. Concurrent callers share `done`.
            if not self._closing:
                # Only exits still owned by a live lifecycle transfer to close.
                # Already-terminal rows (including restart recovery) do not.
                self._shutdown_owners = tuple(
                    owner for owner in self._owners.values() if owner.record.running
                )
                self._closing = True
            done = asyncio.get_running_loop().create_future()
            self._close_done = done
            try:
                for owner in self._shutdown_owners:
                    if owner.record.running:
                        self._claim_close(owner)
                result = await self._shutdown()
            except asyncio.CancelledError:
                if not done.done():
                    done.set_result(self._shutdown_killed)
                raise
            except BaseException as exc:
                if not done.done():
                    done.set_exception(exc)
                    done.exception()  # retrieved here; awaiting callers re-raise it
                self._close_done = None
                self._close_failure_generation += 1
                raise
            done.set_result(result)
            return result
        cancelled = False
        while not done.done():
            try:
                # test-contract: durability close ownership survives caller cancellation
                await asyncio.shield(done)
            except asyncio.CancelledError:
                cancelled = True
        result = done.result()
        if cancelled:
            raise asyncio.CancelledError
        return result

    async def _finish_owned(self, awaitable: Any) -> Any:
        task = asyncio.ensure_future(awaitable)
        cancelled = False
        while not task.done():
            try:
                # test-contract: durability owned registry steps survive cancellation
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        result = task.result()
        if cancelled:
            raise asyncio.CancelledError
        return result

    async def _terminate_owned(
        self,
        processes: Sequence[ToolProcess],
    ) -> None:
        cancelled = False

        async def finish_step(awaitable: Any) -> Any:
            nonlocal cancelled
            task = asyncio.ensure_future(awaitable)
            while not task.done():
                try:
                    # test-contract: durability termination finishes its claimed step
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            return task.result()

        await _terminate_processes(
            processes,
            self.term_grace,
            finish=finish_step,
        )
        if cancelled:
            raise asyncio.CancelledError

    def _claim_close(self, owner: _BackgroundTaskOwner) -> None:
        owner.claim_close(
            self._shutdown_cause or "background task registry closed",
            self._shutdown_phase,
            BACKGROUND_OUTPUT_DRAIN_TIMEOUT,
        )

    async def _shutdown(self) -> tuple[str, ...]:
        cancelled = False

        async def finish(awaitable: Any) -> Any:
            nonlocal cancelled
            try:
                return await self._finish_owned(awaitable)
            except asyncio.CancelledError:
                cancelled = True
                return None

        if self._pending_starts:
            await finish(asyncio.gather(*self._pending_starts))
        # A start whose initial row failed is joined by start(), not by close.
        owners = [
            owner for owner in self._shutdown_owners if owner.record.task_id in self._records
        ]

        async def join_all(awaitables: Sequence[Awaitable[object]]) -> None:
            # All owners/deliveries must settle even when another one failed.
            results = await asyncio.gather(*awaitables, return_exceptions=True)
            for result in results:
                if isinstance(result, asyncio.CancelledError):
                    continue  # a cancelled lifecycle can still have committed terminal state
                if isinstance(result, BaseException):
                    raise result

        await finish(join_all([owner.wait_until_durable() for owner in owners]))
        killed_owners = [owner for owner in owners if owner.close_won and owner.was_killed]
        killed = tuple(owner.record.task_id for owner in killed_owners)
        if killed and not self._shutdown_killed:
            self._notice(BackgroundTaskShutdownNotice(
                "background tasks killed on session exit: " + ", ".join(killed),
                tasks=tuple((owner.record.task_id, owner.record.owner) for owner in killed_owners),
            ))
            self._shutdown_killed = killed
        await finish(join_all([
            self._notify_terminal_exit(owner.record)
            for owner in owners if owner.record.receipt_pending
        ]))
        await finish(join_all([owner.wait_for_close() for owner in owners]))
        # Join deliveries already started by another owner without claiming
        # their pending rows or re-raising their delivery failures from close.
        while exiting := [
            task
            for task in (
                *(owner.lifecycle for owner in self._owners.values()),
                *self._exit_delivery_tasks.values(),
            )
            if task is not None and not task.done()
        ]:
            await finish(asyncio.wait(exiting))
        if self._start_cleanup_error is not None:
            raise self._start_cleanup_error
        self._closing = False
        self._closed = True
        self._shutdown_killed = killed
        self._close_storage()
        if self._storage_lease is not None:
            self._storage_lease.close()
            self._storage_lease = None
        if self._temporary_log_root is not None:
            shutil.rmtree(self._temporary_log_root, ignore_errors=True)
            self._temporary_log_root = None
        if cancelled:
            raise asyncio.CancelledError
        return killed

    def _close_storage(self) -> None:
        self.release_directory()

    def _require_open(self) -> None:
        if self._closing:
            raise RuntimeError("background task registry is closing")
        if self._closed:
            raise RuntimeError("background task registry is closed")

    @property
    def directory_released(self) -> bool:
        """Whether the directory fallback still owns any archive or fd."""
        return self._archive is None and self._directory_fd is None

    def release_directory(self) -> None:
        """Release storage after shutdown or before activation on setup failure."""
        if self._archive is not None:
            self._archive.close()
            self._archive = None
        if self._directory_fd is not None:
            self._release_directory()
            self._directory_fd = None

    def _default_log_path(self, task_id: str) -> Path:
        root = self._session_dir or self._temporary_log_root
        if root is None:
            raise RuntimeError("background log storage is unavailable")
        return root / f"background-{task_id}.log"

    async def _read_durable(
        self, record: _BackgroundRecord, start: int, limit: int
    ) -> bytes:
        if limit <= 0:
            return b""
        owner = self._owners[record.task_id]
        async with owner.storage_lock:
            if owner.log_fd is not None:
                return await run_owned_thread_call(
                    lambda: os.pread(owner.log_fd, limit, start)
                )
            if self._archive is None:
                return b""
            return await run_owned_thread_call(
                lambda: self._archive.pread(record.task_id, start, limit)
            )

    async def _read_output(
        self,
        record: _BackgroundRecord,
        stream: asyncio.StreamReader,
        log_writer: _OrderedLogWriter | None = None,
    ) -> None:
        async def commit_chunk(chunk: bytes) -> None:
            if log_writer is not None:
                await log_writer.write(chunk)
            self._append(record, chunk)

        while chunk := await stream.read(65_536):
            # A drain cutoff can cancel pipe input, not a chunk already read.
            # Join the log write and cursor update before propagating cancellation.
            await self._finish_owned(commit_chunk(chunk))

    async def _drain_stdin(self, writer: asyncio.StreamWriter) -> bool:
        """Drain queued bytes without letting cancellation make them retryable."""

        drain = asyncio.create_task(writer.drain())
        committed = False
        try:
            try:
                await asyncio.wait_for(
                    asyncio.shield(drain), timeout=self.stdin_drain_timeout
                )
            except asyncio.CancelledError:
                # A caller cancellation cannot retract bytes already handed to
                # write(). Give the transport the same bounded chance to commit.
                await asyncio.wait_for(
                    asyncio.shield(drain), timeout=self.stdin_drain_timeout
                )
            committed = True
        except (
            asyncio.TimeoutError,
            BrokenPipeError,
            ConnectionError,
            OSError,
            asyncio.CancelledError,
        ):
            return False
        finally:
            if not committed and not drain.done():
                drain.cancel()
                # test-contract: durability canceled stdin drains are fully reaped
                await asyncio.gather(drain, return_exceptions=True)
        return True

    async def _abort_stdin(self, writer: asyncio.StreamWriter) -> None:
        transport = writer.transport
        transport.abort()
        writer.close()
        try:
            await asyncio.wait_for(writer.wait_closed(), timeout=self.term_grace)
        except (asyncio.TimeoutError, BrokenPipeError, ConnectionError, OSError):
            pass


    async def _close_stdin(self, record: _BackgroundRecord) -> None:
        lock = record.stdin_lock
        if lock is None:
            return
        async with lock:
            if record.stdin_closed:
                return
            record.stdin_closed = True
            writer = record.stdin
            record.stdin = None
            if writer is not None:
                writer.close()

    def _append(self, record: _BackgroundRecord, chunk: bytes) -> None:
        if record.output is None:
            record.output = bytearray()
        record.output.extend(chunk)
        record.total_bytes += len(chunk)
        record.total_lines += chunk.count(b"\n")
        overflow = len(record.output) - self.output_limit
        if overflow > 0:
            trim = overflow
            while trim < len(record.output) and record.output[trim] & 0xC0 == 0x80:
                trim += 1
            del record.output[:trim]
            record.base_cursor += trim

    def _record(self, task_id: str) -> _BackgroundRecord:
        if type(task_id) is not str or not task_id:
            raise ValueError("task_id must be a nonempty string")
        try:
            return self._records[task_id]
        except KeyError as exc:
            raise ValueError(f"unknown background task: {task_id}") from exc

    @staticmethod
    def _status(record: _BackgroundRecord) -> dict[str, Any]:
        result: dict[str, Any] = {
            "task_id": record.task_id,
            "running": record.running,
            "exit_code": record.exit_code,
        }
        if record.note is not None:
            result["note"] = record.note
        return result

    def terminal_metadata(self, task_id: str) -> tuple[str, str] | None:
        """Return internal owner/phase metadata without changing tool results."""

        record = self._record(task_id)
        if record.terminal_phase is None:
            return None
        return record.owner, record.terminal_phase

    def _notice(self, notice: BackgroundTaskNoticeSinkValue) -> None:
        if self._notice_sink is not None:
            self._notice_sink(notice)

    async def _notify_terminal_exit(self, record: _BackgroundRecord) -> None:
        if not record.notify_on_exit:
            return
        log_path = None if record.remove_log_on_archive else record.log_path
        await self._deliver_exit(
            TaskExitInput(
                task_id=record.task_id,
                command=command_headline(record.command),
                exit_code=record.exit_code,
                output_tail=output_tail(record.output),
                log_path=str(log_path) if log_path is not None else None,
                note=record.note,
                owner=record.owner,
                phase=record.terminal_phase or "natural_exit",
                tui_presented=record.tui_presented,
                policy_bounds=record.policy_bounds,
            )
        )

    async def _deliver_exit(self, item: TaskExitInput) -> None:
        """Run every exit-delivery persist as an owned task that close joins.

        A caller that is cancelled stops waiting, not the delivery. After close
        nothing is persisted; the receipt stays pending for restart recovery.
        """
        sink = self._notification_sink
        if sink is None or self._closed:
            return
        delivery = self._exit_delivery_tasks.get(item.task_id)
        if delivery is None:
            self._begin_exit_delivery(item.task_id)
            # eager: the receipt starts in the same step as the terminal publish
            delivery = asyncio.Task(
                self._persist_exit(sink, item), loop=asyncio.get_running_loop(), eager_start=True
            )
            self._exit_delivery_tasks[item.task_id] = delivery
            delivery.add_done_callback(
                lambda done: self._exit_delivery_done(item.task_id, done)
            )
        # test-contract: durability a cancelled caller leaves the persist to its owner
        try:
            await asyncio.shield(delivery)
        except asyncio.CancelledError as exc:
            if delivery.cancelled() and not asyncio.current_task().cancelling():
                raise RuntimeError(f"background task {item.task_id} exit delivery cancelled") from exc
            raise

    def _exit_delivery_done(self, task_id: str, delivery: asyncio.Task[None]) -> None:
        del self._exit_delivery_tasks[task_id]
        self._end_exit_delivery(task_id)
        if not delivery.cancelled() and (error := delivery.exception()) is not None:
            logger.warning("background task %s exit delivery failed: %s", task_id, error)

    async def _persist_exit(
        self, sink: Callable[[TaskExitInput], Awaitable[object]], item: TaskExitInput
    ) -> None:
        task_id = item.task_id
        try:
            await sink(item)
        except ConversationStoreClosedError:
            # The notification writer cannot accept another mutation. Keep the
            # durable pending bit for the next store instead of retrying here.
            return
        record = self._records.get(task_id)
        if record is not None and record.receipt_pending:
            async with self._transition_lock:
                candidate = replace(record, receipt_pending=False)
                rows = self._persistence_rows(tuple(
                    candidate if item is record else item for item in self._records.values()
                ))
                await self._commit_transition(
                    rows, lambda: setattr(record, "receipt_pending", False), None
                )
        self._pending_recovery.pop(task_id, None)

    def _load_previous(self) -> None:
        if self._directory_fd is None:
            return
        try:
            rows = [(row, read_policy_bounds(row)) for row in read_background_task_records(self._directory_fd)]
        except (OSError, ValueError):
            self._persistence_corrupt = True
            return
        for row, bounds in rows:
            task_id = row["task_id"]
            command = row["command"]
            pid = row["pid"]
            was_running = row.get("running") is True
            archived_length = self._archived_lengths.get(task_id, 0)
            note = row.get("note")
            phase = row.get("terminal_phase")
            recovered_note = "exit not observed (zeta restarted)"
            if was_running:
                note = (f"{note}; {recovered_note}" if phase == "task_timeout" and note
                        else recovered_note)
            max_output = row.get("max_output")
            legacy_pending = row.get("receipt_pending") is True
            keyed = "notify_on_exit" in row
            notify_on_exit = row.get("notify_on_exit", True) is not False
            delivered = self._notification_exists(task_id)
            tui_presented = row.get("tui_presented") is True
            owner_name = row.get("owner")
            record = _BackgroundRecord(
                task_id=task_id,
                command=command,
                pid=pid,
                output=bytearray(),
                total_bytes=archived_length,
                base_cursor=archived_length,
                running=False,
                exit_code=(
                    row.get("exit_code")
                    if not was_running and type(row.get("exit_code")) is int
                    else None
                ),
                note=(
                    note
                    if type(note) is str
                    else "task exited when the previous session ended"
                ),
                # a crash after the durable exit notice leaves a stale receipt; only
                # an undelivered exit is still pending (recovery below clears it)
                receipt_pending=legacy_pending and notify_on_exit and not delivered,
                notify_on_exit=notify_on_exit,
                tui_presented=tui_presented,
                policy_bounds=bounds,
                owner=owner_name if type(owner_name) is str else "run_background",
                max_output=max_output if valid_max_output(max_output) else None,
                terminal_phase=(
                    phase
                    if phase in {"natural_exit", "task_kill", "session_shutdown", "task_timeout"}
                    else None
                ),
            )
            owner = _BackgroundTaskOwner(self, record)
            self._records[task_id] = record
            self._owners[task_id] = owner
            should_recover = notify_on_exit and not delivered and (
                was_running or legacy_pending or keyed
            )
            # Old terminal rows without the key were already treated as delivered.
            if should_recover:
                self._pending_recovery[task_id] = TaskExitInput(
                    task_id=task_id,
                    command=command_headline(command),
                    exit_code=None if was_running else record.exit_code,
                    note=record.note,
                    owner=record.owner,
                    phase=record.terminal_phase or "natural_exit",
                    tui_presented=record.tui_presented,
                    policy_bounds=record.policy_bounds,
                )

    async def _commit_transition(
        self,
        rows: tuple[dict[str, object], ...],
        publish: Callable[[], None],
        notice: BackgroundTaskNoticeSinkValue | None,
    ) -> None:
        worker = asyncio.create_task(asyncio.to_thread(self._persist, rows))
        cancelled = False
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled = True
        worker.result()
        publish()
        if notice is not None:
            self._notice(notice)
        if cancelled:
            raise asyncio.CancelledError

    def _persistence_rows(
        self,
        records: Sequence[_BackgroundRecord] | None = None,
        *,
        include_notify_task_id: str | None = None,
    ) -> tuple[dict[str, object], ...]:
        rows: list[dict[str, object]] = []
        for record in self._records.values() if records is None else records:
            row: dict[str, object] = {
                "task_id": record.task_id,
                "command": record.command,
                "pid": record.pid,
                "running": record.running,
                "exit_code": record.exit_code,
                "started_at": record.started_at,
                "ended_at": record.ended_at,
                "note": record.note,
                "receipt_pending": record.receipt_pending,
                "terminal_phase": record.terminal_phase,
                "tui_presented": record.tui_presented,
                "owner": record.owner,
            }
            if record.max_output is not None:
                row["max_output"] = record.max_output
            if record.task_id == include_notify_task_id:
                row["notify_on_exit"] = record.notify_on_exit
            if record.policy_bounds:
                row[DELIVERY_POLICY_BOUNDS] = [bound.to_stored() for bound in record.policy_bounds]
            rows.append(row)
        return tuple(rows)

    def _persist(self, rows: Sequence[dict[str, object]] | None = None) -> None:
        if (
            self._directory_fd is None
            or self._temporary_log_root is not None
            or self._persistence_corrupt
            or self._storage_lease is None
        ):
            return
        self._storage_lease.publish_records(
            self._directory_fd,
            "background_tasks.json",
            self._persistence_rows() if rows is None else rows,
            identity="task_id",
            delete_ids=(),
            publish=write_session_file,
        )


def background_tasks_for_session(
    store: ConversationStore | None, *, command_niceness: int,
    write_scope: ChildWriteScope | None = None,
) -> BackgroundTaskRegistry:
    if store is None:
        return BackgroundTaskRegistry(command_niceness=command_niceness, write_scope=write_scope)
    return BackgroundTaskRegistry(
        session_dir=store.session_dir,
        directory_fd=store.directory_fd,
        command_niceness=command_niceness,
        storage_lease=store._storage_lease,
        notification_exists=store.has_task_exit_notification,
        write_scope=write_scope,
    )


def bind_background_tasks_to_session(
    tasks: BackgroundTaskRegistry, store: ConversationStore
) -> None:
    tasks.set_notification_exists(store.has_task_exit_notification)
    tasks.bind_session_dir(store.session_dir, store.directory_fd, store._storage_lease)
