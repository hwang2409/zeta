"""The built-in general shell tool."""

from __future__ import annotations

import asyncio
import codecs
import io
import math
import os
import re
import shlex
import tempfile
import time
import uuid
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, BinaryIO, TypedDict

from ...core.abort import AbortSignal
from ...core.approval import ApprovedCwdExecution
from ...core.delivery_tool_policy import current_policy_bounds
from ...core.process.shell import (
    ToolExecError,
    ToolProcess,
    create_tool_subprocess_argv,
    create_tool_subprocess_shell,
)
from ...core.thread_call import run_must_complete_thread_call, run_owned_thread_call
from ...protocol.types import StructuredToolResult, ToolSchema
from ...telemetry.effects import (
    ProcessCancelled,
    ProcessEffectSpec,
    ProcessFailed,
    ProcessStarted,
    ProcessSuccess,
    normalize_path,
)
from ...telemetry.final_body import begin_current_effect, current_effect_link
from .._results import _spill_preview
from .._shared import tool_process_record
from .._shared.background_spawn import _kill_and_reap
from .._shared.log_open import create_log_off_loop, open_log_off_loop
from .._shared.process import (
    create_subprocess_shell_in_fd,
    spawn_background,
    tool_subprocess_env,
)
from .._shared.shell_cwd import bind_shell_cwd_async
from ..code import output_budget
from ..registry import (
    ToolExecutionContext,
    ToolOrigin,
    ToolRegistry,
    ToolStream,
    ToolStreamPublisher,
    _error_result,
    _success_result,
    text_block,
)

MAX_TIMEOUT_SECONDS = 3600.0
_DEFAULT_TIMEOUT_SECONDS = 30.0
_INNER_TIMEOUT_MARGIN_SECONDS = 5.0
MAX_OUTPUT_BYTES = 1_048_576
_IN_MEMORY_SPILL_BYTES = 64 * 1024
_SPILL_WRITE_BATCH_BYTES = 512 * 1024


class BashArguments(TypedDict, total=False):
    command: str
    cmd: str
    cwd: str | None
    timeout: float
    max_output: int


class _OutputCapture:
    def __init__(self, limit: int, save_limit: int) -> None:
        self.limit = limit
        # Bytes saved for the spill artifact; later bytes are counted but dropped.
        self.save_limit = save_limit
        self._data = bytearray()
        self._tail = bytearray()
        self._memory = io.BytesIO()
        self._pending = bytearray()
        self._file: BinaryIO | None = None
        self._needs_flush = False
        self._spill_disabled = False
        self.full_size = 0
        self.saved_size = 0
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.truncated = False

    @property
    def data(self) -> bytes:
        return bytes(self._data)

    @property
    def full_output(self) -> BinaryIO:
        return self._file if self._file is not None else self._memory

    @property
    def unsaved_note(self) -> bytes:
        dropped = self.full_size - self.saved_size
        return f"\n[{dropped} later bytes not saved]".encode() if dropped else b""

    @property
    def tail_text(self) -> str:
        return self._tail.decode("utf-8", errors="replace")

    def _record_chunk(self, chunk: bytes) -> bytes:
        self.full_size += len(chunk)
        if self._spill_disabled:
            kept = b""
        else:
            accounted = self.saved_size + len(self._pending)
            kept = (
                chunk[: self.save_limit - accounted]
                if accounted < self.save_limit
                else b""
            )
        self._tail.extend(chunk)
        if len(self._tail) > 1_024:
            del self._tail[:-1_024]
        self._append_text(self._decoder.decode(chunk, final=False))
        return kept

    @staticmethod
    def _open_spill_file(buffered: bytes, kept: bytes) -> BinaryIO:
        handle = tempfile.TemporaryFile()  # noqa: SIM115 - closed by close()/aclose()
        try:
            if buffered:
                handle.write(buffered)
            if kept:
                handle.write(kept)
        except BaseException:
            handle.close()
            raise
        return handle

    async def _flush_pending(self, *, flush_handle: bool = False) -> None:
        handle = self._file
        if handle is None:
            if flush_handle:
                self._memory.flush()
            return
        payload = bytes(self._pending)
        self._pending.clear()
        if not payload and (not flush_handle or not self._needs_flush):
            return

        def _write_and_flush() -> None:
            pos = handle.tell()
            try:
                if payload:
                    handle.write(payload)
                if flush_handle:
                    handle.flush()
            except OSError:
                if payload:
                    with suppress(OSError):
                        handle.seek(pos)
                        handle.truncate(pos)
                raise
            if payload:
                self.saved_size += len(payload)
            self._needs_flush = not flush_handle

        try:
            await run_must_complete_thread_call(_write_and_flush)
        except OSError:
            self._spill_disabled = True
            self._needs_flush = False

    async def append_async(self, chunk: bytes) -> None:
        kept = self._record_chunk(chunk)
        if not kept:
            return
        if self._file is None and self.saved_size + len(kept) <= _IN_MEMORY_SPILL_BYTES:
            self._memory.write(kept)
            self.saved_size += len(kept)
            return
        if self._file is None:
            buffered = self._memory.getvalue()
            try:
                handle = await run_owned_thread_call(
                    lambda: self._open_spill_file(buffered, kept),
                    lambda file: file.close(),
                    close_is_thread_safe=True,
                )
            except OSError:
                self._spill_disabled = True
                return
            self._file = handle
            self._memory.close()
            self.saved_size += len(kept)
            self._needs_flush = True
            return
        self._pending.extend(kept)
        if (
            len(self._pending) >= _SPILL_WRITE_BATCH_BYTES
            or self.saved_size + len(self._pending) >= self.save_limit
        ):
            await self._flush_pending()

    async def flush_async(self) -> None:
        await self._flush_pending(flush_handle=True)

    async def finish_async(self) -> None:
        self._append_text(self._decoder.decode(b"", final=True))
        await self.flush_async()

    def close(self) -> None:
        self._pending.clear()
        if self._file is not None and not self._file.closed:
            self._file.close()
        if not self._memory.closed:
            self._memory.close()

    async def aclose(self) -> None:
        self._pending.clear()
        if self._file is not None and not self._file.closed:
            handle = self._file
            await run_must_complete_thread_call(handle.close)
        if not self._memory.closed:
            self._memory.close()

    def _append_text(self, text: str) -> None:
        remaining = self.limit - len(self._data)
        encoded = text.encode("utf-8")
        if len(encoded) > remaining:
            self.truncated = True
            # Drop the partial character at the end of this decoded chunk.
            while remaining and encoded[remaining] & 0xC0 == 0x80:
                remaining -= 1
            encoded = encoded[:remaining]
        self._data.extend(encoded)


def _shell_env_overrides(
    execution_context: ToolExecutionContext | None, start_cwd: str
) -> dict[str, str]:
    overrides = dict(execution_context.host_environment) if execution_context else {}
    overrides["PWD"] = start_cwd
    return overrides


_LONG_SLEEP_SECONDS = 30.0
_SLEEP = re.compile(r"\bsleep\s+(\d+(?:\.\d+)?)([smh]?)\b")
_CI_WATCH = re.compile(r"\bgh\s+pr\s+checks\b[^|;&\n]*\s--watch\b|\bgh\s+run\s+watch\b")
_LAST_STAGE = re.compile(r"[|;&\n]")
_GREP_TOOLS = frozenset({"grep", "egrep", "fgrep", "rg"})


def _result_hint(
    command: str,
    exit_code: int,
    stdout: str,
    stderr: str,
    elapsed: float,
    timed_out: bool,
) -> str | None:
    """Return one plain-meaning hint for known result shapes."""

    sleeps = (
        float(n) * {"": 1, "s": 1, "m": 60, "h": 3600}[unit]
        for n, unit in _SLEEP.findall(command)
    )
    blocked = timed_out or elapsed >= _LONG_SLEEP_SECONDS
    waits = any(s >= _LONG_SLEEP_SECONDS for s in sleeps) or _CI_WATCH.search(command)
    if blocked and waits:
        return (
            f"this blocked your turn for {math.ceil(elapsed)}s; start it with "
            "run_background and end your turn; its exit wakes you"
        )
    if exit_code == 127 and "rg: command not found" in stderr:
        return "rg is not installed; use `git grep -n` or `grep -rn`"
    if exit_code == 1 and not stdout and not stderr:
        stages = [s for s in _LAST_STAGE.split(command) if s.strip()]
        words = stages[-1].split() if stages else []
        if words[:1] == ["git"]:
            words = words[1:]
        if words and words[0] in _GREP_TOOLS:
            return "exit 1 from grep means no match"
    if exit_code == 8 and re.search(r"\bgh\s+pr\s+checks\b", command):
        return "exit 8 from gh pr checks means checks are pending"
    return None


_DURATION = re.compile(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)([smhd]?)")
_DURATION_UNITS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
_TIMEOUT_FLAGS = frozenset({"--preserve-status", "--foreground", "-v", "--verbose"})
_TIMEOUT_HINT = "pass a larger `timeout` (max 3600) or use run_background"


def _duration(text: str) -> float | None:
    match = _DURATION.fullmatch(text)
    return float(match[1]) * _DURATION_UNITS[match[2]] if match else None


def _inner_timeout_span(args: list[str]) -> float | None:
    """Return DURATION plus any -k grace from coreutils `timeout` arguments."""

    kill: float | None = 0.0
    while args and args[0].startswith("-"):
        flag = args.pop(0)
        if flag in ("-k", "--kill-after", "-s", "--signal"):
            value = args.pop(0) if args else ""
            if flag in ("-k", "--kill-after"):
                kill = _duration(value)
        elif flag.startswith(("--kill-after=", "-k")):
            kill = _duration(flag.split("=", 1)[1] if "=" in flag else flag[2:])
        elif flag not in _TIMEOUT_FLAGS and not flag.startswith(("--signal=", "-s")):
            return None
    duration = _duration(args[0]) if args else None
    if not duration or kill is None:
        return None  # 0 means no limit; unknown syntax keeps the default
    return duration + kill


def _effective_timeout(arguments: BashArguments, command: str) -> float:
    """Use the tool timeout, else a `timeout N` the command starts, else the default."""

    if "timeout" in arguments:
        return arguments["timeout"]
    try:
        lexer = shlex.shlex(
            command.replace("\n", ";"), posix=True, punctuation_chars=True
        )
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return _DEFAULT_TIMEOUT_SECONDS
    spans = [
        _inner_timeout_span(tokens[index + 1 :])
        for index, token in enumerate(tokens)
        if token == "timeout" and (index == 0 or not tokens[index - 1].strip("();<>|&"))
    ]
    longest = max((span for span in spans if span is not None), default=None)
    if longest is None:
        return _DEFAULT_TIMEOUT_SECONDS
    # never lower the default: a short `timeout 2 x && make` still gets 30 s
    raised = max(longest + _INNER_TIMEOUT_MARGIN_SECONDS, _DEFAULT_TIMEOUT_SECONDS)
    return min(raised, MAX_TIMEOUT_SECONDS)


def _extract_command(arguments: BashArguments) -> str:
    command = arguments.get("command")
    if isinstance(command, str) and command:
        return command
    legacy = arguments.get("cmd")
    if isinstance(legacy, str) and legacy:
        return legacy
    raise ValueError("command is required (accepts legacy alias cmd)")


async def _read_pipe(
    pipe: asyncio.StreamReader,
    capture: _OutputCapture,
    stream: ToolStream,
    stream_publisher: ToolStreamPublisher | None,
    log_handle: Any | None,
    abort_signal: AbortSignal,
) -> None:
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while chunk := await pipe.read(65_536):
        await capture.append_async(chunk)
        if log_handle is not None:
            log_handle.write(chunk)
            log_handle.flush()
        if stream_publisher is not None and not abort_signal.is_set():
            text = decoder.decode(chunk, final=False)
            if text:
                stream_publisher.publish(text, stream)
    text = decoder.decode(b"", final=True)
    if stream_publisher is not None and not abort_signal.is_set() and text:
        stream_publisher.publish(text, stream)
    await capture.finish_async()


def _read_cwd_channel(read_fd: int, nonce: str) -> str:
    os.set_blocking(read_fd, False)
    channel_data = bytearray()
    while True:
        try:
            chunk = os.read(read_fd, 65_536)
        except BlockingIOError:
            break
        if not chunk:
            break
        channel_data.extend(chunk)
    nonce_prefix = f"{nonce}\t".encode()
    reported_cwd = ""
    for line in channel_data.splitlines():
        if line.startswith(nonce_prefix):
            candidate = line[len(nonce_prefix) :].decode(errors="replace")
            if Path(candidate).is_absolute():
                reported_cwd = candidate
    return reported_cwd


async def _bash(
    registry: ToolRegistry,
    arguments: BashArguments,
    abort_signal: AbortSignal,
    stream_publisher: ToolStreamPublisher | None = None,
    *,
    execution_context: ToolExecutionContext | None = None,
) -> StructuredToolResult:
    approved_execution = (
        execution_context.approved_execution
        if execution_context is not None
        else None
    )
    approved_cwd = (
        approved_execution
        if isinstance(approved_execution, ApprovedCwdExecution)
        else None
    )
    output_limit = arguments.get(
        "max_output", min(output_budget(registry, execution_context), MAX_OUTPUT_BYTES)
    )
    if type(output_limit) is not int or not 1 <= output_limit <= MAX_OUTPUT_BYTES:
        raise ValueError(f"max_output must be an integer from 1 to {MAX_OUTPUT_BYTES}")
    log_path = arguments.get("_log_path")
    shell_command = _extract_command(arguments)
    timeout = _effective_timeout(arguments, shell_command)
    if arguments.get("_background") is True:
        if log_path is not None:
            await create_log_off_loop(
                lambda: registry.background_tasks.open_log(log_path)
            )
        # Background exec macros own their own completion receipt/notification,
        # so the registry must not also emit a task_exited notification.
        start_cwd, cwd_fd = await bind_shell_cwd_async(
            registry, arguments.get("cwd"), approved_cwd
        )
        task_id, pid = await registry.background_tasks.start(
            shell_command,
            start_cwd,
            cwd_fd=cwd_fd,
            log_path=log_path,
            notify_on_exit=False,
            owner="background_macro",
            environment=_shell_env_overrides(execution_context, start_cwd),
            policy_bounds=current_policy_bounds(registry.delivery_policy),
        )
        message = f"background task {task_id} started (pid {pid})"
        return _success_result(
            text_block(message),
            structured_content={
                "status": "running",
                "task_id": task_id,
                "pid": pid,
                "cwd": start_cwd,
                **({"log_path": str(log_path)} if log_path is not None else {}),
            },
        )

    log_handle = (
        await open_log_off_loop(lambda: registry.background_tasks.open_log(log_path))
        if log_path is not None
        else None
    )
    try:
        start_cwd, cwd_fd = await bind_shell_cwd_async(
            registry, arguments.get("cwd"), approved_cwd
        )
    except BaseException:
        if log_handle is not None:
            log_handle.close()
        raise
    try:
        read_fd, write_fd = os.pipe()
    except BaseException:
        os.close(cwd_fd)
        if log_handle is not None:
            log_handle.close()
        raise
    nonce = uuid.uuid4().hex
    bind_fd = "" if write_fd == 3 else f"exec 3>&{write_fd}; exec {write_fd}>&-; "
    script = (
        f"{bind_fd}"
        f'trap \'printf "%s\\t%s\\n" "{nonce}" "$PWD" >&3\' EXIT; '
        'eval "$2"; status=$?; '
        f'printf "%s\\t%s\\n" "{nonce}" "$PWD" >&3; '
        'exit "$status"'
    )
    argv = ["bash", "-c", script, "zeta-bash", start_cwd, shell_command]
    code_frame = execution_context is not None and execution_context.code_frame
    process: ToolProcess | None = None
    # Each stream saves at most a quarter of the spill size target, so one result
    # cannot fill the session spill budget or evict every older artifact.
    save_limit = registry.spills.max_bytes // 4
    stdout_capture = _OutputCapture(output_limit, save_limit)
    stderr_capture = _OutputCapture(output_limit, save_limit)
    stdout_reader: asyncio.Task[None] | None = None
    stderr_reader: asyncio.Task[None] | None = None
    process_wait: asyncio.Task[int] | None = None
    abort_wait: asyncio.Task[None] | None = None
    timeout_wait: asyncio.Task[None] | None = None
    timed_out = False
    reaping = False
    started = time.monotonic()
    # The command inherits this record's lock, so recovery can find it if zeta dies mid-call.
    record: tool_process_record.ToolProcessRecord | None = None
    effect = None
    effect_started = 0
    effect_finished = False
    # A child agent's commands run in its OS write sandbox; roots have no scope.
    scope = registry.write_scope
    sandbox_run = None
    try:
        try:
            environment = await asyncio.to_thread(
                tool_subprocess_env, _shell_env_overrides(execution_context, start_cwd)
            )
            if scope is not None:
                scope.apply_env(environment)
            if (session_dir := registry.session_dir) is not None and execution_context is not None:
                # Synchronous (about 0.1 ms), so a cancel cannot lose the returned fd and its lock.
                record = tool_process_record.open_record(session_dir, execution_context.tool_call.id)
            spawn_kwargs = {
                "pass_fds": (write_fd,) if record is None else (write_fd, record.fd),
                "env": environment,
                "niceness": registry.command_niceness,
                # Record the group before the command runs, so a crash at any later point leaves it findable.
                "on_spawn": None if record is None else record.set_pgid,
            }
            if scope is not None:  # waits for the denial monitor's stream (max 2 s) before the spawn
                sandbox_run = await scope.start_run()
                spawn_kwargs["sandbox"] = sandbox_run.payload if sandbox_run is not None else None
            if current_effect_link() is not None:
                effect = begin_current_effect(ProcessEffectSpec(
                    "process", "execute", "shell",
                    normalize_path(start_cwd, cwd=registry.bash_cwd, home=os.environ.get("HOME", "")),
                    tuple(sorted(environment)), False,
                ))
                effect_started = time.monotonic_ns()
            if code_frame:
                # The owned argv launcher reaps on failure or startup cancellation.
                process = await create_tool_subprocess_argv(argv, cwd_fd=cwd_fd, **spawn_kwargs)
            else:
                # Replace sh so wait reports Bash's signal, not sh's synthetic 128+n exit.
                command = "exec " + shlex.join(argv)
                if approved_cwd is not None:
                    spawn = create_subprocess_shell_in_fd(command, cwd_fd, **spawn_kwargs)
                else:
                    spawn = create_tool_subprocess_shell(command, cwd_fd=cwd_fd, **spawn_kwargs)
                process = await spawn_background(
                    spawn,
                    require_open=lambda: None,
                    term_grace=0.1,
                    cleanup_timeout=1.0,
                )
            if effect is not None:
                effect.observe(ProcessStarted(process.pid))
        finally:
            os.close(cwd_fd)
            cwd_fd = -1
        if record is not None:
            record.close_parent_fd()
        os.close(write_fd)
        write_fd = -1
        if process.stdout is None or process.stderr is None:
            raise OSError("command output pipes were not created")
        stdout_reader = asyncio.create_task(
            _read_pipe(process.stdout, stdout_capture, "stdout", stream_publisher, log_handle, abort_signal)
        )
        stderr_reader = asyncio.create_task(
            _read_pipe(process.stderr, stderr_capture, "stderr", stream_publisher, log_handle, abort_signal)
        )
        process_wait = asyncio.create_task(process.wait())
        abort_wait = asyncio.create_task(abort_signal.wait())
        timeout_wait = asyncio.create_task(asyncio.sleep(timeout))
        process_tasks = (process_wait, stdout_reader, stderr_reader)
        pending: set[asyncio.Task[Any]] = set(process_tasks) | {abort_wait, timeout_wait}
        while True:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            aborted = abort_signal.is_set()
            reader_failed = any(
                reader.done() and (reader.cancelled() or reader.exception() is not None)
                for reader in (stdout_reader, stderr_reader)
            )
            complete = all(task.done() for task in process_tasks)
            if not aborted and complete:
                if not reader_failed:
                    process_wait.result()
                break
            if aborted or reader_failed or timeout_wait in done:
                # A dead reader can keep the process blocked on a full pipe.
                timed_out = not aborted and not reader_failed
                reaping = True
                await _kill_and_reap(process, process_tasks)
                reaping = False
                if aborted or abort_signal.is_set():
                    if effect is not None:
                        code, signal = _process_exit_facts(process.returncode)
                        effect.finish(ProcessCancelled("cancelled", code, signal, time.monotonic_ns() - effect_started))
                    return _error_result("tool execution canceled")
                break

        code, signal = _process_exit_facts(process.returncode)
        duration = time.monotonic_ns() - effect_started
        outcome: ProcessFailed | ProcessSuccess
        if timed_out:
            outcome = ProcessFailed("failed", "timeout", code, signal, True, duration)
        elif reader_failed:
            outcome = ProcessFailed("failed", "output_pipe", code, signal, False, duration)
        elif code == 0:
            outcome = ProcessSuccess("success", 0, duration)
        else:
            outcome = ProcessFailed("failed", "exit", code, signal, False, duration)
        if effect is not None:
            effect.finish(outcome)
            effect_finished = True
        reported_cwd = _read_cwd_channel(read_fd, nonce)
        stdout = stdout_capture.data.decode(errors="replace")
        stderr = stderr_capture.data.decode(errors="replace")
        cwd_after = reported_cwd if Path(reported_cwd).is_absolute() else start_cwd
        if cwd_after != start_cwd:
            await registry.update_bash_cwd(cwd_after)
        exit_code = process.returncode if process.returncode is not None else 1
        marker = (
            f"[timed out after {timeout:g}s; process group killed]"
            if timed_out
            else None
        )
        combined = "stdout:\n" + stdout + "\nstderr:\n" + stderr
        combined_full_size = len(b"stdout:\n")
        combined_full_size += stdout_capture.full_size
        combined_full_size += len(b"\nstderr:\n")
        combined_full_size += stderr_capture.full_size
        marker_prefix = marker + "\n" if marker is not None else ""
        combined_full_size += len(marker_prefix.encode())
        hint = _result_hint(
            shell_command,
            exit_code,
            stdout,
            stderr,
            time.monotonic() - started,
            timed_out,
        ) or (_TIMEOUT_HINT if timed_out else None)
        denials, nested = (
            await sandbox_run.finish(stderr, cwd_after, exit_code) if sandbox_run is not None else (None, False)
        )
        if scope is not None and (sandbox_line := scope.model_line(denials, nested=nested)) is not None:
            hint = sandbox_line if hint is None else f"{hint}; {sandbox_line}"
        hint_suffix = f"\nhint: {hint}" if hint is not None else ""
        if combined_full_size > output_limit:
            await stdout_capture.flush_async()
            await stderr_capture.flush_async()
            call_id = (
                execution_context.tool_call.id
                if execution_context is not None
                else "bash"
            )
            stdout_note = stdout_capture.unsaved_note
            stderr_note = stderr_capture.unsaved_note
            spill_path = await registry.spills.awrite_parts(
                "bash",
                call_id,
                0,
                (
                    marker_prefix.encode(),
                    b"stdout:\n",
                    stdout_capture.full_output,
                    stdout_note,
                    b"\nstderr:\n",
                    stderr_capture.full_output,
                    stderr_note,
                ),
            )
            combined_tail = (
                "stdout:\n"
                + stdout_capture.tail_text
                + "\nstderr:\n"
                + stderr_capture.tail_text
            )
            shown = marker_prefix + _spill_preview(
                combined,
                spill_path,
                combined_full_size,
                output_limit,
                tail=combined_tail,
                partial=(
                    f"partial: first {save_limit} bytes of each stream"
                    if stdout_note or stderr_note
                    else None
                ),
            )
            content = text_block(
                shown + hint_suffix,
                full_size=combined_full_size,
            )
            content["truncated"] = True
            content["spill_path"] = str(spill_path)
        else:
            content = text_block(
                marker_prefix + combined + hint_suffix,
                full_size=combined_full_size + len(hint_suffix.encode()),
            )
        structured_content: dict[str, Any] = {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "cwd_after": cwd_after,
            "stdout_truncated": stdout_capture.truncated,
            "stderr_truncated": stderr_capture.truncated,
        }
        if timed_out:
            structured_content.update({"timed_out": True, "timeout_seconds": float(timeout)})
        if scope is not None:
            structured_content["sandbox"] = scope.wire(denials)
        if isinstance(outcome, ProcessFailed):
            # This text is safe to report outside a guest even when its payload spilled.
            if outcome.failure == "timeout":
                kind, message = "timeout", f"{marker}\nhint: {_TIMEOUT_HINT}"
            elif outcome.failure == "output_pipe":
                kind, message = "output_pipe", "could not capture command output"
            elif outcome.signal is not None:
                kind, message = "signal", f"process terminated by signal {outcome.signal}"
            elif outcome.exit_code is not None and outcome.exit_code > 0:
                kind, message = "exit_nonzero", f"process exited with status {outcome.exit_code}"
            else:
                kind, message = "error", "process did not report an exit status"
            structured_content["error"] = {"kind": kind, "message": message}
        return {
            "content": [content],
            "isError": isinstance(outcome, ProcessFailed),
            "structuredContent": structured_content,
        }
    except asyncio.CancelledError:
        # If cancellation came from _kill_and_reap, cleanup already finished.
        if (
            not reaping
            and process is not None
            and stdout_reader is not None
            and stderr_reader is not None
            and process_wait is not None
        ):
            try:
                await _kill_and_reap(process, (process_wait, stdout_reader, stderr_reader))
            finally:
                if effect is not None and not effect_finished and process.returncode is not None:
                    code, signal = _process_exit_facts(process.returncode)
                    effect.finish(ProcessCancelled("cancelled", code, signal, time.monotonic_ns() - effect_started))
                    effect_finished = True
        if effect is not None and not effect_finished:
            # spawn_background only delivers caller cancellation after its owned cleanup.
            code, signal = _process_exit_facts(process.returncode if process is not None else None)
            effect.finish(ProcessCancelled("cancelled", code, signal, time.monotonic_ns() - effect_started))
        raise
    except ToolExecError as exc:
        duration = time.monotonic_ns() - effect_started
        if abort_signal.is_set():
            if effect is not None:
                effect.finish(ProcessCancelled("cancelled", None, None, duration))
            return _error_result("tool execution canceled")
        if effect is not None:
            effect.finish(ProcessFailed("failed", "spawn", None, None, False, duration))
        message = f"could not launch Bash: {exc}"
        return {
            "content": [text_block(message)],
            "isError": True,
            "structuredContent": {
                "exit_code": exc.exit_code,
                "error": {"kind": "launch", "message": message},
            },
        }
    except BaseException as exc:
        if effect is not None and not effect_finished:
            code, signal = _process_exit_facts(process.returncode if process is not None else None)
            effect.finish(ProcessFailed(
                "failed", "spawn" if process is None else "output_pipe", code, signal, False,
                time.monotonic_ns() - effect_started,
            ))
        if isinstance(exc, OSError):
            raise ValueError(f"could not execute command: {exc}") from exc  # noqa: TRY004 - retain product error
        raise
    finally:
        if sandbox_run is not None:
            sandbox_run.discard()
        try:
            for waiter in (abort_wait, timeout_wait):
                if waiter is not None and not waiter.done():
                    waiter.cancel()
            await asyncio.gather(
                *(waiter for waiter in (abort_wait, timeout_wait) if waiter is not None),
                return_exceptions=True,
            )
            await stdout_capture.aclose()
            await stderr_capture.aclose()
        finally:
            if log_handle is not None:
                log_handle.close()
            stdout_capture.close()
            stderr_capture.close()
            if cwd_fd >= 0:
                os.close(cwd_fd)
            if write_fd >= 0:
                os.close(write_fd)
            os.close(read_fd)
            if record is not None:
                if process is None or process.returncode is not None:
                    record.remove()
                else:
                    record.close_parent_fd()


def _process_exit_facts(returncode: int | None) -> tuple[int | None, int | None]:
    return (None, -returncode) if returncode is not None and returncode < 0 else (returncode, None)


_BASE_DESCRIPTION = (
    "Run a shell command. Session cwd persists after cd. "
    "Paths outside the session cwd are allowed. "
    "Timeouts are in seconds, up to 3600 seconds. Commands that create "
    "their own session can outlive the timeout."
)

_NATIVE_FILE_OPTIONS = (
    ("read", "read for known files/ranges"),
    ("search", "search for workspace content"),
    ("edit", "edit for targeted replacements"),
    ("write", "write for file creates/overwrites"),
)


def _join_options(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def describe_bash(
    registry: ToolRegistry, schemas: Sequence[ToolSchema]
) -> list[ToolSchema]:
    """Return schemas with the built-in `bash` description naming only available native tools."""
    bash_def = registry.definition_reference("bash")
    if bash_def is None or bash_def.origin is not ToolOrigin.PACKAGED_BUILTIN:
        return list(schemas)
    if not any(schema.get("name") == "bash" for schema in schemas):
        return list(schemas)

    available = frozenset(
        name
        for schema in schemas
        if isinstance(name := schema.get("name"), str)
        and (definition := registry.definition_reference(name)) is not None
        and definition.origin is ToolOrigin.PACKAGED_BUILTIN
    )
    parts = [_BASE_DESCRIPTION]
    file_options = [label for name, label in _NATIVE_FILE_OPTIONS if name in available]
    if file_options:
        pronoun = "it fits" if len(file_options) == 1 else "they fit"
        parts.append(f"Prefer {_join_options(file_options)} when {pronoun}.")
    if "run_background" in available:
        parts.append("For a long-running command, use run_background instead.")
    wait_targets = [
        label
        for name, label in (("run_background", "background tasks"), ("agent", "child agents"))
        if name in available
    ]
    if wait_targets:
        parts.append(
            f"Do not use sleep to wait for {' or '.join(wait_targets)}; their completion wakes you."
        )
    description = " ".join(parts)
    return [
        {**schema, "description": description} if schema.get("name") == "bash" else schema
        for schema in schemas
    ]


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "bash",
        _bash,
        binding="shared",
        approval_subject="command",
        description=_BASE_DESCRIPTION,
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1},
                "cmd": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Deprecated alias for command.",
                },
                "cwd": {
                    "description": (
                        "Working directory override. Relative paths resolve from the "
                        "persisted session cwd. Absolute paths are used as given."
                    )
                },
                "timeout": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": MAX_TIMEOUT_SECONDS,
                    "description": (
                        "Maximum runtime in seconds. Values above 3600 seconds "
                        "are rejected. Commands that create their own session "
                        "can outlive the timeout."
                    ),
                },
                "max_output": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_OUTPUT_BYTES,
                    "description": "Maximum retained output per stream in bytes, up to 1 MiB.",
                },
            },
            "additionalProperties": False,
        },
    )
