"""Bounded, always-on diagnostics for blocked TUI event loops."""

from __future__ import annotations

import asyncio
import fcntl
import gc
import json
import logging
import os
import sys
import sysconfig
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from types import FrameType
from typing import Any

from ..core.fsio import write_all
from ..locking import open_created

logger = logging.getLogger(__name__)

STALL_THRESHOLD_SECONDS = 0.25
STALL_SAMPLE_INTERVAL_SECONDS = 0.1
STALL_LOG_MAX_BYTES = 5 * 1024 * 1024
_MAX_DISTINCT_STACKS = 8
_MAX_FRAMES = 20
_MAX_SAMPLED_THREADS = 32
_MAX_RETAINED_THREADS = 16
_MAX_PATH_CHARS = 240
_MAX_FUNCTION_CHARS = 120
_IDLE_FUNCTIONS = frozenset({"get", "join", "poll", "select", "sleep", "wait"})
_PACKAGE_ROOT = Path(__file__).parents[1]
_STDLIB_ROOT = Path(sysconfig.get_paths()["stdlib"])


class TUIStallWatchdog:
    """Watch one asyncio loop from a daemon thread and log completed stalls.

    The loop's selector records when it enters and leaves ``select``. The
    daemon thread only reads those timestamps, so it never wakes the loop: a
    stall is time spent outside ``select`` for at least ``stall_threshold``.
    """

    def __init__(
        self,
        path: Path,
        *,
        session_id: str,
        stall_threshold: float = STALL_THRESHOLD_SECONDS,
        sample_interval: float = STALL_SAMPLE_INTERVAL_SECONDS,
        max_bytes: int = STALL_LOG_MAX_BYTES,
        clock: Callable[[], float] = time.monotonic,
        utc_now: Callable[[], datetime] = lambda: datetime.now(UTC),
        frames: Callable[[], dict[int, FrameType]] = sys._current_frames,
        thread_names: Callable[[], dict[int, str]] | None = None,
        before_poll: Callable[[], None] | None = None,
        after_sample: Callable[[], None] | None = None,
    ) -> None:
        if min(stall_threshold, sample_interval, max_bytes) <= 0:
            raise ValueError("watchdog timing and size limits must be positive")
        self.path = path
        self.session_id = session_id
        self.stall_threshold = stall_threshold
        self.sample_interval = sample_interval
        self.max_bytes = max_bytes
        self._clock = clock
        self._utc_now = utc_now
        self._frames = frames
        self._thread_names = thread_names or _current_thread_names
        self._before_poll = before_poll
        self._after_sample = after_sample
        self._loop_thread_id: int | None = None
        self._selector: Any = None
        self._select: Callable[..., Any] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._logging_failure_reported = False
        self._gc_callback_installed = False
        self._gc_started: tuple[float, int] | None = None
        self._gc_totals = (0.0, 0, 0, 0, 0.0, 0.0, 0.0)
        self._gc_probe_start = (self._gc_totals, self._gc_started, time.perf_counter())
        # (in select, entered, left, gc snapshot at left). Only the loop thread
        # writes it, with one tuple assignment, so the watchdog reads a
        # consistent state without calling into the loop.
        self._loop_state: tuple[bool, float, float, Any] = (
            True,
            float("-inf"),
            float("-inf"),
            self._gc_probe_start,
        )

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start watching. Call this method from the loop thread."""

        if self._thread is not None:
            raise RuntimeError("TUI stall watchdog is already started")
        selector = getattr(loop, "_selector", None)
        original = getattr(selector, "select", None)
        if original is None:
            raise RuntimeError("TUI stall watchdog needs a selector event loop")
        self._loop_thread_id = threading.get_ident()
        self._loop_state = (False, float("-inf"), self._clock(), self._gc_snapshot())
        clock = self._clock
        gc_snapshot = self._gc_snapshot

        def select(timeout: float | None = None) -> Any:
            _parked, _entered, left, gc_at_left = self._loop_state
            entered = clock()
            self._loop_state = (True, entered, left, gc_at_left)
            try:
                return original(timeout)
            finally:
                self._loop_state = (False, entered, clock(), gc_snapshot())

        self._thread = threading.Thread(
            target=self._watch_safely,
            name="zeta-tui-stall-watchdog",
            daemon=True,
        )
        selector.select = select
        try:
            self._thread.start()
        except BaseException:
            del selector.select
            raise
        self._selector = selector
        self._select = select
        gc.callbacks.append(self._gc_callback)
        self._gc_callback_installed = True

    async def close(self) -> None:
        """Stop the daemon thread without blocking the event loop."""

        self._stop.set()
        selector = self._selector
        if selector is not None and vars(selector).get("select") is self._select:
            del selector.select
        self._selector = None
        if self._gc_callback_installed:
            try:
                gc.callbacks.remove(self._gc_callback)
            except ValueError:
                pass
            self._gc_callback_installed = False
        thread = self._thread
        if thread is not None:
            deadline = asyncio.get_running_loop().time() + 0.2
            try:
                while thread.is_alive() and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)
                thread.join(0)
            except Exception:  # noqa: BLE001, S110 - diagnostics cannot affect shutdown
                pass

    def _gc_snapshot(
        self,
    ) -> tuple[tuple[float, int, int, int, float, float, float], tuple[float, int] | None, float]:
        return (self._gc_totals, self._gc_started, time.perf_counter())

    def _watch_safely(self) -> None:
        try:
            self._watch()
        except Exception:  # noqa: BLE001 - diagnostics must never affect the TUI
            self._stop.set()

    def _watch(self) -> None:
        wait = 0.0
        while not self._stop.wait(wait):
            if self._before_poll is not None:
                self._before_poll()
            parked, _entered, left, gc_at_left = self._loop_state
            if parked:
                # Parked in select: nothing can stall until it returns.
                wait = self.stall_threshold
                continue
            busy = self._clock() - left
            if busy < self.stall_threshold:
                wait = self.stall_threshold - busy
                continue
            if not self._watch_stall(left, busy, gc_at_left):
                return
            wait = 0.0

    def _watch_stall(self, left: float, busy: float, gc_at_left: Any) -> bool:
        """Sample one stall that began at ``left`` until the loop returns to select."""

        started_utc = self._utc_now() - timedelta(seconds=busy)
        stacks: dict[tuple[tuple[str, int, str], ...], list[int]] = {}
        other_threads: dict[
            tuple[int, str],
            dict[tuple[tuple[str, int, str], ...], list[int]],
        ] = {}
        observed_thread_count = 0
        while True:
            parked, entered, current_left, _gc = self._loop_state
            if parked or current_left != left:
                break
            observed_thread_count = max(
                observed_thread_count,
                self._sample_stacks(stacks, other_threads),
            )
            if self._stop.wait(self.sample_interval):
                return False
        # ``entered`` is this stall's end when the loop is still in the same
        # select. If the loop has already left select again, the later of its
        # entries is an upper bound for this stall's end.
        ended = entered if current_left == left else min(entered, current_left)
        self._finish_stall(
            started_utc,
            ended - left,
            stacks,
            other_threads,
            observed_thread_count,
            gc_at_left,
        )
        return True

    def _finish_stall(
        self,
        started_utc: datetime,
        duration: float,
        stacks: dict[tuple[tuple[str, int, str], ...], list[int]],
        other_threads: dict[
            tuple[int, str],
            dict[tuple[tuple[str, int, str], ...], list[int]],
        ],
        observed_thread_count: int,
        gc_probe_start: tuple[
            tuple[float, int, int, int, float, float, float], tuple[float, int] | None, float
        ] | None = None,
    ) -> None:
        gc_end = self._gc_snapshot()
        if duration < self.stall_threshold:
            return
        try:
            self._append_record(
                self._record(
                    started_utc,
                    duration,
                    stacks,
                    other_threads,
                    observed_thread_count,
                    gc_probe_start,
                    gc_end,
                )
            )
        except Exception:
            if not self._logging_failure_reported:
                logger.exception("failed to write TUI stall diagnostic")
                self._logging_failure_reported = True

    def _sample_stacks(
        self,
        stacks: dict[tuple[tuple[str, int, str], ...], list[int]],
        other_threads: dict[
            tuple[int, str],
            dict[tuple[tuple[str, int, str], ...], list[int]],
        ],
    ) -> int:
        frames = self._frames()
        loop_frame = frames.get(self._loop_thread_id)
        if loop_frame is not None:
            _count_stack(stacks, tuple(_trim_stack(loop_frame)))

        names = self._thread_names()
        watchdog_thread_id = threading.get_ident()
        candidates = [
            (thread_id, names.get(thread_id, "unknown"), frame)
            for thread_id, frame in frames.items()
            if thread_id not in {self._loop_thread_id, watchdog_thread_id}
        ]
        candidates.sort(
            key=lambda candidate: (
                _is_idle_frame(candidate[2]),
                candidate[1],
                candidate[0],
            )
        )
        for thread_id, name, frame in candidates[:_MAX_SAMPLED_THREADS]:
            stack = tuple(_trim_stack(frame))
            if not stack:
                continue
            samples = other_threads.setdefault((thread_id, name), {})
            _count_stack(samples, stack)
        if self._after_sample is not None:
            self._after_sample()
        return len(candidates)

    def _record(
        self,
        started: datetime,
        duration: float,
        stacks: dict[tuple[tuple[str, int, str], ...], list[int]],
        other_threads: dict[
            tuple[int, str],
            dict[tuple[tuple[str, int, str], ...], list[int]],
        ],
        observed_thread_count: int,
        gc_probe_start: tuple[
            tuple[float, int, int, int, float, float, float], tuple[float, int] | None, float
        ] | None = None,
        gc_probe_end: tuple[
            tuple[float, int, int, int, float, float, float], tuple[float, int] | None, float
        ] | None = None,
    ) -> dict[str, Any]:
        ordered = sorted(stacks.items(), key=lambda item: (-item[1][0], item[1][1]))
        threads = []
        for (thread_id, name), samples in other_threads.items():
            ordered_samples = sorted(
                samples.items(),
                key=lambda item: (_is_idle_stack(item[0]), -item[1][0], item[1][1]),
            )
            busy_samples = sum(
                count
                for stack, (count, _order) in ordered_samples
                if not _is_idle_stack(stack)
            )
            threads.append(
                {
                    "thread_id": thread_id,
                    "name": name,
                    "busy_samples": busy_samples,
                    "stacks": [
                        {
                            "count": count,
                            "idle": _is_idle_stack(stack),
                            "frames": _frame_records(stack),
                        }
                        for stack, (count, _order) in ordered_samples
                    ],
                }
            )
        threads.sort(
            key=lambda thread: (
                -thread["busy_samples"],
                -sum(stack["count"] for stack in thread["stacks"]),
                thread["name"],
                thread["thread_id"],
            )
        )
        retained_threads = threads[:_MAX_RETAINED_THREADS]
        if gc_probe_end is None:
            gc_probe_end = (self._gc_totals, self._gc_started, time.perf_counter())
        gc_record = self._gc_record(gc_probe_start or self._gc_probe_start, gc_probe_end, duration)
        return {
            "start_time": started.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "duration_ms": round(max(0.0, duration) * 1000, 3),
            "session_id": self.session_id,
            "stacks": [
                {
                    "count": count,
                    "frames": _frame_records(stack),
                }
                for stack, (count, _order) in ordered
            ],
            "other_threads": retained_threads,
            "threads_truncated": max(
                0,
                observed_thread_count - len(retained_threads),
            ),
            "gc": gc_record,
        }

    def _gc_callback(self, phase: str, info: dict[str, Any]) -> None:
        try:
            if phase == "start":
                if self._gc_started is None:
                    self._gc_started = (time.perf_counter(), info.get("generation", 0))
                return
            if phase != "stop":
                return
            started = self._gc_started
            self._gc_started = None
            if started is None:
                return
            milliseconds = max(0.0, time.perf_counter() - started[0]) * 1000
            generation = started[1]
            totals = self._gc_totals
            by_generation = [*totals[4:]]
            if 0 <= generation < len(by_generation):
                by_generation[generation] += milliseconds
            self._gc_totals = (
                totals[0] + milliseconds,
                totals[1] + 1,
                totals[2] + info.get("collected", 0),
                totals[3] + info.get("uncollectable", 0),
                *by_generation,
            )
        except BaseException:  # noqa: BLE001 - diagnostics must never affect garbage collection
            return

    def _gc_record(
        self,
        probe_start: tuple[
            tuple[float, int, int, int, float, float, float], tuple[float, int] | None, float
        ],
        probe_end: tuple[
            tuple[float, int, int, int, float, float, float], tuple[float, int] | None, float
        ],
        duration: float,
    ) -> dict[str, Any]:
        totals_at_probe, started_at_probe, probe_time = probe_start
        totals, started_at_end, end_time = probe_end
        delta = [current - previous for current, previous in zip(totals, totals_at_probe)]
        if started_at_probe is not None and started_at_end != started_at_probe:
            generation = started_at_probe[1]
            elapsed_before_probe = max(0.0, probe_time - started_at_probe[0]) * 1000
            delta[0] -= elapsed_before_probe
            if 0 <= generation < 3:
                delta[4 + generation] -= elapsed_before_probe
        in_progress_ms = 0.0
        if started_at_end is not None:
            generation = started_at_end[1]
            in_progress_ms = max(
                0.0, end_time - max(started_at_end[0], probe_time)
            ) * 1000
            delta[0] += in_progress_ms
            if 0 <= generation < 3:
                delta[4 + generation] += in_progress_ms
        duration_ms = max(0.0, duration) * 1000
        gc_by_generation = {
            str(generation): round(min(max(milliseconds, 0.0), duration_ms), 3)
            for generation, milliseconds in enumerate(delta[4:])
            if milliseconds > 0
        }
        return {
            "ms": round(min(max(delta[0], 0.0), duration_ms), 3),
            "by_gen": gc_by_generation,
            "count": delta[1],
            "collected": delta[2],
            "uncollectable": delta[3],
            "in_progress_ms": round(min(max(in_progress_ms, 0.0), duration_ms), 3),
            "counts": gc.get_count(),
        }

    def _append_record(self, record: dict[str, Any]) -> None:
        _append_bounded_record(self.path, _encode_bounded_record(record, self.max_bytes), self.max_bytes)


def write_tui_diagnostic(
    path: Path, record: dict[str, Any], *, max_bytes: int = STALL_LOG_MAX_BYTES
) -> None:
    """Append one bounded TUI diagnostic without affecting normal operation."""

    try:
        _append_bounded_record(path, _encode_bounded_record(record, max_bytes), max_bytes)
    except Exception:  # noqa: BLE001 - diagnostics must never affect the TUI
        return


def _append_bounded_record(path: Path, encoded: bytes, max_bytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    lock_path = path.with_suffix(".lock")
    with open(open_created(lock_path, os.O_RDWR | os.O_CREAT, 0o600), "r+b") as lock:
        os.chmod(lock_path, 0o600)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if path.exists() and path.stat().st_size + len(encoded) > max_bytes:
                rotated = path.with_name(f"{path.name}.1")
                rotated.unlink(missing_ok=True)
                path.replace(rotated)
            if path.exists():
                fd = os.open(path, os.O_APPEND | os.O_WRONLY, 0o600)
                try:
                    write_all(fd, encoded)
                finally:
                    os.close(fd)
            else:
                temporary = path.with_name(
                    f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                )
                fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                try:
                    write_all(fd, encoded)
                    os.chmod(temporary, 0o600)
                    os.replace(temporary, path)
                finally:
                    os.close(fd)
                    temporary.unlink(missing_ok=True)
            os.chmod(path, 0o600)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _encode_bounded_record(record: dict[str, Any], max_bytes: int) -> bytes:
    limits = (
        (_MAX_DISTINCT_STACKS, _MAX_FRAMES, _MAX_RETAINED_THREADS),
        (4, 12, _MAX_RETAINED_THREADS),
        (2, 8, 12),
        (1, 4, 8),
        (1, 1, 4),
        (0, 0, 0),
    )
    for stack_limit, frame_limit, thread_limit in limits:
        reduced = _reduce_record(
            record,
            stack_limit=stack_limit,
            frame_limit=frame_limit,
            thread_limit=thread_limit,
        )
        encoded = (
            json.dumps(reduced, separators=(",", ":"), ensure_ascii=False) + "\n"
        ).encode("utf-8")
        if len(encoded) <= max_bytes:
            return encoded
    raise ValueError("TUI stall diagnostic metadata exceeds the log size limit")


def _reduce_record(
    record: dict[str, Any],
    *,
    stack_limit: int,
    frame_limit: int,
    thread_limit: int,
) -> dict[str, Any]:
    reduced = dict(record)
    reduced["stacks"] = [
        {**stack, "frames": stack.get("frames", [])[:frame_limit]}
        for stack in record.get("stacks", [])[:stack_limit]
    ]
    threads = record.get("other_threads", [])
    retained_threads = []
    for thread in threads[:thread_limit]:
        retained_thread = dict(thread)
        retained_thread["stacks"] = [
            {**stack, "frames": stack.get("frames", [])[:frame_limit]}
            for stack in thread.get("stacks", [])[:stack_limit]
        ]
        retained_threads.append(retained_thread)
    reduced["other_threads"] = retained_threads
    reduced["threads_truncated"] = (
        record.get("threads_truncated", 0) + len(threads) - len(retained_threads)
    )
    return reduced


def _count_stack(
    samples: dict[tuple[tuple[str, int, str], ...], list[int]],
    stack: tuple[tuple[str, int, str], ...],
) -> None:
    if not stack:
        return
    current = samples.get(stack)
    if current is not None:
        current[0] += 1
    elif len(samples) < _MAX_DISTINCT_STACKS:
        samples[stack] = [1, len(samples)]


def _frame_records(
    stack: tuple[tuple[str, int, str], ...],
) -> list[dict[str, str | int]]:
    return [
        {"file": file, "line": line, "function": function}
        for file, line, function in stack
    ]


def _current_thread_names() -> dict[int, str]:
    return {
        thread.ident: thread.name
        for thread in threading.enumerate()
        if thread.ident is not None
    }


def _is_idle_stack(stack: tuple[tuple[str, int, str], ...]) -> bool:
    if not stack:
        return False
    file, _line, function = stack[0]
    return function in _IDLE_FUNCTIONS or (
        function == "_worker"
        and file.replace("\\", "/").endswith("/concurrent/futures/thread.py")
    )


def _is_idle_frame(frame: FrameType) -> bool:
    return _is_idle_stack(
        ((frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name),)
    )


@lru_cache(maxsize=2048)
def _inspect_filename(filename: str) -> tuple[bool, str]:
    path = Path(filename)
    return _is_relevant_path(path), str(path)[-_MAX_PATH_CHARS:]


def _trim_stack(frame: FrameType) -> list[tuple[str, int, str]]:
    frames: list[tuple[str, int, str]] = []
    innermost = True
    inspect_filename = _inspect_filename
    while frame is not None and len(frames) < _MAX_FRAMES:
        code = frame.f_code
        is_relevant, normalized = inspect_filename(code.co_filename)
        if innermost or is_relevant:
            frames.append(
                (
                    normalized,
                    frame.f_lineno,
                    code.co_name[-_MAX_FUNCTION_CHARS:],
                )
            )
        innermost = False
        frame = frame.f_back
    return frames


def _is_relevant_path(path: Path) -> bool:
    try:
        path.relative_to(_PACKAGE_ROOT)
        return True
    except ValueError:
        pass
    try:
        path.relative_to(_STDLIB_ROOT)
    except ValueError:
        return False
    return "site-packages" not in path.parts


def start_tui_stall_watchdog(
    loop: asyncio.AbstractEventLoop,
    *,
    zeta_home: Path,
    session_id: str,
) -> TUIStallWatchdog | None:
    """Start the TUI watchdog unless the process explicitly opts out."""

    if os.environ.get("ZETA_STALL_WATCHDOG") == "0":
        return None
    try:
        watchdog = TUIStallWatchdog(
            zeta_home / "logs" / "tui-stalls.jsonl", session_id=session_id
        )
        watchdog.start(loop)
        return watchdog
    except Exception:  # noqa: BLE001 - diagnostics must never prevent TUI startup
        return None


__all__ = ["TUIStallWatchdog", "start_tui_stall_watchdog", "write_tui_diagnostic"]
