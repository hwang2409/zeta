from __future__ import annotations

import asyncio
import errno
import io
import os
import re
import shlex
import sys
import tempfile
import threading
import tracemalloc
from contextlib import suppress
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail, hang_guard
from zeta.core.store import ConversationStore
from zeta.protocol.types import ToolCall
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools import bash as bash_module

pytestmark = pytest.mark.platform


def _python_command(source: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(source)}"


def _store(tmp_path: Path, name: str = "session") -> ConversationStore:
    cwd = tmp_path / "cwd"
    cwd.mkdir(exist_ok=True)
    return ConversationStore(
        tmp_path / "sessions", session_id=name, cwd=cwd, bash_cwd=cwd
    )


async def _next_loop_turn() -> None:
    resumed = asyncio.Event()
    asyncio.get_running_loop().call_soon(resumed.set)
    await await_or_fail(resumed.wait(), what="event loop turn")


@pytest.mark.asyncio
async def test_bash_ordinary_call_avoids_temp_file_and_loop_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_temporary_file = tempfile.TemporaryFile
    temp_calls: list[int] = []

    def tracking_temporary_file(*args: object, **kwargs: object) -> object:
        temp_calls.append(threading.get_ident())
        return real_temporary_file(*args, **kwargs)

    monkeypatch.setattr(bash_module.tempfile, "TemporaryFile", tracking_temporary_file)

    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        try:
            result = await registry.execute(
                ToolCall(
                    "bash-ordinary",
                    "bash",
                    {"command": "printf 'hello\\n'; printf 'warn\\n' >&2"},
                )
            )
        finally:
            await registry.close()

    assert result["isError"] is False
    assert result["structuredContent"]["stdout"] == "hello\n"
    assert result["structuredContent"]["stderr"] == "warn\n"
    assert temp_calls == []


@pytest.mark.asyncio
async def test_bash_large_output_creates_temp_file_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_temporary_file = tempfile.TemporaryFile
    loop_thread = threading.get_ident()
    temp_threads: list[int] = []
    temp_started = threading.Event()
    release_temp = threading.Event()

    def gated_temporary_file(*args: object, **kwargs: object) -> object:
        caller = threading.get_ident()
        temp_threads.append(caller)
        if caller != loop_thread:
            temp_started.set()
            assert release_temp.wait(timeout=hang_guard(10))
        return real_temporary_file(*args, **kwargs)

    monkeypatch.setattr(bash_module.tempfile, "TemporaryFile", gated_temporary_file)

    source = (
        "import sys; "
        "sys.stdout.write('☃' * 30000 + 'OUT_END'); "
        "sys.stderr.write('é' * 40000 + 'ERR_END')"
    )
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=1_000,
            skill_catalog=SkillCatalog.empty(),
        )
        task = asyncio.create_task(
            registry.execute(
                ToolCall(
                    "bash-overflow",
                    "bash",
                    {"command": _python_command(source), "max_output": 500},
                )
            )
        )
        try:
            # While TemporaryFile() is blocked in the worker thread, the event
            # loop must stay free to advance turns and release the gate.
            assert await asyncio.to_thread(temp_started.wait, hang_guard(10))
            await _next_loop_turn()
            release_temp.set()
            result = await await_or_fail(task, timeout=20, what="bash overflow task")
        finally:
            release_temp.set()
            with suppress(BaseException):
                await await_or_fail(task, what="bash overflow task cleanup")
            await registry.close()

        block = result["content"][0]
        spilled = Path(block["spill_path"]).read_text(encoding="utf-8")

    assert result["isError"] is False
    assert temp_threads
    assert loop_thread not in temp_threads
    assert block["truncated"] is True
    assert result["structuredContent"]["stdout_truncated"] is True
    assert result["structuredContent"]["stderr_truncated"] is True
    assert spilled == (
        "stdout:\n"
        + ("☃" * 30000 + "OUT_END")
        + "\nstderr:\n"
        + ("é" * 40000 + "ERR_END")
    )


@pytest.mark.asyncio
async def test_bash_overflow_cancel_during_temp_creation_closes_abandoned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    descriptors: list[int] = []
    handles: list[io.FileIO] = []

    class TrackedFile:
        def __init__(self, fd: int) -> None:
            self._fd = fd
            self._handle = io.FileIO(fd, "r+", closefd=False)
            self._closed = False
            handles.append(self._handle)

        @property
        def closed(self) -> bool:
            return self._closed

        def write(self, data: bytes) -> int:
            return self._handle.write(data)

        def flush(self) -> None:
            self._handle.flush()

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._handle.seek(offset, whence)

        def read(self, size: int = -1) -> bytes:
            return self._handle.read(size)

        def close(self) -> None:
            if self._closed:
                return
            self._closed = True
            self._handle.close()
            os.close(self._fd)
            closed.set()

    def gated_temporary_file() -> TrackedFile:
        fd = os.open(
            tmp_path / f"abandoned-{len(descriptors)}",
            os.O_RDWR | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        descriptors.append(fd)
        started.set()
        assert release.wait(timeout=hang_guard(10))
        return TrackedFile(fd)

    monkeypatch.setattr(bash_module.tempfile, "TemporaryFile", gated_temporary_file)

    source = (
        "import sys, time; "
        "sys.stdout.write('x' * 90000); sys.stdout.flush(); "
        "time.sleep(30)"
    )
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=1_000,
            skill_catalog=SkillCatalog.empty(),
        )
        task = asyncio.create_task(
            registry.execute(
                ToolCall(
                    "bash-cancel-overflow",
                    "bash",
                    {"command": _python_command(source)},
                )
            )
        )
        try:
            assert await asyncio.to_thread(started.wait, hang_guard(10))
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what="cancelled bash overflow task")
            release.set()
            assert await asyncio.to_thread(closed.wait, hang_guard(10))
            with pytest.raises(OSError) as err:
                os.fstat(descriptors[0])
            assert err.value.errno == errno.EBADF
        finally:
            release.set()
            with suppress(BaseException):
                await await_or_fail(task, what="cancelled bash overflow cleanup")
            for handle in handles:
                if not handle.closed:
                    handle.close()
            for fd in descriptors:
                with suppress(OSError):
                    os.close(fd)
            await registry.close()


@pytest.mark.asyncio
async def test_bash_overflow_temp_failure_preserves_prefix_and_drains_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_calls = 0

    def failing_temporary_file() -> object:
        nonlocal temp_calls
        temp_calls += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(bash_module.tempfile, "TemporaryFile", failing_temporary_file)

    # 512 KiB + 64-byte tail exceeds OS pipe buffers; the reader must keep
    # draining after rollover failure so the child exits instead of deadlocking.
    payload_len = 512 * 1024
    tail_marker = "Z" * 64
    total_len = payload_len + len(tail_marker)
    source = f"import sys; sys.stdout.write('a' * {payload_len} + {tail_marker!r})"
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=1_000,
            skill_catalog=SkillCatalog.empty(),
        )
        try:
            result = await registry.execute(
                ToolCall(
                    "bash-enospc",
                    "bash",
                    {"command": _python_command(source), "max_output": 1_000},
                )
            )
        finally:
            await registry.close()

        block = result["content"][0]
        spilled = Path(block["spill_path"]).read_text(encoding="utf-8")

    assert result["isError"] is False
    assert result["structuredContent"]["exit_code"] == 0
    assert result["structuredContent"]["stdout"] == "a" * 1_000
    assert temp_calls == 1
    assert tail_marker in block["text"]
    match = re.fullmatch(
        r"stdout:\n(a+)\n\[(\d+) later bytes not saved\]\nstderr:\n",
        spilled,
    )
    assert match is not None, spilled[:200]
    prefix, dropped_text = match.groups()
    assert 0 < len(prefix) <= 65_536
    assert len(prefix) + int(dropped_text) == total_len


@pytest.mark.asyncio
async def test_bash_overflow_write_failure_preserves_saved_prefix_and_drains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_temporary_file = tempfile.TemporaryFile

    class FailingWriteFile:
        def __init__(self) -> None:
            self._inner = real_temporary_file()
            self._writes = 0

        @property
        def closed(self) -> bool:
            return self._inner.closed

        def tell(self) -> int:
            return self._inner.tell()

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._inner.seek(offset, whence)

        def truncate(self, size: int | None = None) -> int:
            return self._inner.truncate(size)

        def read(self, size: int = -1) -> bytes:
            return self._inner.read(size)

        def flush(self) -> None:
            self._inner.flush()

        def close(self) -> None:
            self._inner.close()

        def write(self, data: bytes) -> int:
            self._writes += 1
            # Succeed on initial rollover seeding, fail on the first batched write.
            if self._writes >= 3:
                raise OSError(errno.ENOSPC, "No space left on device")
            return self._inner.write(data)

    monkeypatch.setattr(bash_module.tempfile, "TemporaryFile", FailingWriteFile)

    payload_len = 1_536 * 1024
    tail_marker = "W" * 64
    total_len = payload_len + len(tail_marker)
    source = f"import sys; sys.stdout.write('b' * {payload_len} + {tail_marker!r})"
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=1_000,
            skill_catalog=SkillCatalog.empty(),
        )
        try:
            result = await registry.execute(
                ToolCall(
                    "bash-write-enospc",
                    "bash",
                    {"command": _python_command(source), "max_output": 1_000},
                )
            )
        finally:
            await registry.close()

        block = result["content"][0]
        spilled = Path(block["spill_path"]).read_text(encoding="utf-8")

    assert result["isError"] is False
    assert result["structuredContent"]["exit_code"] == 0
    assert tail_marker in block["text"]
    match = re.fullmatch(
        r"stdout:\n(b+)\n\[(\d+) later bytes not saved\]\nstderr:\n",
        spilled,
    )
    assert match is not None, spilled[:200]
    prefix, dropped_text = match.groups()
    assert len(prefix) > 65_536
    assert len(prefix) + int(dropped_text) == total_len


@pytest.mark.asyncio
async def test_bash_overflow_preserves_cwd_log_and_bounded_memory(
    tmp_path: Path,
) -> None:
    target_dir = tmp_path / "cwd" / "subdir"
    target_dir.mkdir(parents=True)
    log_path = tmp_path / "bash.log"
    payload_bytes = 8 * 1024 * 1024

    source = (
        f"import sys; sys.stdout.write('m' * {payload_bytes}); "
        "sys.stderr.write('e' * 70000)"
    )
    command = f"cd {shlex.quote(str(target_dir))} && {_python_command(source)}"

    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=1_000,
            skill_catalog=SkillCatalog.empty(),
        )
        tracemalloc.start()
        try:
            result = await registry.execute(
                ToolCall(
                    "bash-memory-cwd-log",
                    "bash",
                    {
                        "command": command,
                        "max_output": 512,
                    },
                ),
                _log_path=log_path,
            )
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            await registry.close()

        block = result["content"][0]
        spilled = Path(block["spill_path"])

        assert result["isError"] is False
        assert result["structuredContent"]["cwd_after"] == str(target_dir.resolve())
        assert registry.bash_cwd == str(target_dir.resolve())
        assert log_path.stat().st_size == payload_bytes + 70_000
        assert spilled.stat().st_size == (
            len(b"stdout:\n") + payload_bytes + len(b"\nstderr:\n") + 70_000
        )
        # Peak traced memory stays near ~2.6 MiB (SpillStore's 1 MiB copy chunk)
        # regardless of payload size; buffering the 8 MiB payload breaks this bound.
        assert peak < payload_bytes // 2


@pytest.mark.asyncio
async def test_bash_overflow_timeout_spills_partial_output_and_cleans_up(
    tmp_path: Path,
) -> None:
    source = (
        "import sys, time; "
        "sys.stdout.write('t' * 200000); sys.stdout.flush(); "
        "time.sleep(30)"
    )
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=1_000,
            skill_catalog=SkillCatalog.empty(),
        )
        try:
            result = await registry.execute(
                ToolCall(
                    "bash-timeout-overflow",
                    "bash",
                    {
                        "command": _python_command(source),
                        "timeout": 0.3,
                        "max_output": 256,
                    },
                )
            )
        finally:
            await registry.close()

        block = result["content"][0]
        spilled = Path(block["spill_path"]).read_text(encoding="utf-8")

    assert result["isError"] is True
    assert result["structuredContent"]["timed_out"] is True
    assert block["truncated"] is True
    assert "[timed out after 0.3s; process group killed]" in spilled
    assert "t" * 200000 in spilled
