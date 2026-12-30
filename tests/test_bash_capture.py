from __future__ import annotations

import asyncio
import errno
import io
import os
import shlex
import sys
import tempfile
import threading
import tracemalloc
from contextlib import suppress
from pathlib import Path

import pytest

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
    await asyncio.wait_for(resumed.wait(), 10)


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
            assert release_temp.wait(timeout=10)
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
            assert await asyncio.to_thread(temp_started.wait, 10)
            await _next_loop_turn()
            release_temp.set()
            result = await asyncio.wait_for(task, timeout=20)
        finally:
            release_temp.set()
            with suppress(BaseException):
                await asyncio.wait_for(task, timeout=10)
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
        assert release.wait(timeout=10)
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
            assert await asyncio.to_thread(started.wait, 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=10)
            release.set()
            assert await asyncio.to_thread(closed.wait, 10)
            with pytest.raises(OSError) as err:
                os.fstat(descriptors[0])
            assert err.value.errno == errno.EBADF
        finally:
            release.set()
            with suppress(BaseException):
                await asyncio.wait_for(task, timeout=10)
            for handle in handles:
                if not handle.closed:
                    handle.close()
            for fd in descriptors:
                with suppress(OSError):
                    os.close(fd)
            await registry.close()


@pytest.mark.asyncio
async def test_bash_overflow_temp_failure_preserves_prefix_and_unsaved_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_temporary_file() -> object:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(bash_module.tempfile, "TemporaryFile", failing_temporary_file)

    # 80 KiB fits in the OS pipe buffer after the first 64 KiB read so the child
    # exits cleanly while the second chunk triggers the failing temp spill.
    source = "import sys; sys.stdout.write('a' * 65536 + 'b' * 16384)"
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
                    {"command": _python_command(source), "max_output": 256},
                )
            )
        finally:
            await registry.close()

        block = result["content"][0]
        spilled = Path(block["spill_path"]).read_text(encoding="utf-8")

    assert result["isError"] is False
    assert result["structuredContent"]["stdout"] == "a" * 256
    assert "later bytes not saved]" in spilled
    assert spilled.startswith("stdout:\n" + "a" * 65536)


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
        "sys.stdout.write('t' * 90000); sys.stdout.flush(); "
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
    assert "t" * 90000 in spilled
