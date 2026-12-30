"""Starts in flight remain owned until registration or complete cleanup."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import shlex
import signal
import sys
import threading
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from tests.support.processes import _group_exists, kill_group_if_present
from zeta.tools._shared import background_spawn
from zeta.tools._shared import process as process_module
from zeta.tools._shared.background_task_types import BackgroundTaskNotice, TaskExitInput
from zeta.tools._shared.process import BackgroundTaskRegistry


@pytest.mark.asyncio
async def test_start_state_and_notice_follow_off_loop_durable_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    notices: list[BackgroundTaskNotice] = []
    registry = BackgroundTaskRegistry(
        term_grace=0.03,
        notice_sink=lambda notice: notices.append(notice),  # type: ignore[arg-type]
    )
    writer_threads: list[int] = []
    before_commit: tuple[object, ...] | None = None
    original_persist = registry._persist

    def observe_persist(rows=None) -> None:
        nonlocal before_commit
        writer_threads.append(threading.get_ident())
        # snapshot() feeds the TUI tasks panel, while records feeds serve-owned work.
        before_commit = (
            registry.snapshot(),
            registry.running_count,
            registry.records,
            tuple(notices),
        )
        if len(inspect.signature(original_persist).parameters) == 0:
            original_persist()
        else:
            original_persist(rows)

    monkeypatch.setattr(registry, "_persist", observe_persist)
    task_id, _ = await registry.start("sleep 30", tmp_path)

    assert before_commit == ((), 0, (), ())
    assert [task.task_id for task in registry.snapshot()] == [task_id]
    assert registry.running_count == 1
    assert [record.task_id for record in registry.records] == [task_id]
    assert writer_threads != [threading.get_ident()]
    assert [notice.phase for notice in notices] == ["started"]
    monkeypatch.setattr(registry, "_persist", original_persist)
    await registry.kill(task_id, cause="test requested task stop")
    await registry.close()


@pytest.mark.asyncio
async def test_terminal_state_and_notice_follow_off_loop_durable_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    notices: list[BackgroundTaskNotice] = []
    registry = BackgroundTaskRegistry(
        term_grace=0.03,
        notice_sink=lambda notice: notices.append(notice),  # type: ignore[arg-type]
    )
    task_id, _ = await registry.start("sleep 30", tmp_path)
    notices.clear()
    entered = threading.Event()
    release = threading.Event()
    original_persist = registry._persist

    def gated_persist(rows=None) -> None:
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr(registry, "_persist", gated_persist)
    killing = asyncio.create_task(registry.kill(task_id, cause="test requested task stop"))
    assert await asyncio.to_thread(entered.wait, 10)

    before_commit = (
        registry.snapshot()[0].running,
        registry.running_count,
        registry.records[0].running,
        tuple(notices),
    )
    release.set()
    await asyncio.wait_for(killing, 10)

    assert before_commit == (True, 1, True, ())
    assert not registry.snapshot()[0].running
    assert registry.running_count == 0
    assert not registry.records[0].running
    assert [notice.phase for notice in notices] == ["task_kill"]
    monkeypatch.setattr(registry, "_persist", original_persist)
    await registry.close()


@pytest.mark.asyncio
async def test_start_persistence_failure_reaps_before_returning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    notices: list[BackgroundTaskNotice] = []
    registry = BackgroundTaskRegistry(
        term_grace=0.03,
        notice_sink=lambda notice: notices.append(notice),  # type: ignore[arg-type]
    )
    spawned_pid: int | None = None
    original_spawn = process_module.spawn_background

    async def capture_spawn(*args, **kwargs):
        nonlocal spawned_pid
        process = await original_spawn(*args, **kwargs)
        spawned_pid = process.pid
        return process

    monkeypatch.setattr(process_module, "spawn_background", capture_spawn)
    original_persist = registry._persist
    monkeypatch.setattr(
        registry, "_persist", lambda rows=None: (_ for _ in ()).throw(OSError("disk full"))
    )

    with pytest.raises(OSError, match="disk full"):
        await registry.start("sleep 30", tmp_path)

    assert spawned_pid is not None
    assert not _group_exists(spawned_pid)
    assert registry.running_count == 0
    assert registry.records == ()
    assert notices == []
    monkeypatch.setattr(registry, "_persist", original_persist)
    await registry.close()


@pytest.mark.asyncio
async def test_cancelled_start_waits_for_persist_and_commits_reaped_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    notices: list[BackgroundTaskNotice] = []
    exits: list[TaskExitInput] = []

    async def notify_exit(notification: TaskExitInput) -> None:
        exits.append(notification)

    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    registry = BackgroundTaskRegistry(
        session_dir=tmp_path,
        directory_fd=directory_fd,
        term_grace=0.03,
        notice_sink=lambda notice: notices.append(notice),  # type: ignore[arg-type]
        notification_sink=notify_exit,
    )
    os.close(directory_fd)
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    original_persist = registry._persist
    persist_calls = 0

    def gated_first_persist(rows=None) -> None:
        nonlocal persist_calls
        persist_calls += 1
        if persist_calls == 1:
            entered.set()
            assert release.wait(10)
        if len(inspect.signature(original_persist).parameters) == 0:
            original_persist()
        else:
            original_persist(rows)
        completed.set()

    monkeypatch.setattr(registry, "_persist", gated_first_persist)
    starting = asyncio.create_task(registry.start("sleep 30", tmp_path))
    assert await asyncio.to_thread(entered.wait, 10)
    starting.cancel()
    release.set()
    result = await asyncio.gather(starting, return_exceptions=True)
    assert await asyncio.to_thread(completed.wait, 10)

    assert isinstance(result[0], asyncio.CancelledError)
    rows = json.loads((tmp_path / "background_tasks.json").read_text())
    assert len(rows) == 1
    assert rows[0]["running"] is False
    assert not _group_exists(rows[0]["pid"])
    assert len(registry.snapshot()) == 1
    assert registry.snapshot()[0].task_id == rows[0]["task_id"]
    assert not registry.snapshot()[0].running
    assert len([notice for notice in notices if notice.phase != "started"]) == 1
    assert notices[-1].phase == "natural_exit"
    assert [(item.task_id, item.phase) for item in exits] == [
        (rows[0]["task_id"], "natural_exit")
    ]
    await registry.close()




@pytest.mark.asyncio
async def test_terminal_notice_follows_durable_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    notices: list[BackgroundTaskNotice] = []
    registry = BackgroundTaskRegistry(
        term_grace=0.03,
        notice_sink=lambda notice: notices.append(notice),  # type: ignore[arg-type]
    )
    task_id, _ = await registry.start("sleep 30", tmp_path)
    notices.clear()
    original_persist = registry._persist
    monkeypatch.setattr(
        registry, "_persist", lambda rows=None: (_ for _ in ()).throw(OSError("disk full"))
    )

    with pytest.raises(OSError, match="disk full"):
        await registry.kill(task_id, cause="test requested task stop")

    assert registry.snapshot()[0].running
    assert notices == []
    monkeypatch.setattr(registry, "_persist", original_persist)
    assert await registry.close() == ()
    assert not registry.snapshot()[0].running
    assert registry.terminal_metadata(task_id) == ("run_background", "task_kill")
    assert [notice.phase for notice in notices] == ["task_kill"]




@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize(
    ("command", "limits", "phase", "exit_code", "note"),
    [
        pytest.param("exit 7", {}, "natural_exit", 7, None, id="natural-exit"),
        pytest.param(
            "exec sleep 30", {"timeout": 1}, "task_timeout", -signal.SIGTERM,
            "timed out after 1s", id="timeout",
        ),
    ],
)
async def test_close_retries_terminal_commit_without_reattributing_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    command: str, limits: dict[str, int], phase: str, exit_code: int, note: str | None,
) -> None:
    notices = []
    exits: list[TaskExitInput] = []

    async def notify_exit(item: TaskExitInput) -> None:
        exits.append(item)

    registry = BackgroundTaskRegistry(
        term_grace=0.03, notice_sink=notices.append, notification_sink=notify_exit,
    )
    original_persist = registry._persist
    terminal_attempts: list[dict[str, object]] = []

    def fault_persist(rows: tuple[dict[str, object], ...]) -> None:
        (row,) = rows
        if not row["running"] and row["receipt_pending"]:
            terminal_attempts.append(row)
            if len(terminal_attempts) <= 3:
                raise OSError("terminal commit failed")
        # The timeout already won even if its stop intent never reached disk.
        if row["running"] and row["terminal_phase"] == "task_timeout":
            raise OSError("timeout intent commit failed")
        original_persist(rows)

    # test-contract: durability inject failures before any terminal row can be published
    monkeypatch.setattr(registry, "_persist", fault_persist)
    try:
        task_id, _ = await registry.start(command, tmp_path, **limits)
        with pytest.raises(OSError, match="terminal commit failed"):
            await await_or_fail(registry.wait(task_id), what="terminal commit retries exhausted")

        assert len(terminal_attempts) == 3
        assert registry.snapshot()[0].running
        assert registry.terminal_metadata(task_id) is None
        assert [notice.phase for notice in notices] == ["started"]
        assert exits == []

        killed = await await_or_fail(registry.close(), what="shutdown retries terminal publication")
        assert registry.terminal_metadata(task_id) == ("run_background", phase)
        assert killed == ()
        assert not registry.snapshot()[0].running
        # test-contract: durability retry the same row, including its original end time
        assert terminal_attempts == [terminal_attempts[0]] * 4
        assert [notice.phase for notice in notices] == ["started", phase]
        assert [(item.task_id, item.phase, item.exit_code, item.note) for item in exits] == [
            (task_id, phase, exit_code, note),
        ]
    finally:
        # test-contract: durability allow the final cleanup to persist
        monkeypatch.setattr(registry, "_persist", original_persist)
        await await_or_fail(registry.close(), what="registry closed")


@pytest.mark.parametrize("interruption", [None, "spawn", "cleanup", "cleanup_failure"])
async def test_shutdown_joins_inflight_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interruption: str | None,
) -> None:
    registry = BackgroundTaskRegistry(term_grace=0.03)
    spawn_ready = asyncio.Event()
    release_spawn = asyncio.Event()
    shutdown_started = asyncio.Event()
    stop_entered = asyncio.Event()
    release_stop = asyncio.Event()
    spawned: list[asyncio.subprocess.Process] = []
    use_fd = interruption == "spawn"
    spawn = (
        process_module.create_subprocess_shell_in_fd
        if use_fd else process_module.create_tool_subprocess_shell
    )
    close = registry._shutdown

    async def paused_spawn(*args, **kwargs):
        process = await spawn(*args, **kwargs)
        spawned.append(process)
        assert await process.stdout.readline() == b"ready\n"
        spawn_ready.set()
        await asyncio.wait_for(release_spawn.wait(), 10)
        return process

    async def shutdown():
        shutdown_started.set()
        return await close()

    async def failed_cleanup(*args):
        raise OSError("injected terminate failure")

    if interruption == "cleanup_failure":
        monkeypatch.setattr(background_spawn, "_terminate_unregistered", failed_cleanup)
    if use_fd:
        monkeypatch.setattr(process_module, "create_subprocess_shell_in_fd", paused_spawn)
    else:
        monkeypatch.setattr(process_module, "create_tool_subprocess_shell", paused_spawn)
    monkeypatch.setattr(registry, "_shutdown", shutdown)
    command = "exec " + shlex.join((sys.executable, "-c", (
        "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(30)"
    )))
    cwd_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY) if use_fd else None
    starting = asyncio.create_task(registry.start(command, tmp_path, cwd_fd=cwd_fd))
    closing = None
    try:
        async with asyncio.timeout(5):
            await spawn_ready.wait()
            process = spawned[0]
            original_stop = process.stop

            async def paused_stop(grace):
                if interruption == "cleanup" and not stop_entered.is_set():
                    stop_entered.set()
                    await asyncio.wait_for(release_stop.wait(), 10)
                await original_stop(grace)

            # test-contract: seam the in-flight rejection cleanup before it signals.
            monkeypatch.setattr(process, "stop", paused_stop)
            closing = asyncio.create_task(registry.close())
            await shutdown_started.wait()
            if interruption == "spawn":
                starting.cancel()
                await asyncio.sleep(0)
            release_spawn.set()
            if interruption == "cleanup":
                await stop_entered.wait()
                starting.cancel()
                closing.cancel()
                await asyncio.sleep(0)
                starting.cancel()
                await asyncio.sleep(0)
                assert not starting.done()
                assert not closing.done()
                assert registry._directory_fd is not None
                assert _group_exists(process.pid)
                release_stop.set()
            result, close_result = await asyncio.gather(
                starting, closing, return_exceptions=True,
            )
            if interruption == "cleanup_failure":
                assert isinstance(result, background_spawn.BackgroundSpawnCleanupError)
                assert close_result is result
                assert not registry._closed
                return
            if interruption is None:
                assert isinstance(result, RuntimeError)
                assert "registry is closing" in str(result)
            else:
                assert isinstance(result, asyncio.CancelledError)
            if interruption == "cleanup":
                assert isinstance(close_result, asyncio.CancelledError)
            else:
                assert close_result == ()
            assert process.returncode == -signal.SIGKILL
            assert not _group_exists(process.pid)
            assert registry._closed
            assert registry.records == ()
            assert registry._directory_fd is None
            if cwd_fd is not None:
                with pytest.raises(OSError):
                    os.fstat(cwd_fd)
    finally:
        release_spawn.set()
        release_stop.set()
        for process in spawned:
            kill_group_if_present(process.pid)
        starting.cancel()
        await asyncio.wait_for(
            asyncio.gather(starting, return_exceptions=True), 10
        )
        if closing is not None:
            await asyncio.wait_for(
                asyncio.gather(closing, return_exceptions=True), 10
            )
        monitors = [record.monitor for record in registry.records if record.monitor is not None]
        await asyncio.wait_for(
            asyncio.gather(*monitors, return_exceptions=True), 10
        )
        for process in spawned:
            await asyncio.wait_for(process.communicate(), 10)
        await asyncio.wait_for(
            asyncio.gather(registry.close(), return_exceptions=True), 10
        )


_DELIVERY_ROWS = (
    "success",
    "restart",
    "duplicate",
    "cancel-in-sink",
    "cancel-in-commit",
    "fail-in-sink",
    "fail-in-commit",
    "close-during-owner-delivery",
    "close-during-recovered-delivery",
    "after-close",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("row", _DELIVERY_ROWS)
async def test_exit_delivery_persists_only_inside_its_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str,
) -> None:
    """Every exit-delivery persist is owned, and close joins it before storage goes."""
    loop = asyncio.get_running_loop()
    delivered: list[str] = []
    order: list[str] = []
    sink_entered = asyncio.Event()
    release_sink = asyncio.Event()
    commit_entered = asyncio.Event()
    release_commit = threading.Event()
    gate_sink = row in {"duplicate", "cancel-in-sink", "close-during-owner-delivery", "close-during-recovered-delivery"}

    async def sink(item: TaskExitInput) -> None:
        sink_entered.set()
        if gate_sink:
            await asyncio.wait_for(release_sink.wait(), 10)
        if row == "fail-in-sink":
            raise RuntimeError("sink failed")
        delivered.append(item.task_id)

    recovered = row not in {"success", "close-during-owner-delivery"}
    if recovered:
        # a pending receipt left by the previous session
        (tmp_path / "background_tasks.json").write_text(json.dumps([{
            "task_id": "old", "command": "old command", "pid": 12345,
            "running": False, "exit_code": 0, "note": "done",
            "owner": "run_background", "notify_on_exit": True, "receipt_pending": True,
        }]))
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    registry = BackgroundTaskRegistry(
        session_dir=tmp_path, directory_fd=directory_fd, term_grace=0.03,
    )
    os.close(directory_fd)
    pending = registry.set_notification_sink(sink)
    original_persist = registry._persist

    def observe_persist(rows=None) -> None:
        if row == "cancel-in-commit":
            loop.call_soon_threadsafe(commit_entered.set)
            assert release_commit.wait(10)
        if row == "fail-in-commit" and recovered:
            raise OSError("commit failed")
        if registry._directory_fd is not None:
            order.append("persisted")
        original_persist(rows)

    # test-contract: durability records whether each persist ran on an open directory
    monkeypatch.setattr(registry, "_persist", observe_persist)
    closing: asyncio.Task[tuple[str, ...]] | None = None
    delivery: asyncio.Task[None] | None = None
    try:
        if recovered:
            (item,) = pending
            assert item.task_id == "old"
        else:
            assert pending == ()
        if row == "success":
            task_id, _ = await registry.start("true", tmp_path)
            await await_or_fail(registry.wait(task_id), what="task exit delivered")
            assert delivered == [task_id]
        elif row == "restart":
            await await_or_fail(registry.deliver_recovered_exit(item), what="recovered delivery")
            await await_or_fail(registry.deliver_recovered_exit(item), what="delivered exit is not sent again")
            assert delivered == ["old"]
        elif row == "duplicate":
            first = asyncio.create_task(registry.deliver_recovered_exit(item))
            await await_or_fail(sink_entered.wait(), what="first delivery in sink")
            second = asyncio.create_task(registry.deliver_recovered_exit(item))
            release_sink.set()
            await await_or_fail(asyncio.gather(first, second), what="both deliveries")
            assert delivered == ["old"]
        elif row in {"cancel-in-sink", "cancel-in-commit"}:
            delivery = asyncio.create_task(registry.deliver_recovered_exit(item))
            entered = sink_entered if row == "cancel-in-sink" else commit_entered
            await await_or_fail(entered.wait(), what=f"delivery blocked at {row}")
            delivery.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(delivery, what="cancelled caller returns")
            order.append("caller cancelled")
            release_sink.set()
            release_commit.set()
        elif row in {"fail-in-sink", "fail-in-commit"}:
            error = RuntimeError if row == "fail-in-sink" else OSError
            with pytest.raises(error):
                await await_or_fail(registry.deliver_recovered_exit(item), what="failed delivery")
        elif row.startswith("close-during"):
            if recovered:
                delivery = asyncio.create_task(registry.deliver_recovered_exit(item))
            else:
                task_id, _ = await registry.start("true", tmp_path)
            await await_or_fail(sink_entered.wait(), what="delivery in sink")
            order.clear()
            # the exit is mid-delivery: close starts before the receipt commit
            closing = asyncio.create_task(registry.close())
            await asyncio.sleep(0)
            release_sink.set()
        elif row == "after-close":
            await registry.close()
            await await_or_fail(registry.deliver_recovered_exit(item), what="delivery after close")
            assert delivered == []
            assert not sink_entered.is_set()
        if closing is None and row != "after-close":
            closing = asyncio.create_task(registry.close())
        if closing is not None:
            closing.add_done_callback(lambda _task: order.append("closed"))
            assert await await_or_fail(closing, what="close") == ()
    finally:
        release_sink.set()
        release_commit.set()
        if delivery is not None:
            await asyncio.wait_for(asyncio.gather(delivery, return_exceptions=True), 10)
        await asyncio.wait_for(registry.close(), 10)

    rows = json.loads((tmp_path / "background_tasks.json").read_text())
    receipt_pending = row in {"fail-in-sink", "fail-in-commit", "after-close"}
    assert [r["receipt_pending"] for r in rows] == [receipt_pending]
    assert registry.exit_delivery_pending is False
    if row.startswith("close-during"):
        assert order == ["persisted", "closed"]
    if row.startswith("cancel-in"):
        assert order[-2:] == ["persisted", "closed"]
        assert delivered == ["old"]
