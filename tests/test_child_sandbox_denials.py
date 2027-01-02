"""Child write-sandbox denials: detection and surfaces (ZETA-620 S4).

The platform rows run real commands under a real ``child_write_scope`` and read the real
kernel reports through the process's ``log stream``. Fake streams stand in only for a stream
that never prints its header, that dies, or that never reports the fence.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.branch_reads import branch_entries
from tests.support.child_sandbox import Layout, child_bash, make_layout
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from zeta.agent.tool_results import validated_tool_result
from zeta.core.process import sandbox_denials
from zeta.core.process.os_sandbox import (
    TOKEN_PREFIX,
    LandlockSandbox,
    SandboxLayer,
    SeatbeltSandbox,
    process_is_sandboxed,
)
from zeta.core.process.sandbox_denials import (
    NESTED_SANDBOX_HINT,
    SETUID_SANDBOX_HINT,
    DenialMonitor,
    SandboxDenials,
    classify_stderr,
    parse_report,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from zeta.runtime.loop import AgentLoop
from zeta.server.event_contract import tool_end
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.server.protocol import EventDescriptor, FrameCodec
from zeta.skills import SkillCatalog
from zeta.tools._shared.background_task_types import TaskExitInput
from zeta.tools._shared.process import BackgroundTaskRegistry
from zeta.tools._shared.write_scope import ChildWriteScope, SandboxRun
from zeta.tui.cards.tool import TOOL_CARD_REGISTRY
from zeta.tui.render import render_event

darwin = pytest.mark.skipif(sys.platform != "darwin", reason="macOS kernel sandbox reports")


@pytest.fixture
def layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Layout:
    built = make_layout(tmp_path)
    monkeypatch.setenv("TMPDIR", str(built.tmp))
    return built


@pytest.fixture
def monitor(monkeypatch: pytest.MonkeyPatch):
    """A fresh process monitor per test (the real one is process-global)."""

    created: list[DenialMonitor] = []

    def install(fresh: DenialMonitor | None = None) -> DenialMonitor:
        fresh = fresh or DenialMonitor()
        created.append(fresh)
        # test-contract: seam the one process-wide monitor, replaced per test
        monkeypatch.setattr(sandbox_denials, "_monitor", fresh)
        return fresh

    install()
    yield install
    for each in created:
        each.close()


def enforced(scope: ChildWriteScope) -> ChildWriteScope:
    if process_is_sandboxed():
        pytest.skip("nested Seatbelt: the child scope is inherited here (CI covers this)")
    assert scope.state == "on", scope.reason
    return scope


def work_scope(layout: Layout, name: str = "work") -> tuple[Path, ChildWriteScope]:
    work = layout.t / "fake" / name
    work.mkdir()
    return work, enforced(layout.scope(work))


def sandbox_of(result: dict) -> dict:
    return result["structuredContent"]["sandbox"]


def paths(record: dict) -> list[str]:
    return [item["path"] for item in record["denials"]]


def _event(sandbox: dict, *, exit_code: int = 1) -> StreamEvent:
    call = ToolCall("b1", "bash", {"command": "touch x"})
    result = {
        "content": [{"type": "text", "text": "stdout:\n\nstderr:\n", "truncated": False, "full_size": 17}],
        "isError": exit_code != 0,
        "structuredContent": {"exit_code": exit_code, "stdout": "", "stderr": "", "sandbox": sandbox},
    }
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=validated_tool_result(result, call.id)
    )


def _rendered(event: StreamEvent) -> tuple[str, str]:
    folded, opened = StringIO(), StringIO()
    Console(file=folded, width=200, color_system=None).print(render_event(event))
    Console(file=opened, width=200, color_system=None).print(TOOL_CARD_REGISTRY["bash"](event, False))
    return folded.getvalue(), opened.getvalue()


def _served(event: StreamEvent) -> dict:
    frame = FrameCodec().notification(EventDescriptor.TOOL_END, "session", **tool_end(event, fidelity=True))
    return json.loads(frame)["params"]["tool_result"]["structured_content"]


# --- parser, classifier, hints: every platform ---


def test_parser_reads_a_recorded_kernel_report_and_the_fence() -> None:
    """S4-b: the recorded fence line is a normal `Sandbox:` report carrying the token."""
    token = f"{TOKEN_PREFIX}-7"
    denial = f"Sandbox: touch(65189) deny(1) file-write-create /private/tmp/zs4p/a b\n{token}"
    fence = f"Sandbox: bash(65188) deny(1) file-write-create /private/tmp/zeta-sbx-fence-{token}\n{token}"
    assert parse_report(denial) == (token, "file-write-create", "/private/tmp/zs4p/a b", "touch", 1)
    assert parse_report(fence) == (
        token, "file-write-create", f"/private/tmp/zeta-sbx-fence-{token}", "bash", 1,
    )
    assert parse_report("Sandbox: touch(1) deny(1) file-write-create /x\nzeta-sbx-other-1") is None
    assert parse_report(f"some other kernel line\n{token}") is None


def test_stderr_classifier_keeps_only_paths_the_scope_rejects() -> None:
    text = (
        "touch: /c/x: Operation not permitted\n"
        "fatal: cannot create '/c/z w': Permission denied\n"
        "touch: rel: Operation not permitted\n"
        "touch: /ok/y: Operation not permitted\n"
        "cp: /c/n: No such file or directory"
    )
    found = classify_stderr(text, "/c/cwd", lambda path: path.startswith("/c"))
    assert found.source == "stderr"
    assert [(item["path"], item["process"]) for item in found.denials] == [
        ("/c/x", "touch"), ("/c/z w", None), ("/c/cwd/rel", "touch"),
    ]


def test_denials_are_bounded_to_twenty_pairs_plus_a_dropped_count() -> None:
    """S4-h bounds, on the classifier's tally (the kernel path shares it)."""
    text = "\n".join(f"touch: /c/f{index}: Operation not permitted" for index in range(25))
    found = classify_stderr(text + "\n" + "touch: /c/f0: Operation not permitted", "/", lambda _p: True)
    assert len(found.denials) == 20 and found.dropped == 5
    assert found.denials[0]["count"] == 2
    long = classify_stderr(f"touch: /c/{'x' * 900}: Operation not permitted", "/", lambda _p: True)
    assert len(str(long.denials[0]["path"]).encode()) == 512


@pytest.mark.parametrize(("exit_code", "stderr"), [(71, ""), (133, ""), (1, "sandbox initialization failed: x")])
def test_nested_sandbox_hint(exit_code: int, stderr: str) -> None:
    """S4-g: rc 71, rc 133, and `sandbox initialization failed` give the M1 hint."""
    assert sandbox_denials.nested_sandbox(exit_code, stderr)
    assert sandbox_denials.sandbox_hints(exit_code, stderr) == (NESTED_SANDBOX_HINT,)
    scope = ChildWriteScope("on", None)
    assert scope.model_line(SandboxDenials("kernel"), hints=(NESTED_SANDBOX_HINT,)) == NESTED_SANDBOX_HINT
    assert not sandbox_denials.nested_sandbox(1, "plain failure")


def test_seatbelt_profile_allows_readonly_setuid_tools(tmp_path: Path) -> None:
    payload = SeatbeltSandbox((SandboxLayer(allow=True, subpaths=(str(tmp_path),)),), str(tmp_path))
    argv, _rules = payload.launch(("/bin/sh", "sh", "-c", "true"))
    profile = argv[argv.index("-p") + 1]
    assert '(allow process-exec (literal "/bin/ps") (with no-sandbox))' in profile
    assert '(allow process-exec (literal "/usr/bin/top") (with no-sandbox))' in profile


@pytest.mark.asyncio
async def test_setuid_sandbox_hint(tmp_path: Path) -> None:
    # a real setuid file: a sandboxed test process cannot set the bit itself (the kernel strips it)
    suid = next(
        (Path(p) for p in ("/bin/ps", "/usr/bin/passwd", "/usr/bin/su", "/bin/su") if os.path.exists(p) and os.stat(p).st_mode & 0o6000),
        None,
    )
    if suid is None:
        pytest.skip("no setuid program on this host")
    plain = tmp_path / "plain"
    plain.write_bytes(b"")
    plain.chmod(0o755)

    assert sandbox_denials.setuid_sandbox(f"{suid}: Operation not permitted")
    assert sandbox_denials.setuid_sandbox(f"/bin/bash: {suid}: Operation not permitted")
    assert sandbox_denials.setuid_sandbox("log: Cannot run while sandboxed")
    assert not sandbox_denials.setuid_sandbox(f"{plain}: Operation not permitted")
    assert not sandbox_denials.setuid_sandbox(f"{tmp_path / 'missing'}: Operation not permitted")
    assert not sandbox_denials.setuid_sandbox(f"{tmp_path}: Operation not permitted")

    assert sandbox_denials.sandbox_hints(126, f"{suid}: Operation not permitted") == (SETUID_SANDBOX_HINT,)
    assert sandbox_denials.sandbox_hints(1, "log: Cannot run while sandboxed") == (SETUID_SANDBOX_HINT,)
    assert sandbox_denials.sandbox_hints(1, f"{plain}: Operation not permitted") == ()

    scope = ChildWriteScope("on", None)
    assert scope.model_line(SandboxDenials("kernel"), hints=(SETUID_SANDBOX_HINT,)) == SETUID_SANDBOX_HINT

    seatbelt_run = SandboxRun(scope, SeatbeltSandbox((), str(tmp_path)), None, None)
    _denials, hints = await seatbelt_run.finish("log: Cannot run while sandboxed", str(tmp_path), 1)
    assert hints == (SETUID_SANDBOX_HINT,)

    landlock_run = SandboxRun(scope, LandlockSandbox((str(tmp_path),), 0), None, None)
    _denials, hints = await landlock_run.finish("log: Cannot run while sandboxed", str(tmp_path), 1)
    assert hints == ()


@pytest.mark.asyncio
async def test_incomplete_empty_kernel_result_falls_back_to_stderr_classifier(tmp_path: Path) -> None:
    class FakeMonitor:
        dead = False

        def __init__(self, result: SandboxDenials) -> None:
            self.result = result

        async def finish(self, _payload: object, _watch: object) -> SandboxDenials:
            return self.result

    scope = ChildWriteScope("on", None)
    payload = SeatbeltSandbox((), str(tmp_path))
    output = "zeta-bash: line 1: /outside/path: Operation not permitted"

    empty_run = SandboxRun(scope, payload, FakeMonitor(SandboxDenials("kernel", complete=False)), object())
    denials, _hints = await empty_run.finish(output, str(tmp_path), 1)
    assert denials.source == "stderr"
    assert len(denials.denials) == 1
    assert denials.denials[0]["path"] == "/outside/path"
    assert "zeta sandbox probably denied 1 write" in (scope.model_line(denials) or "")

    kernel_item = {"op": "file-write-create", "path": "/k/x", "process": "touch", "count": 1}
    kept_run = SandboxRun(
        scope, payload, FakeMonitor(SandboxDenials("kernel", (kernel_item,), complete=False)), object(),
    )
    kept, _hints = await kept_run.finish(output, str(tmp_path), 1)
    assert kept.source == "kernel"
    assert kept.denials == (kernel_item,)


@pytest.mark.parametrize(
    ("sandbox", "line"),
    [
        (
            {"state": "on", "reason": None, "source": "kernel", "dropped": 0, "complete": True, "denials": [
                {"op": "file-write-create", "path": "/c/x", "process": "git", "count": 1},
                {"op": "file-write-unlink", "path": "/c/y", "process": "git", "count": 1},
            ]},
            "sandbox denied 2 writes · /c/x (+1)",
        ),
        (
            {"state": "on", "reason": None, "source": "stderr", "dropped": 0, "complete": True, "denials": [
                {"op": "file-write", "path": "/c/x", "process": "touch", "count": 1},
            ]},
            "sandbox probable denial · /c/x",
        ),
        (
            {"state": "on", "reason": None, "source": "kernel", "dropped": 0, "complete": False, "denials": []},
            "sandbox denial report incomplete",
        ),
        ({"state": "on", "reason": None, "source": "kernel", "dropped": 0, "complete": True, "denials": []}, None),
    ],
)
def test_bash_card_and_tool_end_show_denials(sandbox: dict, line: str | None) -> None:
    """S4-f: the folded line and open card through the real render path; serve tool_end carries it."""
    event = _event(sandbox)
    for text in _rendered(event):
        if line is None:
            assert "sandbox" not in text
        else:
            assert line in text
    assert _served(event)["sandbox"] == sandbox


def test_bash_card_abbreviates_home() -> None:
    home = os.path.expanduser("~")
    sandbox = {"state": "on", "reason": None, "source": "kernel", "dropped": 3, "complete": True, "denials": [
        {"op": "file-write-create", "path": f"{home}/fun/zeta/x", "process": "touch", "count": 1},
    ]}
    folded, opened = _rendered(_event(sandbox))
    assert "sandbox denied 4 writes · ~/fun/zeta/x (+3)" in folded
    assert "sandbox denied 4 writes · ~/fun/zeta/x (+3)" in opened


# --- the real kernel and log stream: macOS ---


@darwin
@pytest.mark.platform
@pytest.mark.asyncio
async def test_first_spawn_reports_a_denial_and_a_concurrent_child_sees_none(layout: Layout, monitor) -> None:
    """S4-a and S4-c: the first sandboxed spawn of the process reports its denial (`complete: true`);
    a concurrent second child's result has no denial."""
    denied_work, denied_scope = work_scope(layout, "a")
    clean_work, clean_scope = work_scope(layout, "b")
    target = layout.checkout / "x"
    process_monitor = sandbox_denials.denial_monitor()
    assert process_monitor is not None and not process_monitor.running
    [denied], [clean] = await await_or_fail(asyncio.gather(
        child_bash(layout.t / "s1", denied_scope, denied_work, [f"sleep 0.2; touch {target}"]),
        child_bash(layout.t / "s2", clean_scope, clean_work, ["sleep 0.3; touch ./ok"]),
    ), what="two concurrent children")
    record = sandbox_of(denied)
    assert record["source"] == "kernel" and record["complete"] is True, record
    assert record["denials"] == [{"op": "file-write-create", "path": str(target), "process": "touch", "count": 1}]
    assert record["dropped"] == 0
    assert f"zeta sandbox denied 1 write outside this child's write roots: {target} (touch)." in (
        denied["content"][0]["text"]
    )
    assert f"writable: {denied_work}, temp dirs" in denied["content"][0]["text"]
    assert sandbox_of(clean) == {
        "state": "on", "reason": None, "source": "kernel", "denials": [], "dropped": 0, "complete": True,
    }
    assert denied_scope.denial_count == 1 and clean_scope.denial_count == 0
    assert process_monitor.starts == 1


@darwin
@pytest.mark.platform
def test_the_fence_inside_an_allowed_root_is_still_denied(layout: Layout) -> None:
    """S4-b: the profile's last rule denies the fence even though it lies in $TMPDIR, a root."""
    _work, scope = work_scope(layout)
    payload = scope.os_payload()
    assert payload is not None and payload.fence.startswith(str(layout.tmp) + "/")
    assert scope.allows_write(payload.fence)
    import subprocess

    done = subprocess.run(payload.fence_argv(), capture_output=True, text=True, timeout=hang_guard(30), check=False)
    assert done.returncode != 0 and "Operation not permitted" in done.stderr
    assert not os.path.exists(payload.fence)


@darwin
@pytest.mark.platform
@pytest.mark.asyncio
async def test_bounds_fence_time_and_the_loop_stays_free(layout: Layout, monitor) -> None:
    """S4-d and S4-h: 25 denials give 20 plus `dropped: 5`; the fence after a clean command is
    under 200 ms; the event loop keeps ticking while the stream and fence run."""
    work, scope = work_scope(layout)
    gaps: list[float] = []
    stop = asyncio.Event()

    async def heartbeat() -> None:
        last = time.monotonic()
        while not stop.is_set():
            # test-contract: latency the loop's tick gap is what this row measures
            await asyncio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    beat = asyncio.create_task(heartbeat())
    try:
        targets = " ".join(f"{layout.checkout}/f{index}" for index in range(25))
        [many] = await child_bash(layout.t / "s", scope, work, [f"for f in {targets}; do touch $f; done"])
        run = await scope.start_run()
        assert run is not None
        started = time.monotonic()
        denials, _hints = await run.finish("", str(work), 0)
        fence_seconds = time.monotonic() - started
    finally:
        stop.set()
        await await_or_fail(beat, what="heartbeat")
    record = sandbox_of(many)
    assert record["complete"] is True
    assert len(record["denials"]) == 20 and record["dropped"] == 5
    assert denials.complete is True and denials.denials == ()
    assert fence_seconds < 0.2, fence_seconds
    assert max(gaps) < 0.15, max(gaps)


@darwin
@pytest.mark.platform
def test_a_monitor_whose_header_never_comes_falls_back_within_two_seconds(layout: Layout, monitor) -> None:
    """S4-c: no `Filtering the log data` header: the call uses the classifier (`stderr`)."""
    monitor(DenialMonitor(("/bin/sleep", "30")))
    work, scope = work_scope(layout)
    started = time.monotonic()
    [result] = asyncio.run(child_bash(layout.t / "s", scope, work, [f"touch {layout.checkout}/x"]))
    elapsed = time.monotonic() - started
    record = sandbox_of(result)
    assert record["source"] == "stderr" and paths(record) == [str(layout.checkout / "x")]
    # test-contract: latency the header wait is bounded at 2 s, then the classifier answers
    assert elapsed < 2 + 1.5, elapsed
    assert "zeta sandbox probably denied 1 write" in result["content"][0]["text"]


@darwin
@pytest.mark.platform
def test_a_dead_monitor_hands_over_to_the_classifier_and_renders_probable(layout: Layout, monitor) -> None:
    """S4-e: the stream prints its header, then dies; later results are `stderr` and "probable"."""
    fake = monitor(DenialMonitor(("/bin/sh", "-c", "echo 'Filtering the log data using x'; exit 0")))
    work, scope = work_scope(layout)
    results = asyncio.run(child_bash(
        layout.t / "s", scope, work, ["sleep 0.3", f"touch {layout.checkout}/x"],
    ))
    assert fake.dead
    record = sandbox_of(results[1])
    assert record["source"] == "stderr" and paths(record) == [str(layout.checkout / "x")]
    folded, opened = _rendered(_event(record))
    assert f"sandbox probable denial · {layout.checkout}/x" in folded
    assert f"sandbox probable denial · {layout.checkout}/x" in opened


@pytest.mark.asyncio
async def test_a_fence_that_is_never_reported_returns_incomplete_within_the_bound(tmp_path: Path, monitor) -> None:
    """S4-d bound: a stream that never reports the fence still returns in 200 ms, `complete: false`."""
    fake = monitor(DenialMonitor(("/bin/sh", "-c", "echo 'Filtering the log data using x'; exec sleep 30")))
    payload = SeatbeltSandbox((SandboxLayer(allow=True, subpaths=(str(tmp_path),)),), str(tmp_path))
    watch = await fake.watch(payload)
    assert watch is not None
    started = time.monotonic()
    denials = await fake.finish(payload, watch)
    # test-contract: latency the fence wait is bounded at 200 ms
    assert time.monotonic() - started < 0.2 + 0.1
    assert denials.complete is False and denials.source == "kernel"


@pytest.mark.asyncio
async def test_a_watch_cancelled_while_the_stream_starts_still_lets_it_stop_when_idle(
    tmp_path: Path, monitor,
) -> None:
    """A spawn cancelled before the stream header arrives must not pin the stream for good."""
    timers: list[tuple[float, object]] = []

    class FakeTimer:
        def __init__(self, seconds: float, callback) -> None:
            self.callback = callback
            timers.append((seconds, self))

        def cancel(self) -> None:
            pass

    fake = monitor(DenialMonitor(("/bin/sh", "-c", "exec sleep 30"), timer=FakeTimer))
    payload = SeatbeltSandbox((SandboxLayer(allow=True, subpaths=(str(tmp_path),)),), str(tmp_path))
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    real_start = fake._start

    def start() -> None:
        real_start()
        loop.call_soon_threadsafe(started.set)

    # test-contract: seam to learn when the stream process exists (it never sends a header)
    fake._start = start
    pending = asyncio.create_task(fake.watch(payload))
    await await_or_fail(started.wait(), what="the log stream to start")
    assert fake.running
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(pending, what="the cancelled watch to end")
    assert [seconds for seconds, _ in timers] == [30], "a cancelled watch left its token; the idle stop never fires"
    await asyncio.to_thread(timers[-1][1].callback)
    assert not fake.running


@darwin
@pytest.mark.platform
def test_the_monitor_stops_when_idle_and_restarts_for_the_next_spawn(layout: Layout, monitor) -> None:
    """S4-j (fake clock): the stream stops 30 s after the last sandboxed command ends, and the
    next sandboxed spawn starts it again and still reports its denial with `complete: true`."""
    timers: list[tuple[float, object]] = []

    class FakeTimer:
        def __init__(self, seconds: float, callback) -> None:
            self.cancelled = False
            timers.append((seconds, self))
            self.callback = callback

        def cancel(self) -> None:
            self.cancelled = True

    fake = monitor(DenialMonitor(timer=FakeTimer))
    work, scope = work_scope(layout)

    async def scenario() -> list[dict]:
        [first] = await child_bash(layout.t / "s1", scope, work, [f"touch {layout.checkout}/x"])
        seconds, timer = timers[-1]
        assert seconds == 30 and not timer.cancelled and fake.running
        await asyncio.to_thread(timer.callback)  # the clock reaches 30 s idle
        assert not fake.running
        [second] = await child_bash(layout.t / "s2", scope, work, [f"touch {layout.checkout}/y"])
        return [first, second]

    first, second = asyncio.run(scenario())
    assert fake.starts == 2
    for result, name in ((first, "x"), (second, "y")):
        record = sandbox_of(result)
        assert record["source"] == "kernel" and record["complete"] is True
        assert paths(record) == [str(layout.checkout / name)]


@darwin
@pytest.mark.platform
@pytest.mark.asyncio
async def test_background_task_denials_reach_the_log_and_task_exited(layout: Layout, monitor) -> None:
    """S4-i: the denial line is in the task log and in `task_exited.output_tail`."""
    work, scope = work_scope(layout)
    exits: list[TaskExitInput] = []

    async def notify_exit(item: TaskExitInput) -> None:
        exits.append(item)

    session = layout.t / "session"
    session.mkdir()
    directory_fd = os.open(session, os.O_RDONLY | os.O_DIRECTORY)
    registry = BackgroundTaskRegistry(
        session_dir=session, directory_fd=directory_fd, notification_sink=notify_exit, write_scope=scope,
    )
    os.close(directory_fd)
    try:
        task_id, _pid = await registry.start(f"touch {layout.checkout}/x; echo done", work)
        await asyncio.wait_for(registry.wait(task_id), hang_guard(30))
        output = await registry.output(task_id)
    finally:
        await registry.close()
    line = f"[zeta sandbox] denied file-write-create {layout.checkout}/x (touch)"
    assert line in output["output"]
    [exited] = exits
    assert line in exited.output_tail
    assert scope.denial_count == 1


def test_root_sessions_get_no_sandbox_record_and_start_no_monitor(layout: Layout, monitor) -> None:
    """Roots are unchanged: no `sandbox` key, no stream."""
    work = layout.t / "fake" / "root"
    work.mkdir()
    [result] = asyncio.run(child_bash(layout.t / "s", None, work, [f"touch {uuid.uuid4().hex}"]))
    assert "sandbox" not in result["structuredContent"]
    assert not sandbox_denials._monitor.running and sandbox_denials._monitor.starts == 0


@darwin
@pytest.mark.platform
@pytest.mark.asyncio
async def test_a_foreground_child_denial_reaches_every_surface(tmp_path: Path, monitor) -> None:
    """S4-f with a real denial: the child's bash result (TUI card, serve tool_end, history rows),
    and the parent's receipt counter (TUI agent card, serve tool_end)."""
    if process_is_sandboxed():
        pytest.skip("nested Seatbelt: the child scope is inherited here (CI covers this)")
    # the running zeta checkout is protected for every child (X1)
    target = Path(__file__).resolve().parents[1] / f"zeta-s4-probe-{uuid.uuid4().hex}"
    call = ToolCall("fg", "agent", {"prompt": "work", "description": "fg child"})
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[call]),
        ScriptedTurn(tool_calls=[ToolCall("cb", "bash", {"command": f"touch {target}"})]),
        ScriptedTurn([TextContent("child done")]),
        ScriptedTurn([TextContent("parent done")]),
    ])
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        events = [event async for event in loop.run_turn("start", origin=MessageOrigin.USER)]
        [end] = [
            event for event in events
            if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_call.name == "agent"
        ]
        receipt = end.tool_result.structured_content["sandbox"]
        assert receipt == {"state": "on", "reason": None, "denials": 1}
        card = StringIO()
        Console(file=card, width=200, color_system=None).print(render_event(end))
        assert "child sandbox: on, 1 denial" in card.getvalue()
        assert _served(end)["sandbox"] == receipt
        child_store = ConversationStore(store.session_dir / "agents", session_id="1")
        try:
            entries = [entry for entry in branch_entries(child_store) if entry.type == "message"]
            [bash] = [
                message.tool_result for entry in entries
                if (message := Message.from_dict(entry.data["message"])).tool_result
            ]
            record = bash.structured_content["sandbox"]
            assert record["source"] == "kernel" and record["complete"] is True
            assert record["denials"] == [
                {"op": "file-write-create", "path": str(target), "process": "touch", "count": 1},
            ]
            rows = [row for entry in entries for row in _history_entry_rows(entry, {}, fidelity=True)]
            [served] = [row["tool_result"] for row in rows if row.get("tool_result")]
            assert served["structured_content"]["sandbox"] == record
        finally:
            child_store.close()
        assert not target.exists()
    finally:
        await loop.close()
        store.close()
