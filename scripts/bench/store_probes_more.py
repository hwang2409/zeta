"""Probes 3-7 for store_probes.py: eviction, turn-start context, child RPCs,
zeta serve, and transcript search / memory prep. See store_probes.py."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import store_probes
from sandbox import STUB_MODEL, STUB_PROVIDER, load1, timed
from store_probes import (
    OPS,
    RESULTS,
    WORKTREE,
    _meta,
    count_ops,
    fractions_for,
    load,
    make_home,
    profile,
    reset_home,
    sample,
    scale,
    summary,
    user_message,
)

from zeta.core.store.eviction_view import eviction_view_items
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.storage_format import advance


def _assistant(text: str) -> Message:
    return Message(MessageRole.ASSISTANT, [TextContent(text)])


def _assembler(opened: Any) -> Any:
    from zeta.core.context import ContextAssembler

    metadata = opened.metadata
    return ContextAssembler(
        opened.store,
        token_budget=metadata.compaction_budget,
        retained_tail=metadata.retained_tail,
        system_prompt=metadata.system_prompt,
    )


# --------------------------------------------------------- 3. eviction events


def marker_stats(conversation: Path) -> dict[str, Any]:
    """Share of transcript bytes held by eviction marker (compaction) rows."""
    with conversation.open("rb") as handle:
        return marker_stats_of(handle)


def marker_stats_of(lines: Any) -> dict[str, Any]:
    markers = marker_bytes = total = 0
    for line in lines:
        total += len(line)
        if b'"compaction"' in line and json.loads(line).get("type") == "compaction":
            markers += 1
            marker_bytes += len(line)
    return {
        "markers": markers,
        "marker_bytes": marker_bytes,
        "transcript_bytes": total,
        "marker_share": round(marker_bytes / total, 4) if total else 0.0,
    }


async def _evict_event(store: Any, assembler: Any, event: int) -> dict[str, Any]:
    """One counted eviction event and what it wrote."""
    seq_before = store.active_branch_head_sequence()
    size_before = store.path.stat().st_size
    markers_before = store.compaction_marker_count()
    with OPS.measure() as ops:
        started = time.perf_counter_ns()
        context = await assembler.assemble_context(
            force=True, bypass_eviction_hysteresis=True
        )
        elapsed = (time.perf_counter_ns() - started) / 1e6
    marker = store.latest_compaction_marker()
    data = marker.data if marker is not None else {}
    floor = data.get("fact_floor")
    branch = await asyncio.to_thread(lambda: tuple(store.stream_rows(store.branch_refs())))
    view = None if marker is None else eviction_view_items(marker, branch)
    bytes_written = store.path.stat().st_size - size_before
    new_marker = store.compaction_marker_count() > markers_before
    # On-disk bytes of the compaction rows this event appended.
    with store.path.open("rb") as handle:
        handle.seek(size_before)
        marker_bytes = marker_stats_of(handle)["marker_bytes"]
    return {
        "event": event + 1,
        "ms_while_counting": round(elapsed, 3),
        "load": load(),
        "rows_written": store.active_branch_head_sequence() - seq_before,
        "bytes_written": bytes_written,
        "new_marker": new_marker,
        "marker_bytes": marker_bytes,
        "marker_share_of_bytes_written": (
            round(marker_bytes / max(1, bytes_written), 4) if new_marker else 0.0
        ),
        "fact_floor_bytes": len(json.dumps(floor)) if floor is not None else 0,
        "view_items": len(view) if view is not None else None,
        "context_messages": len(context.messages),
        "context_tokens": context.token_count,
        "log_rows": len(store.resident_refs()),
        "ops": ops,
    }


def _append_mirrors(store: Any, event: int, count: int) -> None:
    """Append ``count`` root completion mirrors in the shape this build writes."""
    from types import SimpleNamespace

    from zeta.agent.conversation_channel import root_mirror_data
    from zeta.core.checkpoints import ConversationEntry

    lead = SimpleNamespace(session_dir=store.session_dir / "agents" / "1")
    for index in range(count):
        child = f"evict-probe:{event}:{index}"
        full = store._agent_notification_data(
            child, child_session_path=str(lead.session_dir / "agents" / str(index + 1)),
            description="probe child", status="completed", text="probe report " * 200,
            display_only=True, report={"status": "done", "summary": "probe summary " * 150},
        )
        receipt = ConversationEntry(1, f"{event:08d}{index:024d}", None, "main", "notification",
                                    {**full, "display_only": False})
        store.append_agent_notification_if_absent(root_mirror_data(store, full, (lead, receipt)))


def probe_evict(args: argparse.Namespace) -> dict[str, Any]:
    """ContextAssembler.assemble_context(force=True, bypass_eviction_hysteresis=True).

    This is the manual /compact deterministic eviction path. No backend is
    given, so no model is called. Before each event the probe appends 20
    user/assistant pairs of about 2 KB, so every event has new material, and
    ``--mirror-rows`` root completion mirrors (never in the eviction view).
    """
    from zeta.core.session import SessionManager

    home, sid = make_home(1.0)
    conversation = home / "sessions" / sid / "conversation.jsonl"
    markers_before = marker_stats(conversation)
    opened = SessionManager(home).open(sid)
    store = opened.store
    events: list[dict[str, Any]] = []
    filler = "word " * 400
    try:
        assembler = _assembler(opened)

        async def run() -> None:
            store.bind_owner_thread()
            for event in range(args.events):
                for index in range(20):
                    store.append_message(
                        user_message(f"evict probe {event}.{index} {filler}")
                    )
                    store.append_message(_assistant(f"reply {event}.{index} {filler}"))
                _append_mirrors(store, event, args.mirror_rows)
                events.append(await _evict_event(store, assembler, event))
            times = []
            for event in range(args.n):
                for index in range(4):
                    store.append_message(
                        user_message(f"timed {event}.{index} {filler}")
                    )
                    store.append_message(
                        _assistant(f"timed reply {event}.{index} {filler}")
                    )
                started = time.perf_counter_ns()
                await assembler.assemble_context(
                    force=True, bypass_eviction_hysteresis=True
                )
                times.append(((time.perf_counter_ns() - started) / 1e6, load1()))
            events.append({"timed_events_uninstrumented": summary(times)})

        asyncio.run(run())
        store.append_message(user_message("profile " + filler))
        events.append(
            {
                "profile": profile(
                    f"evict-{args.session}",
                    lambda: asyncio.run(
                        assembler.assemble_context(
                            force=True, bypass_eviction_hysteresis=True
                        )
                    ),
                )
            }
        )
    finally:
        store.close()
        reset_home()
    return {
        "function": "ContextAssembler.assemble_context(force=True, bypass_eviction_hysteresis=True)",
        "transcript_markers_before": markers_before,
        "events": events,
    }


# ------------------------------------------------------ 4. turn-start context


def probe_context(args: argparse.Namespace) -> dict[str, Any]:
    """Per-turn prompt build: prepare_context() then assemble()
    (runtime/loop/agent.py:845-866), plus the resume-time memory block refresh
    zeta.runtime.prompt_resume._conservative_context -> projected memory refresh."""

    out: dict[str, Any] = {
        "functions": [
            "ContextAssembler.prepare_context",
            "ContextAssembler.assemble",
            "request: prepare_context + assemble after one untimed append (head move)",
            "zeta.runtime.prompt_resume._conservative_context",
        ]
    }
    for fraction in fractions_for(args):
        out[str(fraction)] = _context_row(args, fraction)
    return out


def _context_row(args: argparse.Namespace, fraction: float) -> dict[str, Any]:
    from zeta.core.session import SessionManager
    from zeta.project_registry import ProjectRegistry
    from zeta.runtime.prompt_resume import _conservative_context

    home, sid = make_home(fraction)
    opened = SessionManager(home).open(sid)
    store = opened.store
    row: dict[str, Any] = {"scale": scale(home, sid)}
    try:
        assembler = _assembler(opened)
        counter = iter(range(10**9))

        def prepare() -> Any:
            return asyncio.run(assembler.prepare_context())

        def assemble() -> Any:
            return asyncio.run(assembler.assemble())

        def request() -> Any:
            async def build() -> Any:
                await assembler.prepare_context()
                return await assembler.assemble()

            return asyncio.run(build())

        def move_head() -> None:
            # Each model request follows a head move; the append is not timed.
            store.append_message(user_message(f"turn {next(counter)}"))

        def memory() -> Any:
            projection = ProjectRegistry(home / "projects").project_context_projection(
                opened.metadata.project_id
            )
            return _conservative_context(
                opened.metadata,
                home=home,
                project_features_enabled=True,
                projection=projection,
            )

        row["prepare_context"], _ = sample(prepare, args.n)
        row["prepare_context_ops"] = count_ops(prepare)
        row["assemble"], messages = sample(assemble, args.n)
        row["assemble_messages"] = len(messages)
        row["assemble_ops"] = count_ops(assemble)
        request()  # steady state: the loaded rows and counts are warm
        times = []
        for _ in range(args.n):
            move_head()
            times.append(timed(request)[1])
        row["request"] = summary(times)
        move_head()
        row["request_ops"] = count_ops(request)
        row["request_message_from_dict"] = row["request_ops"].get("message_from_dict", 0)
        row["memory_refresh"], _ = sample(memory, args.n)
        row["memory_refresh_ops"] = count_ops(memory)
        row["system_prompt_chars"] = len(opened.metadata.system_prompt)
        if fraction == 1.0:
            move_head()
            row["request_profile"] = profile(f"context-request-{args.session}", request)
    finally:
        store.close()
        reset_home(fraction)
    return row


# ---------------------------------------------------------- 5. child RPCs


def probe_children(args: argparse.Namespace) -> dict[str, Any]:
    """zeta.tools.agent._agent_status / _agent_output (the agent_status and
    agent_output tool handlers) and the parent-side spawn writes
    ConversationStore.allocate_agent_index + register_agent_child
    (called by agent/runner.py:run_agent_tool)."""
    from types import SimpleNamespace

    from zeta.core.session import SessionManager
    from zeta.protocol.types import ToolCall
    from zeta.tools.agent import _active_agent_receipts, _agent_output, _agent_status

    home, sid = make_home(1.0)
    opened = SessionManager(home).open(sid)
    store = opened.store
    out: dict[str, Any] = {"scale": scale(home, sid)}
    try:
        registry = SimpleNamespace(session_store=store, max_output_chars=10_000)
        receipts = _active_agent_receipts(store)
        out["active_receipts"] = len(receipts)
        sizes = {
            handle: (path / "conversation.jsonl").stat().st_size
            for handle, path in receipts.items()
            if (path / "conversation.jsonl").exists()
        }
        big = max(sizes, key=sizes.get)
        out["largest_child"] = {"handle": big, "conversation_bytes": sizes[big]}

        def call(handler: Any, arguments: dict[str, Any]) -> Any:
            return asyncio.run(handler(registry, arguments, None))

        first = call(_agent_output, {"handle": big})
        total = first["structuredContent"]["total"]
        out["agent_output_total_chars"] = total
        cases = {
            "agent_status_list": (_agent_status, {}),
            "agent_status_handle": (_agent_status, {"handle": big}),
            "agent_output_first": (_agent_output, {"handle": big}),
            "agent_output_last": (
                _agent_output,
                {"handle": big, "offset": max(0, total - 5000)},
            ),
        }
        for name, (handler, arguments) in cases.items():
            out[name], result = sample(
                lambda h=handler, a=arguments: call(h, a), args.n
            )
            out[name + "_ops"] = count_ops(lambda h=handler, a=arguments: call(h, a))
            out[name + "_response_bytes"] = len(json.dumps(result))
        out["agent_status_list_profile"] = profile(
            f"agent-status-{args.session}", lambda: call(_agent_status, {})
        )
        out["agent_output_profile"] = profile(
            f"agent-output-{args.session}", lambda: call(_agent_output, {"handle": big})
        )
        state = store.session_dir / "session_state.json"
        out["session_state_bytes"] = state.stat().st_size

        def spawn_parent_side() -> None:
            index = store.allocate_agent_index()
            store.register_agent_child(
                ToolCall(
                    f"probe-{index}", "agent", {"prompt": "x", "description": "probe"}
                ),
                child_session_path=str(store.session_dir / "agents" / str(index)),
                description="probe",
                child_instance_id=f"{sid}:{index}",
            )

        out["spawn_parent_side"], _ = sample(spawn_parent_side, args.n)
        out["spawn_parent_side_ops"] = count_ops(spawn_parent_side)
        out["session_state_bytes_after"] = state.stat().st_size
    finally:
        store.close()
        reset_home()
    return out


# ------------------------------------------------------------- 6. zeta serve


FRAME_TIMEOUT = 120  # seconds to wait for one serve frame


class Client:
    def __init__(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.reader, self.writer, self.ident = reader, writer, 0
        self.retries = 0

    async def request(
        self, method: str, params: dict[str, Any]
    ) -> tuple[dict[str, Any], float, int]:
        self.ident += 1
        ident = self.ident
        started = time.perf_counter_ns()
        frame_out = {"jsonrpc": "2.0", "id": ident, "method": method, "params": params}
        self.writer.write((json.dumps(frame_out) + "\n").encode())
        await self.writer.drain()
        while True:
            # A stalled serve fails the probe instead of hanging it.
            line = await asyncio.wait_for(self.reader.readline(), FRAME_TIMEOUT)
            if not line:
                raise RuntimeError("serve closed the connection")
            frame = json.loads(line)
            if frame.get("id") == ident:
                elapsed = (time.perf_counter_ns() - started) / 1e6
                if "error" in frame:
                    raise RuntimeError(f"{method}: {frame['error']}")
                return frame["result"], elapsed, len(line)


FEATURES = [
    "session_history_fidelity",
    "session_history_backward",
    "approval_reconnect",
    "served_turn_end",
]


async def connect(socket: Path) -> Client:
    """Connect and say hello. A controller that just disconnected can still be
    registered for a moment; retry that refusal (counted in Client.retries)."""
    retries = 0
    while True:
        reader, writer = await asyncio.open_unix_connection(
            str(socket), limit=8 * 1024 * 1024
        )
        client = Client(reader, writer)
        try:
            await client.request(
                "hello", {"protocol_version": "1.2", "features": FEATURES}
            )
        except RuntimeError as exc:
            writer.close()
            if "already connected" not in str(exc) or retries >= 500:
                raise
            retries += 1
            await asyncio.sleep(0.01)
            continue
        client.retries = retries
        return client


async def serve_session(socket: Path, sid: str, n: int) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def record(name: str, elapsed: float, size: int, **extra: Any) -> None:
        item = out.setdefault(name, {"times": [], "frames": []})
        item["times"].append((elapsed, load1()))
        item["frames"].append(size)
        item.update(extra)

    client = await connect(socket)
    _, elapsed, size = await client.request("resume", {"session_id": sid})
    record("resume", elapsed, size)
    for _ in range(n):
        _, elapsed, size = await client.request("status", {})
        record("status", elapsed, size)
    pages: list[tuple[int, int]] = []
    offset: int | None = 0
    walk_started = time.perf_counter_ns()
    while offset is not None:
        result, _, _ = await client.request(
            "session_history", {"session_id": sid, "offset": offset}
        )
        pages.append((offset, len(result["messages"])))
        offset = result.get("next_offset")
    out["forward_walk"] = {
        "pages": len(pages),
        "ms_total": round((time.perf_counter_ns() - walk_started) / 1e6, 3),
        "messages_per_page_head": [count for _, count in pages[:4]],
        "messages_per_page_tail": [count for _, count in pages[-3:]],
    }
    picks = {
        "first": pages[0][0],
        "middle": pages[len(pages) // 2][0],
        "last": pages[-1][0],
    }
    for name, start in picks.items():
        for _ in range(n):
            result, elapsed, size = await client.request(
                "session_history", {"session_id": sid, "offset": start}
            )
            record(
                f"history_forward_{name}",
                elapsed,
                size,
                offset=start,
                messages=len(result["messages"]),
            )
    for _ in range(n):
        result, elapsed, size = await client.request(
            "session_history", {"session_id": sid, "before": None}
        )
        record(
            "history_backward_first", elapsed, size, messages=len(result["messages"])
        )
    validator = result.get("history_validator")
    before = result.get("next_before")
    for _ in range(n):
        if before is None:
            break
        page, elapsed, size = await client.request(
            "session_history",
            {"session_id": sid, "before": before, "history_validator": validator},
        )
        record("history_backward_next", elapsed, size, messages=len(page["messages"]))
        before = page.get("next_before")
    client.writer.close()
    await client.writer.wait_closed()
    cursor = picks["last"]
    for _ in range(n):
        started = time.perf_counter_ns()
        again = await connect(socket)
        await again.request("status", {})
        _, _, size = await again.request(
            "session_history", {"session_id": sid, "offset": cursor}
        )
        record(
            "reconnect_hello_status_history",
            (time.perf_counter_ns() - started) / 1e6,
            size,
            cursor=cursor,
            hello_retries_last=again.retries,
        )
        again.writer.close()
        await again.writer.wait_closed()
    for item in out.values():
        if "times" in item:
            item.update(summary(item.pop("times")))
            item["frame_bytes_p50"] = int(statistics.median(item.pop("frames")))
    return out


def probe_serve(args: argparse.Namespace) -> dict[str, Any]:
    """Real `python -m zeta serve` subprocess for timings; an in-process
    ZetaServer over the same socket protocol for op counts per request.
    `--child-history` runs probe_child_history instead."""
    if args.child_history:
        return probe_child_history(args)
    home, sid = make_home(1.0)
    session_cwd = _meta(home / "sessions" / sid)["cwd"]
    out: dict[str, Any] = {"scale": scale(home, sid)}
    box = store_probes.BOX
    assert box is not None and box.stub is not None
    socket = box.root / "serve.sock"
    env = box.env(home, PYTHONPATH=f"{box.site}{os.pathsep}{WORKTREE / 'src'}")
    seen = len(box.stub.requests)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"serve-stderr-{args.session}.log", "w") as stderr:
        process = box.spawn(
            [
                sys.executable,
                "-c",
                # The `zeta` console script entry point (zeta.cli.main:main).
                "import sys; from zeta.cli.main import main; sys.exit(main())",
                "serve",
                "--socket",
                str(socket),
                "--provider",
                STUB_PROVIDER,
                "--model",
                STUB_MODEL,
                "--no-auto-memory",
                "--approval-reconnect-grace",
                "0",
            ],
            env=env,
            # The launch directory sets the read scope: the session's own project.
            cwd=session_cwd,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )
        try:
            deadline = time.monotonic() + 90
            while not socket.exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("serve did not start; see serve-stderr log")
                time.sleep(0.05)
            out["subprocess"] = asyncio.run(serve_session(socket, sid, args.n))
            out["subprocess_env"] = "PYTHONPATH=" + env["PYTHONPATH"]
        finally:
            try:
                box.stop(process)
            finally:
                socket.unlink(missing_ok=True)
    # Requests a resume-started wake turn sent to the stub (never a real provider).
    out["subprocess_stub_requests"] = len(box.stub.requests) - seen

    from zeta.server import ZetaServer
    from zeta.server.handlers import history_projection

    async def in_process() -> dict[str, Any]:
        server = await asyncio.to_thread(
            lambda: ZetaServer(
                home=home,
                cwd=session_cwd,
                socket_path=socket,
                provider=STUB_PROVIDER,
                model=STUB_MODEL,
                auto_memory=False,
                approval_reconnect_grace=0,
            )
        )
        result: dict[str, Any] = {}
        try:
            await server.start()
            client = await connect(socket)
            with OPS.measure() as ops:
                await client.request("resume", {"session_id": sid})
            result["resume_ops"] = ops
            store = server.controllers.attached().runtime.opened.store
            for name, params in (
                ("history_forward_first_cold", {"session_id": sid, "offset": 0}),
                ("history_forward_first_cached", {"session_id": sid, "offset": 0}),
                ("history_backward_first", {"session_id": sid, "before": None}),
            ):
                with OPS.measure() as ops:
                    await client.request("session_history", params)
                result[name + "_ops"] = ops
            store.append_message(user_message("serve probe append"))
            with OPS.measure() as ops:
                started = time.perf_counter_ns()
                await client.request(
                    "session_history", {"session_id": sid, "before": None}
                )
                ops["ms_while_counting"] = round(
                    (time.perf_counter_ns() - started) / 1e6, 3
                )
            result["history_after_one_append_ops"] = ops
            with OPS.measure() as ops:
                await client.request("status", {})
            result["status_ops"] = ops
            client.writer.close()
            store.append_message(user_message("profile append"))
            result["history_projection_profile"] = profile(
                f"serve-history-projection-{args.session}",
                lambda: history_projection.history_projection(
                    store, fidelity=True, served_turn_end=True
                ),
            )
        finally:
            try:
                await server.close()
            finally:
                socket.unlink(missing_ok=True)
        return result

    out["in_process_ops"] = asyncio.run(in_process())
    reset_home()
    return out


# ------------------------------------- 6b. serve child_run_history readers


async def connect_observer(socket: Path) -> Client:
    reader, writer = await asyncio.open_unix_connection(
        str(socket), limit=8 * 1024 * 1024
    )
    client = Client(reader, writer)
    await client.request(
        "hello",
        {
            "protocol_version": "1.2",
            "features": [*FEATURES, "child_run_history", "serve_observers"],
            "role": "observer",
        },
    )
    return client


def _two_largest_children(session: Path, sid: str) -> list[dict[str, Any]]:
    agents = session / "agents"
    sizes = {
        child.name: (child / "conversation.jsonl").stat().st_size
        for child in (agents.iterdir() if agents.is_dir() else ())
        if child.name.isdigit() and (child / "conversation.jsonl").is_file()
    }
    if len(sizes) < 2:
        raise SystemExit("--child-history needs two children: replay with --with-children")
    picks = sorted(sizes, key=sizes.__getitem__, reverse=True)[:2]
    return [{"run_id": f"{sid}:{name}", "conversation_bytes": sizes[name]} for name in picks]


def probe_child_history(args: argparse.Namespace) -> dict[str, Any]:
    """child_run_history newest-page reads through an in-process ZetaServer
    (ConnectionRegistry.read_child_run_history). Each phase reports per-page
    ms and how many child stores the server opened (read-only
    ConversationStore constructions under agents/):

    - same_child: one observer reads child A n times;
    - alternating: one observer reads A, B, A, B, ... (2n reads);
    - concurrent: two observers read A and B at the same time (n each).
    """
    from zeta.core.store import ConversationStore
    from zeta.server import ZetaServer

    home, sid = make_home(1.0)
    session_cwd = _meta(home / "sessions" / sid)["cwd"]
    children = _two_largest_children(home / "sessions" / sid, sid)
    first, second = (child["run_id"] for child in children)
    out: dict[str, Any] = {"scale": scale(home, sid), "children": children}
    box = store_probes.BOX
    assert box is not None
    socket = box.root / "serve.sock"
    opens: Counter[str] = Counter()
    phase = ["resume"]
    original_init = ConversationStore.__init__

    def counting_init(self: Any, directory: Any, *rest: Any, **kwargs: Any) -> None:
        if kwargs.get("_observer_snapshot") and "agents" in Path(directory).parts:
            opens[phase[0]] += 1
        original_init(self, directory, *rest, **kwargs)

    async def read(client: Client, run_id: str) -> tuple[float, float]:
        _, elapsed, _ = await client.request(
            "child_run_history", {"session_id": sid, "run_id": run_id}
        )
        return elapsed, load1()

    async def reads(client: Client, run_ids: list[str]) -> list[tuple[float, float]]:
        return [await read(client, run_id) for run_id in run_ids]

    async def run() -> dict[str, Any]:
        server = await asyncio.to_thread(
            lambda: ZetaServer(
                home=home,
                cwd=session_cwd,
                socket_path=socket,
                provider=STUB_PROVIDER,
                model=STUB_MODEL,
                auto_memory=False,
                approval_reconnect_grace=0,
            )
        )
        result: dict[str, Any] = {}
        try:
            await server.start()
            controller = await connect(socket)
            await controller.request("resume", {"session_id": sid})
            one, two = await connect_observer(socket), await connect_observer(socket)
            phase[0] = "same_child"
            times = await reads(one, [first] * args.n)
            result["same_child"] = summary(times)
            phase[0] = "alternating"
            times = await reads(one, [first, second] * args.n)
            result["alternating"] = summary(times)
            phase[0] = "concurrent"
            started = time.perf_counter_ns()
            times_a, times_b = await asyncio.gather(
                reads(one, [first] * args.n), reads(two, [second] * args.n)
            )
            result["concurrent"] = {
                "wall_ms": round((time.perf_counter_ns() - started) / 1e6, 3),
                "reader_a": summary(times_a),
                "reader_b": summary(times_b),
            }
            for client in (one, two, controller):
                client.writer.close()
        finally:
            try:
                await server.close()
            finally:
                socket.unlink(missing_ok=True)
        for name in ("same_child", "alternating", "concurrent"):
            result[name]["child_store_opens"] = opens[name]
        return result

    ConversationStore.__init__ = counting_init
    try:
        out["in_process"] = asyncio.run(run())
    finally:
        ConversationStore.__init__ = original_init
        reset_home()
    return out


# ---------------------------------------------- 7. search and memory prep


def probe_search(args: argparse.Namespace) -> dict[str, Any]:
    """TranscriptIndex.search / .append (transcript_search/index.py) and the
    memory reconcile prep: AutoMemoryReconciler._transcript_state,
    _transcript_chunk, ProjectRegistry._entry_memory_state, and
    entry_reconciler._prepare_request. The invoke (provider) is never called."""
    from datetime import UTC, datetime

    from zeta.memory.auto import AutoMemoryReconciler
    from zeta.memory.entry_reconciler import _prepare_request
    from zeta.memory.reconciler import Transcript
    from zeta.project_registry import ProjectRegistry
    from zeta.transcript_search.index import TranscriptIndex, TranscriptSource

    home, sid = make_home(1.0)
    session_dir = home / "sessions" / sid
    project_id = _meta(session_dir)["project_id"]
    project_dir = home / "projects" / project_id
    out: dict[str, Any] = {"scale": scale(home, sid), "project_id": project_id}
    index = TranscriptIndex(project_dir, project_id)
    source = TranscriptSource(sid, session_dir, project_id)
    # A retained project index can contain unrelated sessions.
    index.rebuild([source])
    out["index_bytes"] = index.path.stat().st_size
    for query in (
        "eviction marker",
        "merge lock",
        "serve resume history",
        "flaky test macos",
    ):
        out[f"search[{query}]"], hits = sample(
            lambda q=query: index.search(q, limit=10), args.n
        )
        out[f"search[{query}]"]["hits"] = len(hits)
    out["search_ops"] = count_ops(lambda: index.search("eviction marker", limit=10))
    started = time.perf_counter_ns()
    with OPS.measure() as ops:
        status = index.append(source)
    out["index_append_first"] = {
        "ms_while_counting": round((time.perf_counter_ns() - started) / 1e6, 3),
        "ops": ops,
        "status": str(status)[:300],
    }
    out["index_append_steady"], _ = sample(lambda: index.append(source), args.n)
    out["index_append_steady_ops"] = count_ops(lambda: index.append(source))

    registry = ProjectRegistry(home / "projects")

    async def stub_invoke(
        prompt: str,
    ) -> str:  # the provider boundary; never awaited here
        raise RuntimeError("provider stub")

    reconciler = AutoMemoryReconciler(
        registry=registry,
        project_id=project_id,
        session_id=sid,
        session_dir=session_dir,
        invoke=stub_invoke,
    )
    out["last_reconciled_seq"] = reconciler.last_reconciled_seq

    def cold_state() -> Any:
        reconciler._transcript_cursor = None
        return reconciler._transcript_state()

    out["transcript_state_cold"], state = sample(cold_state, args.n)
    out["transcript_state_cold_ops"] = count_ops(cold_state)
    out["transcript_state_warm"], _ = sample(reconciler._transcript_state, args.n)
    out["transcript_state_warm_ops"] = count_ops(reconciler._transcript_state)
    latest = state[0]
    start = max(1, min(reconciler.last_reconciled_seq + 1, latest))
    out["chunk_range"] = [start, latest]
    out["transcript_chunk"], chunk = sample(
        lambda: reconciler._transcript_chunk(start, latest), args.n
    )
    out["transcript_chunk_ops"] = count_ops(
        lambda: reconciler._transcript_chunk(start, latest)
    )
    out["chunk_rows"] = len(chunk[0])
    reconciler._transcript_cursor = None
    out["transcript_chunk_no_cursor_ops"] = count_ops(
        lambda: reconciler._transcript_chunk(start, latest)
    )
    try:
        out["memory_state"], snapshot = sample(
            lambda: registry._entry_memory_state(project_id), args.n
        )
        out["memory_state_ops"] = count_ops(
            lambda: registry._entry_memory_state(project_id)
        )
        rows = chunk[0] or [{"seq": latest, "type": "message"}]
        transcript = Transcript(sid, tuple(rows))
        today = datetime.now(UTC).date()
        out["prepare_request"], request = sample(
            lambda: _prepare_request(transcript, snapshot.state, as_of=today), args.n
        )
        out["prompt_bytes"] = len(request.prompt.encode())
        out["prepare_request_profile"] = profile(
            f"memory-prepare-request-{args.session}",
            lambda: _prepare_request(transcript, snapshot.state, as_of=today),
        )
        out["transcript_state_cold_profile"] = profile(
            f"memory-transcript-state-cold-{args.session}", cold_state
        )
    except Exception as exc:  # noqa: BLE001 - report the failure instead of hiding it
        out["memory_prep_error"] = repr(exc)[:400]
    return out


# ------------------------------------------- 8. approval appends (ZETA-437)


APPROVAL_COUNTS = (50, 100, 200)


def _approval_pair(store: Any, index: int) -> tuple[Callable[[], Any], ...]:
    """The three appends of one approved tool call: request, resolution, result."""
    from zeta.protocol.types import ToolCall, ToolResult, ToolUseContent

    call = ToolCall(f"approval-{index}", "bash", {"command": f"echo {index}"})
    result = ToolResult(call.id, str(index))
    return (
        lambda: store.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
            [(call.id, call)],
        ),
        lambda: store.append_approval_resolution(call.id, "allow"),
        lambda: store.append_message(
            Message(MessageRole.TOOL_RESULT, [TextContent(result.content)], tool_result=result)
        ),
    )


def probe_approvals(args: argparse.Namespace) -> dict[str, Any]:
    """ConversationStore.append_message_with_approval_requests,
    append_approval_resolution, and the tool-result append_message, for N
    approved tool calls on a new synthetic store per N (no session copy).
    Reports per-append ms for the first and last 10 pairs and the op counts
    of pair N+1."""
    from zeta.core.session import SessionManager

    box = store_probes.BOX
    assert box is not None
    out: dict[str, Any] = {"counts": list(APPROVAL_COUNTS)}
    names = ("request", "resolution", "tool_result")
    for count in APPROVAL_COUNTS:
        home = box.root / f"approvals-{count}"
        home.mkdir(mode=0o700)
        advance(home, expected_epoch=0)
        box.use_home(home)
        opened = SessionManager(home).create(
            provider=STUB_PROVIDER, model=STUB_MODEL, cwd=WORKTREE, auto_project=False
        )
        store = opened.store

        try:
            times: dict[str, list[tuple[float, float]]] = {name: [] for name in names}
            for index in range(count):
                for name, step in zip(names, _approval_pair(store, index), strict=True):
                    times[name].append(timed(step)[1])
            row: dict[str, Any] = {}
            for name in names:
                row[f"{name}_first10"] = summary(times[name][:10])
                row[f"{name}_last10"] = summary(times[name][-10:])
            for name, step in zip(names, _approval_pair(store, count), strict=True):
                row[f"{name}_ops_at_n"] = count_ops(step)
            out[str(count)] = row
        finally:
            store.close()
            shutil.rmtree(home)
    return out


MORE_PROBES: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "approvals": probe_approvals,
    "evict": probe_evict,
    "context": probe_context,
    "children": probe_children,
    "serve": probe_serve,
    "search": probe_search,
}
