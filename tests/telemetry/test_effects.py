"""Public effect capture, strict projection, and local tool parity."""

from __future__ import annotations

import asyncio
import json
import socket
import sqlite3
from contextlib import closing
from dataclasses import replace
from typing import get_args

import pytest

from tests.support.owned import hang_guard
from tests.telemetry.test_capture_v2 import (
    _capture_env,
    _hold_output_slots,
)
from zeta.models.catalog import ModelUnavailable
from zeta.protocol.types import ToolCall
from zeta.skills import SkillCatalog
from zeta.telemetry import effects as e
from zeta.telemetry.attempt_output import _WRITER, drain_capture
from zeta.telemetry.capture_client import (
    FrameType,
    SeriesJoin,
    encode_frame,
    recv_frame,
)
from zeta.telemetry.final_body import (
    begin_current_effect,
    current_effect_link,
    current_tool_recorder,
    tool_observation_scope,
)
from zeta.telemetry.owner import owner_to_wire
from zeta.telemetry.receiver import reader
from zeta.telemetry.receiver.paths import database_path
from zeta.telemetry.recorder import Activity
from zeta.tools import ToolRegistry

pytestmark = pytest.mark.platform
LINK = e.EffectLink("activity_1", "call_1")
PROCESS = e.ProcessEffectSpec("process", "execute", "shell", e.NormalizedPath("cwd", ()), ("HOME",), False)
FILE = e.FileEffectSpec("file", "edit", e.NormalizedPath("home", ("file.txt",)), "atomic_replace", 1, 2, 4)
NETWORK = e.NetworkEffectSpec("network", "request", "GET", e.RedactedUrl("https", "example.test", "default", (), ()), 0, 0, False)
MCP = e.ExternalToolEffectSpec("external_tool", "mcp_call", "server", "tool", 1, "submitted")
CHILD_REFUSED = e.ChildAdmissionRefusalSpec("child", "spawn", "admission_refusal", "invalid_prompt")
CHILD = e.ChildSubmittedSpawnSpec("child", "spawn", "submitted_spawn", "preset", True, "model", None, 1)
STORE = e.StoreEffectSpec("store", "mutation", "append_message")
CASES = (
    (PROCESS, (e.ProcessStarted(42),), e.ProcessSuccess("success", 0, 20)),
    (PROCESS, (), e.ProcessFailed("failed", "spawn", None, None, False, 20)),
    (PROCESS, (e.ProcessStarted(42),), e.ProcessCancelled("cancelled", None, 15, 20)),
    (FILE, (), e.FileSuccess("success", "durable")),
    (FILE, (), e.FileFailed("failed", "concurrent_change")),
    (FILE, (), e.FileCancelled("cancelled")),
    (FILE, (), e.FilePartial("partial", "published_not_durable")),
    (NETWORK, (), e.NetworkFailed("failed", "connect", None, 0, 0, 20)),
    (NETWORK, (e.NetworkResponseObserved(302, True),), e.NetworkSuccess("success", 302, 0, 0, 20)),
    (NETWORK, (e.NetworkResponseObserved(200, False), e.NetworkBodyObserved(4, 6)), e.NetworkCancelled("cancelled", 200, 4, 6, 20)),
    (NETWORK, (e.NetworkResponseObserved(200, False), e.NetworkBodyObserved(4, 6)), e.NetworkPartial("partial", "response_safety_ceiling", 200, 4, 6, 20)),
    (MCP, (), e.ExternalToolSuccess("success")),
    (replace(MCP, request_disposition="refused"), (), e.ExternalToolRefused("refused", "unavailable")),
    (MCP, (), e.ExternalToolFailed("failed", "error_result")),
    (MCP, (), e.ExternalToolCancelled("cancelled")),
    (CHILD_REFUSED, (), e.ChildAdmissionRefused("refused", "invalid_prompt")),
    (CHILD, (), e.ChildSpawnFailed("failed", "failed", "setup")),
    (CHILD, (e.ChildAllocated("child-1"),), e.ChildSpawnCancelled("cancelled", "cancelled")),
    (CHILD, (e.ChildAllocated("child-1"), e.ChildStarted("running")), e.ChildSpawnSuccess("success", "running")),
    (CHILD, (e.ChildAllocated("child-1"), e.ChildStarted("running")), e.ChildSpawnPartial("partial", "child_committed_setup_incomplete", "running")),
    (STORE, (), e.StoreCommitted("success", 1, 2, 1, False)),
    (STORE, (), e.StoreNoCommitFailed("failed", "generation_conflict")),
    (STORE, (), e.StoreCancelledBeforeSubmission("cancelled")),
)


def decoded(node):
    if isinstance(node, list):
        tag, items = node
        if tag == "o":
            return {key: decoded(value) for _, key, value in items}
        return [decoded(value) for value in items]
    return node


def series(env):
    _WRITER.submit(lambda: None).result(hang_guard())
    with closing(sqlite3.connect(database_path(env.home))) as database:
        ids = database.execute("SELECT group_id FROM content_observations WHERE kind='attempt_output' AND ordinal=0 ORDER BY created_ns").fetchall()
    return {key: reader.completed_attempt_output(env.home, env.owner, key) for (key,) in ids}


def payloads(result):
    assert result.status == "available", result
    return [decoded(record)["value"] for record in result.content.records]


def test_round_trip_closed_effect_vocabulary(tmp_path):
    assert {type(spec) for spec, _, _ in CASES} == set(get_args(e.EffectSpec))
    assert {type(fact) for _, progress, _ in CASES for fact in progress} == set(get_args(e.EffectProgressFacts))
    assert {type(facts) for _, _, facts in CASES} == set(get_args(e.EffectTerminalFacts))
    from dataclasses import asdict

    with _capture_env(tmp_path, use_default_socket=True) as env:
        for spec, progress, terminal in CASES:
            handle = env.recorder.begin_effect(spec, link=LINK)
            for fact in progress:
                handle.observe(fact)
            handle.finish(terminal)
            handle.finish(terminal)
            _WRITER.submit(lambda: None).result(hang_guard())
        outputs = series(env)
        assert len(outputs) == len(CASES)
        for (group, result), (spec, progress, terminal) in zip(outputs.items(), CASES, strict=True):
            assert group.startswith("effect_") and len(group) == 31
            assert result.content.terminal == terminal.terminal
            rows = [decoded(record) for record in result.content.records]
            assert [row["disposition"] for row in rows] == ["open", *["observed"] * len(progress), "terminal_facts"]
            assert [row["record_ordinal"] for row in rows] == list(range(len(rows)))
            for value, facts in zip(payloads(result), (spec, *progress, terminal), strict=True):
                expected_facts = json.loads(json.dumps(asdict(facts)))
                assert value == {"activity": "effect", "effect_schema": 1, "kind": spec.kind,
                                 "operation": spec.operation, "link": asdict(LINK), "facts": expected_facts}


def test_effect_noops_and_invalid_transitions(tmp_path):
    assert current_effect_link() is None
    assert current_tool_recorder() is None
    begin_current_effect(FILE).finish(e.FileSuccess("success", "durable"))
    with _capture_env(tmp_path, use_default_socket=True) as env:
        with tool_observation_scope(env.recorder, LINK.tool_activity_id, LINK.tool_call_id):
            assert current_effect_link() == LINK
            assert current_tool_recorder() is env.recorder
            with tool_observation_scope(None, None, "ignored"):
                assert current_effect_link() is None
            assert current_effect_link() == LINK
            for spec in (replace(FILE, kind="unknown"), replace(FILE, operation="write"),
                         replace(FILE, bytes_after=True), replace(FILE, replacement_count=0),
                         replace(FILE, path=e.NormalizedPath("cwd", ("..",))), object()):
                begin_current_effect(spec).finish(e.FileSuccess("success", "durable"))
            with _hold_output_slots(env, "active"):
                begin_current_effect(FILE).finish(e.FileSuccess("success", "durable"))
            # Invalid specs open nothing; the effect refused at the active limit leaves a receipt.
            assert drain_capture(hang_guard())  # The receipt goes on the receipt lane, not the writer.
            [refused] = [result for group, result in series(env).items() if group.startswith("effect_")]
            assert refused == ("unavailable", "output_active_limit")
            for facts in ((e.NetworkBodyObserved(1, 1),),
                          (e.NetworkResponseObserved(200, False), e.NetworkResponseObserved(200, False)),
                          (e.NetworkResponseObserved(True, False),)):
                handle = begin_current_effect(NETWORK)
                for fact in facts:
                    handle.observe(fact)
                handle.finish(e.NetworkFailed("failed", "request", None, 0, 0, 1))
                _WRITER.submit(lambda: None).result(hang_guard())
            for spec, fact in ((FILE, e.ProcessSuccess("success", 0, 1)),
                               (CHILD_REFUSED, e.ChildAdmissionRefused("refused", "mcp_setup")),
                               (MCP, e.ExternalToolRefused("refused", "unavailable"))):
                begin_current_effect(spec).finish(fact)
            good = begin_current_effect(FILE)
            good.finish(e.FileSuccess("success", "durable"))
            good.finish(e.FileCancelled("cancelled"))
            good.observe(e.ProcessStarted(42))
        assert current_effect_link() is None
        assert current_tool_recorder() is None
        from zeta.telemetry import final_body

        assert not hasattr(final_body, "tool_recorder_scope")
        assert not hasattr(final_body, "_TOOL_RECORDER")
        results = [result for key, result in series(env).items() if key.startswith("effect_")]
        assert [result.content for result in results if result.content == "content_invalid"] == ["content_invalid"] * 3
        [available] = [result for result in results if result.status == "available"]
        assert available.content.terminal == "success"


def send_batch(env, group, terminal, rows, *, ordinal=0):
    import os

    series = {"kind": "effect", "tool_activity_id": LINK.tool_activity_id} if group.startswith("effect_") else {"kind": "provider_attempt"}
    header = {**owner_to_wire(env.owner), "attempt_id": group, "terminal": terminal,
              "pid": os.getpid(), "birth": [], "ordinal": ordinal, "series": series}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(hang_guard())
        conn.connect(str(env.socket_path))
        conn.sendall(encode_frame(FrameType.OUTPUT_BATCH, json.dumps(header).encode() + b"\n" + json.dumps(rows).encode()))
        return recv_frame(conn)[0]


def test_effect_receiver_rejects_bad_wire_and_projection(tmp_path):
    from dataclasses import asdict

    with _capture_env(tmp_path, use_default_socket=True) as env:
        assert send_batch(env, "wire", "partial", []) is FrameType.COMPLETE
        for terminal in ("process_lost", "bogus"):
            assert send_batch(env, "wire-rejected", terminal, []) is FrameType.REFUSE
        group = "effect_" + "0" * 24
        value = {"activity": "effect", "effect_schema": 1, "kind": "file", "operation": "edit",
                 "link": asdict(LINK), "facts": asdict(FILE)}
        row = {"disposition": "open", "record_ordinal": 0, "observed_ns": 1, "value": value}
        for changes in ({"unknown": 1}, {"kind": "unlisted"}, {"operation": "read"}, {"effect_schema": True},
                        {"link": {**asdict(LINK), "extra": True}}, {"link": {"tool_activity_id": "activity"}},
                        {"link": {**asdict(LINK), "tool_call_id": "x" * 513}},
                        {"facts": {**asdict(FILE), "bytes_before": True}},
                        {"facts": {**asdict(FILE), "publication": "overwrite"}}):
            assert send_batch(env, group, "success", [{**row, "value": {**value, **changes}}]) is FrameType.REFUSE
        assert send_batch(env, group, None, [row]) is FrameType.COMPLETE
        # A structurally valid terminal cannot complete a series with the wrong immutable link.
        wrong_link = {**asdict(LINK), "tool_call_id": "different"}
        assert send_batch(env, group, "success", [{**row, "disposition": "terminal_facts", "record_ordinal": 1,
            "value": {**value, "link": wrong_link, "facts": asdict(e.FileSuccess("success", "durable"))}}], ordinal=1) is FrameType.COMPLETE
        assert reader.completed_attempt_output(env.home, env.owner, group) == ("unavailable", "content_invalid")


@pytest.mark.asyncio
# Only the timeout case sets a short timeout; a short timeout on the others races process startup.
@pytest.mark.parametrize(("command", "timeout", "terminal", "fact"), [
    ("printf marker", None, "success", ("exit_code", 0)), ("exit 3", None, "failed", ("exit_code", 3)),
    ("sleep 5", 0.15, "failed", ("failure", "timeout")),
])
async def test_real_bash_effect_preserves_tool_result(tmp_path, command, timeout, terminal, fact):
    with _capture_env(tmp_path, use_default_socket=True) as env:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        try:
            call = ToolCall("bash-check", "bash", {"command": command} | ({} if timeout is None else {"timeout": timeout}))
            expected = await registry.execute(call)
            with Activity(env.recorder, SeriesJoin("native_tool"), {"name": call.name}) as activity:
                with tool_observation_scope(env.recorder, activity.id, call.id):
                    result = await registry.execute(call)
                activity.tool_result(result)
            assert result == expected
            outputs = await asyncio.to_thread(series, env)
            assert len(outputs) == 2
            [effect] = [value for key, value in outputs.items() if key.startswith("effect_")]
            opened, observed, sealed = payloads(effect)
            assert sealed["facts"]["terminal"] == terminal
            assert sealed["facts"][fact[0]] == fact[1]
            assert observed["facts"]["pid"] > 0
            assert opened["link"] == {"tool_activity_id": activity.id, "tool_call_id": call.id}
            assert command not in str(payloads(effect))
        finally:
            await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("matched", [True, False])
async def test_real_edit_effect_only_opens_at_publication(tmp_path, matched):
    with _capture_env(tmp_path, use_default_socket=True) as env:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        target = tmp_path / "target.txt"
        target.write_text("original")
        call = ToolCall("edit-check", "edit", {"path": target.name, "old_string": "original" if matched else "absent", "new_string": "new"})
        try:
            expected = await registry.execute(call)
            target.write_text("original")
            with tool_observation_scope(env.recorder, LINK.tool_activity_id, call.id):
                assert await registry.execute(call) == expected
            outputs = await asyncio.to_thread(series, env)
            assert len(outputs) == int(matched)
            if matched:
                opened, sealed = payloads(next(iter(outputs.values())))
                assert opened["facts"] == {"kind": "file", "operation": "edit", "path": {"anchor": "cwd", "segments": [target.name]},
                                           "publication": "atomic_replace", "replacement_count": 1, "bytes_before": 8, "bytes_after": 3}
                assert sealed["facts"] == {"terminal": "success", "durability": "durable"}
            assert target.read_text() == ("new" if matched else "original")
        finally:
            await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["redirect", "http_status", "ceiling", "cancel"])
async def test_real_fetch_effect_per_stream(tmp_path, monkeypatch, mode):
    import httpx

    from tests.support.owned import await_or_fail
    from zeta.tools import fetch as fetch_tool

    reached = asyncio.Event()
    release = asyncio.Event()
    requests = []

    class PausedBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"one"
            reached.set()
            await await_or_fail(release.wait(), what="response release")

    async def handler(request):
        requests.append((request.url.host, request.url.path))
        if mode == "redirect" and request.url.host == "192.0.2.1":
            raise httpx.ConnectError("refused")
        if mode == "redirect" and request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/done?next=redirect-query-secret"})
        if mode == "http_status":
            return httpx.Response(418, content=b"not recorded")
        if mode == "cancel":
            return httpx.Response(200, stream=PausedBody(), headers={"content-type": "text/plain"})
        return httpx.Response(200, text="body-not-an-effect")

    async_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    # test-contract: replace only dialing; keep the real registry, streams, decoder and receiver.
    monkeypatch.setattr(fetch_tool.httpx, "AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
    monkeypatch.setattr(fetch_tool.socket, "getaddrinfo", lambda *args, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, 0))
        for host in ("192.0.2.1", "192.0.2.2")
    ])
    with _capture_env(tmp_path, use_default_socket=True) as env:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        try:
            args = {"url": "https://example.test/start?k=query-effect-secret#fragment-effect-secret"}
            if mode == "ceiling":
                args["max_bytes"] = 4
            call = ToolCall("fetch-check", "fetch", args)
            with tool_observation_scope(env.recorder, LINK.tool_activity_id, call.id):
                if mode == "cancel":
                    task = asyncio.create_task(registry.execute(call))
                    try:
                        await await_or_fail(reached.wait(), what="first response bytes written")
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await await_or_fail(task, what="fetch cancellation propagates")
                    finally:
                        release.set()
                        if not task.done():
                            await await_or_fail(task, what="fetch cleanup")
                else:
                    result = await registry.execute(call)
                    if mode == "http_status":
                        assert result["isError"] and "HTTP 418" in result["content"][0]["text"]
                    elif mode == "ceiling":
                        assert not result["isError"] and "stopped at" in result["content"][0]["text"]
                    else:
                        assert not result["isError"] and "body-not-an-effect" in result["content"][0]["text"]
            data = [payloads(result) for result in (await asyncio.to_thread(series, env)).values()]
            assert len(data) == len(requests)
            opens = [rows[0]["facts"] for rows in data]
            assert [facts["request_ordinal"] for facts in opens] == list(range(len(requests)))
            assert all(facts["url"]["host"] == "example.test" for facts in opens)
            terminals = [rows[-1]["facts"] for rows in data]
            if mode == "redirect":
                assert [facts["address_index"] for facts in opens] == [0, 1, 0, 1]
                assert [(facts["terminal"], facts["status"]) for facts in terminals] == [
                    ("failed", None), ("success", 302), ("failed", None), ("success", 200),
                ]
                assert [facts["url"]["query_keys"] for facts in opens] == [["k"], ["k"], ["next"], ["next"]]
                assert terminals[-1]["received_bytes"] == terminals[-1]["decoded_bytes"] == len(b"body-not-an-effect")
            else:
                [terminal] = terminals
                expected = {"http_status": ("failed", 418, 0), "ceiling": ("partial", 200, 4), "cancel": ("cancelled", 200, 3)}
                assert (terminal["terminal"], terminal["status"], terminal["received_bytes"]) == expected[mode]
                assert terminal["decoded_bytes"] == terminal["received_bytes"]
            for text in ("query-effect-secret", "redirect-query-secret", "fragment-effect-secret", "body-not-an-effect", "192.0.2."):
                assert text not in str(data)
        finally:
            await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["spawn", "abort"])
async def test_real_bash_failure_and_abort(tmp_path, monkeypatch, mode):
    from tests.support.owned import await_or_fail
    from zeta.tools import bash as bash_tool

    spawned = asyncio.Event()
    processes = []
    original = bash_tool.spawn_background

    async def spawn(awaitable, **kwargs):
        if mode == "spawn":
            awaitable.close()
            raise OSError("fixture spawn failed")
        process = await original(awaitable, **kwargs)
        processes.append(process)
        spawned.set()
        return process

    # test-contract: fail actual spawn admission or wait for its real process, not a synthetic terminal.
    monkeypatch.setattr(bash_tool, "spawn_background", spawn)
    with _capture_env(tmp_path, use_default_socket=True) as env:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        try:
            with tool_observation_scope(env.recorder, LINK.tool_activity_id, "bash-failure"):
                call = ToolCall("bash-failure", "bash", {"command": "sleep 30"})
                if mode == "spawn":
                    result = await registry.execute(call)
                else:
                    task = asyncio.create_task(registry.execute(call))
                    try:
                        await await_or_fail(spawned.wait(), what="real process spawned")
                        registry.abort()
                        result = await await_or_fail(task, what="abort reaps child")
                    finally:
                        if not task.done():
                            registry.abort()
                            await await_or_fail(task, what="abort cleanup")
            assert result["isError"]
            [effect] = (await asyncio.to_thread(series, env)).values()
            rows = payloads(effect)
            facts = rows[-1]["facts"]
            if mode == "spawn":
                assert "could not execute command: fixture spawn failed" in result["content"][0]["text"]
                assert len(rows) == 2 and facts["failure"] == "spawn"
                assert facts["exit_code"] is facts["signal"] is None
            else:
                assert result["content"][0]["text"] == "tool execution canceled"
                [process] = processes
                assert process.returncode is not None
                assert len(rows) == 3 and rows[1]["facts"] == {"pid": process.pid}
                assert facts["terminal"] == "cancelled"
                assert (facts["exit_code"], facts["signal"]) == ((None, -process.returncode) if process.returncode < 0 else (process.returncode, None))
        finally:
            await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["before", "during", "after", "concurrent"])
async def test_real_edit_terminal_uses_caller_publication_outcome(tmp_path, monkeypatch, phase):
    import os
    import stat
    import threading

    from tests.support.owned import await_or_fail
    from zeta.tools import _atomic_replace as atomic
    from zeta.tools import edit as edit_tool

    target = tmp_path / "target.txt"
    target.write_text("original")
    reached = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    real_edit_replace = edit_tool.atomic_replace
    real_fsync = os.fsync
    real_rename = os.replace
    real_temporary = atomic._write_temporary

    def pause():
        reached.set()
        assert release.wait(hang_guard()), "test did not release publication"

    def replace_target(*args, **kwargs):
        try:
            if phase == "concurrent":
                target.write_text("changed")
            return real_edit_replace(*args, **kwargs)
        finally:
            finished.set()

    def rename(*args, **kwargs):
        if kwargs.get("dst_dir_fd") is not None and args[1] == target.name:
            pause()
        return real_rename(*args, **kwargs)

    def fsync(fd):
        # No other test worker can pause the receiver's own directory fsync.
        if threading.current_thread().name.startswith("asyncio_") and stat.S_ISDIR(os.fstat(fd).st_mode):
            pause()
        return real_fsync(fd)

    def write_temporary(*args, **kwargs):
        pause()
        return real_temporary(*args, **kwargs)

    with _capture_env(tmp_path, use_default_socket=True) as env:
        # test-contract: pause the real publication at the guard's three factual states.
        monkeypatch.setattr(edit_tool, "atomic_replace", replace_target)
        if phase == "before":
            # test-contract: seam hold the temporary write before publication admission.
            monkeypatch.setattr(atomic, "_write_temporary", write_temporary)
        elif phase == "during":
            monkeypatch.setattr(os, "replace", rename)
        elif phase == "after":
            monkeypatch.setattr(os, "fsync", fsync)
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        call = ToolCall("edit-abort", "edit", {"path": target.name, "old_string": "original", "new_string": "new"})
        try:
            with tool_observation_scope(env.recorder, LINK.tool_activity_id, call.id):
                task = asyncio.create_task(registry.execute(call))
                try:
                    if phase != "concurrent":
                        assert await asyncio.to_thread(reached.wait, hang_guard()), phase
                        registry.abort()
                    result = await await_or_fail(task, what="edit caller returned before publication was released")
                finally:
                    release.set()
                    await asyncio.to_thread(finished.wait, hang_guard())
                    if not task.done():
                        await await_or_fail(task, what="edit worker cleanup")
            [effect] = (await asyncio.to_thread(series, env)).values()
            expected = {
                "before": ("tool execution canceled", {"terminal": "cancelled"}, "original"),
                "during": ("publication was in progress; file write outcome is unknown", {"terminal": "partial", "partial_reason": "publication_outcome_unknown"}, "new"),
                "after": ("file was written; durability was not confirmed before cancellation", {"terminal": "partial", "partial_reason": "published_not_durable"}, "new"),
                "concurrent": ("changed while edit was in progress", {"terminal": "failed", "failure": "concurrent_change"}, "changed"),
            }
            message, facts, text = expected[phase]
            assert result["isError"] and message in result["content"][0]["text"]
            assert payloads(effect)[-1]["facts"] == facts
            assert target.read_text() == text
        finally:
            await registry.close()


@pytest.mark.asyncio
async def test_effect_redaction_and_io_stay_off_event_loop(tmp_path, monkeypatch, caplog):
    import hashlib
    import threading

    from tests.telemetry.test_capture_v2 import _inspect_no_secret_leak
    from zeta.telemetry.attempt_output import AttemptOutput
    from zeta.telemetry.receiver import capture, content

    secret = "AKIAIOSFODNN7EXAMPLE"
    env_value = "fixture-environment-value-not-captured"
    event_loop_thread = threading.get_ident()

    def off_loop(fn):
        def guarded(*args, **kwargs):
            assert threading.get_ident() != event_loop_thread, fn.__name__
            return fn(*args, **kwargs)

        return guarded

    # test-contract: seam detect any telemetry I/O or canonicalization moved onto the tool loop.
    monkeypatch.setattr(AttemptOutput, "_exchange", off_loop(AttemptOutput._exchange))
    monkeypatch.setattr(capture, "canonicalize", off_loop(capture.canonicalize))
    monkeypatch.setattr(capture, "owner_liveness", off_loop(capture.owner_liveness))
    # test-contract: seam guard the projection executor.
    monkeypatch.setattr(reader, "_snapshot", off_loop(reader._snapshot))
    monkeypatch.setenv("ZETA_EFFECT_TEST_ENV", env_value)
    with _capture_env(tmp_path, use_default_socket=True) as env:
        workspace = tmp_path / secret
        workspace.mkdir()
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        try:
            call = ToolCall("redaction-check", "bash", {"command": "printf %s body-not-copied", "cwd": str(workspace)})
            with tool_observation_scope(env.recorder, LINK.tool_activity_id, call.id):
                result = await registry.execute(call)
            assert not result["isError"] and "body-not-copied" in result["content"][0]["text"]
            [effect] = (await asyncio.to_thread(series, env)).values()
            opened = payloads(effect)[0]["facts"]
            assert opened["cwd"]["segments"] == ["[secret omitted]"]
            assert "ZETA_EFFECT_TEST_ENV" in opened["env_names"]
            forbidden = (secret, env_value, "body-not-copied", hashlib.sha256(secret.encode()).hexdigest())
            assert all(text not in str(effect) and text not in caplog.text for text in forbidden)
            _inspect_no_secret_leak(env.telemetry_dir, env.server.ledger, tuple(text.encode() for text in forbidden))
            with closing(sqlite3.connect(database_path(env.home))) as db:
                rows = db.execute("SELECT hash,uncompressed_bytes,compressed_bytes FROM content_blobs").fetchall()
                assert rows
                for digest, size, compressed in rows:
                    # test-contract: durability examine the actual canonical blob, not only the projected fields.
                    canonical = content.read_v2_slice(db, digest, size, compressed, 0, size)
                    assert all(text.encode() not in canonical for text in forbidden)
                assert db.execute("SELECT kind FROM content_observations WHERE kind='effect'").fetchall() == []
        finally:
            await registry.close()


async def effect_records(env, kind):
    outputs = await asyncio.to_thread(series, env)
    return [
        payloads(value) for key, value in outputs.items()
        if key.startswith("effect_") and payloads(value)[0]["kind"] == kind
    ]


def assert_effect_secret_absent(env, secret, captured_logs):
    import hashlib

    from tests.telemetry.test_capture_v2 import _inspect_no_secret_leak
    from zeta.telemetry.receiver import content

    forbidden = (secret.encode(), hashlib.sha256(secret.encode()).hexdigest().encode())
    assert all(value not in captured_logs.encode() for value in forbidden)
    _inspect_no_secret_leak(env.telemetry_dir, env.server.ledger, forbidden)
    with closing(sqlite3.connect(database_path(env.home))) as db:
        rows = db.execute("SELECT hash,uncompressed_bytes,compressed_bytes FROM content_blobs").fetchall()
        for digest, size, compressed in rows:
            # test-contract: durability check the canonical bytes actually retained by the receiver.
            canonical = content.read_v2_slice(db, digest, size, compressed, 0, size)
            assert all(value not in canonical for value in forbidden)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,terminal", [
    ("success", {"terminal": "success"}),
    ("error", {"terminal": "failed", "failure": "error_result"}),
    ("refused", {"terminal": "refused", "refusal": "unavailable"}),
    ("exception", {"terminal": "failed", "failure": "exception"}),
    ("cancel", {"terminal": "cancelled"}),
])
async def test_mounted_mcp_effect(tmp_path, monkeypatch, caplog, mode, terminal):
    from tests.test_mcp import _FakeClient
    from zeta.core.abort import AbortSignal
    from zeta.mcp.config import MCPServerConfig
    from zeta.mcp.server_actor import MCPServerActor

    config = MCPServerConfig("effect-test", "stdio", command="unused")
    entered = asyncio.Event()
    calls = []
    secret = "sk-proj-" + "M" * 48
    response = {"content": [{"type": "text", "text": secret}], "isError": mode == "error", "structuredContent": None}
    error = RuntimeError("mounted call raised")

    class Client(_FakeClient):
        async def call_tool(self, name, arguments, abort_signal):
            calls.append((name, arguments))
            if mode == "cancel":
                entered.set()
                await asyncio.wait_for(asyncio.Future(), hang_guard())
            return response

    client = Client(config)

    async def list_tools(client):
        await client.connect()
        return await client.list_tools()

    with _capture_env(tmp_path, use_default_socket=True) as env:
        primary = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        scoped = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        actor = MCPServerActor(config, source=tmp_path, registry=primary, publish=lambda *_: None,
                               build_client=lambda _: client, connect_and_list=list_tools)
        actor.start()
        try:
            await asyncio.wait_for(actor.wait_started(), hang_guard())
            [tool] = await client.list_tools()
            assert actor.register_tool_for(scoped, tool)
            [name] = [name for name in scoped.registered_names if scoped.is_mcp_tool(name)]
            # Keep the mounted handler to exercise the guard on a dispatch that
            # already acquired its definition before the registry was restricted.
            definition = scoped.definition_reference(name)
            assert definition is not None
            if mode == "refused":
                actor.set_primary_registry_only(True)
            if mode == "exception":
                async def raise_from_call(*args, **kwargs):
                    raise error

                monkeypatch.setattr(actor, "call_tool", raise_from_call)
            arguments = {"secret": secret}
            with (
                Activity(env.recorder, SeriesJoin("native_tool"), {"name": name}) as activity,
                tool_observation_scope(env.recorder, activity.id, "mcp-call"),
            ):
                if mode == "cancel":
                    task = asyncio.create_task(definition.handler(arguments, AbortSignal()))
                    try:
                        await asyncio.wait_for(entered.wait(), hang_guard())
                    finally:
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.wait_for(task, hang_guard())
                elif mode == "exception":
                    with pytest.raises(RuntimeError) as raised:
                        await definition.handler(arguments, AbortSignal())
                    assert raised.value is error
                else:
                    result = await definition.handler(arguments, AbortSignal())
                    if mode == "refused":
                        assert result["isError"] is True
                        assert "not available" in result["content"][0]["text"]
                    else:
                        assert result == response
                    activity.tool_result(result)
            assert calls == ([("echo", arguments)] if mode in {"success", "error", "cancel"} else [])
            [records] = await effect_records(env, "external_tool")
            opened, sealed = records
            assert opened["link"] == {"tool_activity_id": activity.id, "tool_call_id": "mcp-call"}
            assert opened["facts"]["request_disposition"] == ("refused" if mode == "refused" else "submitted")
            assert opened["facts"]["tool"] == "echo"
            assert sealed["facts"] == terminal
            assert secret not in str(records)
            await asyncio.to_thread(assert_effect_secret_absent, env, secret, caplog.text)
        finally:
            await actor.close()
            await scoped.close()
            await primary.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [
    *get_args(e.ChildRefusalClass), "completed", "failed", "cancelled", "background",
    "setup_failed", "setup_cancelled", "partial", "programmatic", "unlinked",
])
async def test_child_effect_at_real_spawn_seams(tmp_path, monkeypatch, caplog, mode):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.agent import runner
    from zeta.agent.child_run_owner import ChildControlError
    from zeta.agent.presets import AGENT_PRESETS, GENERAL_PRESET
    from zeta.core.abort import AbortSignal
    from zeta.core.child_runs import read_child_lifecycle
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import TextContent
    from zeta.runtime.loop import AgentLoop
    from zeta.skills.agent_catalog import AgentCatalog

    secret = "sk-proj-" + "C" * 48
    overrides = {
        "invalid_prompt": {"prompt": ""}, "invalid_description": {"description": ""},
        "model_policy": {"preset": "absent"}, "invalid_max_turns": {"max_turns": 0},
        "directory_prepare": {"cwd": str(tmp_path / "absent")}, "invalid_background": {"background": "bad"},
        "external_harness_selection": {"preset": "external", "model": "gemini-4-neon-high"},
    }
    background = mode in {"background", "programmatic"}
    arguments = {"prompt": secret, "description": secret, "background": background, **overrides.get(mode, {})}
    error = RuntimeError("setup failed")
    entered = asyncio.Event()

    async def fail_setup(*args, **kwargs):
        raise error

    async def refuse_harness(*args, **kwargs):
        raise ChildControlError("state_unavailable", detail="unavailable")

    async def held(*args, **kwargs):
        return "held test backend"

    async def block_create(*args, **kwargs):
        entered.set()
        await asyncio.wait_for(asyncio.Future(), hang_guard())

    backend = FakeBackend([] if mode == "failed" else [ScriptedTurn(content=[TextContent(secret)])])

    def seed_home_id(db_path):
        db_path.with_name("home-id").write_text("a" * 32 + "\n")

    with _capture_env(tmp_path, use_default_socket=True, seed_db=seed_home_id) as env:
        store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
        loop = AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True,
            agent_catalog=AgentCatalog((*AGENT_PRESETS.values(), replace(GENERAL_PRESET, name="external", harness="agy"))),
            max_agent_depth=0 if mode == "nesting_limit" else 2,
        )
        signal = AbortSignal()
        call = ToolCall("child-call", "agent", arguments)
        try:
            if mode == "plan_mode":
                # test-contract: seam put the real child adapter under plan-mode policy.
                monkeypatch.setattr(loop, "_plan_mode", True)
            if mode == "external_harness_selection":
                monkeypatch.setattr(runner._ExternalChild, "select", refuse_harness)
            if mode == "backend_resolution":
                monkeypatch.setattr(runner, "resolve_child_backend", lambda *_: (None, error))
            if mode == "model_unavailable":
                refused = ModelUnavailable("gpt-x", "codex:work1", ("gpt-a",), (), 0.0)
                refusal = ChildControlError("model_unavailable", detail=refused.message(), refusal=refused)
                monkeypatch.setattr(runner, "resolve_child_backend", lambda *_: (None, refusal))
            if mode == "held_backend":
                monkeypatch.setattr(runner, "refuse_held_child_backend", held)
            if mode == "mcp_setup":
                # test-contract: seam inject failure at the MCP admission boundary.
                monkeypatch.setattr(loop, "_ensure_mcp_servers", fail_setup)
            if mode == "setup_failed":
                monkeypatch.setattr(runner.child_worktree.ChildDirectory, "create", fail_setup)
            if mode == "setup_cancelled":
                monkeypatch.setattr(runner.child_worktree.ChildDirectory, "create", block_create)
            if mode == "partial":
                # test-contract: seam fail setup after durable start, before child loop installation.
                monkeypatch.setattr(runner, "_build_child_loop", fail_setup)
            if mode == "cancelled":
                signal.abort()

            def run():
                return runner.run_agent_tool(loop, call, arguments, signal, None, runner.validated_tool_result, str)

            with tool_observation_scope(None if mode == "unlinked" else env.recorder, LINK.tool_activity_id, call.id):
                if mode == "programmatic":
                    assert await runner.spawn_child(loop, agent_type=GENERAL_PRESET.name, task=secret, cwd=None)
                elif mode == "setup_failed":
                    with pytest.raises(RuntimeError) as raised:
                        await run()
                    assert raised.value is error
                elif mode == "cancelled":
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(run(), hang_guard())
                elif mode == "setup_cancelled":
                    task = asyncio.create_task(run())
                    try:
                        await asyncio.wait_for(entered.wait(), hang_guard())
                    finally:
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.wait_for(task, hang_guard())
                else:
                    result = await asyncio.wait_for(run(), hang_guard())
                    assert result["isError"] is (mode in get_args(e.ChildRefusalClass) or mode in {"failed", "partial"})
                    assert result.get("isCanceled", False) is (mode == "cancelled")
            records = await effect_records(env, "child")
            operations = await asyncio.to_thread(reader.iter_operations, env.home, env.owner)
            child_facts = [row for row in operations if row["operation_kind"] == "child"]
            if mode in {"programmatic", "unlinked"}:
                assert child_facts == []
                assert records == []
                assert await effect_records(env, "store") == []
                return
            [records] = records
            assert all(row["link"] == {"tool_activity_id": LINK.tool_activity_id, "tool_call_id": call.id} for row in records)
            facts = [row["facts"] for row in records]
            if mode in get_args(e.ChildRefusalClass):
                row, = child_facts
                assert not store.agent_children()
                assert row["terminal_kind"] == "refused"
                assert row["records"][1]["subtype"] == "policy_refused"
                assert row["records"][1]["scalar"]["child_refusal"] == mode
                assert facts == [
                    {"kind": "child", "operation": "spawn", "shape": "admission_refusal", "refusal_class": mode},
                    {"terminal": "refused", "refusal_class": mode},
                ]
                return
            spawned, = [row for row in child_facts if row["records"][1]["subtype"] == "accepted"]
            assert spawned["terminal_kind"] == {
                "completed": "success", "background": "success", "failed": "failed",
                "setup_failed": "failed", "cancelled": "cancelled", "setup_cancelled": "cancelled",
                "partial": "interrupted",
            }[mode]
            assert any(item["scalar"] == {"kind": "child", "identity": f"{store.session_id}:1"}
                       for item in spawned["records"]), spawned["records"]
            assert any(item["subtype"] == "dispatch" for item in spawned["records"]) is not mode.startswith("setup_")
            assert facts[0] == {"kind": "child", "operation": "spawn", "shape": "submitted_spawn",
                                "preset": GENERAL_PRESET.name, "background": background,
                                "model": backend.model, "harness": None, "child_depth": 1}
            assert facts[1] == {"child_instance_id": f"{store.session_id}:1"}
            assert facts[2:-1] == ([] if mode.startswith("setup_") else [{"spawn_state": "running"}])
            assert facts[-1] == {
                "completed": {"terminal": "success", "child_state": "completed"},
                "failed": {"terminal": "failed", "child_state": "failed", "failure": "foreground"},
                "cancelled": {"terminal": "cancelled", "child_state": "cancelled"},
                "background": {"terminal": "success", "child_state": "running"},
                "setup_failed": {"terminal": "failed", "child_state": "failed", "failure": "setup"},
                "setup_cancelled": {"terminal": "cancelled", "child_state": "cancelled"},
                "partial": {"terminal": "partial", "child_state": "running", "partial_reason": "child_committed_setup_incomplete"},
            }[mode]
            child_id = f"{store.session_id}:1"
            lifecycle, _ = read_child_lifecycle(store, store.session_dir.absolute() / "agents" / "1")
            if mode.startswith("setup_"):
                assert not store.agent_children()
            else:
                assert lifecycle.value["handle"] == child_id
                if not background and mode != "partial":
                    assert lifecycle.value["state"] == ("canceled" if mode == "cancelled" else facts[-1]["child_state"])
            assert secret not in str(facts)
            if mode == "completed":
                await asyncio.to_thread(assert_effect_secret_absent, env, secret, caplog.text)
        finally:
            await loop.close()
            await asyncio.to_thread(store.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,terminal", [
    ("success", "success"), ("retry", "success"), ("retry_failure", "generation_conflict"),
    ("conflict_no_retry", "generation_conflict"), ("submission", "submission"), ("mutation", "mutation"),
    ("mutation_on_cancel", "mutation"), ("lock_cancel", "cancelled"),
    ("committed_on_cancel", "success"), ("return_committed_on_cancel", "success"),
    ("before_install", "success"), ("callback", "success"), ("unlinked", None), ("unknown", None),
])
async def test_store_effect_at_real_commit_seams(tmp_path, monkeypatch, caplog, mode, terminal):
    from tests.support.branch_reads import branch_messages
    from zeta.core.checkpoints.mutation import ConversationGenerationConflict
    from zeta.core.store import ConversationStore
    from zeta.core.store import _async_writes as writes
    from zeta.core.store._step_delivery import PromptInput
    from zeta.protocol.types import Message, MessageOrigin, MessageRole, TextContent

    secret = "sk-proj-" + "S" * 48
    error = RuntimeError("test commit failure")
    before = asyncio.Event()
    install = asyncio.Event()
    done = asyncio.Event()
    released = None
    attempts = []
    actual_deltas = []

    def fail(*args, **kwargs):
        raise error

    execute = writes.execute_mutation

    def execute_test(writer, command, generation):
        if not isinstance(command, writes._StoreMutationCommand):
            return execute(writer, command, generation)
        attempts.append(command)
        if mode in {"retry", "retry_failure", "conflict_no_retry"} and (len(attempts) == 1 or mode == "retry_failure"):
            raise ConversationGenerationConflict(generation, generation + 1)
        if mode == "mutation":
            raise error
        delta = execute(writer, command, generation)
        actual_deltas.append(delta)
        return delta

    async def before_install():
        if mode == "before_install":
            raise error
        install.set()
        await asyncio.wait_for(done.wait(), hang_guard())

    with _capture_env(tmp_path, use_default_socket=True) as env:
        root = tmp_path / "sessions"
        store = ConversationStore(root, cwd=tmp_path)
        lock_held = False
        task = None
        try:
            monkeypatch.setattr(writes, "execute_mutation", execute_test)
            if mode == "submission":
                original_executor = asyncio.get_running_loop().run_in_executor

                def reject_submission(executor, fn, *args):
                    if fn is writes._run_gated_mutation:
                        raise error
                    return original_executor(executor, fn, *args)

                monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", reject_submission)
            if mode in {"committed_on_cancel", "return_committed_on_cancel", "before_install"}:
                # test-contract: seam inject failure or cancellation after actual commit, before install.
                monkeypatch.setattr(store, "_before_committed_install", before_install)
            if mode == "lock_cancel":
                await store._async_write_lock.acquire()
                lock_held = True
                # test-contract: seam observe real resident lock wait.
                monkeypatch.setattr(store, "_async_write_queued", before.set)
            if mode == "mutation_on_cancel":
                # Fail at the worker's real pre-write gate, after caller cancellation.
                import threading

                loop = asyncio.get_running_loop()
                released = threading.Event()

                def before_write():
                    loop.call_soon_threadsafe(before.set)
                    assert released.wait(hang_guard())
                    raise error

                # test-contract: seam gate the real durable worker before its write.
                monkeypatch.setattr(store, "_before_committed_mutation", before_write)
                # test-contract: seam observe real deferred-cancel boundary.
                monkeypatch.setattr(store, "_submitted_mutation_cancelled", lambda _: released.set())
            message = Message(MessageRole.ASSISTANT, [TextContent(secret)])

            class Unmapped(writes._AppendMessageCommand):
                pass

            async def commit():
                if mode == "unknown":
                    return await store._commit_storage_command(Unmapped(message=message, parent_id=None))
                if mode == "conflict_no_retry":
                    return await store._commit_storage_command(writes._RefreshCommand(accept_external_generation=True))
                if mode == "return_committed_on_cancel":
                    return await store.commit_delivery_input(PromptInput(secret, MessageOrigin.AGENT_SEND, None), return_committed_on_cancel=True)
                return await store.append_message_async(message, on_persisted=fail if mode == "callback" else None)

            with tool_observation_scope(None if mode == "unlinked" else env.recorder, LINK.tool_activity_id, LINK.tool_call_id):
                if mode in {"lock_cancel", "mutation_on_cancel", "committed_on_cancel", "return_committed_on_cancel"}:
                    task = asyncio.create_task(commit())
                    await asyncio.wait_for((before if mode in {"lock_cancel", "mutation_on_cancel"} else install).wait(), hang_guard())
                    if mode in {"committed_on_cancel", "return_committed_on_cancel"}:
                        [records] = await effect_records(env, "store")
                        assert records[-1]["facts"]["terminal"] == "success"
                        assert not task.done()
                    task.cancel()
                    done.set()
                    if mode == "return_committed_on_cancel":
                        assert await asyncio.wait_for(task, hang_guard()) == actual_deltas[-1].result
                    elif mode == "mutation_on_cancel":
                        with pytest.raises(RuntimeError) as raised:
                            await asyncio.wait_for(task, hang_guard())
                        assert raised.value is error
                    else:
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.wait_for(task, hang_guard())
                elif mode in {"submission", "mutation", "before_install", "callback"}:
                    with pytest.raises(RuntimeError) as raised:
                        await commit()
                    assert raised.value is error
                elif mode in {"retry_failure", "conflict_no_retry"}:
                    with pytest.raises(ConversationGenerationConflict):
                        await commit()
                else:
                    assert await commit() == actual_deltas[-1].result
            effects = await effect_records(env, "store")
            if terminal is None:
                assert effects == []
            else:
                [(opened, sealed)] = effects
                label = {"return_committed_on_cancel": "commit_delivery_input", "conflict_no_retry": "refresh"}.get(mode, "append_message")
                assert opened["facts"] == {"kind": "store", "operation": "mutation", "mutation": label}
                assert opened["link"] == {"tool_activity_id": LINK.tool_activity_id, "tool_call_id": LINK.tool_call_id}
                if terminal == "success":
                    [delta] = actual_deltas
                    assert sealed["facts"] == {"terminal": "success", "generation_before": delta.generation_before,
                                               "generation_after": delta.generation_after, "committed_rows": len(delta.committed_entries),
                                               "duplicate": delta.duplicate}
                elif terminal == "cancelled":
                    assert sealed["facts"] == {"terminal": "cancelled"}
                else:
                    assert sealed["facts"] == {"terminal": "failed", "failure": terminal}
                assert secret not in str(effects)
                if mode == "success":
                    await asyncio.to_thread(assert_effect_secret_absent, env, secret, caplog.text)
            assert len(attempts) == (2 if mode in {"retry", "retry_failure"} else 0 if mode in {"lock_cancel", "submission", "mutation_on_cancel"} else 1)
            if mode != "return_committed_on_cancel":
                with ConversationStore(root, session_id=store.session_id) as reopened:
                    assert [msg.content[0].text for msg in branch_messages(reopened)] == ([secret] if actual_deltas else [])
        finally:
            done.set()
            if released is not None:
                released.set()
            if lock_held:
                store._async_write_lock.release()
            if task is not None and not task.done():
                task.cancel()
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), hang_guard())
            await asyncio.to_thread(store.close)


@pytest.mark.asyncio
async def test_exact_store_command_labels_before_lock(tmp_path, monkeypatch):
    from zeta.core.store import ConversationStore
    from zeta.core.store import _async_writes as writes

    # Independent specification: compare emitted public labels from real lock
    # admission; these payloads must never be needed before the lock is entered.
    expected = dict(line.split() for line in """
        Refresh refresh
        BranchOperation branch_operation
        AppendMessage append_message
        AppendMessageWithApprovals append_message_with_approvals
        AppendChildRunStarted append_child_run_started
        AppendApprovalHistory append_approval_history
        AppendClientDelivery append_client_delivery
        DeliverClientSteering deliver_client_steering
        DropClientSteering drop_client_steering
        AppendWakeStart append_wake_start
        AppendTurnEnd append_turn_end
        RecordNotificationDelivery record_notification_delivery
        PresentNotifications present_notifications
        WarmStepDelivery warm_step_delivery
        CommitDeliveryInput commit_delivery_input
        StageDeliveryRequest stage_delivery_request
        AcknowledgeStagedDelivery acknowledge_staged_delivery
        AdmitStepDeliveryTerminal admit_step_delivery_terminal
        SettleStepDeliveryTerminal settle_step_delivery_terminal
        DrainStepDeliveryTerminal drain_step_delivery_terminal
        AcceptExplicitFinish accept_explicit_finish
        CancelExplicitChild cancel_explicit_child
        ExplicitFinishReport explicit_finish_report
        TerminalTransition terminal_transition
        IdleNudgeEligible idle_nudge_eligible
        ResolveApproval resolve_approval
        SetBashCwd set_bash_cwd
        MarkAgentCanceled mark_agent_cancelled
        AllocateAgentIndex allocate_agent_index
        ReserveChildSpawnOperation allocate_agent_index
        EnsureReservedChildDirectory allocate_agent_index
        RegisterAgentChild register_agent_child
        CheckpointExternalChild checkpoint_external_child
        SelectChildAccounts select_child_accounts
        SwitchChildModel switch_child_model
        RecordProviderSwitch record_provider_switch
        RecordWorktreeState record_worktree_state
        ChildTurns child_turns
        ReserveQuestionSettlement reserve_question_settlement
        ChildQuestions child_questions
        ChildActivity child_activity
        ChildSuspension child_suspension
        RepairChildInterruption repair_child_interruption
        CloseChildApprovalHistory close_child_approval_history
        AppendAgentNotificationIfAbsent append_agent_notification_if_absent
        AppendChildRecovered append_child_recovered
        FinishAgentChild finish_agent_child
        FinishAgentParent finish_agent_parent
        EnsureTurnLimitHandoff ensure_turn_limit_handoff
        FinishAgentLifecycle finish_agent_lifecycle
        UpdateAgentLifecycleResult update_agent_lifecycle_result
        AppendPendingPrompt append_pending_prompt
    """.strip().splitlines())
    classes = {
        name.removeprefix("_").removesuffix("Command"): cls
        for name, cls in vars(writes).items()
        if isinstance(cls, type) and cls is not writes._StoreMutationCommand
        and issubclass(cls, writes._StoreMutationCommand)
    }
    assert classes.keys() == expected.keys()
    with _capture_env(tmp_path, use_default_socket=True) as env:
        store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
        queued = asyncio.Event()
        # test-contract: seam observe a real lock waiter, without running any mutation payload.
        monkeypatch.setattr(store, "_async_write_queued", queued.set)
        actual = {}
        try:
            async with store._async_write_lock:
                for name, cls in classes.items():
                    with tool_observation_scope(env.recorder, LINK.tool_activity_id, name):
                        task = asyncio.create_task(store._commit_storage_command(object.__new__(cls)))
                        try:
                            await asyncio.wait_for(queued.wait(), hang_guard())
                        finally:
                            task.cancel()
                            with pytest.raises(asyncio.CancelledError):
                                await asyncio.wait_for(task, hang_guard())
                        queued.clear()
                    # Drain between commands to keep the test independent of queue capacity.
                    await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            records = await effect_records(env, "store")
            assert len(records) == len(expected)
            for opened, sealed in records:
                actual[opened["link"]["tool_call_id"]] = opened["facts"]["mutation"]
                assert sealed["facts"] == {"terminal": "cancelled"}
            assert actual == expected
        finally:
            await asyncio.to_thread(store.close)


@pytest.mark.asyncio
async def test_cross_module_store_transcript_parity_and_cardinality(tmp_path, monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    import httpx

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.test_mcp import _FakeClient
    from zeta.agent import runner
    from zeta.core.abort import AbortSignal
    from zeta.core.checkpoints import mutation
    from zeta.core.store import ConversationStore
    from zeta.mcp.config import MCPServerConfig
    from zeta.mcp.server_actor import MCPServerActor
    from zeta.protocol.types import Message, MessageRole, TextContent
    from zeta.runtime.loop import AgentLoop
    from zeta.tools import fetch as fetch_tool

    # Freeze the row ID generator only for the two isolated representative writes.
    row_id = bytes(range(16))
    message = Message(MessageRole.ASSISTANT, [TextContent("same authoritative row")])
    with _capture_env(tmp_path, use_default_socket=True) as env:
        snapshots = []
        with monkeypatch.context() as patch:
            patch.setattr(mutation, "os", SimpleNamespace(path=mutation.os.path, urandom=lambda _: row_id))
            for enabled in (False, True):
                with (
                    ConversationStore(tmp_path / str(enabled), session_id="parity", cwd=tmp_path) as store,
                    tool_observation_scope(env.recorder if enabled else None, LINK.tool_activity_id, "write"),
                ):
                    row = await store.append_message_async(message)
                    assert row.id == row_id.hex()
                    snapshots.append(store.path.read_bytes().split(b"\n", 1)[1])
        assert snapshots[0] == snapshots[1]

        with ConversationStore(tmp_path / "child-store", cwd=tmp_path) as store:
            backend = FakeBackend([ScriptedTurn(content=[TextContent("child answer")])])
            loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
            call = ToolCall("child", "agent", {"prompt": "work", "description": "work"})
            try:
                with (
                    Activity(env.recorder, SeriesJoin("native_tool"), {"name": call.name}) as activity,
                    tool_observation_scope(env.recorder, activity.id, call.id),
                ):
                    result = await runner.run_agent_tool(loop, call, call.arguments, AbortSignal(), None,
                                                         runner.validated_tool_result, str)
                    assert not result["isError"]
                    activity.tool_result(result)
                registry = loop.tool_registry
                config = MCPServerConfig("combined", "stdio", command="unused")
                client = _FakeClient(config)
                actor = MCPServerActor(config, source=tmp_path, registry=registry, publish=lambda *_: None,
                                       build_client=lambda _: client, connect_and_list=lambda client: client.list_tools())
                actor.start()
                try:
                    await asyncio.wait_for(actor.wait_started(), hang_guard())
                    [mcp_name] = [name for name in registry.registered_names if registry.is_mcp_tool(name)]
                    target = tmp_path / "edit.txt"
                    target.write_text("before")
                    async_client = httpx.AsyncClient
                    transport = httpx.MockTransport(lambda request: (
                        httpx.Response(302, headers={"location": "/end"}) if request.url.path == "/start"
                        else httpx.Response(200, text="ok")
                    ))
                    monkeypatch.setattr(fetch_tool.httpx, "AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
                    monkeypatch.setattr(fetch_tool.socket, "getaddrinfo", lambda *args, **kwargs: [
                        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 0))
                    ])
                    # This checks cross-module cardinality, not the bounded queue's overflow.
                    await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
                    for name, arguments in (
                        ("bash", {"command": "printf ok"}),
                        ("edit", {"path": str(target), "old_string": "before", "new_string": "after"}),
                        ("fetch", {"url": "https://example.test/start"}),
                        (mcp_name, {}),
                    ):
                        with (
                            Activity(env.recorder, SeriesJoin("native_tool"), {"name": name}) as activity,
                            tool_observation_scope(env.recorder, activity.id, name),
                        ):
                            result = await registry.execute(ToolCall(name, name, arguments), _skip_approval=True)
                            assert not result["isError"], result
                            activity.tool_result(result)
                        await asyncio.to_thread(series, env)

                finally:
                    await actor.close()
                outputs = await asyncio.to_thread(series, env)
                assert len([key for key in outputs if not key.startswith("effect_")]) == 5
                opened = [payloads(value)[0] for key, value in outputs.items() if key.startswith("effect_")]
                assert Counter(row["kind"] for row in opened if row["kind"] != "store") == {
                    "child": 1, "process": 1, "file": 1, "network": 2, "external_tool": 1,
                }
                assert [row["facts"]["request_ordinal"] for row in opened if row["kind"] == "network"] == [0, 1]
                [child] = await effect_records(env, "child")
                allocated = child[1]["facts"]["child_instance_id"]
                assert allocated == f"{store.session_id}:1"
                stores = await effect_records(env, "store")
                assert [records[0]["facts"]["mutation"] for records in stores if records[0]["link"]["tool_call_id"] == "write"] == ["append_message"]
                child_writes = [records[0]["facts"]["mutation"] for records in stores if records[0]["link"]["tool_call_id"] == "child"]
                assert child_writes.count("allocate_agent_index") == 1
                assert child_writes.count("register_agent_child") == 1
                assert child_writes.count("append_child_run_started") == 1
            finally:
                await loop.close()


def _tool_joins(env):
    """Each stored tool operation's link facts, and every stored series projection."""
    assert drain_capture(hang_guard())
    with closing(sqlite3.connect(database_path(env.home))) as database:
        links: dict[str, dict[str, list[str]]] = {}
        for operation, subtype, identity in database.execute(
                "SELECT r.operation_id, r.subtype, json_extract(r.scalar_json, '$.identity') FROM fact_records r "
                "JOIN fact_operations o USING(operation_id) WHERE o.operation_kind='tool' AND r.record_kind='link' "
                "ORDER BY r.operation_id, r.ordinal"):
            links.setdefault(operation, {}).setdefault(subtype, []).append(identity)
        rows = database.execute(
            "SELECT group_id, series_kind, tool_activity_id, next_ordinal, terminal, incomplete_reason "
            "FROM output_attempts ORDER BY group_id").fetchall()
    return links, rows


def _effect_tool_loop(env, started, release):
    from types import SimpleNamespace

    from tests.support.owned import await_or_fail
    from zeta.telemetry import Telemetry

    class Registry:
        def is_mcp_tool(self, _name):
            return False

        async def execute(self, call, **_options):
            spec = replace(FILE, path=e.NormalizedPath("home", (call.arguments["file"],)))
            started.append(call.arguments["file"])
            if len(started) == 2:
                release.set()
            await await_or_fail(release.wait(), what="both duplicate calls running")
            begin_current_effect(spec).finish(e.FileSuccess("success", "durable"))
            return {"content": [{"type": "text", "text": "done"}]}

    return SimpleNamespace(tool_registry=Registry(), telemetry=Telemetry.disabled(), capture_recorder=env.recorder,
                           conversation_id="session:1", agent_profile="fixture")


@pytest.mark.asyncio
async def test_duplicate_tool_call_ids_join_by_exact_activity(tmp_path):
    from tests.support.owned import await_or_fail
    from zeta.core.tool_dispatch import execute_owned_tool
    from zeta.protocol.types import ToolResult

    started: list[str] = []
    release = asyncio.Event()
    with _capture_env(tmp_path, use_default_socket=True) as env:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")  # Operation facts need the home identity.
        loop = _effect_tool_loop(env, started, release)
        calls = [asyncio.create_task(execute_owned_tool(loop, ToolCall("same-call", "edit", {"file": name}),
                                                        lambda value, call_id: ToolResult(call_id, "done")))
                 for name in ("first.txt", "second.txt")]
        for task in calls:
            assert (await await_or_fail(task, what="duplicate call")).content == "done"
        links, rows = await asyncio.to_thread(_tool_joins, env)
        assert len(links) == 2
        assert [found["tool"] for found in links.values()] == [["same-call"], ["same-call"]]
        activities = [found["activity"] for found in links.values()]
        assert all(len(ids) == 1 for ids in activities)
        activities = {ids[0] for ids in activities}
        assert len(activities) == 2
        native = {group for group, kind, *_ in rows if kind == "native_tool"}
        effects = {activity: group for group, kind, activity, *_ in rows if kind == "effect"}
        assert native == activities == set(effects)
        assert len([row for row in rows if row[1] == "effect"]) == 2
        outputs = await asyncio.to_thread(series, env)
        for activity in activities:
            # The effect joined to this activity belongs to the call whose arguments the activity holds.
            arguments = payloads(outputs[activity])[1]
            opened = payloads(outputs[effects[activity]])[0]
            assert opened["link"] == {"tool_activity_id": activity, "tool_call_id": "same-call"}
            assert opened["facts"]["path"]["segments"] == [arguments["file"]]


@pytest.mark.asyncio
async def test_effect_refused_at_admission_leaves_joined_receipt(tmp_path):
    from zeta.core.tool_dispatch import execute_owned_tool
    from zeta.protocol.types import ToolResult

    started: list[str] = []
    release = asyncio.Event()
    release.set()  # One call: nothing to wait for.
    with _capture_env(tmp_path, use_default_socket=True) as env:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")  # Operation facts need the home identity.
        loop = _effect_tool_loop(env, started, release)
        with _hold_output_slots(env, "active"):
            result = await execute_owned_tool(loop, ToolCall("refused-call", "edit", {"file": "f.txt"}),
                                              lambda value, call_id: ToolResult(call_id, "done"))
        assert result.content == "done"
        links, rows = await asyncio.to_thread(_tool_joins, env)
        [found] = links.values()
        [activity] = found["activity"]
        [native] = [row for row in rows if row[1] == "native_tool"]
        [effect] = [row for row in rows if row[1] == "effect"]
        # Both series were refused at the active limit, and each is still stored as a scalar receipt.
        assert native == (activity, "native_tool", None, 0, "success", "output_active_limit")
        assert effect[0].startswith("effect_")
        assert effect[1:] == ("effect", activity, 0, "success", "output_active_limit")
