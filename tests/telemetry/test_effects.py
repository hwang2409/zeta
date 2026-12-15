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
from zeta.protocol.types import ToolCall
from zeta.skills import SkillCatalog
from zeta.telemetry import effects as e
from zeta.telemetry.attempt_output import _WRITER
from zeta.telemetry.capture_client import FrameType, encode_frame, recv_frame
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
            assert not any(group.startswith("effect_") for group in series(env))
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

    header = {**owner_to_wire(env.owner), "attempt_id": group, "terminal": terminal,
              "pid": os.getpid(), "birth": [], "ordinal": ordinal}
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
@pytest.mark.parametrize(("command", "terminal", "fact"), [
    ("printf marker", "success", ("exit_code", 0)), ("exit 3", "failed", ("exit_code", 3)),
    ("sleep 5", "failed", ("failure", "timeout")),
])
async def test_real_bash_effect_preserves_tool_result(tmp_path, command, terminal, fact):
    with _capture_env(tmp_path, use_default_socket=True) as env:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        try:
            call = ToolCall("bash-check", "bash", {"command": command, "timeout": 0.15})
            expected = await registry.execute(call)
            with Activity(env.recorder, "native_tool", {"name": call.name}) as activity:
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
                    canonical = content._read_v2_blob(db, digest, size, compressed)
                    assert all(text.encode() not in canonical for text in forbidden)
                assert db.execute("SELECT kind FROM content_observations WHERE kind='effect'").fetchall() == []
        finally:
            await registry.close()
