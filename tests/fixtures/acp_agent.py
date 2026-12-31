#!/usr/bin/env python3
"""A wire-level fake ACP Agent. It never invokes another Agent or a model."""

import json
import os
import signal
import sys
import time
from pathlib import Path

LEDGER = Path("wire.jsonl")
if sys.argv[1:] == ["usage", "--json"]:
    # agy's no-model quota report; the test writes usage.json, or usage-hang to stall.
    with LEDGER.open("a") as stream:
        stream.write(json.dumps({"usage": True}) + "\n")
    if Path("usage-hang").exists():
        signal.pause()
    if not Path("usage.json").exists():
        sys.exit(3)
    sys.stdout.write(Path("usage.json").read_text())
    sys.exit(0)
SCENARIO = sys.argv[-1]  # an optional leading `acp` mirrors agy's launch
Path("exec.marker").touch()  # proves exec happened, before any wire frame
SECRET = "untrusted-wire-marker"
SID = (
    "fake-recovery" if SCENARIO.startswith("recover-") or SCENARIO in {"fixture-cycle", "controls-restart"}
    else f"fake-session-{os.getpid()}"
)


def record(**data):
    with LEDGER.open("a") as stream:
        stream.write(json.dumps(data) + "\n")


def encode(**data):
    return json.dumps({"jsonrpc": "2.0", **data}, ensure_ascii=False).encode() + b"\n"


def send(**data):
    raw(encode(**data))


def raw(data):
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def receive():
    line = sys.stdin.buffer.readline()
    if not line:
        record(eof=True)
        return None
    frame = json.loads(line)
    record(frame=frame)
    return frame


def request(method):
    frame = receive()
    assert frame["method"] == method
    return frame


def update(tag="agent_message_chunk", text="hello ", sid=SID, **fields):
    send(method="session/update", params={"sessionId": sid, "update": {
        "sessionUpdate": tag, "content": {"type": "text", "text": text}, **fields,
    }})


OVERSIZE = 300_000


def oversized(tag, **fields):
    """Send one progress update padded with SECRET to exactly OVERSIZE bytes."""
    def frame(pad):
        update = {"sessionUpdate": tag, **fields}
        if tag == "tool_call":
            update["content"] = [{"type": "content", "content": {"type": "text", "text": pad}}]
        elif tag == "tool_call_update":
            update["rawOutput"] = pad
        else:
            update["content"] = {"type": "text", "text": pad}
        return encode(method="session/update", params={"sessionId": SID, "update": update})
    short = len(frame(""))
    raw(frame((SECRET * OVERSIZE)[:OVERSIZE - short]))


def wait_release(name):
    until = time.monotonic() + 10
    while not Path(name).exists() and time.monotonic() < until:
        time.sleep(0.01)  # test-contract: latency poll the integration test release file
    assert Path(name).exists()


def permission(options, *, sid=SID, call=None, call_id="one"):
    send(id=19, method="session/request_permission", params={
        "sessionId": sid, "options": options, "toolCall": call or {"toolCallId": call_id, "title": SECRET},
    })



def overflow_after_release():
    until = time.monotonic() + 10
    while not Path("release-overflow").exists() and time.monotonic() < until:
        time.sleep(0.01)  # test-contract: latency wait for the pending control assertion
    assert Path("release-overflow").exists()
    sys.stderr.buffer.write(b"x" * ((256 << 10) + 1))
    sys.stderr.buffer.flush()



# Mirrors zeta's Neon option table (agy 1.5.23 shape, confirmed 2026-12-06); kept as literals so a table change fails here.
MODEL_ID, THINKING_ID = "model", "thought_level"
NEON, OTHER = "gemini-4-neon", "gemini-3-flash"
LEVELS = {NEON: ["low", "medium", "high", "xhigh"], OTHER: ["low", "high"]}
if SCENARIO == "level-missing":
    LEVELS[NEON] = ["low", "medium"]
HOSTILE = [OTHER, "\x1b[31mred", "line\nbreak", "x" * 200, *(f"m{n}" for n in range(36))]


def config_options(model, level, *, grouped=False):
    models = HOSTILE if SCENARIO == "hostile-values" else [
        OTHER, "gemini-4-pro" if SCENARIO == "neon-missing" else NEON,
    ]
    values = [{"value": value, "name": value} for value in models]
    if SCENARIO == "model-skipped":
        values.append({"value": "malformed"})
    if grouped:
        values = [{"group": "gemini", "name": "Gemini", "options": values}]
    options = [{"id": MODEL_ID, "name": "Model", "category": "model", "type": "select",
                "currentValue": model, "options": values}]
    if SCENARIO != "thinking-missing":
        options.append({"id": THINKING_ID, "name": "Thinking level", "category": "thought_level",
                        "type": "select", "currentValue": level,
                        "options": [{"value": value, "name": value} for value in LEVELS[model]]})
    return options


def set_option(option_id, values, stall):
    frame = request("session/set_config_option")
    params = frame["params"]
    assert params["configId"] == option_id and params["sessionId"] == SID
    assert params["value"] in values
    if SCENARIO == stall:
        signal.pause()
    return frame["id"], params["value"]


def select_choice(request_id, result, enabled, *, grouped=False):
    """Answer like the documented agy shape: a model select, then a model-dependent thinking select."""
    if enabled:
        result["configOptions"] = config_options(OTHER, LEVELS[OTHER][-1], grouped=grouped)
    send(id=request_id, result=result)
    if not enabled or SCENARIO in {"model-skipped", "neon-missing", "hostile-values"}:
        return
    request_id, model = set_option(MODEL_ID, [NEON], "model-stall")
    model = OTHER if SCENARIO == "model-mismatch" else model
    send(id=request_id, result={"configOptions": config_options(model, LEVELS[model][0], grouped=grouped)})
    if SCENARIO in {"model-mismatch", "thinking-missing", "level-missing"}:
        return
    request_id, level = set_option(THINKING_ID, LEVELS[NEON], "thinking-stall")
    if SCENARIO == "thinking-mismatch":
        level = "medium" if level == "low" else "low"
    model = OTHER if SCENARIO == "model-drift" else NEON
    send(id=request_id, result={"configOptions": config_options(model, level, grouped=grouped)})

def run():
    signal.alarm(25)
    record(pid=os.getpid(), cwd=os.getcwd(), sid=SID, scrubbed="ZETA_HOME" not in os.environ)
    init = request("initialize")
    assert init["params"]["protocolVersion"] == 1
    capabilities = init["params"]["clientCapabilities"]
    assert capabilities in ({}, {"session": {"configOptions": {}}})
    selecting = bool(capabilities)
    if SCENARIO == "first-use":
        assert selecting
    assert init["params"]["clientInfo"]["name"] == "zeta"
    if SCENARIO.startswith("stderr-"):
        sys.stderr.buffer.write(b"x" * ((256 << 10) + int(SCENARIO.split("-")[1])))
        sys.stderr.buffer.flush()
    version = {"version": 2, "version_type": "1"}.get(SCENARIO, 1)
    hello = {"protocolVersion": version}
    if SCENARIO.startswith("recover-"):
        hello["agentCapabilities"] = {"loadSession": True, "sessionCapabilities": (
            {"resume": {}} if SCENARIO == "recover-resume" else {}
        )}
    send(id=init["id"], result=hello)
    if SCENARIO == "duplicate_response":
        send(id=init["id"], result={**hello, "_meta": {"ignored": SECRET}})
    new = receive()
    if new is None:
        return
    if SCENARIO.startswith("recover-"):
        method = "session/resume" if SCENARIO == "recover-resume" else "session/load"
        assert new["method"] == method
        assert new["params"] == {"cwd": os.getcwd(), "mcpServers": [], "sessionId": SID}
        if method == "session/load":
            update("user_message_chunk", "durable prompt")
            update(text="du")
            update(text="rable answer")
            update("tool_call", content=[], toolCallId="replay-tool", title="Replay operation")
            update("tool_call_update", content=[], toolCallId="replay-tool", status="completed")
            update("user_message_chunk", "interrupted prompt")
            if SCENARIO == "recover-count":
                for _ in range(256):
                    update(text="x")
            if SCENARIO == "recover-bytes":
                update(text="x" * (256 << 10))
            if SCENARIO == "recover-stall":
                signal.pause()
            if SCENARIO == "recover-invalid":
                update(content={"type": "text", "badField": SECRET})
        select_choice(new["id"], {}, selecting, grouped=True)
        record(restored=True)
        while (frame := receive()) is not None:
            if frame["method"] == "session/prompt":
                assert frame["params"]["sessionId"] == SID
                update(text="first live answer")
                send(id=frame["id"], result={"stopReason": "end_turn"})
        return
    assert new["method"] == "session/new"
    assert new["params"] == {"cwd": os.getcwd(), "mcpServers": []}
    if SCENARIO in {"early_commands", "early_commands_mismatch"}:
        send(method="session/update", params={"sessionId": SID, "update": {
            "sessionUpdate": "available_commands_update", "availableCommands": [],
        }})
    select_choice(new["id"], {"sessionId": SECRET if SCENARIO == "early_commands_mismatch" else SID}, selecting)
    prompt = request("session/prompt")
    assert prompt["params"]["sessionId"] == SID
    assert prompt["params"]["prompt"] == [{"type": "text", "text": prompt["params"]["prompt"][0]["text"]}]
    task = prompt["params"]["prompt"][0]["text"]
    if SCENARIO == "first-use":
        # A fresh one-shot child has a profile body and task, but no queued delivery suffix.
        prefix = "Run the one-shot offline task.\n\nfirst-use-agy-"
        if task == prefix + "cancel-task":
            update("agent_thought_chunk", "waiting for cancellation")
        else:
            assert task == prefix + "complete-task", "unexpected first-use child prompt"
            update("agent_thought_chunk", "preparing offline result")
            while not Path("release-first-use").exists():
                time.sleep(0.01)  # test-contract: latency wait for the runner's observed progress gate
            update("tool_call", content=[], toolCallId="first-use-tool", title="offline inspection", status="completed")
            update(text="offline agy result")
            send(id=prompt["id"], result={"stopReason": "end_turn"})
        while receive() is not None:
            pass
        return
    if SCENARIO == "follow_up":
        until = time.monotonic() + 10
        while not Path("release-prompt").exists() and time.monotonic() < until:
            time.sleep(0.01)  # test-contract: latency poll the integration test release file
        assert Path("release-prompt").exists()

    if SCENARIO == "tool-start":
        update("tool_call", content=[], toolCallId="held-tool", title="Held\ninspection", status="in_progress")
        wait_release("release-step")
        update(text="tool finished")
        send(id=prompt["id"], result={"stopReason": "end_turn"})
        while receive() is not None:
            pass
        return
    if SCENARIO == "tool-oversize":
        # Each progress frame is exactly OVERSIZE bytes, over the 256 KiB progress cap and under the frame cap.
        oversized("tool_call", toolCallId="big-tool", title="Held inspection", status="in_progress")
        wait_release("release-step")
        oversized("tool_call_update", toolCallId="big-tool", status="completed")
        oversized("agent_thought_chunk")
        update(text="tool finished")
        send(id=prompt["id"], result={"stopReason": "end_turn"})
        while receive() is not None:
            pass
        return
    if SCENARIO in {"active-prompt", "idle-prompt"}:
        for index in range(10):
            if SCENARIO == "active-prompt" or index == 0:
                update(text="working\n")
            else:
                update("future_update", oversized="unused")
            # test-contract: latency a real ACP subprocess stays open between activity updates
            time.sleep(0.10)
        update(text="done")
        send(id=prompt["id"], result={"stopReason": "end_turn"})
        while receive() is not None:
            pass
        return
    if SCENARIO == "long-report":
        update(text="Retained opening.\n" + "é" * 25_000)
        update(text="\n```zeta-report\nstatus: failed\nsummary: Closing report after long output.\n```\n")
        send(id=prompt["id"], result={"stopReason": "end_turn"})
        while receive() is not None:
            pass
        return
    if SCENARIO == "partial-frame-failure":
        Path("inspection.txt").write_text("fixture artifact")
        update("tool_call", content=[], toolCallId="inspect", title="Inspect artifact", status="completed")
        update(text="Inspection reached the artifact.\n")
        update(text="Login at http://localhost:1455/auth/callback?code=oauthcallbackcanary5678&state=s\n")
        update(text="Authorization: Bearer ")
        update(text="fixturecredentialcanary1234\n" + "é" * 900 + "\n")
        update(text="reply-tail-canary\n" + "x" * 12_000)
        raw(b"raw-wire-canary " + b"x" * (1 << 20) + b"\n")
        while receive() is not None:
            pass
        return
    if SCENARIO == "partial-cut-failure":
        # The wire fails after a chunk cut a credential short of its redaction pattern.
        update(text="Checked the workspace.\n")
        update(text="Authorization: Bearer cutfragcanary")
        raw(b"x" * (1 << 20) + b"\n")
        while receive() is not None:
            pass
        return
    if SCENARIO == "text-stream":
        wait_release("release-text")
        update(text="live ")
        update(text="part")
        wait_release("release-step")
        update(text=" done")
        send(id=prompt["id"], result={"stopReason": "end_turn"})
        while receive() is not None:
            pass
        return
    if SCENARIO.startswith("controls-"):
        scenario = SCENARIO.removeprefix("controls-")
        options = [{"kind": kind, "optionId": oid, "name": name} for kind, oid, name in [
            ("allow_always", "sticky-a", "Persist in vendor"),
            ("reject_once", "odd-deny", "Decline this operation"),
            ("allow_once", "odd-allow", "Permit this operation"),
            ("reject_always", "sticky-r", "Never in vendor"),
        ]]
        if scenario == "absent":
            options = []
        elif scenario == "ambiguous":
            options.append({**options[2], "optionId": "another"})
        elif scenario == "duplicate":
            options[0]["optionId"] = options[2]["optionId"]
        elif scenario == "always":
            options = [options[0], options[3]]
        elif scenario == "unknown":
            options[2]["kind"] = "future_kind"
        if scenario in {"announced", "telemetry"}:
            update("tool_call", content=[], toolCallId="one", title="Inspect workspace", status="pending")
        if scenario == "telemetry":
            permission(options, call={"toolCallId": "one", "title": "Inspect workspace",
                                      "locations": [{"path": "sample.txt"}],
                                      "rawInput": {"token": "fixture-nested-secret"}})
        elif scenario == "command":
            # The observed agy shape: the command line is rawInput.CommandLine and the title.
            line = Path("command-line").read_text()
            permission(options, call={"toolCallId": "one", "title": line, "kind": "execute",
                                      "rawInput": {"CommandLine": line, "WaitMsBeforeAsync": 5000}})
        else:
            permission(options, call={"toolCallId": "one", "title": "Inspect workspace", "kind": "execute",
                                      "locations": [{"path": "sample.txt"}], "rawInput": {"command": "fake-op"}})
        if scenario == "restart":
            # Keep the old leader attributable after serve loses its ACP pipes.
            signal.pause()
        if scenario == "overflow":
            overflow_after_release()
        if scenario == "cancel":
            until = time.monotonic() + 10
            while not Path("release-control").exists() and time.monotonic() < until:
                time.sleep(0.01)  # test-contract: latency poll the integration test release file
            assert Path("release-control").exists()
            send(method="$/cancel_request", params={"requestId": 19})
        while (response := receive()) is not None:
            if response.get("id") == 19:
                break
        if response is None:
            return
        if scenario == "unknown":
            while receive() is not None:
                pass
            return
        if Path("hold-step").exists():
            wait_release("release-step")
        if scenario == "telemetry":
            update("tool_call_update", content=[], toolCallId="one", rawOutput={"lines": ["one", "two"]})
            update("tool_call_update", content=[], toolCallId="one", rawOutput={"oversized": "x" * 70_000})
            update(text="permission finished sk-")
            update(text="C" * 40)
        else:
            update(text="permission finished")
        send(id=prompt["id"], result={"stopReason": "end_turn"})
        while receive() is not None:
            pass
        return
    if SCENARIO.startswith("question-"):
        case = SCENARIO.removeprefix("question-")
        chunks, stop = json.loads(task.split("\n\n")[-1])
        for chunk in chunks:
            update(text=chunk)
        if case == "streaming":
            record(ready=True)
            until = time.monotonic() + 10
            while not Path("release-question").exists() and time.monotonic() < until:
                time.sleep(0.01)  # test-contract: latency poll the integration test release file
            assert Path("release-question").exists()
        if case == "tool-after":
            update(tag="tool_call", content=[], toolCallId="after", title="unexpected tool")
        send(id=prompt["id"], result={"stopReason": stop})
        if case == "overflow":
            overflow_after_release()
        while (frame := receive()) is not None:
            if frame.get("method") == "session/prompt":
                update(text="answer received\n\n```zeta-report\nstatus: done\nsummary: answer received\n```")
                send(id=frame["id"], result={"stopReason": "end_turn"})
        return

    if SCENARIO == "script":
        # Each prompt gets the next scripted reply; the last reply repeats.
        replies = json.loads(task.split("\n\n")[-1])
        frame, index = prompt, 0
        while frame is not None:
            if frame.get("method") == "session/prompt":
                record(prompt=index)
                update(text=replies[min(index, len(replies) - 1)])
                send(id=frame["id"], result={"stopReason": "end_turn"})
                index += 1
            frame = receive()
        return
    if SCENARIO == "agent-error-callback":
        send(id=prompt["id"], error={"code": -32603, "message": "Login failed", "data":
                                     "http://localhost:1455/auth/callback?code=oauthcodecanary9876&state=s"})
        while receive() is not None:
            pass
        return
    if SCENARIO == "agent-error":
        # The first prompt fails as agy reports a turn error; a retry in the same session answers.
        send(id=prompt["id"], error={"code": -32603, "message": "Internal error",
                                     "data": "RESOURCE_EXHAUSTED:\x1b[31m quota\n" + "x" * 400})
        while (frame := receive()) is not None:
            if frame.get("method") == "session/prompt":
                assert frame["params"]["sessionId"] == SID
                update(text="after reset")
                send(id=frame["id"], result={"stopReason": "end_turn"})
        return
    if SCENARIO.startswith("output-"):
        update(text="é" * (5000 + int(SCENARIO.split("-")[1])))
        send(id=prompt["id"], result={"stopReason": "end_turn"})
        while receive() is not None:
            pass
        return
    match SCENARIO:
        case "future-update":
            update("agent_thought_chunk", text="sk-")
            update("future_update", rawOutput={"token": "future-fixture-secret"})
            update("future_update", oversized="x" * 70_000)
            update("agent_thought_chunk", text="D" * 40)
        case "utf8":
            raw(b"\xff" + SECRET.encode() + b"\n")
        case "json":
            raw(b'{"' + SECRET.encode() + b'"\n')
        case "batch":
            raw(json.dumps([SECRET]).encode() + b"\n")
        case "envelope":
            send(id=prompt["id"], method=SECRET, result={})
        case "id":
            send(id=True, error={"code": 1, "message": SECRET})
        case "update_schema":
            update(content={"type": "text", "badField": SECRET})
        case "wrong_session":
            update(sid=SECRET)
        case "oversize":
            raw(SECRET.encode() * (2**20 // len(SECRET) + 1))
            signal.pause()
        case "aggregate":
            for _ in range(25):
                send(method="unknown/large", params={"padding": SECRET * 40_000})
        case "exit":
            os._exit(17)
        case "partial_final":
            raw(encode(id=prompt["id"], result={"stopReason": "end_turn"}).rstrip(b"\n"))
            os.close(sys.stdout.fileno())
            signal.pause()
        case "stdout_eof":
            os.close(sys.stdout.fileno())
            signal.pause()  # EOF must reach the client before the process exits.
            return
        case "permission_schema":
            permission([{"name": SECRET}])
        case "permission":
            permission([{"kind": "allow_once", "optionId": "once", "name": "Once"}])
            assert receive()["result"]["outcome"] == {"outcome": "cancelled"}
        case "unoffered_update":
            update(tag="subagent_update", text=SECRET)
        case "unoffered":
            send(method="auth/status_update", params={"secret": SECRET})
        case "auth":
            send(id=prompt["id"], error={"code": -32000, "message": SECRET, "data": SECRET})
    if SCENARIO in {
        "utf8", "json", "batch", "envelope", "id", "update_schema", "wrong_session", "aggregate",
        "permission_schema", "unoffered", "unoffered_update", "auth",
    }:
        while receive() is not None:
            pass
        return
    if SCENARIO != "future-update":
        update(tag="agent_thought_chunk", text="thinking")
    update(tag="tool_call", content=[], toolCallId="tool", title="inspect", status="completed", rawInput=SECRET, rawOutput=SECRET)
    update(text="hello \x1b\u202e\u200b\U000e0041")
    update(text=task)
    send(id=prompt["id"], result={"stopReason": "end_turn"})
    while receive() is not None:
        pass


if __name__ == "__main__":
    run()
