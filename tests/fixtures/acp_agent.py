#!/usr/bin/env python3
"""A wire-level fake ACP Agent. It never invokes another Agent or a model."""

import json
import os
import signal
import sys
from pathlib import Path

SCENARIO, = sys.argv[1:]
LEDGER = Path("wire.jsonl")
SECRET = "untrusted-wire-marker"
SID = f'fake-session-{os.getpid()}'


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


def permission(options, *, sid=SID, call=None, call_id="one"):
    send(id=19, method="session/request_permission", params={
        "sessionId": sid, "options": options, "toolCall": call or {"toolCallId": call_id, "title": SECRET},
    })



def approval_scenario(prompt):
    mode = SCENARIO.removeprefix("approval_")
    if mode == "surface":
        mode = "cancel" if prompt["params"]["prompt"][0]["text"] == "hold" else "plain"
        update(tag="agent_thought_chunk", text="checking fixture")
        update(text="fixture progress")
    options = [{"name": SECRET, "optionId": kind, "kind": kind} for kind in (
        "allow_always", "reject_always", "allow_once", "reject_once",
    ) if kind != mode.removeprefix("no_")]
    call = {
        "toolCallId": "operation", "title": "read \x1b\u202e\u200b\U000e0041 input", "kind": "read",
        "locations": [{"path": "/work/" + "long-" * 34 + "input.txt", "line": 4}],
        "content": [
            {"type": "content", "content": {"type": "text", "text": "read this file"}},
            {"type": "terminal", "terminalId": SECRET},
        ],
        "rawInput": SECRET, "rawOutput": SECRET, "_meta": {"path": SECRET},
    }
    if mode == "history":
        send(method="session/update", params={"sessionId": SID, "update": {
            "sessionUpdate": "tool_call_update", "toolCallId": "operation", "title": "prior title",
            "kind": "delete", "locations": [{"path": "/prior/path"}],
        }})
    if mode == "large_string":
        call["locations"][0]["path"] = "é" * 2049
    if mode == "large_total":
        call["locations"] = [{"path": "x" * 4000}] * 5
    if mode == "large_count":
        call["locations"] *= 32
    if mode == "no_details":
        call.pop("locations")
    if mode == "bad_kind":
        options[0]["kind"] = SECRET
    if mode == "duplicate_option":
        options.append(options[0])
    if mode == "empty_options":
        options.clear()
    if mode == "empty_call":
        call["toolCallId"] = ""
    if mode == "late":
        # Deliver both ordered frames before the client can react to prompt completion.
        raw(encode(id=prompt["id"], result={"stopReason": "end_turn"}) + encode(
            id=19, method="session/request_permission", params={
                "sessionId": SID, "options": options, "toolCall": call,
            },
        ))
    else:
        permission(options, sid=SECRET if mode == "wrong_session" else SID, call=call)
    if mode == "duplicate":
        signal.sigwait({signal.SIGUSR1})
        permission(options, call=call)
    while (reply := receive()) is not None and reply.get("method") == "$/cancel_request":
        pass
    if reply is None:
        return
    assert reply["id"] == 19
    if mode == "repeat":
        permission(options, call=call)
    if mode not in {"cancel", "late", "post_cancel", "timeout"}:
        send(id=prompt["id"], result={"stopReason": "end_turn"})
    while (frame := receive()) is not None:
        if frame.get("method") == "session/cancel" and mode in {"cancel", "post_cancel", "timeout"}:
            if mode == "post_cancel":
                permission(options, call_id="after-cancel")
                assert receive()["result"]["outcome"] == {"outcome": "cancelled"}
            send(id=prompt["id"], result={"stopReason": "cancelled"})
        if frame.get("method") == "session/close":
            send(id=frame["id"], result={})

def run():
    signal.alarm(25)
    if SCENARIO == "approval_duplicate":
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
    if SCENARIO == "ignore_cancel":
        child = os.fork()
        if not child:
            signal.pause()
            os._exit(0)

        def term(*_):
            _, status = os.waitpid(child, 0)
            record(term=True, child=child, child_signal=os.WTERMSIG(status))

        signal.signal(signal.SIGTERM, term)
    elif SCENARIO in {"utf8", "json", "batch", "envelope", "id", "permission_schema"}:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    record(pid=os.getpid(), cwd=os.getcwd(), sid=SID, scrubbed="ZETA_HOME" not in os.environ)
    if SCENARIO == "before_initialize":
        signal.pause()
        return
    init = request("initialize")
    assert init["params"]["protocolVersion"] == 1
    assert init["params"]["clientCapabilities"] == {}
    assert init["params"]["clientInfo"]["name"] == "zeta"
    version = {"version": 2, "version_type": "1"}.get(SCENARIO, 1)
    hello = {"protocolVersion": version}
    if SCENARIO in {"close", "ignore_cancel", "permission_cancel", "advertised"}:
        hello["agentCapabilities"] = {"sessionCapabilities": {"close": {}}}
    send(id=init["id"], result=hello)
    if SCENARIO == "duplicate_response":
        send(id=init["id"], result={**hello, "_meta": {"ignored": SECRET}})
    new = receive()
    if new is None:
        return
    assert new["method"] == "session/new"
    assert new["params"] == {"cwd": os.getcwd(), "mcpServers": []}
    if SCENARIO == "new":
        while receive() is not None:
            pass
        return
    if SCENARIO in {"early_commands", "early_commands_mismatch"}:
        send(method="session/update", params={"sessionId": SID, "update": {
            "sessionUpdate": "available_commands_update", "availableCommands": [],
        }})
    send(id=new["id"], result={"sessionId": SECRET if SCENARIO == "early_commands_mismatch" else SID})
    prompt = request("session/prompt")
    assert prompt["params"]["sessionId"] == SID
    assert prompt["params"]["prompt"] == [{"type": "text", "text": prompt["params"]["prompt"][0]["text"]}]
    task = prompt["params"]["prompt"][0]["text"]

    if SCENARIO.startswith("approval_"):
        approval_scenario(prompt)
        return
    match SCENARIO:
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
        case "stdout_eof":
            os.close(sys.stdout.fileno())
            signal.pause()  # EOF must reach the client before the process exits.
            return
        case "permission_schema":
            permission([{"name": SECRET}])
        case "duplicate_request" | "permission" | "permission_cancel":
            options = [{"kind": "allow_once", "optionId": "once", "name": "Once"}]
            permission(options)
            if SCENARIO == "duplicate_request":
                permission(options)
            elif SCENARIO == "permission":
                for _ in range(2):
                    reply = receive()
                    assert reply["id"] == 19
                    assert reply["result"]["outcome"] == {"outcome": "cancelled"}
                    if _ == 0:
                        permission(options, call_id="two")
        case "stderr":
            data = SECRET.encode() * 2048
            for _ in range(128):
                sys.stderr.buffer.write(data)
            sys.stderr.buffer.flush()
        case "unknown_update":
            update(tag="future_update", text=SECRET)
        case "unknown_method":
            send(method=SECRET, params={"text": SECRET})
        case "ignored_update":
            update(tag="user_message_chunk", text=SECRET)
        case "update_metadata":
            send(method="session/update", params={
                "sessionId": SID, "update": {"sessionUpdate": "agent_message_chunk",
                                             "content": {"type": "text", "text": "safe "}},
                "_meta": {"session_id": SECRET, "update": SECRET},
            })
        case "unoffered_update":
            update(tag="subagent_update", text=SECRET)
        case "unoffered":
            send(method="auth/status_update", params={"secret": SECRET})
        case "advertised":
            for i, method in enumerate((SECRET, "fs/read_text_file", "terminal/kill"), 100):
                send(id=i, method=method, params={"extra": SECRET, "sessionId": SID, "terminalId": SECRET})
                assert receive() == {"jsonrpc": "2.0", "id": i, "error": {
                    "message": "Method not found", "code": -32601,
                }}
        case "auth":
            send(id=prompt["id"], error={"code": -32000, "message": SECRET, "data": SECRET})
        case "progress":
            update(text="é" * (180 << 10))
            update(text="second")
    if SCENARIO in {
        "utf8", "json", "batch", "envelope", "id", "update_schema", "wrong_session", "aggregate",
        "duplicate_request", "permission_schema", "unoffered", "unoffered_update", "auth",
    }:
        while receive() is not None:
            pass
        return
    if SCENARIO not in {"prompt", "ignore_cancel", "permission_cancel", "timeout"}:
        update(tag="agent_thought_chunk", text="thinking")
        update(tag="tool_call", content=[], toolCallId="tool", title="inspect", status="completed", rawInput=SECRET, rawOutput=SECRET)
        update(text="hello \x1b\u202e\u200b\U000e0041")
        update(text=task)
        send(id=prompt["id"], result={"stopReason": "end_turn"})
    while (frame := receive()) is not None:
        if frame.get("method") == "session/cancel":
            assert frame["params"] == {"sessionId": SID}
            if SCENARIO != "ignore_cancel":
                send(id=prompt["id"], result={"stopReason": "cancelled"})
        if frame.get("method") == "session/close":
            assert frame["params"] == {"sessionId": SID}
            if SCENARIO not in {"close", "ignore_cancel"}:
                send(id=frame["id"], result={})
    if SCENARIO == "ignore_cancel":
        while True:
            signal.pause()


if __name__ == "__main__":
    run()
