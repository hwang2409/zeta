#!/usr/bin/env python3
"""A wire-level fake ACP Agent. It never invokes another Agent or a model."""

import json
import os
import signal
import sys
import time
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



def run():
    signal.alarm(25)
    if SCENARIO in {"utf8", "json", "batch", "envelope", "id", "permission_schema"}:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    record(pid=os.getpid(), cwd=os.getcwd(), sid=SID, scrubbed="ZETA_HOME" not in os.environ)
    init = request("initialize")
    assert init["params"]["protocolVersion"] == 1
    assert init["params"]["clientCapabilities"] == {}
    assert init["params"]["clientInfo"]["name"] == "zeta"
    version = {"version": 2, "version_type": "1"}.get(SCENARIO, 1)
    hello = {"protocolVersion": version}
    send(id=init["id"], result=hello)
    if SCENARIO == "duplicate_response":
        send(id=init["id"], result={**hello, "_meta": {"ignored": SECRET}})
    new = receive()
    if new is None:
        return
    assert new["method"] == "session/new"
    assert new["params"] == {"cwd": os.getcwd(), "mcpServers": []}
    if SCENARIO in {"early_commands", "early_commands_mismatch"}:
        send(method="session/update", params={"sessionId": SID, "update": {
            "sessionUpdate": "available_commands_update", "availableCommands": [],
        }})
    send(id=new["id"], result={"sessionId": SECRET if SCENARIO == "early_commands_mismatch" else SID})
    prompt = request("session/prompt")
    assert prompt["params"]["sessionId"] == SID
    assert prompt["params"]["prompt"] == [{"type": "text", "text": prompt["params"]["prompt"][0]["text"]}]
    task = prompt["params"]["prompt"][0]["text"]
    if SCENARIO == "follow_up":
        until = time.monotonic() + 10
        while not Path("release-prompt").exists() and time.monotonic() < until:
            time.sleep(0.01)  # test-contract: latency poll the integration test release file
        assert Path("release-prompt").exists()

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
    update(tag="agent_thought_chunk", text="thinking")
    update(tag="tool_call", content=[], toolCallId="tool", title="inspect", status="completed", rawInput=SECRET, rawOutput=SECRET)
    update(text="hello \x1b\u202e\u200b\U000e0041")
    update(text=task)
    send(id=prompt["id"], result={"stopReason": "end_turn"})
    while receive() is not None:
        pass


if __name__ == "__main__":
    run()
