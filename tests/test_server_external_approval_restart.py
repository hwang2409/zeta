"""Recover an external approval after an owned serve process is killed."""

import asyncio
import json
import os
import signal
import sys
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_contract import ServeContract
from zeta.tools._shared import _external_identity as platform
from zeta.tools._shared.tool_process_record import ExternalLaunch

pytest_plugins = ("tests.support.socket_fixtures",)
_FEATURES = ("child_run_control_v1", "child_run_events", "child_runs", "approval_restart_reason")


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.asyncio
async def test_external_restart_with_pending_approval(tmp_path, monkeypatch):
    home = tmp_path / "home"
    profiles = home / "agents"
    home.mkdir(mode=0o700)
    profiles.mkdir()
    (profiles / "external-fixture.md").write_text(
        "---\nname: external-fixture\ndescription: offline fixture\nharness: agy\n"
        "accepts_follow_ups: true\n---\nOffline fixture.\n"
    )
    fixture = Path(__file__).parent / "fixtures" / "acp_agent.py"

    def configure(scenario):
        (home / "acp.json").write_text(json.dumps({"agents": {
            "agy": {"command": sys.executable, "args": [str(fixture), scenario]},
        }}))

    configure("controls-restart")
    owned = await ServeContract.start(tmp_path, "unix")
    old = None
    stopped = False
    try:
        try:
            client = await owned.connect()
            await client.request("hello", "hello", {"protocol_version": "1.2", "features": ["session_replay_seq", *_FEATURES]})
            created = await client.request("new", "new_session", {"provider": "codex"})
            scope = {"session_id": created["result"]["session"]["session_id"]}
            joined = await client.request("join", "session_history_and_subscribe", scope)
            assert "result" in joined, joined
            spawned = await client.request("spawn", "child_run_spawn", {
                **scope, "agent_type": "external-fixture", "model": "gemini-4-neon-high", "task": "interrupted prompt", "cwd": str(tmp_path),
            })
            run_id = spawned["result"]["data"]["run_id"]
            approval = await client.event("approval_request")
            assert approval["agent_instance_id"] == run_id
            old = await asyncio.to_thread(platform.identity, _rows(tmp_path / "wire.jsonl")[0]["pid"])
            assert old is not None and old.pid == old.pgid == old.sid and not old.zombie
            owned._process.kill()
            stopped = True
            await await_or_fail(owned._process.communicate(), what="reap hard-stopped serve")
            assert owned._process.returncode == -signal.SIGKILL
        finally:
            if not stopped:
                await owned.close()
            else:
                await client.close()

        current = await asyncio.to_thread(platform.identity, old.pid)
        assert current is not None and current.birth == old.birth and not current.zombie
        configure("recover-resume")
        child_log = home / "sessions" / scope["session_id"] / "agents" / run_id.rsplit(":", 1)[1] / "conversation.jsonl"

        def resolutions():
            return [row["data"] for row in _rows(child_log) if row["type"] == "approval_resolution"]

        assert resolutions() == []
        def forbidden(launch):
            pytest.fail("recovery launched over an unowned external process")

        # test-contract: seam reject replacement acquisition before exec
        monkeypatch.setattr(ExternalLaunch, "__enter__", forbidden)
        wire_before = (tmp_path / "wire.jsonl").read_bytes()
        for _ in range(2):
            server = replay_server(home, "unix", lambda *_: (FakeBackend([]), "offline"))
            async with AsyncExitStack() as cleanup:
                cleanup.push_async_callback(server.close)
                client = await connect_replay(server, "unix")
                cleanup.push_async_callback(client.close)
                await negotiate(client, extra=_FEATURES, protocol_version="1.2")
                resumed = await client.request(2, "resume", scope)
                assert "result" in resumed, resumed
                assert (tmp_path / "wire.jsonl").read_bytes() == wire_before
                history = await client.request(3, "session_history", scope)
                end, = [row for row in history["result"]["messages"] if row.get("event") == "approval_end"]
                assert end["request_id"] == approval["request_id"]
                assert end["data"] == {"decision": "abort", "reason": "server_restarted"}
                resolution, = resolutions()
                assert resolution["request_id"] == approval["tool_call"]["id"]
                assert (resolution["decision"], resolution["reason"]) == ("abort", "server_restarted")
                current = await asyncio.to_thread(platform.identity, old.pid)
                assert current is not None and current.birth == old.birth and not current.zombie
    finally:
        if old is not None:
            current = await asyncio.to_thread(platform.identity, old.pid)
            if current is not None and current.birth == old.birth and not current.zombie:
                os.kill(old.pid, signal.SIGKILL)
