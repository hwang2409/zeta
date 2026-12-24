from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from tests.support.server_client import event, request
from tests.support.sockets import short_socket_path as _socket_path
from zeta.core.session_operation import OPERATION_FILE
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.remote_sync import LocalTransport, push_session
from zeta.storage_format import StorageFormatError, advance, open_writer, verify

pytest_plugins = ("tests.support.socket_fixtures",)


def _entrypoint() -> Path:
    path = Path(sys.executable).with_name("zeta")
    assert path.is_file(), (
        f"installed zeta entrypoint not found beside {sys.executable}"
    )
    return path


async def _start_server(home: Path, socket_path: Path, cwd: Path):
    environment = os.environ.copy()
    environment["ZETA_HOME"] = str(home)
    environment["ZETA_TEST_SCRIPTED_PROVIDER"] = "1"
    return await asyncio.create_subprocess_exec(
        _entrypoint(),
        "serve",
        "--socket",
        str(socket_path),
        "--provider",
        "codex",
        "--cwd",
        str(cwd),
        "--no-auto-memory",
        env=environment,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def _connect_ready(
    process: asyncio.subprocess.Process, socket_path: Path, default_socket: Path,
    *, features: tuple[str, ...] = (),
):
    async with asyncio.timeout(30):
        while True:
            assert not default_socket.exists(), "zeta serve ignored the --socket path"
            assert process.returncode is None, await _process_output(process)
            try:
                reader, writer = await asyncio.open_unix_connection(str(socket_path))
            except (FileNotFoundError, ConnectionRefusedError):
                await asyncio.sleep(0)
                continue
            break
    hello = (
        await request(reader, writer, "hello", "hello", {
            "protocol_version": "1.2", "features": list(features),
        })
    )[-1]
    assert hello["result"]["server"] == "zeta"
    return reader, writer, hello["result"]


async def _process_output(process: asyncio.subprocess.Process) -> str:
    stdout, stderr = await process.communicate()
    return (stdout + stderr).decode(errors="replace")


async def _send(reader, writer, request_id: str, text: str) -> None:
    sent = (await request(reader, writer, request_id, "send", {"text": text}))[-1]
    assert sent["result"]["accepted"] is True
    reply = await event(reader, "assistant_message")
    assert reply["message"]["content"] == [
        {"type": "text", "text": f"you said: {text}"}
    ]
    await event(reader, "agent_end")


async def _stop(process: asyncio.subprocess.Process, socket_path: Path) -> None:
    process.send_signal(signal.SIGTERM)
    output = await _process_output(process)
    assert process.returncode == 0, output
    assert not socket_path.exists(), "SIGTERM left the serve socket behind"


@asynccontextmanager
async def _serve_process(
    home: Path, socket_path: Path, cwd: Path, *, features=("served_turn_end",),
):
    process = await _start_server(home, socket_path, cwd)
    try:
        reader, writer, hello = await _connect_ready(
            process, socket_path, home / "run" / "serve.sock", features=features,
        )
        try:
            yield reader, writer, hello
            await _stop(process, socket_path)
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        if process.returncode is None:
            process.kill()
            await process.communicate()


def _assert_runtime_lease_released(home: Path, session_id: str) -> None:
    lease_path = home / "sessions" / session_id / "runtime.lease"
    with lease_path.open("r+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pytest.fail("SIGTERM left the session runtime lease held")
        finally:
            fcntl.flock(lease, fcntl.LOCK_UN)


def _message_texts(messages: list[dict[str, object]], role: str) -> list[str]:
    return [
        block["text"]
        for message in messages
        if message["role"] == role
        for block in message["content"]
        if block["type"] == "text"
    ]


def test_installed_serve_refuses_public_socket_directory(tmp_path: Path) -> None:
    socket_path = _socket_path(tmp_path)
    socket_path.parent.chmod(0o755)
    environment = os.environ.copy()
    environment["ZETA_HOME"] = str(tmp_path / "home")
    result = subprocess.run(
        [_entrypoint(), "serve", "--socket", str(socket_path), "--provider", "codex"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert "zeta serve:" in result.stderr
    assert str(socket_path.parent.resolve()) in result.stderr
    assert "private owner-only directory" in result.stderr
    assert "Traceback" not in result.stderr


def test_installed_serve_refuses_held_socket_lock_without_traceback(tmp_path: Path) -> None:
    socket_path = tmp_path / "run" / "serve.sock"
    socket_path.parent.mkdir(mode=0o700)
    with socket_path.with_suffix(".sock.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(
            [_entrypoint(), "serve", "--provider", "codex", "--no-auto-memory"],
            env={
                **os.environ,
                "ZETA_HOME": str(tmp_path),
                "ZETA_TEST_SCRIPTED_PROVIDER": "1",
            },
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    assert result.returncode == 1, result.stderr
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    expected = (
        f"zeta serve: a server is already listening on {socket_path}. "
        "Connect your client to that socket, or stop the running server before retrying."
    )
    assert result.stderr.splitlines() == [expected]


@pytest.mark.asyncio
async def test_installed_serve_process_survives_reconnect_and_restart(
    tmp_path: Path,
) -> None:
    token = hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]
    home = Path("/tmp").resolve() / f"zeta-process-{token}-home"
    socket_path = _socket_path(tmp_path)
    default_socket = home / "run" / "serve.sock"
    processes: list[asyncio.subprocess.Process] = []
    writers: list[asyncio.StreamWriter] = []

    try:
        async with asyncio.timeout(90):
            first = await _start_server(home, socket_path, tmp_path)
            processes.append(first)
            reader, writer, _ = await _connect_ready(first, socket_path, default_socket)
            writers.append(writer)

            created = (await request(reader, writer, "new", "new_session", {}))[-1]
            session_id = created["result"]["session"]["session_id"]
            await _send(reader, writer, "first", "first process turn")

            writer.close()
            await writer.wait_closed()
            writers.remove(writer)

            reader, writer, _ = await _connect_ready(first, socket_path, default_socket)
            writers.append(writer)
            resumed = (
                await request(
                    reader, writer, "resume", "resume", {"session_id": session_id}
                )
            )[-1]
            assert resumed["result"]["session"]["session_id"] == session_id
            await _send(reader, writer, "second", "reconnected turn")

            await _stop(first, socket_path)
            _assert_runtime_lease_released(home, session_id)
            writer.close()
            await writer.wait_closed()
            writers.remove(writer)

            second = await _start_server(home, socket_path, tmp_path)
            processes.append(second)
            reader, writer, _ = await _connect_ready(second, socket_path, default_socket)
            writers.append(writer)
            resumed = (
                await request(
                    reader, writer, "resume-again", "resume", {"session_id": session_id}
                )
            )[-1]
            assert resumed["result"]["session"]["session_id"] == session_id

            history = (
                await request(
                    reader,
                    writer,
                    "history",
                    "session_history",
                    {"session_id": session_id},
                )
            )[-1]["result"]["messages"]
            assert _message_texts(history, "user") == [
                "first process turn",
                "reconnected turn",
            ]
            assert _message_texts(history, "assistant") == [
                "you said: first process turn",
                "you said: reconnected turn",
            ]

            await _stop(second, socket_path)
            _assert_runtime_lease_released(home, session_id)
    finally:
        for writer in writers:
            writer.close()
            await writer.wait_closed()
        for process in processes:
            if process.returncode is None:
                process.kill()
                await process.communicate()
        socket_path.unlink(missing_ok=True)
        Path(f"{socket_path}.lock").unlink(missing_ok=True)
        shutil.rmtree(home, ignore_errors=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("origin", "torn"), [("relay", False), ("local", False), ("relay", True)])
async def test_completed_inbox_wake_does_not_repeat_after_sigterm(
    tmp_path: Path, origin: str, torn: bool,
) -> None:
    home = tmp_path / "home"
    socket_path = _socket_path(tmp_path)
    registry = ProjectRegistry(home / "projects")
    message_id = "c" * 32
    try:
        project = await asyncio.to_thread(registry.create_project, "project", "wake test", tmp_path)
        project_id = project.project_id
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        async with asyncio.timeout(hang_guard(45)):
            async with _serve_process(home, socket_path, tmp_path) as (reader, writer, _):
                created = (await request(reader, writer, "new", "new_session"))[-1]
                sid = created["result"]["session"]["session_id"]
                if origin == "relay":
                    envelope = {
                        "id": message_id,
                        "from": f"remote/{project_id}/sender",
                        "from_session_id": "a" * 32,
                        "to": f"local/{project_id}/receiver",
                        "to_session_id": sid,
                        "kind": "info",
                        "title": "An update",
                        "body": "Hello from the relay",
                        "created_at": "2026-12-01T01:00:00Z",
                        "expires_at": "2026-12-02T01:00:00Z",
                        "in_reply_to": None,
                    }
                    assert await asyncio.to_thread(
                        inbox.publish_relay_information, envelope,
                        recipient_project=project_id, recipient_session=sid,
                    ) == "imported"
                else:
                    assert await asyncio.to_thread(
                        inbox.send_user, from_project=project_id, from_session=sid,
                        to_project=project_id, to_session=sid, kind="info", title="An update",
                        body="Hello from the local inbox", message_id=message_id,
                    ) == message_id
                start = await event(reader, "turn_start")
                [cause] = start["data"]["cause"]
                assert cause["kind"] == "project_inbox"
                assert [item["message_id"] for item in cause["messages"]] == [message_id]
                await event(reader, "agent_end")

            transcript = home / "sessions" / sid / "conversation.jsonl"
            lines = transcript.read_bytes().splitlines(keepends=True)
            rows = [json.loads(line) for line in lines]
            assert any(row["type"] == "turn_end" and row["data"] == {
                "turn_id": start["data"]["turn_id"], "reason": "completed",
            } for row in rows)
            assert any(row["type"] == "notification_ack" and row["data"]["notification_id"]
                       == cause["notification_id"] for row in rows)
            [unread] = (await asyncio.to_thread(inbox.read, project_id))["new"]
            assert unread["id"] == message_id
            if torn:
                # Simulate a durable prefix of the append: keep the receipt but
                # lose the final turn_end row. It must not suppress retry.
                end_index = next(i for i, row in enumerate(rows) if row["type"] == "turn_end")
                assert rows[end_index - 1]["data"].get("message_ids") == [message_id]
                if origin == "relay":
                    assert rows[end_index + 1]["data"] == {
                        "op": "terminal", "turn_id": start["data"]["turn_id"], "state": "completed",
                    }
                transcript.write_bytes(b"".join(lines[:end_index]))
            [claim] = (home / "projects" / project_id / "inbox" / "wake").glob("*.wake")
            # Expire the real 10-second claim without a wall-clock sleep.
            expired = time.time() - 11
            os.utime(claim, (expired, expired))

            async with _serve_process(home, socket_path, tmp_path) as (reader, writer, _):
                resumed = (await request(reader, writer, "resume", "resume", {"session_id": sid}))[-1]
                assert resumed["result"]["session"]["session_id"] == sid
                if origin == "relay" and not torn:
                    assert await asyncio.to_thread(
                        inbox.publish_relay_information, envelope,
                        recipient_project=project_id, recipient_session=sid,
                    ) == "duplicate"
                if torn:
                    await event(reader, "agent_end")
                else:
                    try:
                        async with asyncio.timeout(1):
                            await event(reader, "agent_end")
                    except TimeoutError:
                        pass

            rows = [json.loads(line) for line in transcript.read_text().splitlines()]
            notices = [row for row in rows if row["type"] == "notification"
                       and row["data"].get("message_ids") == [message_id]]
            if torn:
                assert len(notices) == 2, "the unfinished inbox wake did not retry"
            else:
                assert len(notices) == 1, "direct resume re-notified the completed inbox wake"
            assert sum(row["type"] == "turn_end" for row in rows) == 1
    finally:
        registry._storage_lease.close()


async def _advance_operation_home(home: Path):
    return await asyncio.to_thread(
        subprocess.run,
        [_entrypoint(), "storage-format", "advance", "--expected-epoch", "16", "--target-epoch", "17"],
        env={**os.environ, "ZETA_HOME": str(home)},
        capture_output=True, text=True, timeout=hang_guard(30), check=False,
    )


@pytest.mark.asyncio
@pytest.mark.platform
async def test_operation_activation_requires_offline_advance(tmp_path: Path) -> None:
    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=16)
    socket_path = _socket_path(tmp_path)
    feature = "idempotent_new_session_v1"
    operation = {"operation_id": "activate-after-restart"}
    async with _serve_process(home, socket_path, tmp_path, features=(feature,)) as (reader, writer, hello):
        assert feature not in hello["capabilities"].get("features", [])
        rejected, = await request(reader, writer, "operation", "new_session", operation)
        assert rejected["error"]["code"] == -32602
        assert not list((home / "sessions").glob("*/meta.json"))
        legacy, = await request(reader, writer, "legacy", "new_session")
        assert set(legacy["result"]) == {"session"}
        sid = legacy["result"]["session"]["session_id"]
        metadata = home / "sessions" / sid / "meta.json"
        before = metadata.read_bytes()
        blocked = await _advance_operation_home(home)
        assert blocked.returncode != 0 and "active writers" in blocked.stderr
    assert verify(home).writer_epoch == 16  # A compatible launch did not advance it.

    advanced = await _advance_operation_home(home)
    assert advanced.returncode == 0, advanced.stderr
    assert verify(home).writer_epoch == 17

    def open_as_predecessor():
        with open_writer(home, capability=16):
            pytest.fail("predecessor writer opened the advanced home")

    with pytest.raises(StorageFormatError, match="newer than writer capability 16"):
        await asyncio.to_thread(open_as_predecessor)
    assert metadata.read_bytes() == before

    async with _serve_process(home, socket_path, tmp_path, features=(feature,)) as (reader, writer, hello):
        assert feature in hello["capabilities"]["features"]
        resumed, = await request(reader, writer, "resume", "resume", {"session_id": sid})
        assert resumed["result"]["session"]["session_id"] == sid
        created, = await request(reader, writer, "operation", "new_session", operation)
        assert created["result"]["duplicate"] is False


@pytest.mark.asyncio
@pytest.mark.platform
async def test_installed_serve_operation_survives_restart_and_remote_install_until_delete(
    tmp_path: Path,
) -> None:
    home, remote = tmp_path / "home", tmp_path / "remote"
    socket_path = _socket_path(tmp_path)
    features = ("idempotent_new_session_v1",)
    params = {"operation_id": "move-this-session"}
    transcript = "persisted before transfer"
    async with _serve_process(home, socket_path, tmp_path, features=features) as (reader, writer, _):
        created, = await request(reader, writer, "create", "new_session", params)
        assert created["result"]["duplicate"] is False
        sid = created["result"]["session"]["session_id"]
        await _send(reader, writer, "turn", transcript)

    await asyncio.to_thread(push_session, home, LocalTransport(remote), session_id=sid)
    source = home / "sessions" / sid
    target = remote / "sessions" / sid
    assert (target / OPERATION_FILE).read_bytes() == (source / OPERATION_FILE).read_bytes()
    for served_home in (home, remote):
        async with _serve_process(served_home, socket_path, tmp_path, features=features) as (reader, writer, _):
            recovered, = await request(reader, writer, "retry", "new_session", params)
            assert recovered["result"]["duplicate"] is True
            assert recovered["result"]["session"]["session_id"] == sid
            history, = await request(reader, writer, "history", "session_history", {"session_id": sid})
            assert f"you said: {transcript}" in json.dumps(history["result"])

    async with _serve_process(remote, socket_path, tmp_path, features=features) as (reader, writer, _):
        deleted, = await request(reader, writer, "delete", "delete_session", {"session_id": sid})
        assert deleted["result"]["session_id"] == sid
        assert not target.exists()
        recreated, = await request(reader, writer, "recreate", "new_session", params)
        assert recreated["result"]["duplicate"] is False
        assert recreated["result"]["session"]["session_id"] == sid
        history, = await request(reader, writer, "history", "session_history", {"session_id": sid})
        assert transcript not in json.dumps(history["result"])
    assert transcript in (source / "conversation.jsonl").read_text()
