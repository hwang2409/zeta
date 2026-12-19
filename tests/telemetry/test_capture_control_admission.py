"""Raw capture admission requires a control drain on the same connection."""

from __future__ import annotations

import http.client
import os
import socket
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.support.capture import SettlingRecorder, settle
from tests.support.owned import hang_guard
from tests.support.processes import wait_readable
from tests.support.sockets import short_socket_path
from zeta.session_incarnation import create_incarnation, current_owner
from zeta.telemetry.capture_client import (
    CaptureFacts,
    FrameType,
    recv_frame,
    send_json_frame,
)
from zeta.telemetry.receiver import _capture_ipc, _capture_worker
from zeta.telemetry.receiver.capture import CaptureServer
from zeta.telemetry.receiver.paths import database_path
from zeta.telemetry.receiver.store import Writer
from zeta.telemetry.spool import CAPTURE_SOCKET_NAME


@pytest.mark.platform
@pytest.mark.parametrize("cut", ["first_connection", "same_generation_reconnect", "receiver_restart"])
def test_raw_hello_cannot_bypass_control_drain(tmp_path, cut):
    session = tmp_path / "sessions" / "session"
    session.mkdir(parents=True)
    create_incarnation(session)
    owner = current_owner(tmp_path, "session")
    assert owner is not None
    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, "cap")

    @contextmanager
    def receiver():
        writer = Writer(database_path(tmp_path))
        writer.start()
        server = CaptureServer(directory, writer, socket_path=path)
        try:
            server.start()
            yield server
        finally:
            server.close()
            writer.close()

    def connect():
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(3)
            sock.connect(str(path))
        except OSError:
            sock.close()
            raise
        return sock

    previous_generation = None
    if cut == "receiver_restart":
        with receiver() as previous:
            previous_generation = previous.generation
            with closing(connect()):
                pass
        assert not path.exists(), "receiver shutdown must unlink its listener"

    with receiver() as server:
        if previous_generation is not None:
            assert server.generation != previous_generation
        if cut == "same_generation_reconnect":
            with closing(connect()):
                pass
        facts = CaptureFacts(
            method="POST", endpoint_class="messages", media_type="application/json",
            serializer_version="v2", wire_bytes=2, logical_owner_class="session",
            attempt_ordinal=0, group_id="test-call", kind="provider_attempt",
        )
        with closing(connect()) as client:
            send_json_frame(client, FrameType.HELLO, {
                "owner_scope": "session",
                "source_session_id": owner.source_session_id,
                "source_incarnation_id": owner.source_incarnation_id,
                "attempt_id": "test-attempt",
                "facts": facts.to_safe_dict(),
            })
            frame, _ = recv_frame(client)
            assert frame == FrameType.REFUSE, f"{cut}: raw HELLO admitted without a control drain"


@pytest.mark.platform
def test_locked_receiver_owns_and_unlinks_capture_socket():
    # Keep the production lock and lifespan; only let the OS pick the HTTP port.
    script = """\
import os
import socket
import sqlite3
import sys
import threading
from pathlib import Path
from zeta.telemetry.receiver import process

home = Path(sys.argv[1])
connect = sqlite3.connect
serial = 0

def observe_writer(*args, **kwargs):
    global serial
    db = connect(*args, **kwargs)
    serial += 1
    connection = serial
    def trace(sql):
        for table in ("capture_incarnations", "capture_commits", "content_attempts"):
            if sql.startswith(f"INSERT INTO {table} ") or sql.startswith(f"INSERT INTO {table}("):
                with (home / "test-writer-effects").open("a") as log:
                    print(table, os.getpid(), threading.get_ident(), connection, file=log)
    db.set_trace_callback(trace)
    return db

sqlite3.connect = observe_writer
bind = socket.create_server
def bind_ephemeral(address):
    listener = bind((address[0], 0))
    print(listener.getsockname()[1], flush=True)
    return listener

process.socket.create_server = bind_ephemeral
raise SystemExit(process.run_receiver(home))
"""
    # A short real home works with both Linux and macOS sockaddr_un limits.
    with TemporaryDirectory(prefix="zcap-", dir="/tmp") as home_name:
        home = Path(home_name)
        path = home / "telemetry" / CAPTURE_SOCKET_NAME
        (home / "settings.toml").write_text('[otel]\nendpoint = "http://127.0.0.1:4323/v1/traces"\n')
        root = home / "sessions" / "session"
        root.mkdir(parents=True)
        create_incarnation(root)
        owner = current_owner(home, "session")
        assert owner is not None
        command = [sys.executable, "-c", script, str(home)]
        with subprocess.Popen(
            command, env={**os.environ, "ZETA_HOME": str(home)}, stdout=subprocess.PIPE,
        ) as receiver:
            try:
                wait_readable(receiver.stdout, what="receiver HTTP port")
                port = int(receiver.stdout.readline())
                with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
                    connection.request("GET", "/health", headers={"Host": f"127.0.0.1:{port}"})
                    response = connection.getresponse()
                    assert response.status == 200
                    response.read()
                assert path.is_socket(), "running receiver did not start its home capture worker"
                assert stat.S_IMODE(path.stat().st_mode) == 0o600
                from zeta.telemetry.capture_client import BytesBodyRef, start_capture

                raw = b"{}"
                for seq in range(2):
                    facts = CaptureFacts("POST", "messages", "application/json", "v2", len(raw), "session",
                                         seq, "writer-proof")
                    capture = start_capture(home=home, owner=owner, attempt_id=f"audit-{seq}",
                                            body_ref=BytesBodyRef(raw), facts=facts, socket_path=path)
                    assert settle(home, owner, capture).status == "available"
                effects = [line.split() for line in (home / "test-writer-effects").read_text().splitlines()]
                # The receiver writes ``available`` with the content, so no client terminal batch commits.
                assert [effect[0] for effect in effects] == [
                    "capture_incarnations", "content_attempts", "content_attempts",
                ]
                assert {pid for _, pid, _, _ in effects} == {str(receiver.pid)}
                assert len({(thread, conn) for _, _, thread, conn in effects}) == 1, (
                    "lease, terminal and content writes must share one receiver thread and SQLite connection"
                )
            finally:
                receiver.terminate()
                try:
                    receiver.wait(timeout=hang_guard())
                except subprocess.TimeoutExpired:
                    receiver.kill()
                    receiver.wait(timeout=hang_guard())
        assert not path.exists(), "orderly receiver shutdown left its capture listener behind"


@pytest.mark.platform
def test_receiver_issues_control_lease_before_raw_admission(tmp_path):
    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, "lease")
    writer = Writer(database_path(tmp_path))
    writer.start()
    server = CaptureServer(directory, writer, socket_path=path)
    try:
        server.start()
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as client:
            client.settimeout(3)
            client.connect(str(path))
            # Literal wire kind keeps the test runnable on a base without lease frames.
            client.sendall(b"\x00\x00\x00\x02\x0e{}")
            assert client.recv(1, socket.MSG_PEEK), "receiver closed instead of issuing a control lease"
            frame, _ = recv_frame(client)
            assert int(frame) == 15, "receiver did not reply with an initialization lease"
    finally:
        server.close()
        writer.close()


@pytest.mark.platform
@pytest.mark.parametrize("cut", ["before_commit", "after_commit", "after_control_ack", "after_retirement", "clock_rollback"])
def test_restarted_receiver_recovers_final_effect_at_expiry(tmp_path, cut):
    from zeta.telemetry.capture_client import decode_json_payload

    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, "recover")
    clock = 10**18
    day = 86_400 * 10**9
    final_cut = None

    def fault(name, info):
        if final_cut == name and info.get("action") == "batch":
            raise OSError("injected disconnect")

    @contextmanager
    def connect():
        writer = Writer(database_path(tmp_path), clock_ns=lambda: clock)
        writer.start()
        server = CaptureServer(directory, writer, socket_path=path, fault_hook=fault)
        try:
            server.start()
            with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as client:
                client.settimeout(3)
                client.connect(str(path))
                yield client, server.generation
        finally:
            server.close()
            writer.close()

    def send(client, name, body):
        send_json_frame(client, FrameType[name], body)

    def read(client, expected):
        frame, raw = recv_frame(client)
        assert frame.name == expected
        return decode_json_payload(raw)

    with connect() as (client, first_generation):
        send(client, "INIT_LEASE_REQUEST", {})
        lease = read(client, "INIT_LEASE")
        init = {"incarnation": lease["incarnation"], "observed_generation": None, "history_mode": "new",
                "token": lease["token"]}
        send(client, "CLIENT_HELLO", init)
        hello = read(client, "CLIENT_STATE")
        expiry = hello["retire_at"]
        assert expiry == clock + 89 * day
        send(client, "CONTROL_DRAIN", {"watermark": 0})
        assert read(client, "CONTROL_DRAIN_ACK") == {"watermark": 0}
        final = {"incarnation": lease["incarnation"], "seq": 1, "final": True, "entries": [],
                 "saturated_counters": {"queue_full": {"count": 2**63 - 1, "saturated": True}}}
        clock = expiry - 10**9
        final_cut = {"before_commit": "before_control_commit", "after_commit": "after_control_commit"}.get(cut)
        if cut == "clock_rollback":
            # Persist the original clock value, not an old-final commit.
            send(client, "CONTROL_DRAIN", {"watermark": 0})
            assert read(client, "CONTROL_DRAIN_ACK") == {"watermark": 0}
        else:
            send(client, "CONTROL_BATCH", final)
            if final_cut:
                assert client.recv(1) == b"", "a cut without a control reply must leave the sender unacknowledged"
            else:
                assert read(client, "CONTROL_ACK") == {"incarnation": lease["incarnation"], "seq": 1}
    final_cut = None
    clock = expiry + (day if cut == "after_retirement" else 0)
    if cut == "clock_rollback":
        resume = {"incarnation": lease["incarnation"], "history_mode": "resume",
                  "observed_generation": first_generation}
        with connect() as (client, _):
            send(client, "CLIENT_HELLO", resume)
            assert read(client, "CLIENT_STATE")["history_state"] == "control_history_lost"
        clock = expiry - 2 * 10**9
        with connect() as (client, _):
            send(client, "CLIENT_HELLO", resume)
            assert read(client, "REFUSE")["reason"] == "clock_regressed", "rollback reopened expired controls"
        clock = expiry
        with connect() as (client, _):
            send(client, "CLIENT_HELLO", resume)
            assert read(client, "CLIENT_STATE")["history_state"] == "control_history_lost"
            send(client, "CONTROL_BATCH", final)
            assert read(client, "REFUSE")["reason"] == "control_history_lost"
        return
    with connect() as (client, generation):
        assert generation != first_generation
        send(client, "CLIENT_HELLO", {"incarnation": lease["incarnation"], "history_mode": "resume",
                                      "observed_generation": first_generation})
        state = read(client, "CLIENT_STATE")
        expected = {"before_commit": "control_history_lost", "after_retirement": "control_outcome_unknown"}.get(
            cut, "current",
        )
        assert state["history_state"] == expected
        if expected == "current":
            assert state["watermark"] == 1
            send(client, "CONTROL_BATCH", final)
            assert read(client, "CONTROL_ACK")["seq"] == 1
            send(client, "CLIENT_CLOSE", {"last_seq": 1})
            assert read(client, "CLIENT_CLOSE_ACK") == {"last_seq": 1}
            send(client, "CONTROL_DRAIN", {"watermark": 1})
            read(client, "REFUSE")
        else:
            send(client, "CONTROL_BATCH", final)
            assert read(client, "REFUSE")["reason"] == expected


@pytest.mark.platform
@pytest.mark.parametrize("phase", ["pass1_chunk", "before_pass2_begin", "after_finalize_before_commit"])
def test_active_owner_sweep_prevents_publication_after_deletion(tmp_path, phase):
    import threading

    from zeta.telemetry.capture_client import BytesBodyRef, start_capture

    root = tmp_path / "sessions" / "session"
    root.mkdir(parents=True)
    create_incarnation(root)
    owner = current_owner(tmp_path, "session")
    assert owner is not None
    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, "active-delete")
    paused, release = threading.Event(), threading.Event()

    def fault(cut, _):
        if cut == phase:
            paused.set()
            assert release.wait(hang_guard()), "test did not release the transform"

    writer = Writer(database_path(tmp_path))
    writer.start()
    server = CaptureServer(directory, writer, socket_path=path, fault_hook=fault, owner_sweep_interval=0.01)
    try:
        server.start()
        body = BytesBodyRef(b"{}")
        facts = CaptureFacts(
            method="POST", endpoint_class="messages", media_type="application/json",
            serializer_version="v2", wire_bytes=2, logical_owner_class="session",
            attempt_ordinal=0, group_id="test-call", kind="provider_attempt",
        )
        attempt = start_capture(home=tmp_path, owner=owner, attempt_id="test-attempt", body_ref=body,
                                facts=facts, socket_path=path)
        assert paused.wait(hang_guard()), f"capture never reached {phase}"
        root.rename(tmp_path / "deleted-session")
        result = attempt.wait(timeout=hang_guard())
        assert result.status != "available"
        assert body.released
        release.set()
        assert server.wait_idle(timeout=2)
        assert server.ledger.snapshot()["file_count"] == 0
        assert server.ledger.snapshot()["spool_bytes"] == 0
        assert server.ledger.snapshot()["tracked_fd_count"] == 0
    finally:
        release.set()
        server.close()
        writer.close()


@pytest.mark.platform
@pytest.mark.parametrize('loss', ['lease', 'state'])
def test_public_initialization_reply_loss_preserves_only_received_identity(tmp_path, loss):
    import sqlite3

    from zeta.telemetry.capture_client import decode_json_payload

    directory = tmp_path / 'telemetry'
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, 'lease-loss')
    now = 1_800_000_000 * 10**9
    reply_to_lose = 'INIT_LEASE' if loss == 'lease' else 'CLIENT_STATE'
    armed = True

    def fault(cut, payload):
        nonlocal armed
        if armed and cut == 'before_control_reply' and payload['frame'] == reply_to_lose:
            armed = False
            raise OSError('lost reply')

    @contextmanager
    def connection():
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as sock:
            sock.settimeout(2)
            sock.connect(str(path))
            yield sock

    def read(sock, frame):
        kind, data = recv_frame(sock)
        assert kind == frame
        return decode_json_payload(data)

    def lease(sock):
        send_json_frame(sock, FrameType.INIT_LEASE_REQUEST, {})
        return read(sock, FrameType.INIT_LEASE)

    def hello(sock, identity):
        send_json_frame(sock, FrameType.CLIENT_HELLO, {'incarnation': identity['incarnation'],
                        'token': identity['token'], 'history_mode': 'new', 'observed_generation': None})
        return read(sock, FrameType.CLIENT_STATE)

    writer = Writer(database_path(tmp_path), clock_ns=lambda: now)
    writer.start()
    server = CaptureServer(directory, writer, socket_path=path, fault_hook=fault)
    try:
        server.start()
        with connection() as first:
            if loss == 'lease':
                send_json_frame(first, FrameType.INIT_LEASE_REQUEST, {})
            else:
                identity = lease(first)
                send_json_frame(first, FrameType.CLIENT_HELLO, {'incarnation': identity['incarnation'],
                                'token': identity['token'], 'history_mode': 'new', 'observed_generation': None})
            assert first.recv(1) == b''
        with closing(sqlite3.connect(database_path(tmp_path))) as db, connection() as second:
            old_row = db.execute('SELECT id, established, length(token_hash) FROM capture_incarnations').fetchone()
            assert old_row[1:] == (int(loss == 'state'), 32)
            if loss == 'lease':
                identity = lease(second)
                assert identity['incarnation'] != old_row[0]
            assert hello(second, identity)['watermark'] == 0
            assert db.execute('SELECT count(*) FROM capture_commits').fetchone() == (0,)
            now += 301 * 10**9
            with connection() as third:
                send_json_frame(third, FrameType.CLIENT_HELLO, {'incarnation': identity['incarnation'],
                                'history_mode': 'resume', 'observed_generation': server.generation})
                assert read(third, FrameType.CLIENT_STATE)['history_state'] == 'current'
            assert db.execute('SELECT id, token_hash FROM capture_incarnations').fetchall() == [(identity['incarnation'], None)]
    finally:
        server.close()
        writer.close()


@pytest.mark.platform
def test_capture_worker_accepts_slow_startup_ready(monkeypatch):
    channel, endpoint = socket.socketpair()
    with channel, endpoint:
        startup_channel = Mock(wraps=channel)
        process = Mock()
        process.poll.return_value = None

        def recvmsg(*args):
            # Simulate the first reply becoming readable at t=6 without sleeping.
            if startup_channel.recvmsg.call_count == 1 and channel.gettimeout() < 6:
                raise TimeoutError("startup deadline expired before ready")
            return channel.recvmsg(*args)

        startup_channel.recvmsg.side_effect = recvmsg
        _capture_ipc.send(endpoint, ["ready"])
        monkeypatch.setattr(_capture_ipc, "time", SimpleNamespace(monotonic=lambda: 0))
        monkeypatch.setattr(
            _capture_worker, "socket", SimpleNamespace(socketpair=lambda: (startup_channel, endpoint.dup()))
        )
        monkeypatch.setattr(
            _capture_worker, "subprocess", SimpleNamespace(Popen=Mock(return_value=process), DEVNULL=subprocess.DEVNULL)
        )
        worker = _capture_worker.CaptureWorker(bytes(16))
        try:
            with suppress(TimeoutError):
                worker.start()
            assert worker.alive(), "the receiver must accept a child ready after six simulated seconds"
            assert channel.gettimeout() == 1, "the startup deadline must not carry over to normal IPC"
        finally:
            worker.close()


@pytest.mark.platform
@pytest.mark.parametrize("cut", ["partial_chunk", "over_length", "short_total", "duplicate_field"])
def test_upload_rejects_incomplete_or_invalid_body(tmp_path, cut):
    from zeta.telemetry.capture_client import (
        decode_json_payload,
        encode_frame,
        pack_chunk_payload,
    )

    session = tmp_path / "sessions" / "session"
    session.mkdir(parents=True)
    create_incarnation(session)
    owner = current_owner(tmp_path, "session")
    assert owner is not None
    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, "frames")
    writer = Writer(database_path(tmp_path))
    writer.start()
    server = CaptureServer(directory, writer, socket_path=path)
    try:
        server.start()
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as client:
            client.settimeout(hang_guard())
            client.connect(str(path))
            send_json_frame(client, FrameType.INIT_LEASE_REQUEST, {})
            kind, payload = recv_frame(client)
            assert kind is FrameType.INIT_LEASE
            lease = decode_json_payload(payload)
            send_json_frame(client, FrameType.CLIENT_HELLO, {
                "incarnation": lease["incarnation"], "token": lease["token"],
                "history_mode": "new", "observed_generation": None,
            })
            assert recv_frame(client)[0] is FrameType.CLIENT_STATE
            send_json_frame(client, FrameType.CONTROL_DRAIN, {"watermark": 0})
            assert recv_frame(client)[0] is FrameType.CONTROL_DRAIN_ACK
            facts = CaptureFacts("POST", "messages", "application/json", "v2", 2, "session", 0, "test-call")
            send_json_frame(client, FrameType.HELLO, {
                "owner_scope": "session",
                "source_session_id": owner.source_session_id, "source_incarnation_id": owner.source_incarnation_id,
                "attempt_id": "test-attempt", "facts": facts.to_safe_dict(),
            })
            assert recv_frame(client)[0] is FrameType.ADMIT
            chunk = pack_chunk_payload(0, 0, b"{}")
            send_json_frame(client, FrameType.UPLOAD_BEGIN, {})
            if cut == "partial_chunk":
                client.sendall(encode_frame(FrameType.UPLOAD_CHUNK, chunk)[:-1])
                # A stalled upload times out before the cut: a refusal, a receiver-written row, no commit.
                kind, payload = recv_frame(client)
                assert kind is FrameType.REFUSE and decode_json_payload(payload)["reason"] == "connection_lost"
                assert client.recv(1) == b""
            else:
                if cut == "over_length":
                    client.sendall(encode_frame(FrameType.UPLOAD_CHUNK, pack_chunk_payload(0, 0, b"{} ")))
                elif cut == "short_total":
                    client.sendall(encode_frame(FrameType.UPLOAD_CHUNK, pack_chunk_payload(0, 0, b"{")))
                    send_json_frame(client, FrameType.UPLOAD_END, {"total_wire_bytes": 1})
                else:
                    client.sendall(encode_frame(FrameType.UPLOAD_CHUNK, chunk))
                    client.sendall(encode_frame(FrameType.UPLOAD_END, b'{"total_wire_bytes":2,"total_wire_bytes":2}'))
                kind, payload = recv_frame(client)
                assert kind is FrameType.REFUSE and decode_json_payload(payload)["reason"] == "content_invalid"
        with closing(sqlite3.connect(database_path(tmp_path))) as db:
            rows = db.execute("SELECT attempt, status FROM capture_terminals").fetchall()
        # Every admitted capture leaves exactly one receiver-written terminal.
        assert rows == [("test-attempt", "connection_lost" if cut == "partial_chunk" else "content_invalid")]
        assert server.wait_idle(), "invalid input left an attempt active"
        assert server.ledger.snapshot()["spool_bytes"] == 0
        assert server.ledger.snapshot()["tracked_fd_count"] == 0
        assert not list(directory.glob("capture-*.bin"))
        assert not list(directory.glob("capture-*.enc"))
    finally:
        server.close()
        writer.close()


@pytest.mark.platform
@pytest.mark.parametrize("expire_before_ordinary_ack", [False, True])
def test_sender_keeps_two_banks_across_pre_rotation_restart(tmp_path, expire_before_ordinary_ack):
    import queue
    import sqlite3

    from zeta.telemetry.capture_client import decode_json_payload
    from zeta.telemetry.capture_control import ControlRefused, Terminal
    from zeta.telemetry.capture_sender import ControlSender

    root = tmp_path / "sessions" / "session"
    root.mkdir(parents=True)
    create_incarnation(root)
    owner = current_owner(tmp_path, "session")
    assert owner is not None
    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, "rebind")
    now = 1_800_000_000 * 10**9
    expiry = now + 89 * 86_400 * 10**9
    sender = ControlSender(clock=lambda: now)
    drop_reply = "CONTROL_ACK"
    wire = []
    batches = []
    leases = []

    def record(attempt):
        sender.record(Terminal(owner.source_session_id, owner.source_incarnation_id, attempt, "body_changed"))

    def fault(cut, info):
        if cut == "before_control_reply" and info["frame"] == drop_reply:
            raise OSError("lose a committed acknowledgement")

    @contextmanager
    def receiver():
        writer = Writer(database_path(tmp_path), clock_ns=lambda: now)
        writer.start()
        server = CaptureServer(directory, writer, socket_path=path, fault_hook=fault)
        try:
            server.start()
            yield writer
        finally:
            server.close()
            writer.close()

    def recover():
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as sock:
            sock.settimeout(2)
            sock.connect(str(path))

            def exchange(name, value, expected):
                wire.append(name)
                if name == "CONTROL_BATCH":
                    batches.append(value)
                    if value["final"]:
                        record("pending-only")
                send_json_frame(sock, FrameType[name], value)
                kind, data = recv_frame(sock)
                reply = decode_json_payload(data)
                if kind is FrameType.REFUSE:
                    raise ControlRefused(reply["reason"])
                assert kind is FrameType[expected]
                if kind is FrameType.INIT_LEASE:
                    leases.append(reply["incarnation"])
                return reply

            return sender.recover(exchange, path)

    record("old-sealed")
    with receiver() as writer:
        put_control = writer._queue.put_control

        def refuse_first_batch(item):
            request, _, _ = item
            if request.action == "batch":
                raise queue.Full
            put_control(item)

        # test-contract: seam inject queue.Full at the sole-writer mailbox admission cut
        writer._queue.put_control = refuse_first_batch
        with pytest.raises(ControlRefused, match="^queue_full$"):
            recover()
        with closing(sqlite3.connect(database_path(tmp_path))) as db:
            assert db.execute("SELECT count(*) FROM capture_terminals").fetchone() == (0,)
    refused, = batches
    batches.clear()
    with receiver(), pytest.raises(EOFError):
        recover()
    record("old-live")
    now = expiry - 2 * 10**9
    with receiver(), pytest.raises(EOFError):
        recover()
    assert refused == batches[0] == batches[1], "refusal, lost ACK and restart must replay the exact sealed bank"
    assert len(leases) == 1, "ordinary batch without its exact ACK must not allocate a pending identity"

    if expire_before_ordinary_ack:
        now = expiry
        with receiver(), pytest.raises(ControlRefused, match="^control_history_lost$"):
            recover()
        assert len(batches) == 2 and len(leases) == 1
    else:
        drop_reply = "CLIENT_CLOSE_ACK"
        with receiver(), pytest.raises(EOFError):
            recover()
        assert batches[2] == batches[0]
        assert len(leases) == 2
        drop_reply = None
        with receiver():
            start = len(wire)
            assert not recover(), "replaying old close cannot enable raw"
            assert wire[start:] == ["CLIENT_HELLO", "CLIENT_CLOSE"]
            start = len(wire)
            assert recover(), "raw is enabled only after the unchanged pending bank drains"
            assert wire[start:] == ["CLIENT_HELLO", "CONTROL_BATCH", "CONTROL_DRAIN"]
        ordinary, final, pending = batches[2:]
        assert [(b["incarnation"], b["seq"], b["final"], [e["attempt"] for e in b["entries"]])
                for b in (ordinary, final, pending)] == [
            (leases[0], 1, False, ["old-sealed"]),
            (leases[0], 2, True, ["old-live"]),
            (leases[1], 1, False, ["pending-only"]),
        ]
    with closing(sqlite3.connect(database_path(tmp_path))) as db:
        attempts = db.execute("SELECT attempt FROM capture_terminals ORDER BY attempt").fetchall()
        assert attempts == ([("old-sealed",)] if expire_before_ordinary_ack else
                            [("old-live",), ("old-sealed",), ("pending-only",)])
        expected_commits = 1 if expire_before_ordinary_ack else 3
        assert db.execute("SELECT length(safe_payload_hash) FROM capture_commits").fetchall() == [(32,)] * expected_commits


@pytest.mark.platform
@pytest.mark.parametrize("receiver_present", [False, True], ids=["absent", "admission-timeout"])
def test_recorder_does_not_read_before_admission(tmp_path, receiver_present):
    import sqlite3
    import threading
    from contextlib import ExitStack

    from zeta.telemetry.capture_client import BytesBodyRef
    from zeta.telemetry.recorder import ObservationRecorder

    root = tmp_path / "sessions" / "session"
    root.mkdir(parents=True)
    create_incarnation(root)
    owner = current_owner(tmp_path, "session")
    recorder = SettlingRecorder(ObservationRecorder.capture(tmp_path, "session"))
    assert owner is not None and recorder is not None
    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, "admission-cut")
    hello, release = threading.Event(), threading.Event()

    def fault(point, info):
        if point == "after_hello" and info["attempt_id"] == "without-admit":
            hello.set()
            assert release.wait(hang_guard())

    with ExitStack() as stack:
        if receiver_present:
            writer = Writer(database_path(tmp_path))
            stack.callback(writer.close)
            writer.start()
            server = CaptureServer(directory, writer, socket_path=path, fault_hook=fault)
            stack.callback(server.close)
            stack.callback(release.set)
            server.start()
        body = BytesBodyRef(b"{}")
        facts = CaptureFacts("POST", "messages", "application/json", "v2", 2, "session", 0, "admission-cut")
        handle = recorder.begin_final_body(owner, "without-admit", body, facts, socket_path=path)
        stack.callback(handle.cancel)
        if receiver_present:
            assert hello.wait(hang_guard())
        expected = "admission_timeout" if receiver_present else "receiver_unavailable"
        assert handle.wait(hang_guard()).status == expected
        assert body.released and body.read_calls == 0
        if receiver_present:
            release.set()
            # The next real admission drains the previous terminal before streaming.
            probe = recorder.begin_final_body(owner, "probe", BytesBodyRef(b"{}"), facts, socket_path=path)
            stack.callback(probe.cancel)
            assert probe.wait(hang_guard()).status == "available"
            assert server.wait_idle(timeout=hang_guard())
            # The late grant finds the client gone and writes ``connection_lost``; the client's
            # ``admission_timeout`` may land first. One non-``available`` row survives either way.
            with closing(sqlite3.connect(database_path(tmp_path))) as db:
                rows = db.execute("SELECT status FROM capture_terminals WHERE attempt='without-admit'").fetchall()
            assert rows in ([(expected,)], [("connection_lost",)]), rows


@pytest.mark.platform
def test_control_restart_retirement_reuses_capacity(tmp_path):
    import sqlite3

    from zeta.telemetry.capture_client import decode_json_payload
    from zeta.telemetry.capture_control import (
        CONTROL_ENTRY_BYTES,
        DAY_NS,
        Batch,
        canonical,
    )

    # Scale the bank count down, not the entry width or crash/retirement protocol.
    session_id = "s" * 96
    session = tmp_path / "sessions" / session_id
    session.mkdir(parents=True)
    create_incarnation(session)
    owner = current_owner(tmp_path, session_id)
    assert owner is not None
    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    path = short_socket_path(tmp_path, "retire")
    db_path = database_path(tmp_path)
    clock = 10**18
    previous_child = None
    generations = set()

    def read(peer, expected):
        frame, payload = recv_frame(peer)
        assert frame is expected
        return decode_json_payload(payload)

    @contextmanager
    def receiver(cut=None):
        nonlocal previous_child

        def fault(point, info):
            if point == cut and info["action"] == "batch":
                raise OSError("disconnect without acknowledging the batch")

        writer = Writer(db_path, clock_ns=lambda: clock)
        writer.start()
        server = CaptureServer(directory, writer, socket_path=path, fault_hook=fault)
        try:
            assert previous_child is None or previous_child.poll() is not None
            assert server.start() == 0
            child, channel = server._worker.process, server._worker.channel
            assert child is not None and child.poll() is None and channel is not None
            previous_child = child
            assert server.generation not in generations
            generations.add(server.generation)
            with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as peer:
                peer.settimeout(hang_guard())
                peer.connect(str(path))
                yield peer, server.generation
            assert server.wait_idle(timeout=hang_guard())
            assert not server._attempts and not server._pending
            assert server.health_snapshot["raw_credits_high_water"] == server._admission.reserved_high_water == 0
        finally:
            server.close()
            writer.close()
        assert child.poll() is not None and channel.fileno() == -1
        assert not path.exists()
        snap = server.ledger.snapshot()
        assert snap["tracked_fd_count"] == snap["file_count"] == snap["spool_bytes"] == 0
        assert not list(directory.glob("capture-*"))
        assert not writer._thread.is_alive()

    def new(peer):
        send_json_frame(peer, FrameType.INIT_LEASE_REQUEST, {})
        lease = read(peer, FrameType.INIT_LEASE)
        send_json_frame(peer, FrameType.CLIENT_HELLO, {
            "incarnation": lease["incarnation"], "token": lease["token"],
            "history_mode": "new", "observed_generation": None,
        })
        state = read(peer, FrameType.CLIENT_STATE)
        assert state["history_state"] == "current" and state["watermark"] == 0
        return lease["incarnation"], state["retire_at"]

    def resume(peer, incarnation, observed_generation, history, watermark):
        send_json_frame(peer, FrameType.CLIENT_HELLO, {
            "incarnation": incarnation, "history_mode": "resume", "observed_generation": observed_generation,
        })
        state = read(peer, FrameType.CLIENT_STATE)
        assert (state["history_state"], state["watermark"]) == (history, watermark)

    def reconcile(terminals, commits, count, incarnations):
        with closing(sqlite3.connect(db_path)) as db:
            assert db.execute("SELECT session,owner,attempt,status FROM capture_terminals ORDER BY attempt").fetchall() == (
                sorted(terminals, key=lambda row: row[2])
            )
            assert db.execute("SELECT incarnation,sequence,safe_payload_hash,committed_at FROM capture_commits ORDER BY incarnation,sequence").fetchall() == (
                sorted(commits)
            )
            assert db.execute("SELECT reason,count FROM capture_control_counts").fetchall() == (
                [("queue_full", count)] if count else []
            )
            assert {row[0] for row in db.execute("SELECT id FROM capture_incarnations")} == incarnations
            assert db.execute("SELECT count(*) FROM content_attempts").fetchone() == (0,)
        # No readers are pinned. Last writer close uses SQLite's normal WAL checkpoint.
        wal = db_path.with_name(db_path.name + "-wal")
        assert not wal.exists() or wal.stat().st_size == 0
        return db_path.stat().st_size

    with receiver():
        pass
    baseline = reconcile([], [], 0, set())
    filled_sizes = []
    for cycle in range(2):
        terminals, commits, incarnations = [], [], set()
        for bank in range(2):
            with receiver("before_control_commit") as (peer, generation):
                incarnation, expiry = new(peer)
                incarnations.add(incarnation)
                entries = []
                for index in range(128):
                    entry = {"session": session_id, "owner": owner.source_incarnation_id,
                             "attempt": f"{cycle}-{bank}-{index:03d}", "status": "cancelled"}
                    entry["attempt"] += "x" * (CONTROL_ENTRY_BYTES - len(canonical(entry)))
                    assert len(canonical(entry)) == CONTROL_ENTRY_BYTES
                    entries.append(entry)
                batch = {"incarnation": incarnation, "seq": 1, "final": False, "entries": entries,
                         "saturated_counters": {"queue_full": {"count": 1, "saturated": False}}}
                send_json_frame(peer, FrameType.CONTROL_BATCH, batch)
                assert peer.recv(1) == b""
            reconcile(terminals, commits, bank, incarnations)

            with receiver("after_control_commit") as (peer, restarted):
                resume(peer, incarnation, generation, "current", 0)
                send_json_frame(peer, FrameType.CONTROL_BATCH, batch)
                assert peer.recv(1) == b""
            terminals.extend((e["session"], e["owner"], e["attempt"], e["status"]) for e in entries)
            commits.append((incarnation, (1).to_bytes(8), Batch.parse(batch).safe_hash, clock))
            reconcile(terminals, commits, bank + 1, incarnations)

            with receiver() as (peer, generation):
                resume(peer, incarnation, restarted, "current", 1)
                send_json_frame(peer, FrameType.CONTROL_BATCH, batch)
                assert read(peer, FrameType.CONTROL_ACK) == {"incarnation": incarnation, "seq": 1}
                send_json_frame(peer, FrameType.CONTROL_DRAIN, {"watermark": 1})
                assert read(peer, FrameType.CONTROL_DRAIN_ACK) == {"watermark": 1}
            filled = reconcile(terminals, commits, bank + 1, incarnations)
        filled_sizes.append(filled)

        clock = expiry
        with receiver() as (peer, expired_generation):
            # Ordinary commits are durable, but there is proof no old-final sequence committed.
            resume(peer, incarnation, generation, "control_history_lost", 1)
            send_json_frame(peer, FrameType.CONTROL_DRAIN, {"watermark": 1})
            assert read(peer, FrameType.REFUSE)["reason"] == "control_history_lost"
        reconcile(terminals, commits, 2, incarnations)

        clock = expiry + DAY_NS
        with receiver() as (peer, _):
            resume(peer, incarnation, expired_generation, "control_outcome_unknown", 0)
            send_json_frame(peer, FrameType.CONTROL_BATCH, batch)
            assert read(peer, FrameType.REFUSE)["reason"] == "control_outcome_unknown"
        assert reconcile([], [], 0, set()) <= filled

    assert filled_sizes[0] > baseline
    assert filled_sizes[1] <= filled_sizes[0], "replacement batches grew the checkpointed DB after retirement"


def test_capture_finishes_connection_lost_when_the_receiver_never_recovers_control(tmp_path):
    import threading

    from zeta.telemetry.capture_client import BytesBodyRef, start_capture

    session = tmp_path / "sessions" / "session"
    session.mkdir(parents=True)
    create_incarnation(session)
    owner = current_owner(tmp_path, "session")
    assert owner is not None
    path = short_socket_path(tmp_path, "cap")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(4)
    listener.settimeout(0.05)
    connections = []
    stop = threading.Event()

    def receiver():
        # A receiver that answers every control hello with lost history. Stop
        # after many connections so an unbounded client loop ends unavailable.
        with listener:
            while len(connections) < 64 and not stop.is_set():
                try:
                    conn, _ = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    return
                connections.append(conn)
                with conn, suppress(OSError, EOFError):
                    conn.settimeout(hang_guard())
                    assert recv_frame(conn)[0] is FrameType.INIT_LEASE_REQUEST
                    send_json_frame(conn, FrameType.INIT_LEASE, {
                        "incarnation": "1" * 32, "token": "2" * 32, "init_expires_at": 2**62})
                    assert recv_frame(conn)[0] is FrameType.CLIENT_HELLO
                    send_json_frame(conn, FrameType.CLIENT_STATE, {
                        "generation": "3" * 32, "history_state": "control_history_lost",
                        "watermark": 0, "retire_at": None})

    thread = threading.Thread(target=receiver, daemon=True)
    thread.start()
    facts = CaptureFacts(
        method="POST", endpoint_class="messages", media_type="application/json",
        serializer_version="v2", wire_bytes=2, logical_owner_class="session",
        attempt_ordinal=0, group_id="test-call", kind="provider_attempt",
    )
    handle = start_capture(home=tmp_path, owner=owner, attempt_id="never-recovers",
                           body_ref=BytesBodyRef(b"{}"), facts=facts, socket_path=path)
    try:
        outcome = handle.wait(timeout=hang_guard(10))
        assert outcome is not None and outcome.status == "connection_lost", outcome
    finally:
        handle.cancel()
        stop.set()
        thread.join(hang_guard(10))
    from zeta.telemetry.capture_client import RECOVER_CONNECTIONS

    assert len(connections) == RECOVER_CONNECTIONS
