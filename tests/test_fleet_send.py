"""Focused tests for ZETA-628 fleet.send (`fleet_send_v1`) and local TUI `/fleet send`."""

from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import read_pty_until, reap_process
from tests.support.serve_contract import ServeContract
from tests.support.server_client import close_serve
from tests.support.server_client import request as rpc_request
from tests.support.sockets import short_socket_path
from tests.test_fleet_presence import _PROMPT, _start_tui_pty, _wait_for_fleet_list
from zeta.fleet import spool
from zeta.fleet.provenance import MAX_TEXT_BYTES
from zeta.fleet.slash import run_fleet_slash
from zeta.runtime.loop import fleet_delivery
from zeta.server import ZetaServer
from zeta.server.handlers.registry import Resolve, _valid_resolve_policy
from zeta.server.protocol import Access, served_methods
from zeta.storage_format import WRITER_EPOCH, advance

pytestmark = pytest.mark.platform


def test_fleet_send_resolve_policy_forbids_controller_acquisition() -> None:
    [descriptor] = [item for item in served_methods() if item.wire == "fleet.send"]
    assert descriptor.feature == "fleet_send_v1"
    assert descriptor.access is Access.FLEET_WRITE
    assert _valid_resolve_policy(descriptor, Resolve.NONE)
    for forbidden in (
        Resolve.OWNED,
        Resolve.OWNED_FIRST,
        Resolve.SELECTED,
        Resolve.OBSERVER_VIEW,
        Resolve.INTERACTION_JOIN,
    ):
        assert not _valid_resolve_policy(descriptor, forbidden)


@pytest.mark.asyncio
async def test_real_tui_and_serve_socket_fleet_send_provenance_retry_activation_and_local_tui_slash(
    tmp_path: Path,
) -> None:
    root = tmp_path / "serve"
    root.mkdir(parents=True, exist_ok=True)
    home = root / "home"
    work = tmp_path / "work"
    work.mkdir()
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)

    contract = await ServeContract.start(root, "unix")
    tui_proc: subprocess.Popen[bytes] | None = None
    master_fd = slave_fd = -1
    try:
        # 1. Ordinary controller never advertises or executes fleet.send, even if it offers fleet_send_v1.
        ctrl = await contract.connect("controller")
        ctrl_hello = await ctrl.request(
            "h-ctrl",
            "hello",
            {
                "protocol_version": "1.2",
                "features": ["fleet_read_v1", "fleet_send_v1", "session_replay_seq"],
            },
        )
        assert "fleet.list" in ctrl_hello["result"]["capabilities"]["requests"]
        assert "fleet.send" not in ctrl_hello["result"]["capabilities"]["requests"]
        created = await ctrl.request("new", "new_session", {})
        serve_sid = created["result"]["session"]["session_id"]

        # 2. Observer never advertises fleet.send and fails with observer_read_only (-32008).
        obs = await contract.connect("observer")
        obs_hello = await obs.request(
            "h-obs",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "observer",
                "features": ["serve_observers", "fleet_read_v1", "fleet_send_v1"],
            },
        )
        assert "fleet.list" in obs_hello["result"]["capabilities"]["requests"]
        assert "fleet.send" not in obs_hello["result"]["capabilities"]["requests"]
        obs_denied = await obs.request("obs-send", "fleet.send", {})
        assert obs_denied["error"]["code"] == -32008
        assert obs_denied["error"]["data"] == {
            "code": "observer_read_only",
            "method": "fleet.send",
            "reason": "observer_read_only",
        }
        await obs.close()

        # 3. fleet_controller without fleet_send_v1 cannot call fleet.send.
        fc_read = await contract.connect("controller")
        fc_read_hello = await fc_read.request(
            "h-fc-read",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_read_v1"],
            },
        )
        assert fc_read_hello["result"]["capabilities"]["requests"] == ["fleet.list"]
        assert (await fc_read.request("fc-read-send", "fleet.send", {}))["error"]["code"] == -32601
        await fc_read.close()

        # 4. Separate sessionless fleet_controller with fleet_send_v1 coexists with the
        #    active resident legacy controller on the SAME Unix socket (no slot acquisition).
        fc = await contract.connect("controller")
        fc_hello = await fc.request(
            "h-fc",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_read_v1", "fleet_send_v1", "ping"],
            },
        )
        assert fc_hello["result"]["capabilities"]["requests"] == [
            "fleet.list",
            "fleet.send",
            "ping",
        ]
        assert (await fc.request("fc-ping", "ping", {}))["result"] == {"pong": True}

        # Start a separate real TUI PTY root in the same home.
        tui_proc, master_fd, slave_fd = _start_tui_pty(home, work)
        pty_output = bytearray()
        await asyncio.to_thread(
            read_pty_until,
            master_fd,
            _PROMPT,
            process=tui_proc,
            output=pty_output,
            timeout=hang_guard(60),
        )
        both = await _wait_for_fleet_list(
            fc,
            lambda page: len(page["items"]) == 2,
            what="serve and TUI PTY roots in fleet.list",
        )
        by_id = {item["session_id"]: item for item in both["items"]}
        serve_addr = by_id[serve_sid]["address"]
        tui_sid = next(sid for sid in by_id if sid != serve_sid)
        tui_addr = by_id[tui_sid]["address"]

        # Ordinary controller attempting fleet.send with a valid payload still fails with -32601.
        ctrl_denied = await ctrl.request(
            "ctrl-send",
            "fleet.send",
            {"target": serve_addr, "operation_id": "ctrl-attempt", "text": "denied"},
        )
        assert ctrl_denied["error"]["code"] == -32601

        # 5. Send via Unix socket fleet.send to the addressed serve root.
        serve_send_params = {
            "target": serve_addr,
            "operation_id": "op-serve-1",
            "text": "status check via fleet socket",
            "on_behalf_of": {"label": "front door claim"},
        }
        receipt_reply = await fc.request("send-serve-1", "fleet.send", serve_send_params)
        receipt = receipt_reply["result"]
        assert receipt["state"] == "accepted"
        assert receipt["target"] == serve_addr
        assert receipt["operation_id"] == "op-serve-1"
        assert receipt["event_id"].startswith("fleet:")

        # Duplicate exact retry returns the exact same receipt.
        retry_reply = await fc.request("send-serve-retry", "fleet.send", serve_send_params)
        assert retry_reply["result"] == receipt

        # Reusing operation_id with different payload/attribution/activation returns conflict (-32005).
        for mutated in (
            {**serve_send_params, "text": "mutated text"},
            {**serve_send_params, "on_behalf_of": None},
            {**serve_send_params, "target": {**serve_addr, "activation_id": "0" * 32}},
        ):
            conflict = await fc.request("send-conflict", "fleet.send", mutated)
            assert conflict["error"]["code"] == -32005
            assert conflict["error"]["data"] == {"code": "fleet_operation_conflict"}

        # Serve root delivers live fleet_message + durable history row with external provenance.
        frames = (
            await await_or_fail(ctrl.event("agent_end", collect=True), what="serve fleet delivery")
        )["events"]
        live, = [frame["data"] for frame in frames if frame.get("event") == "fleet_message"]
        assert live["event_id"] == receipt["event_id"]
        assert live["operation_id"] == "op-serve-1"
        assert live["fleet"] == {
            "origin": "fleet",
            "author": "external",
            "authority": "information",
            "from": "fleet_controller",
            "text": "status check via fleet socket",
            "on_behalf_of": {"label": "front door claim"},
        }
        assert not any(frame.get("event") == "user_message" for frame in frames)

        history = (
            await ctrl.request("hist-1", "session_history", {"session_id": serve_sid})
        )["result"]["messages"]
        hist_row, = [
            row for row in history if row.get("notification", {}).get("kind") == "fleet_message"
        ]
        assert hist_row["role"] == "system"
        assert hist_row["notification"]["fleet"] == live["fleet"]
        assert all(row["role"] != "user" for row in history)

        # 6. Send via Unix socket fleet.send to the addressed separate TUI PTY root.
        tui_send_params = {
            "target": tui_addr,
            "operation_id": "op-tui-1",
            "text": "hello addressed tui root",
            "on_behalf_of": {"label": "operator claim"},
        }
        tui_receipt = (await fc.request("send-tui-1", "fleet.send", tui_send_params))["result"]
        assert tui_receipt["state"] == "accepted"
        assert tui_receipt["target"] == tui_addr
        for token in (b"external, information only", b"operator claim", b"hello addressed tui root"):
            await asyncio.to_thread(
                read_pty_until,
                master_fd,
                token,
                process=tui_proc,
                output=pty_output,
                timeout=hang_guard(30),
            )

        # 7. Explicit local TUI `/fleet send` uses the same domain spool with from="local_tui".
        slash_start = len(pty_output)
        bad_act = "f" * 32 if serve_addr["activation_id"] != "f" * 32 else "e" * 32
        os.write(master_fd, f"/fleet send {serve_sid}@{bad_act} stale target\r".encode("ascii"))
        await asyncio.to_thread(
            read_pty_until,
            master_fd,
            b"offline or activation does not match",
            process=tui_proc,
            output=pty_output,
            start=slash_start,
            timeout=hang_guard(30),
        )

        # Serve slash_run keeps /fleet read-only and refuses /fleet send.
        serve_slash_send = await ctrl.request(
            "serve-slash-send",
            "slash_run",
            {"session_id": serve_sid, "text": f"/fleet send {tui_sid} from serve slash"},
        )
        assert serve_slash_send["result"] == {
            "kind": "output",
            "text": "fleet send is only available in the local TUI; use fleet.send over serve",
        }

        slash_ok_start = len(pty_output)
        os.write(
            master_fd,
            f"/fleet send {serve_sid}@{serve_addr['activation_id']} local tui note\r".encode("ascii"),
        )
        await asyncio.to_thread(
            read_pty_until,
            master_fd,
            f"fleet: accepted send to {serve_sid}".encode("ascii"),
            process=tui_proc,
            output=pty_output,
            start=slash_ok_start,
            timeout=hang_guard(30),
        )
        tui_frames = (
            await await_or_fail(ctrl.event("agent_end", collect=True), what="local_tui fleet delivery")
        )["events"]
        local_live, = [frame["data"] for frame in tui_frames if frame.get("event") == "fleet_message"]
        assert local_live["fleet"] == {
            "origin": "fleet",
            "author": "external",
            "authority": "information",
            "from": "local_tui",
            "text": "local tui note",
        }
        assert not any(frame.get("event") == "user_message" for frame in tui_frames)

        # 8. Wrong activation / restart: after TUI restarts with a fresh activation, a new
        #    operation to the old activation fails with fleet_target_offline (-32005),
        #    while retrying the already-accepted operation still succeeds with the same receipt.
        tui_proc.kill()
        await asyncio.to_thread(reap_process, tui_proc, timeout=hang_guard())
        tui_proc = None
        os.close(slave_fd)
        os.close(master_fd)
        master_fd = slave_fd = -1

        assert (await fc.request("retry-offline-tui", "fleet.send", tui_send_params))["result"] == tui_receipt

        tui_proc, master_fd, slave_fd = _start_tui_pty(home, work, "--resume", tui_sid)
        pty_output2 = bytearray()
        await asyncio.to_thread(
            read_pty_until,
            master_fd,
            _PROMPT,
            process=tui_proc,
            output=pty_output2,
            timeout=hang_guard(60),
        )
        restarted = await _wait_for_fleet_list(
            fc,
            lambda page: any(item["session_id"] == tui_sid for item in page["items"]),
            what="resumed TUI root in fleet.list",
        )
        tui_addr_2 = next(item["address"] for item in restarted["items"] if item["session_id"] == tui_sid)
        assert tui_addr_2["activation_id"] != tui_addr["activation_id"]

        for wrong_target in (
            tui_addr,  # stale activation from before restart
            {**tui_addr_2, "execution_epoch": "0" * 32},
            {**tui_addr_2, "machine_id": "0" * 32},
            {**tui_addr_2, "session_id": "0" * 32},
        ):
            offline = await fc.request(
                "send-wrong-act",
                "fleet.send",
                {"target": wrong_target, "operation_id": "op-wrong-act", "text": "stale"},
            )
            assert offline["error"]["code"] == -32005
            assert offline["error"]["data"] == {"code": "fleet_target_offline"}

        # 9. Malformed inputs & spoofed sender/authority fields fail with -32602.
        base = {"target": serve_addr, "operation_id": "op-bad", "text": "hello"}
        for bad_params in (
            {**base, "from": "local_tui"},
            {**base, "author": "user"},
            {**base, "authority": "trusted_assignment"},
            {**base, "origin": "user"},
            {**base, "on_behalf_of": {"label": "claim", "authority": "user"}},
            {**base, "on_behalf_of": {"label": "bad\x07bell"}},
            {**base, "on_behalf_of": {"label": "   "}},
            {**base, "target": {**serve_addr, "extra": "x"}},
            {**base, "target": {**serve_addr, "activation_id": "not-hex"}},
            {**base, "target": {**serve_addr, "session_id": "../escape"}},
            {**base, "operation_id": ""},
            {**base, "operation_id": "-bad-prefix"},
            {**base, "text": "   "},
            {**base, "text": "has\x00nul"},
            {**base, "text": "é" * (MAX_TEXT_BYTES // 2 + 1)},
            {"target": serve_addr, "operation_id": "missing-text"},
        ):
            rejected = await fc.request("send-malformed", "fleet.send", bad_params)
            assert rejected["error"]["code"] == -32602

        await fc.close()
        await ctrl.close()
    finally:
        if tui_proc is not None and tui_proc.poll() is None:
            tui_proc.kill()
            await asyncio.to_thread(reap_process, tui_proc, timeout=hang_guard())
        if slave_fd >= 0:
            os.close(slave_fd)
        if master_fd >= 0:
            os.close(master_fd)
        await await_or_fail(contract.close(), what="close serve contract", timeout=hang_guard())


@pytest.mark.asyncio
async def test_fleet_send_rejects_scoped_interaction_participant_observer_bearer_and_old_epoch(
    tmp_path: Path,
) -> None:
    # A. Multi-controller + shared_session_interaction participant cannot send;
    #    coexisting fleet_controller can send without acquiring a controller slot.
    multi_root = tmp_path / "multi"
    multi_root.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(advance, multi_root / "home", expected_epoch=0, target_epoch=WRITER_EPOCH)
    multi = await ServeContract.start(multi_root, "unix")
    try:
        owner = await multi.connect("controller")
        await owner.request(
            "h-owner",
            "hello",
            {
                "protocol_version": "1.2",
                "features": [
                    "multi_controller",
                    "session_replay_seq",
                    "shared_session_interaction",
                    "fleet_read_v1",
                    "fleet_send_v1",
                ],
            },
        )
        sid = (await owner.request("new", "new_session", {}))["result"]["session"]["session_id"]

        participant = await multi.connect("controller")
        p_hello = await participant.request(
            "h-part",
            "hello",
            {
                "protocol_version": "1.2",
                "features": [
                    "multi_controller",
                    "session_replay_seq",
                    "shared_session_interaction",
                    "fleet_read_v1",
                    "fleet_send_v1",
                ],
            },
        )
        assert "fleet.send" not in p_hello["result"]["capabilities"]["requests"]
        joined = await participant.request("join", "session_interaction_join", {"session_id": sid})
        assert joined["result"]["interaction"] == {"session_id": sid, "role": "participant"}

        fc = await multi.connect("controller")
        fc_hello = await fc.request(
            "h-fc",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_read_v1", "fleet_send_v1"],
            },
        )
        assert fc_hello["result"]["capabilities"]["requests"] == ["fleet.list", "fleet.send"]
        listed = await _wait_for_fleet_list(
            fc,
            lambda page: any(item["session_id"] == sid for item in page["items"]),
            what="multi-controller root in fleet.list",
        )
        addr = next(item["address"] for item in listed["items"] if item["session_id"] == sid)

        # Participant cannot call fleet.send even with the exact live address.
        p_denied = await participant.request(
            "p-send",
            "fleet.send",
            {"target": addr, "operation_id": "p-op", "text": "participant must not send"},
        )
        assert p_denied["error"]["code"] == -32601

        # Sessionless fleet_controller succeeds alongside owner + participant.
        ok = await fc.request(
            "fc-send",
            "fleet.send",
            {"target": addr, "operation_id": "fc-multi-op", "text": "hello shared root"},
        )
        assert ok["result"]["state"] == "accepted"

        await fc.close()
        await participant.close()
        await owner.close()
    finally:
        await await_or_fail(multi.close(), what="close multi contract", timeout=hang_guard())

    # B. Loopback WebSocket: observer bearer rejected for fleet_controller; controller bearer allowed.
    ws_root = tmp_path / "ws"
    ws_root.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(advance, ws_root / "home", expected_epoch=0, target_epoch=WRITER_EPOCH)
    ws = await ServeContract.start(ws_root, "websocket")
    try:
        obs_bearer = await ws.connect("observer")
        denied = await obs_bearer.request(
            "ws-obs-fc",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_send_v1"],
            },
        )
        assert denied["error"]["code"] == -32602
        assert denied["error"]["message"] == "credential permits observer role only"
        await obs_bearer.close()

        fc_ws = await ws.connect("controller")
        fc_ws_hello = await fc_ws.request(
            "ws-ctrl-fc",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_send_v1"],
            },
        )
        assert fc_ws_hello["result"]["capabilities"]["requests"] == ["fleet.send"]
        await fc_ws.close()
    finally:
        await await_or_fail(ws.close(), what="close ws contract", timeout=hang_guard())

    # C. Storage-gated below FLEET_DELIVERY (epoch 26): hello drops fleet_send_v1 and
    #    local TUI /fleet send refuses with the storage upgrade notice.
    old_root = tmp_path / "old"
    old_root.mkdir(parents=True, exist_ok=True)
    old_home = old_root / "home"
    await asyncio.to_thread(advance, old_home, expected_epoch=0, target_epoch=WRITER_EPOCH - 1)
    old = await ServeContract.start(old_root, "unix")
    try:
        fc_old = await old.connect("controller")
        old_hello = await fc_old.request(
            "h-old",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_read_v1", "fleet_send_v1"],
            },
        )
        assert old_hello["result"]["capabilities"]["requests"] == ["fleet.list"]
        assert "fleet_send_v1" not in old_hello["result"]["capabilities"]["features"]
        assert "fleet_send_v1" in old_hello["result"]["storage_upgrade"]["unavailable_features"]
        assert (await fc_old.request("old-send", "fleet.send", {}))["error"]["code"] == -32601
        await fc_old.close()
    finally:
        await await_or_fail(old.close(), what="close old-epoch contract", timeout=hang_guard())

    upgrade_msg = run_fleet_slash(
        old_home,
        "send " + ("0" * 32) + " hi",
        allow_send=True,
        home_epoch=WRITER_EPOCH - 1,
    )
    assert "fleet_delivery" in upgrade_msg
    assert "zeta storage-format advance" in upgrade_msg


@pytest.mark.asyncio
async def test_fleet_send_maps_spool_full_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=WRITER_EPOCH)
    socket_path = short_socket_path(tmp_path)
    server = ZetaServer(
        home=home,
        cwd=tmp_path,
        socket_path=socket_path,
        provider="codex",
        backend_factory=lambda _provider, model, _home: (FakeBackend([]), model or "offline"),
    )
    # test-contract: seam pause background spool polling so the single pending slot stays occupied while testing MAX_PENDING.
    monkeypatch.setattr(fleet_delivery, "_FLEET_POLL_SECONDS", 60.0)
    await server.start()
    monkeypatch.setattr(spool, "MAX_PENDING", 1)

    ctrl_r = ctrl_w = fc_r = fc_w = None
    try:
        ctrl_r, ctrl_w = await asyncio.open_unix_connection(str(socket_path))
        await rpc_request(
            ctrl_r, ctrl_w, "h1", "hello", {"protocol_version": "1.2", "features": ["fleet_read_v1"]}
        )
        sid = (await rpc_request(ctrl_r, ctrl_w, "n1", "new_session", {}))[0]["result"]["session"]["session_id"]

        fc_r, fc_w = await asyncio.open_unix_connection(str(socket_path))
        await rpc_request(
            fc_r,
            fc_w,
            "h2",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "fleet_controller",
                "features": ["fleet_read_v1", "fleet_send_v1"],
            },
        )
        listed = (await rpc_request(fc_r, fc_w, "l1", "fleet.list", {}))[0]["result"]
        addr = next(item["address"] for item in listed["items"] if item["session_id"] == sid)

        first = (
            await rpc_request(
                fc_r,
                fc_w,
                "s1",
                "fleet.send",
                {"target": addr, "operation_id": "op-1", "text": "one"},
            )
        )[0]
        assert first["result"]["state"] == "accepted"

        second = (
            await rpc_request(
                fc_r,
                fc_w,
                "s2",
                "fleet.send",
                {"target": addr, "operation_id": "op-2", "text": "two"},
            )
        )[0]
        assert second["error"]["code"] == -32005
        assert second["error"]["data"] == {"code": "fleet_spool_full"}
    finally:
        writers = [w for w in (fc_w, ctrl_w) if w is not None]
        await close_serve(server, *writers)
