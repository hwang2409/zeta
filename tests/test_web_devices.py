"""web_devices_v2: tailnet nodes as web devices, sign-out and allow, and the stored file, through real serve."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import logging
import os
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_contract import ServeContract
from zeta import web_devices
from zeta.accounts import pool_alert
from zeta.cli.main import main
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.server.web import access as web_access
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.web_devices import MAX_DEVICES, TailnetNode, WebDevices, WebDevicesError

from .test_server_websocket import close_serve

PROXY = "https://mac.tail123.ts.net"
LOGIN = "owner@example.com"
PHONE = TailnetNode("nPhone1CNTRL", "phone", LOGIN)
LAPTOP = TailnetNode("nLaptop2CNTRL", "laptop", LOGIN)
NODES = {"100.64.0.9": PHONE, "100.64.0.10": LAPTOP}
FEATURES = ["web_devices_v2", "web_identity_v1", "multi_controller"]
pytestmark = pytest.mark.platform


def _discovery(home: Path) -> dict:
    return json.loads((home / "run" / "serve.ws.json").read_text())


async def _rpc(socket, method: str, **params) -> dict:
    async with asyncio.timeout(hang_guard(10)):
        await socket.send(json.dumps({"jsonrpc": "2.0", "id": method, "method": method, "params": params}))
        while True:
            reply = json.loads(await socket.recv())
            if reply.get("id") == method:
                return reply


def _tailnet(port: int, ip: str):
    return connect(
        "ws://mac.tail123.ts.net/web/socket", host="127.0.0.1", port=port, proxy=None, origin=PROXY,
        subprotocols=["zeta.v1"], additional_headers={"Tailscale-User-Login": LOGIN, "X-Forwarded-For": ip},
    )


def _local(port: int):
    return connect(f"ws://127.0.0.1:{port}/web/socket", origin=f"http://127.0.0.1:{port}", subprotocols=["zeta.v1"])


async def _entry(port: int, ip: str) -> tuple[int, bytes]:
    async with asyncio.timeout(hang_guard(10)):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(
                f"GET / HTTP/1.1\r\nHost: mac.tail123.ts.net\r\nTailscale-User-Login: {LOGIN}\r\n"
                f"X-Forwarded-For: {ip}\r\nConnection: close\r\n\r\n".encode()
            )
            await writer.drain()
            raw = await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
    head, _, body = raw.partition(b"\r\n\r\n")
    return int(head.split()[1]), body


async def _refused_status(port: int, ip: str) -> int:
    with pytest.raises(InvalidStatus) as refused:
        async with _tailnet(port, ip):
            pytest.fail("a signed-out device upgraded")
    return refused.value.response.status_code


@pytest.mark.asyncio
async def test_revoke_closes_live_sockets_and_allow_restores_access(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(f'[web]\nallowed_logins = ["{LOGIN}"]\n')
    # test-contract: seam tailscale whois answers for the two fake tailnet clients
    monkeypatch.setattr(web_access, "tailnet_node", NODES.get)
    server = ZetaServer(home=home, port=0, web=True, web_origin=PROXY, provider="codex")
    await server.start()
    try:
        port = server._websocket.port
        async with _local(port) as owner, _tailnet(port, "100.64.0.9") as phone, _tailnet(port, "100.64.0.10") as laptop:
            for socket in (owner, phone, laptop):
                hello = await _rpc(socket, "hello", protocol_version="1.2", features=FEATURES)
                assert "device_revoke" in hello["result"]["capabilities"]["requests"], hello
            rows = (await _rpc(phone, "device_list"))["result"]["devices"]
            assert rows[0] == {**web_devices.local_row(), "current": False}
            assert {(row["device_id"], row["label"], row["login"], row["blocked"]) for row in rows[1:]} == {
                (node.device_id, node.label, LOGIN, False) for node in (PHONE, LAPTOP)
            }
            assert {row["device_id"]: row["current"] for row in rows} == {
                "local": False, PHONE.device_id: True, LAPTOP.device_id: False,
            }
            assert {row["device_id"] for row in (await _rpc(owner, "device_list"))["result"]["devices"] if row["current"]} == {"local"}
            refused = await _rpc(owner, "device_revoke", device_id="local")
            assert refused["error"]["code"] == -32602 and refused["error"]["data"]["reason"] == "cannot_revoke_local"
            assert (await _rpc(owner, "device_revoke", device_id="no such id!"))["error"]["code"] == -32602
            assert (await _rpc(owner, "device_revoke", device_id="nUnknownCNTRL"))["result"] == {"revoked": False}

            # the owner signs the phone out: its live socket closes with 4401, the laptop stays
            assert (await _rpc(owner, "device_revoke", device_id=PHONE.device_id))["result"] == {"revoked": True}
            with pytest.raises(ConnectionClosed) as closed:
                async with asyncio.timeout(hang_guard(10)):
                    while True:
                        await phone.recv()
            assert (closed.value.rcvd.code, closed.value.rcvd.reason) == (4401, "device_revoked")
            assert "result" in await _rpc(laptop, "device_list")
        assert await _refused_status(port, "100.64.0.9") == 403
        status, body = await _entry(port, "100.64.0.9")
        assert status == 403 and b'data-reason="device_revoked"' in body
        assert b"This device was signed out on <code>mac</code>. Ask the owner to allow it again." in body
        assert (await _entry(port, "100.64.0.10"))[0] == 200

        # allow again from the same list: the phone gets back in
        async with _local(port) as owner:
            await _rpc(owner, "hello", protocol_version="1.2", features=FEATURES)
            assert (await _rpc(owner, "device_allow", device_id=PHONE.device_id))["result"] == {"allowed": True}
        assert (await _entry(port, "100.64.0.9"))[0] == 200

        # a CLI sign-out reaches a running serve through its poll of the devices file
        async with _tailnet(port, "100.64.0.10") as laptop:
            await _rpc(laptop, "hello", protocol_version="1.2", features=FEATURES)
            monkeypatch.setenv("ZETA_HOME", str(home))
            assert await asyncio.to_thread(main, ["serve", "devices", "revoke", LAPTOP.device_id]) == 0
            assert f"signed out {LAPTOP.device_id}" in capsys.readouterr().out
            with pytest.raises(ConnectionClosed) as closed:
                async with asyncio.timeout(hang_guard(10)):
                    while True:
                        await laptop.recv()
            assert closed.value.rcvd.code == 4401
        assert await asyncio.to_thread(main, ["serve", "devices", "list"]) == 0
        listed = capsys.readouterr().out
        assert "local  This Mac  (this Mac; cannot be signed out)" in listed
        assert f"{LAPTOP.device_id}  laptop  {LOGIN}" in listed and "signed out" in listed
        assert await asyncio.to_thread(main, ["serve", "devices", "revoke", "local"]) == 1
        assert "This Mac cannot be signed out" in capsys.readouterr().err
        assert await asyncio.to_thread(main, ["serve", "devices", "allow", LAPTOP.device_id]) == 0
    finally:
        await close_serve(server)


def _stored(home: Path) -> dict:
    return json.loads((home / "run" / "web-devices.json").read_text())


def test_store_round_trip_replaces_a_version_1_file_and_bounds_devices(tmp_path, caplog, monkeypatch):
    home = tmp_path / "home"
    store = WebDevices(home)
    path = home / "run" / "web-devices.json"
    home.mkdir(mode=0o700)
    path.parent.mkdir(mode=0o700)
    # the retired pairing file: token hashes and codes read as nothing and go on the first write
    path.write_text(json.dumps({"version": 1, "devices": [{"device_id": "0" * 16, "token_sha256": "1" * 64}], "pairing": []}))
    os.chmod(path, 0o600)
    assert store.listing() == [web_devices.local_row()]
    now = datetime(2027, 1, 2, 12, 0, tzinfo=UTC)
    assert store.admit(PHONE, now=now)
    assert _stored(home) == {"version": 2, "devices": [{
        "device_id": PHONE.device_id, "label": "phone", "login": LOGIN,
        "first_seen_at": "2027-01-02T12:00:00Z", "last_seen_at": "2027-01-02T12:00:00Z", "blocked": False,
    }]}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and "token_sha256" not in path.read_text()

    # last_seen_at moves at most once per 10 minutes; a label or login change writes at once
    stamp = store.stamp()
    assert store.admit(PHONE, now=now + timedelta(minutes=9)) and store.stamp() == stamp
    assert store.admit(PHONE, now=now + timedelta(minutes=10))
    assert _stored(home)["devices"][0]["last_seen_at"] == "2027-01-02T12:10:00Z"
    renamed = TailnetNode(PHONE.device_id, "phone 2", LOGIN)
    assert store.admit(renamed, now=now + timedelta(minutes=11))
    assert _stored(home)["devices"][0]["label"] == "phone 2"

    # sign out and allow; This Mac cannot be signed out
    assert store.set_blocked(PHONE.device_id, True) and store.blocked_ids() == {PHONE.device_id}
    assert not store.admit(PHONE, now=now + timedelta(hours=1))
    assert store.set_blocked(PHONE.device_id, False) and store.admit(PHONE, now=now + timedelta(hours=1))
    assert not store.set_blocked("nUnknownCNTRL", True)
    with pytest.raises(WebDevicesError) as local:
        store.set_blocked("local", True)
    assert local.value.reason == "cannot_revoke_local"
    assert not store.set_blocked("local", False)

    # a known allowed device stays in when the last_seen_at touch cannot be written; a new one must be recorded
    def no_space(*_args):
        raise OSError(errno.ENOSPC, "no space")

    later = now + timedelta(days=1)
    with monkeypatch.context() as patch:
        # test-contract: seam a failed file publish is the ENOSPC path
        patch.setattr(web_devices, "_publish", no_space)
        assert store.admit(PHONE, now=later)
        with pytest.raises(OSError):
            store.admit(LAPTOP, now=later)
    lock_fd = os.open(home / "run" / "web-devices.lock", os.O_RDWR)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)  # another writer holds the lock past the timeout
        with monkeypatch.context() as patch:
            # test-contract: seam the lock timeout, shortened so a held lock times out at once
            patch.setattr(web_devices, "_LOCK_TIMEOUT", 0.0)
            assert store.admit(PHONE, now=later)
            with pytest.raises(WebDevicesError) as busy:
                store.admit(LAPTOP, now=later)
            assert busy.value.reason == "busy"
    finally:
        os.close(lock_fd)

    # a refused file admits nothing and closes every tailnet socket, with one warning naming no content
    good = path.read_bytes()
    caplog.set_level(logging.WARNING)
    for bad in (
        b"{not json",
        json.dumps({**json.loads(good), "extra": 1}).encode(),
        json.dumps({"version": 2, "devices": [{**json.loads(good)["devices"][0], "blocked": "yes"}]}).encode(),
        json.dumps({"version": 3, "devices": []}).encode(),
        b" " * (256 * 1024 + 1),
    ):
        path.write_bytes(bad)
        assert store.blocked_ids() is None
        with pytest.raises(WebDevicesError) as refused:
            store.admit(PHONE, now=later)
        assert refused.value.reason == "file_refused"
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1 and "extra" not in warnings[0] and "not json" not in warnings[0]
    path.write_bytes(good)
    os.chmod(path, 0o644)
    assert store.blocked_ids() is None  # an unsafe mode is refused too
    os.chmod(path, 0o600)
    assert store.blocked_ids() == frozenset()

    # bounds: a full file forgets the allowed device seen longest ago, never a signed-out one
    blocked = TailnetNode("nBlocked0CNTRL", "old", LOGIN)
    assert store.admit(blocked, now=now - timedelta(days=30)) and store.set_blocked(blocked.device_id, True)
    for index in range(MAX_DEVICES - 2):
        assert store.admit(TailnetNode(f"n{index}CNTRL", f"device {index}", LOGIN), now=later + timedelta(seconds=index))
    assert len(_stored(home)["devices"]) == MAX_DEVICES
    assert store.admit(LAPTOP, now=later + timedelta(days=1))
    ids = {row["device_id"] for row in _stored(home)["devices"]}
    assert len(ids) == MAX_DEVICES and blocked.device_id in ids and LAPTOP.device_id in ids
    assert PHONE.device_id not in ids  # seen longest ago among the allowed devices
    assert not store.admit(blocked, now=later + timedelta(days=2))
    with pytest.raises(WebDevicesError):
        store.admit(TailnetNode("local", "spoof", LOGIN))
    assert web_devices.node_label("x" * 100, "nId") == "x" * 64
    assert web_devices.node_label("é" * 40, "nId") == "é" * 32 and web_devices.node_label("\x00", "nId") == "nId"


@pytest.mark.parametrize(("code", "kept"), [(errno.EMFILE, True), (errno.ENFILE, True), (errno.ELOOP, False)])
def test_a_transient_open_failure_keeps_tailnet_sockets(tmp_path, monkeypatch, code, kept):
    store = WebDevices(tmp_path / "home")
    assert store.admit(PHONE)
    real_open = os.open

    def failing_open(path, *args, **kwargs):
        if path == web_devices.DEVICES_FILE:
            raise OSError(code, os.strerror(code))
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        # test-contract: seam the host is out of descriptors (EMFILE/ENFILE) or the file is a symlink (ELOOP)
        patch.setattr(web_devices.os, "open", failing_open)
        if kept:
            # the serve poll keeps every tailnet socket on an OSError and reads again next second
            with pytest.raises(OSError):
                store.blocked_ids()
        else:
            assert store.blocked_ids() is None, "a refused file closes every tailnet socket"
    assert store.blocked_ids() == frozenset()


@pytest.mark.asyncio
async def test_below_epoch_refuses_tailnet_devices_and_the_commands(tmp_path, capsys, monkeypatch):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=30)
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        token = (await asyncio.to_thread(_discovery, home))["controller_token"]
        port = (await asyncio.to_thread(_discovery, home))["port"]
        async with connect(f"ws://127.0.0.1:{port}/", subprotocols=["zeta.v1", f"zeta.bearer.{token}"]) as host:
            hello = await _rpc(host, "hello", protocol_version="1.1", features=["web_devices_v2"])
            assert "web_devices_v2" not in hello["result"]["capabilities"]["features"]
            assert "web_devices_v2" in hello["result"]["storage_upgrade"]["unavailable_features"]
            assert (await _rpc(host, "device_list"))["error"]["code"] == -32601
    finally:
        await contract.close()
    with pytest.raises(WebDevicesError) as below:
        await asyncio.to_thread(WebDevices(home).admit, PHONE)
    assert below.value.reason == "below_epoch"
    monkeypatch.setenv("ZETA_HOME", str(home))
    assert await asyncio.to_thread(main, ["serve", "devices", "list"]) == 1
    assert "update the storage format first" in capsys.readouterr().err
    assert not (home / "run" / "web-devices.json").exists()


@pytest.mark.asyncio
async def test_tui_devices_lists_signs_out_and_allows(tmp_path):
    home = tmp_path / "home"

    def seed() -> str:
        manager = SessionManager(home)
        try:
            created = manager.create(provider="codex", model="m", cwd=tmp_path, auto_project=False)
            created.store.close()
            return created.metadata.session_id
        finally:
            # test-contract: seam the fixture releases its home lease
            manager._storage_lease.close()

    session_id = await asyncio.to_thread(seed)
    await asyncio.to_thread(WebDevices(home).admit, PHONE)
    store = ConversationStore(home / "sessions", session_id=session_id)
    from zeta.tui.app import TUIApp

    app = TUIApp(AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()), provider="codex",
                 model="offline", zeta_home=home)
    try:
        dispatch = app._slash_commands.dispatch_async
        listed = await await_or_fail(dispatch(app, "/devices"), what="/devices")
        assert "This Mac" in listed and f"{PHONE.device_id}  phone  {LOGIN}" in listed and "allowed" in listed
        assert await dispatch(app, f"/devices revoke {PHONE.device_id}") == f"signed out {PHONE.device_id}"
        assert await asyncio.to_thread(WebDevices(home).blocked_ids) == {PHONE.device_id}
        assert await dispatch(app, f"/devices allow {PHONE.device_id}") == f"allowed {PHONE.device_id} again"
        assert await dispatch(app, "/devices revoke local") == "devices: This Mac cannot be signed out"
        assert (await dispatch(app, "/devices pair")).startswith("usage: /devices")
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_serve_discovery_publishes_web_origin_only_when_configured(tmp_path):
    origin = "https://machine.tail123.ts.net"
    with_root = tmp_path / "with_origin"
    with_contract = await ServeContract.start(
        with_root, "websocket", serve_flags=("--web", "--web-origin", origin),
    )
    try:
        with_home = with_root / "home"
        discovery = await asyncio.to_thread(_discovery, with_home)
        assert discovery.get("web_origin") == origin and discovery["ws_auth"] == ["subprotocol", "query"]
        assert await asyncio.to_thread(pool_alert.web_origin, with_home) == origin
    finally:
        await with_contract.close()

    without_root = tmp_path / "without_origin"
    without_contract = await ServeContract.start(
        without_root, "websocket", serve_flags=("--web",),
    )
    try:
        without_home = without_root / "home"
        discovery = await asyncio.to_thread(_discovery, without_home)
        assert "web_origin" not in discovery
        assert await asyncio.to_thread(pool_alert.web_origin, without_home) is None
    finally:
        await without_contract.close()
