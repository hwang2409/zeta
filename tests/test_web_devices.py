"""web_devices_v1: pairing codes, device tokens, revoke, and the stored file, through real serve."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import logging
import os
import stat
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.keys import Keys
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_contract import ServeClient, ServeContract
from tests.support.tui_render import render_full_screen
from zeta import web_devices
from zeta.accounts import pool_alert
from zeta.cli.main import main
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.server.transport import PAIRING_FAILURE_LIMIT, WebSocketServer
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.web_devices import MAX_DEVICES, WebDevices, WebDevicesError

FEATURES = ["web_devices_v1"]


def _discovery(home: Path) -> dict:
    return json.loads((home / "run" / "serve.ws.json").read_text())


async def _open(home: Path, protocols: list[str], *, origin: str | None = None, query: str = ""):
    discovery = await asyncio.to_thread(_discovery, home)
    return await await_or_fail(
        connect(f"ws://127.0.0.1:{discovery['port']}/{query}", subprotocols=protocols, origin=origin),
        what="WebSocket connect",
    )


async def _status(home: Path, protocols: list[str], **kwargs) -> int:
    """The HTTP upgrade status: 101 for an accepted handshake (then closed at once)."""
    try:
        socket = await _open(home, protocols, **kwargs)
    except InvalidStatus as refused:
        return refused.response.status_code
    await await_or_fail(socket.close(), what="close accepted probe")
    return 101


async def _client(home: Path, protocols: list[str]) -> ServeClient:
    client = ServeClient(websocket=await _open(home, protocols))
    hello = await client.request("h", "hello", {"protocol_version": "1.1", "features": FEATURES})
    assert "error" not in hello, hello
    client.hello = hello["result"]
    return client


def _reason(reply: dict) -> tuple[int, str]:
    return reply["error"]["code"], reply["error"]["data"]["reason"]


async def _pair(home: Path, code: str, label: str = "phone") -> tuple[str, str]:
    client = await _client(home, ["zeta.v1", f"zeta.pair.{code}"])
    try:
        result = (await client.request("c", "device_pair_complete", {"label": label}))["result"]
        return result["device_id"], result["device_token"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_pairing_flow_rate_limit_revoke_and_restart(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    store = WebDevices(home)
    contract = await ServeContract.start(tmp_path, "websocket")
    secrets_seen: list[str] = []
    try:
        discovery = await asyncio.to_thread(_discovery, home)
        assert discovery["ws_auth"] == ["subprotocol", "query", "device", "pair"]
        bearer = discovery["controller_token"]

        # rate limit: 4 failed pairing handshakes keep a pending code, the 5th voids it
        code, _expires = await asyncio.to_thread(store.pair_start)
        secrets_seen.append(code)
        for _ in range(4):
            assert await _status(home, ["zeta.v1", "zeta.pair.ZZZZ-ZZZZ"]) == 401
        assert await _status(home, ["zeta.v1", f"zeta.pair.{code}"]) == 101
        assert await _status(home, ["zeta.v1", "zeta.pair.ZZZZ-ZZZZ"]) == 401
        assert await _status(home, ["zeta.v1", f"zeta.pair.{code}"]) == 401

        # concurrent wrong codes do not escape the limit: once they are all refused, the right code is too
        # (the order inside one concurrent batch is checked in test_concurrent_pairing_guesses_are_serialized)
        code, _expires = await asyncio.to_thread(store.pair_start)
        secrets_seen.append(code)
        statuses = await await_or_fail(asyncio.gather(
            *[_status(home, ["zeta.v1", "zeta.pair.ZZZZ-ZZZZ"]) for _ in range(20)],
        ), what="concurrent pairing guesses")
        assert statuses == [401] * 20
        assert await _status(home, ["zeta.v1", f"zeta.pair.{code}"]) == 401, "the right code survived 20 concurrent failures"

        # handshake table: one credential kind with a value, beside zeta.v1; Origin is still enforced
        code, _expires = await asyncio.to_thread(store.pair_start)
        secrets_seen.append(code)
        assert await _status(home, ["zeta.v1", f"zeta.bearer.{bearer}", f"zeta.pair.{code}"]) == 401
        assert await _status(home, ["zeta.v1", "zeta.device."]) == 401
        assert await _status(home, ["zeta.v1", "zeta.device." + "A" * 43]) == 401
        assert await _status(home, [f"zeta.pair.{code}"]) == 401
        assert await _status(home, ["zeta.v1", f"zeta.pair.{code}"], origin="http://evil.example:80") == 403
        assert await _status(home, ["zeta.v1", f"zeta.bearer.{bearer}"]) == 101
        host = await _client(home, ["zeta.v1", f"zeta.bearer.{bearer}"])
        assert "device_pair_complete" not in host.hello["capabilities"]["requests"]
        await host.close()

        # the pairing role: hello, then only device_pair_complete; lower case without the dash is accepted
        pairing = await _client(home, ["zeta.v1", f"zeta.pair.{code.replace('-', '').lower()}"])
        assert pairing.hello["capabilities"]["requests"] == ["device_pair_complete"]
        assert "web_devices_v1" in pairing.hello["capabilities"]["features"]
        assert _reason(await pairing.request("l", "list_sessions", {})) == (-32001, "unauthorized")
        assert _reason(await pairing.request("d", "device_list", {})) == (-32001, "unauthorized")
        assert _reason(await pairing.request("b", "device_pair_complete", {"label": "\n"})) == (-32602, "invalid_params")
        result = (await pairing.request("c", "device_pair_complete", {"label": "phone"}))["result"]
        device_id, token = result["device_id"], result["device_token"]
        secrets_seen.append(token)
        assert _reason(await pairing.request("again", "device_pair_complete", {"label": "x"})) == (
            -32005, "pairing_code_consumed",
        )
        await pairing.close()
        assert await _status(home, ["zeta.v1", f"zeta.pair.{code}"]) == 401  # single use
        assert await _status(home, ["zeta.v1"], query=f"?token={token}") == 401  # query stays controller-only

        # a device connection is a controller that cannot mint codes
        device = await _client(home, ["zeta.v1", f"zeta.device.{token}"])
        assert "device_pair_start" in device.hello["capabilities"]["requests"]
        assert _reason(await device.request("s", "device_pair_start", {})) == (-32001, "device_cannot_pair")
        rows = (await device.request("l", "device_list", {}))["result"]["devices"]
        assert [(row["device_id"], row["label"], row["current"]) for row in rows] == [(device_id, "phone", True)]
        await device.close()

        # the host controller mints a code; two completes race and one wins
        host = await _client(home, ["zeta.v1", f"zeta.bearer.{bearer}"])
        started = (await host.request("s", "device_pair_start", {}))["result"]
        assert len(started["code"]) == 9 and started["code"][4] == "-"
        secrets_seen.append(started["code"])
        assert [row["current"] for row in (await host.request("l", "device_list", {}))["result"]["devices"]] == [False]
        await host.close()
        first = await _client(home, ["zeta.v1", f"zeta.pair.{started['code']}"])
        second = await _client(home, ["zeta.v1", f"zeta.pair.{started['code']}"])
        replies = await await_or_fail(asyncio.gather(
            first.request("c", "device_pair_complete", {"label": "tablet"}),
            second.request("c", "device_pair_complete", {"label": "tablet"}),
        ), what="racing completes")
        winners = [reply["result"] for reply in replies if "result" in reply]
        assert len(winners) == 1
        assert [_reason(reply) for reply in replies if "error" in reply] == [(-32005, "pairing_code_consumed")]
        kept_token = winners[0]["device_token"]
        secrets_seen.append(kept_token)
        await first.close()
        await second.close()

        # revoke from the CLI while the device is connected: its socket closes 4401 within 2 s
        live = await _client(home, ["zeta.v1", f"zeta.device.{token}"])
        # test-contract: seam the close code is on the raw client socket
        socket = live._websocket
        started_at = time.monotonic()
        assert await asyncio.to_thread(main, ["serve", "devices", "revoke", device_id]) == 0
        await await_or_fail(socket.wait_closed(), what="revoked socket close")
        # test-contract: latency the fixed interface promises a revoked socket closes within 2 s
        assert time.monotonic() - started_at < 2.5
        assert (socket.close_code, socket.close_reason) == (4401, "device_revoked")
        assert await _status(home, ["zeta.v1", f"zeta.device.{token}"]) == 401

        # on disk: 0600, hashes only
        info = await asyncio.to_thread(os.stat, home / "run" / "web-devices.json")
        assert stat.S_IMODE(info.st_mode) == 0o600
        stored = await asyncio.to_thread((home / "run" / "web-devices.json").read_text)
        assert all(value not in stored and value.replace("-", "") not in stored for value in secrets_seen)
        assert [device["label"] for device in json.loads(stored)["devices"]] == ["tablet"]

        # a transient read error in the revoke poll keeps device sockets open (only a refused file closes them)
        kept = await _client(home, ["zeta.v1", f"zeta.device.{kept_token}"])
        run_dir, path = home / "run", home / "run" / "web-devices.json"
        await asyncio.to_thread(os.chmod, run_dir, 0o100)  # stat works, opening run/ fails with EACCES
        try:
            await asyncio.to_thread(os.utime, path, ns=(info.st_atime_ns, info.st_mtime_ns + 10**9))
            # test-contract: latency two revoke polls (1 s each) must run against the unreadable run/
            await asyncio.sleep(2.5)
        finally:
            await asyncio.to_thread(os.chmod, run_dir, 0o700)
        assert "result" in await kept.request("l", "device_list", {})
        await kept.close()
    finally:
        await contract.close()
    output = contract.output.decode(errors="replace")

    # a paired device reconnects after a serve restart with no new code
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        again = await _client(home, ["zeta.v1", f"zeta.device.{kept_token}"])
        assert "device_list" in again.hello["capabilities"]["requests"]
        await again.close()
    finally:
        await contract.close()
    output += contract.output.decode(errors="replace")
    for value in secrets_seen:
        assert value not in output and value.replace("-", "") not in output


@pytest.mark.asyncio
async def test_hosted_app_socket_admits_a_device_and_checks_origin_before_pairing(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    await asyncio.to_thread(advance, home, expected_epoch=0)
    store = WebDevices(home)
    code, _expires = await asyncio.to_thread(store.pair_start)
    digest = await asyncio.to_thread(store.pending_code, code)
    _device_id, token = await asyncio.to_thread(store.pair_complete, digest, "phone")
    server = ZetaServer(home=home, port=0, web=True, provider="codex")
    await await_or_fail(server.start(), what="start serve")
    try:
        ws = server._websocket
        assert ws is not None
        uri, local = f"ws://127.0.0.1:{ws.port}/web/socket", f"http://127.0.0.1:{ws.port}"
        socket = await await_or_fail(
            connect(uri, origin=local, subprotocols=["zeta.v1", f"zeta.device.{token}"]), what="device connect",
        )
        try:
            client = ServeClient(websocket=socket)
            hello = await client.request("h", "hello", {"protocol_version": "1.1", "features": FEATURES})
            assert "result" in hello, "a paired device on the hosted app socket signs in as a controller"
            assert "device_pair_complete" not in hello["result"]["capabilities"]["requests"]
        finally:
            await await_or_fail(socket.close(), what="close device socket")
        code, _expires = await asyncio.to_thread(store.pair_start)
        for _ in range(PAIRING_FAILURE_LIMIT):
            with pytest.raises(InvalidStatus) as refused:
                await await_or_fail(
                    connect(uri, origin="http://evil.example:80", subprotocols=["zeta.v1", "zeta.pair.ZZZZ-ZZZZ"]),
                    what="foreign-origin pairing",
                )
            assert refused.value.response.status_code == 403
        # a refused origin spends no pairing failure: the pending code still pairs
        pairing = await await_or_fail(
            connect(uri, origin=local, subprotocols=["zeta.v1", f"zeta.pair.{code}"]), what="pairing connect",
        )
        await await_or_fail(pairing.close(), what="close pairing socket")
    finally:
        await await_or_fail(server.close(), what="close serve")


class _WatchedDevices(WebDevices):
    """Records each pairing-code check and void in server order; the first check waits until every guess arrived."""

    def __init__(self, home: Path) -> None:
        super().__init__(home)
        self.guard = threading.Lock()
        self.all_arrived = threading.Event()
        self.in_flight = self.max_in_flight = 0
        self.events: list[tuple[str, bool]] = []
        self.right = ""

    def pending_code(self, supplied: object, now: datetime | None = None) -> str | None:
        with self.guard:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            first = not self.events and self.in_flight == 1
        if first:
            # every other guess is now inside the server: unserialized, they read the code meanwhile
            assert self.all_arrived.wait(hang_guard(10)), "the pairing guesses never all reached the server"
        found = super().pending_code(supplied, now)
        with self.guard:
            self.in_flight -= 1
            self.events.append(("right" if supplied == self.right else "wrong", found is not None))
        return found

    def void_codes(self) -> None:
        super().void_codes()
        with self.guard:
            self.events.append(("void", True))


class _CountingServer(WebSocketServer):
    """Counts handshakes as they enter the server, before any pairing lock."""

    arrived = 0
    expected = 0

    async def _authorize(self, connection, request):
        self.arrived += 1
        if self.arrived == self.expected:
            self.devices.all_arrived.set()
        return await super()._authorize(connection, request)


@pytest.mark.asyncio
async def test_concurrent_pairing_guesses_are_serialized(tmp_path):
    """20 wrong codes and the right one at once: the server checks them one at a time, in any order, and the
    right code is accepted only when fewer than the limit of failures came before it."""
    home = tmp_path / "home"
    (home / "run").mkdir(mode=0o700, parents=True)
    home.chmod(0o700)
    devices = _WatchedDevices(home)
    code, _expires = await asyncio.to_thread(devices.pair_start)
    devices.right = code

    async def accept(connection, _writer) -> None:
        await connection.close()

    server = _CountingServer(
        port=0, origins=[], path=home / "run" / "serve.ws.json", lock_path=home / "run" / "serve.ws.lock",
        secure_parent=False, accept=accept, instance_id="pairing-test", devices=devices,
    )
    server.expected = 21
    await server.start()
    try:
        statuses = await await_or_fail(asyncio.gather(
            *[_status(home, ["zeta.v1", "zeta.pair.ZZZZ-ZZZZ"]) for _ in range(20)],
            _status(home, ["zeta.v1", f"zeta.pair.{code}"]),
        ), what="concurrent pairing guesses")
        assert devices.max_in_flight == 1, "pairing handshakes read the code concurrently"
        events = devices.events
        first_void = events.index(("void", True))
        failures_before_void = sum(1 for kind, found in events[:first_void] if not found)
        assert failures_before_void == PAIRING_FAILURE_LIMIT, events
        right_at = next(index for index, (kind, _found) in enumerate(events) if kind == "right")
        assert events[right_at][1] == (right_at < first_void), events
        assert statuses[-1] == (101 if right_at < first_void else 401), (statuses[-1], events)
        assert statuses[:-1] == [401] * 20
        assert await _status(home, ["zeta.v1", f"zeta.pair.{code}"]) == 401, "the right code survived the batch"
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_below_epoch_refuses_device_auth_and_pairing_commands(tmp_path, capsys, monkeypatch):
    home = tmp_path / "home"
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=30)
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        assert (await asyncio.to_thread(_discovery, home))["ws_auth"] == ["subprotocol", "query"]
        assert await _status(home, ["zeta.v1", "zeta.pair.ABCD-EFGH"]) == 401
        assert await _status(home, ["zeta.v1", "zeta.device." + "A" * 43]) == 401
        host = await _client(home, ["zeta.v1", f"zeta.bearer.{(await asyncio.to_thread(_discovery, home))['controller_token']}"])
        assert "web_devices_v1" not in host.hello["capabilities"]["features"]
        assert "web_devices_v1" in host.hello["storage_upgrade"]["unavailable_features"]
        assert (await host.request("s", "device_pair_start", {}))["error"]["code"] == -32601
        await host.close()
    finally:
        await contract.close()
    monkeypatch.setenv("ZETA_HOME", str(home))
    assert await asyncio.to_thread(main, ["serve", "devices", "pair"]) == 1
    assert "update the storage format first" in capsys.readouterr().err
    assert not (home / "run" / "web-devices.json").exists()


@pytest.mark.parametrize(("code", "kept"), [(errno.EMFILE, True), (errno.ENFILE, True), (errno.ELOOP, False)])
def test_a_transient_open_failure_keeps_device_auth_on(tmp_path, monkeypatch, code, kept):
    store = WebDevices(tmp_path / "home")
    device_id, _token = store.pair_complete(store.pending_code(store.pair_start()[0]), "phone")
    real_open = os.open

    def failing_open(path, *args, **kwargs):
        if path == web_devices.DEVICES_FILE:
            raise OSError(code, os.strerror(code))
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        # test-contract: seam the host is out of descriptors (EMFILE/ENFILE) or the file is a symlink (ELOOP)
        patch.setattr(web_devices.os, "open", failing_open)
        if kept:
            # the serve poll keeps every paired socket on an OSError and reads again next second
            with pytest.raises(OSError):
                store.device_ids()
        else:
            assert store.device_ids() is None, "a refused file turns device auth off"
    assert store.device_ids() == frozenset({device_id})


def test_store_refuses_bad_files_expires_codes_and_bounds_devices(tmp_path, caplog, monkeypatch):
    home = tmp_path / "home"
    store = WebDevices(home)
    code, _expires = store.pair_start()
    digest = store.pending_code(code)
    assert digest is not None and store.pending_code(code.lower()) == digest
    # TTL: a code is pending for 10 minutes, then neither handshake nor complete accepts it
    later = datetime.now(UTC) + timedelta(minutes=11)
    assert store.pending_code(code, now=later) is None
    with pytest.raises(WebDevicesError) as expired:
        store.pair_complete(digest, "phone", now=later)
    assert expired.value.reason == "pairing_code_consumed"
    device_id, token = store.pair_complete(digest, "phone")
    assert store.authenticate(token) == device_id

    # a matched token stays authenticated when the last_seen_at touch cannot be written
    def no_space(*_args):
        raise OSError(errno.ENOSPC, "no space")

    with monkeypatch.context() as patch:
        # test-contract: seam a failed file publish is the ENOSPC path
        patch.setattr(web_devices, "_publish", no_space)
        assert store.authenticate(token, now=later) == device_id
    lock_fd = os.open(home / "run" / "web-devices.lock", os.O_RDWR)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)  # another writer holds the lock past the timeout
        with monkeypatch.context() as patch:
            # test-contract: seam the lock timeout, shortened so a held lock times out at once
            patch.setattr(web_devices, "_LOCK_TIMEOUT", 0.0)
            assert store.authenticate(token, now=later) == device_id
    finally:
        os.close(lock_fd)

    path = home / "run" / "web-devices.json"
    good = path.read_bytes()
    caplog.set_level(logging.WARNING)
    for bad in (
        b"{not json",
        json.dumps({**json.loads(good), "extra": 1}).encode(),
        json.dumps({**json.loads(good), "pairing": [{"code_sha256": "0" * 64, "expires_at": "2026-01-01T00:00:00Z"}] * 5}).encode(),
        b" " * (64 * 1024 + 1),
    ):
        path.write_bytes(bad)
        caplog.clear()
        assert store.authenticate(token) is None and store.pending_code(code) is None
        with pytest.raises(WebDevicesError) as refused:
            store.pair_start()
        assert refused.value.reason == "file_refused"
        warnings = [record.getMessage() for record in caplog.records]
        assert len(warnings) == 1 and "extra" not in warnings[0] and "not json" not in warnings[0]
        path.write_bytes(good)
        assert store.authenticate(token) == device_id  # a good file turns device auth back on
    os.chmod(path, 0o644)
    assert store.authenticate(token) is None  # an unsafe mode is refused too
    assert store.revoke(None) == 0  # revoke --all resets a refused file
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and store.devices() == []
    assert store.authenticate(token) is None

    for index in range(MAX_DEVICES):
        store.pair_complete(store.pending_code(store.pair_start()[0]), f"device {index}")
    with pytest.raises(WebDevicesError) as full:
        store.pair_complete(store.pending_code(store.pair_start()[0]), "one too many")
    assert full.value.reason == "device_limit"
    assert store.revoke(None) == MAX_DEVICES


def _paint(app, width: int = 90, height: int = 24) -> str:
    # test-contract: seam the real full-screen session renders the overlay
    session = app._active_session
    session.app.output = SimpleNamespace(get_size=lambda: Size(rows=height, columns=width))
    screen = render_full_screen(session, width, height=height)
    with set_app(session.app):
        screen.draw_all_floats()
    return "\n".join(
        "".join(screen.data_buffer[row][col].char for col in range(width)).rstrip() for row in range(height)
    )


@pytest.mark.asyncio
async def test_tui_devices_pair_shows_the_code_only_in_the_overlay(tmp_path):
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
    store = ConversationStore(home / "sessions", session_id=session_id)
    app = _make_app(AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()), home)
    try:
        assert await await_or_fail(app._slash_commands.dispatch_async(app, "/devices pair"), what="/devices pair") == ""
        screen = _paint(app)
        line = next(row for row in screen.splitlines() if "pairing code: " in row)
        code = line.split("pairing code: ")[1][:9]
        assert len(code) == 9 and code[4] == "-"
        # test-contract: seam press esc through the real key binding
        session = app._active_session
        with set_app(session.app):
            binding = next(b for b in session.app.key_bindings.get_bindings_for_keys((Keys.Escape,)) if b.filter())
            binding.call(SimpleNamespace(app=session.app))
        assert "pairing code" not in _paint(app)
        stored = await asyncio.to_thread(
            lambda: "".join(p.read_text(errors="replace") for p in (home / "sessions").rglob("*") if p.is_file())
        )
        assert code not in stored and code.replace("-", "") not in stored

        devices = WebDevices(home)
        await asyncio.to_thread(lambda: devices.pair_complete(devices.pending_code(code), "phone"))
        listed = await app._slash_commands.dispatch_async(app, "/devices")
        assert "phone" in listed and code not in listed
        assert await app._slash_commands.dispatch_async(app, "/devices revoke all") == "revoked 1 device"
        assert (await app._slash_commands.dispatch_async(app, "/devices bogus")).startswith("usage: /devices")
    finally:
        await app.close()


def _make_app(loop, home):
    from zeta.tui.app import TUIApp

    app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
    # test-contract: seam build the real full-screen layout without a terminal
    session = app._make_session()
    app._active_session = session
    app._install_full_screen_layout(session)
    return app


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
        assert discovery.get("web_origin") == origin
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
