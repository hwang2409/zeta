"""web_push_v1: RFC 8291/8292 crypto, the stored subscriptions, and sends through real serve."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import struct
from contextlib import ExitStack
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from zeta import attention_records, storage_format
from zeta.core.session import SessionManager
from zeta.protocol.types import TextContent
from zeta.server import ZetaServer
from zeta.server.web import access as web_access
from zeta.web_devices import TailnetNode, WebDevices
from zeta.web_push import WebPush, WebPushError, WebPushStore
from zeta.web_push.crypto import (
    b64url,
    encrypt,
    load_point,
    public_point,
    unb64url,
    vapid_authorization,
)
from zeta.web_push.store import MAX_SUBSCRIPTIONS, PUSH_FILE, VAPID_FILE

from .test_server_websocket import close_serve
from .test_web_devices import LOGIN, PROXY, _local, _rpc, _tailnet

PHONE = TailnetNode("nPhone1CNTRL", "phone", LOGIN)
FEATURES = ["web_push_v1", "web_devices_v2", "web_identity_v1", "multi_controller", "operator_notification_v1"]
ENDPOINT = "https://push.example.com/send/abc"
pytestmark = pytest.mark.platform


def _hmac(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def _decrypt(body: bytes, ua_private: ec.EllipticCurvePrivateKey, auth: bytes) -> bytes:
    """The user agent's side of RFC 8291, written out here so a sender bug cannot hide in shared code."""
    salt, (record_size, idlen) = body[:16], struct.unpack("!IB", body[16:21])
    as_public, ciphertext = body[21:21 + idlen], body[21 + idlen:]
    assert record_size == 4096 and idlen == 65
    ua_public = public_point(ua_private)
    ecdh = ua_private.exchange(ec.ECDH(), load_point(as_public))
    ikm = _hmac(_hmac(auth, ecdh), b"WebPush: info\x00" + ua_public + as_public + b"\x01")
    prk = _hmac(salt, ikm)
    cek = _hmac(prk, b"Content-Encoding: aes128gcm\x00\x01")[:16]
    nonce = _hmac(prk, b"Content-Encoding: nonce\x00\x01")[:12]
    plain = AESGCM(cek).decrypt(nonce, ciphertext, None)
    assert plain.endswith(b"\x02"), "the last record ends with the 0x02 delimiter"
    return plain[:-1]


def _verify_vapid(header: str, endpoint: str, public_key: str) -> dict:
    scheme, _, rest = header.partition(" ")
    fields = dict(part.strip().split("=", 1) for part in rest.split(","))
    assert scheme == "vapid" and fields["k"] == public_key
    head, claims, signature = fields["t"].split(".")
    assert json.loads(unb64url(head)) == {"typ": "JWT", "alg": "ES256"}
    raw = unb64url(signature)
    key = load_point(unb64url(public_key))
    key.verify(
        encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")),
        f"{head}.{claims}".encode(), ec.ECDSA(SHA256()),
    )
    decoded = json.loads(unb64url(claims))
    assert decoded["aud"] == "https://" + endpoint.split("/")[2]
    return decoded


def _browser() -> tuple[ec.EllipticCurvePrivateKey, bytes, dict[str, str]]:
    key, auth = ec.generate_private_key(ec.SECP256R1()), os.urandom(16)
    return key, auth, {"p256dh": b64url(public_point(key)), "auth": b64url(auth)}


def test_encryption_matches_the_rfc_8291_example() -> None:
    # RFC 8291 section 5 and appendix A: the published keys, salt, and resulting body
    as_private = ec.derive_private_key(
        int.from_bytes(unb64url("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw"), "big"), ec.SECP256R1(),
    )
    body = encrypt(
        b"When I grow up, I want to be a watermelon",
        unb64url("BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4"),
        unb64url("BTBZMqHH6r4Tts7J_aSIgg"), as_private=as_private, salt=unb64url("DGv6ra1nlYgDCS1FRnbzlw"),
    )
    assert b64url(public_point(as_private)) == (
        "BP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A8"
    )
    assert b64url(body) == (
        "DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27ml"
        "mlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPT"
        "pK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN"
    )
    ua_private = ec.derive_private_key(
        int.from_bytes(unb64url("q1dXpw3UpT5VOmu_cf_v6ih07Aems3njxI-JWgLcM94"), "big"), ec.SECP256R1(),
    )
    assert _decrypt(body, ua_private, unb64url("BTBZMqHH6r4Tts7J_aSIgg")) == b"When I grow up, I want to be a watermelon"


def test_vapid_header_signs_the_audience_expiry_and_subject() -> None:
    key = ec.generate_private_key(ec.SECP256R1())
    header = vapid_authorization("https://fcm.googleapis.com:443/wp/abc?x=1", key, "mailto:zeta@localhost", 1_000)
    claims = _verify_vapid(header, "https://fcm.googleapis.com:443/wp/abc", b64url(public_point(key)))
    assert claims == {"aud": "https://fcm.googleapis.com:443", "exp": 1_000 + 12 * 3600, "sub": "mailto:zeta@localhost"}


_, _, _KEYS = _browser()


@pytest.mark.parametrize(("endpoint", "keys", "kinds", "reason"), [
    ("http://push.example.com/x", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://127.0.0.1/x", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://10.1.2.3/x", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://[::1]/x", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://169.254.169.254/latest", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://localhost/x", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://printer.local/x", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://user:pw@push.example.com/x", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://push.example.com/x#frag", _KEYS, ["completion"], "invalid_endpoint"),
    ("https://push.example.com/" + "a" * 2048, _KEYS, ["completion"], "invalid_endpoint"),
    ("https://push.example.com/a b", _KEYS, ["completion"], "invalid_endpoint"),
    (ENDPOINT, {**_KEYS, "auth": b64url(b"short")}, ["completion"], "invalid_keys"),
    (ENDPOINT, {**_KEYS, "p256dh": b64url(b"\x04" + b"\x01" * 64)}, ["completion"], "invalid_keys"),
    (ENDPOINT, {**_KEYS, "p256dh": "not base64!"}, ["completion"], "invalid_keys"),
    (ENDPOINT, {"p256dh": _KEYS["p256dh"]}, ["completion"], "invalid_keys"),
    (ENDPOINT, _KEYS, [], "invalid_kinds"),
    (ENDPOINT, _KEYS, ["completion", "completion"], "invalid_kinds"),
    (ENDPOINT, _KEYS, ["everything"], "invalid_kinds"),
    (ENDPOINT, _KEYS, "completion", "invalid_kinds"),
])
def test_subscribe_refuses_outside_input(tmp_path: Path, endpoint, keys, kinds, reason) -> None:
    with pytest.raises(WebPushError) as refused:
        WebPushStore(tmp_path).subscribe("local", endpoint, keys, kinds)
    assert refused.value.reason == reason
    assert not (tmp_path / "run" / PUSH_FILE).exists(), "a refused subscription writes nothing"


def test_store_round_trip_bounds_and_permissions(tmp_path: Path) -> None:
    store = WebPushStore(tmp_path)
    public = store.public_key()
    assert load_point(unb64url(public)) and store.public_key() == public, "one key, made once"
    first = store.subscribe("local", ENDPOINT, _KEYS, ["completion", "attention"])
    assert store.subscribe(PHONE.device_id, ENDPOINT, _KEYS, ["fyi"]) == first, "same endpoint, same row"
    listing = store.listing()
    assert listing == [{
        "subscription_id": first, "device_id": PHONE.device_id, "push_host": "push.example.com",
        "kinds": ["fyi"], "created_at": listing[0]["created_at"], "last_ok_at": None,
    }]
    assert "send/abc" not in json.dumps(listing) and _KEYS["auth"] not in json.dumps(listing)
    for name in (PUSH_FILE, VAPID_FILE):
        assert (tmp_path / "run" / name).stat().st_mode & 0o777 == 0o600
    for index in range(1, MAX_SUBSCRIPTIONS):
        store.subscribe("local", f"{ENDPOINT}/{index}", _KEYS, ["completion"])
    with pytest.raises(WebPushError) as full:
        store.subscribe("local", f"{ENDPOINT}/over", _KEYS, ["completion"])
    assert full.value.reason == "subscription_limit"
    store.record([first], ["x" * 22])  # an unknown id is ignored
    assert WebPushStore(tmp_path).target(first).kinds == frozenset({"fyi"})
    assert next(row for row in store.listing() if row["subscription_id"] == first)["last_ok_at"] is not None
    assert store.remove_devices([PHONE.device_id, "local"]) == 1, "This Mac is never signed out"
    assert store.unsubscribe(first) is False and len(store.listing()) == MAX_SUBSCRIPTIONS - 1


@pytest.mark.parametrize("damage", ["symlink", "hardlink", "shared", "malformed", "bad_version"])
@pytest.mark.parametrize("name", [PUSH_FILE, VAPID_FILE])
def test_an_unsafe_or_malformed_file_is_refused(tmp_path: Path, damage: str, name: str) -> None:
    store = WebPushStore(tmp_path)
    store.subscribe("local", ENDPOINT, _KEYS, ["completion"])
    store.public_key()
    path = tmp_path / "run" / name
    if damage == "symlink":
        path.replace(tmp_path / "elsewhere")
        path.symlink_to(tmp_path / "elsewhere")
    elif damage == "hardlink":
        os.link(path, tmp_path / "second-link")
    elif damage == "shared":
        path.chmod(0o644)
    elif damage == "malformed":
        path.write_bytes(b"{not json")
    else:
        path.write_text(json.dumps({"version": 2, "subscriptions": [], "attention_ns": None}))
    with pytest.raises(WebPushError) as refused:
        store.public_key() if name == VAPID_FILE else store.listing()
    assert refused.value.reason == "file_refused"


def _seed_attention(home: Path, cwd: Path, titles: list[str], kind: str = "decision") -> list[str]:
    manager = SessionManager(home)
    with ExitStack() as cleanup:
        opened = manager.create(provider="codex", model="offline", cwd=cwd, auto_project=False, name="push")
        cleanup.callback(opened.store.close)
        with storage_format.open_reader(home) as epoch:
            store = attention_records.AttentionStore(opened.store.session_dir, writer_epoch=epoch)
        return [
            store.request(session_id=opened.metadata.session_id, project_id=None, entry_id=None, entry_seq=None,
                          title=title, why="because", kind=kind).id
            for title in titles
        ]


def test_attention_watermark_never_repeats_or_drops_across_restart(tmp_path: Path) -> None:
    home, cwd = tmp_path / "home", tmp_path / "cwd"
    home.mkdir(mode=0o700)
    cwd.mkdir()
    backlog = _seed_attention(home, cwd, ["old item"])
    first = WebPush(home, subject="mailto:t@example.com", devices=None, title_for=lambda _id: None)
    assert first.scan_attention() == [], "the first scan on a home pushes no backlog"
    fresh = _seed_attention(home, cwd, ["new one", "new two"])
    assert [record.id for record in first.scan_attention()] == fresh
    assert first.scan_attention() == []
    # a restart (a new sender on the same home) repeats nothing, and a second serve never claims twice
    later = _seed_attention(home, cwd, ["after restart"], kind="answer")
    restarted = WebPush(home, subject="mailto:t@example.com", devices=None, title_for=lambda _id: None)
    other = WebPush(home, subject="mailto:t@example.com", devices=None, title_for=lambda _id: None)
    assert [record.id for record in restarted.scan_attention()] == later
    assert other.scan_attention() == [] and restarted.scan_attention() == []
    assert backlog[0] not in {record.id for record in restarted.scan_attention()}


class _PushService:
    """A fake push service: records each request and answers with the next scripted status."""

    def __init__(self) -> None:
        self.requests: asyncio.Queue[httpx.Request] = asyncio.Queue()
        self.statuses: list[int] = []

    def transport(self) -> httpx.MockTransport:
        async def handle(request: httpx.Request) -> httpx.Response:
            await request.aread()
            self.requests.put_nowait(request)
            return httpx.Response(self.statuses.pop(0) if self.statuses else 201)

        return httpx.MockTransport(handle)

    async def next(self, what: str) -> httpx.Request:
        return await await_or_fail(self.requests.get(), what=what)


def _message(request: httpx.Request, browser: tuple, public_key: str) -> dict:
    key, auth, _ = browser
    assert request.headers["TTL"] == "3600" and request.headers["Content-Encoding"] == "aes128gcm"
    _verify_vapid(request.headers["Authorization"], str(request.url), public_key)
    return json.loads(_decrypt(request.content, key, auth))


@pytest.mark.asyncio
async def test_serve_pushes_tests_turns_and_drops_expired_subscriptions(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")]), ScriptedTurn(content=[TextContent("again")])])
    server = ZetaServer(home=home, port=0, web=True, provider="codex",
                        backend_factory=lambda _p, model, _h: (backend, model or "offline"))
    service = _PushService()
    # test-contract: seam the push service is a fake HTTP endpoint; everything before it is real serve
    server.web_push._transport = service.transport()
    await server.start()
    try:
        async with _local(server._websocket.port) as tab:
            await _rpc(tab, "hello", protocol_version="1.2", features=FEATURES)
            config = (await _rpc(tab, "web_push_config"))["result"]
            assert config["subscriptions"] == []
            browser = _browser()
            refused = await _rpc(tab, "web_push_subscribe", endpoint="https://10.0.0.1/x", keys=browser[2],
                                 kinds=["completion"])
            assert refused["error"]["code"] == -32602 and refused["error"]["data"]["reason"] == "invalid_endpoint"
            subscribed = await _rpc(tab, "web_push_subscribe", endpoint=ENDPOINT, keys=browser[2],
                                    kinds=["completion", "error", "approval", "attention"])
            subscription_id = subscribed["result"]["subscription_id"]

            sent = (await _rpc(tab, "web_push_test", subscription_id=subscription_id))["result"]
            assert sent == {"sent": True, "status": 201}
            request = await service.next("the test push")
            assert str(request.url) == ENDPOINT
            assert _message(request, browser, config["public_key"]) == {"kind": "test", "title": "Notifications work"}
            listing = await _rpc(tab, "web_push_config")
            assert listing["result"]["subscriptions"][0]["device_id"] == "local"
            assert listing["result"]["subscriptions"][0]["last_ok_at"] is not None
            assert "send/abc" not in json.dumps(listing) and browser[2]["auth"] not in json.dumps(listing)

            # a real root turn ends: its completion notice becomes a push naming the session
            created = await _rpc(tab, "new_session", provider="codex")
            session_id = created["result"]["session"]["session_id"]
            await _rpc(tab, "rename_session", session_id=session_id, name="Fix the login bug")
            await _rpc(tab, "send", text="hi")
            message = _message(await service.next("the completion push"), browser, config["public_key"])
            assert message == {"kind": "completion", "session_id": session_id, "title": "Fix the login bug"}

            # a visible tab alerts itself, so its device gets no push; hidden again, push resumes
            assert (await _rpc(tab, "web_presence", visible=True))["result"] == {}
            server.web_push.notice(session_id, "approval")
            service.statuses.append(410)
            assert (await _rpc(tab, "web_presence", visible=False))["result"] == {}
            server.web_push.notice(session_id, "error")
            message = _message(await service.next("the error push"), browser, config["public_key"])
            assert message["kind"] == "error", "the approval notice was skipped while the tab was visible"
            # the 410 answer deleted the subscription once that send settles
            # test-contract: seam wait for the sender's own dispatch tasks, not a clock
            await await_or_fail(asyncio.gather(*server.web_push._dispatches), what="the error dispatch")
            assert (await _rpc(tab, "web_push_config"))["result"]["subscriptions"] == []
            gone = await _rpc(tab, "web_push_test", subscription_id=subscription_id)
            assert gone["error"]["data"]["reason"] == "unknown_subscription"
        assert service.requests.empty()
    finally:
        await close_serve(server)


@pytest.mark.asyncio
async def test_signing_a_device_out_deletes_its_subscriptions(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(f'[web]\nallowed_logins = ["{LOGIN}"]\n')
    # test-contract: seam tailscale whois answers for the fake tailnet phone
    monkeypatch.setattr(web_access, "tailnet_node", {"100.64.0.9": PHONE}.get)
    server = ZetaServer(home=home, port=0, web=True, web_origin=PROXY, provider="codex")
    service = _PushService()
    server.web_push._transport = service.transport()
    await server.start()
    try:
        port = server._websocket.port
        async with _local(port) as owner, _tailnet(port, "100.64.0.9") as phone:
            for socket in (owner, phone):
                await _rpc(socket, "hello", protocol_version="1.2", features=FEATURES)
            unknown = await _rpc(owner, "web_push_test", subscription_id="a" * 22)
            assert unknown["error"]["data"]["reason"] == "unknown_subscription"
            for index, socket in enumerate((phone, owner)):
                await _rpc(socket, "web_push_subscribe", endpoint=f"{ENDPOINT}/{index}", keys=_KEYS, kinds=["completion"])
            rows = (await _rpc(owner, "web_push_config"))["result"]["subscriptions"]
            assert sorted(row["device_id"] for row in rows) == sorted(["local", PHONE.device_id])
            assert (await _rpc(owner, "device_revoke", device_id=PHONE.device_id))["result"] == {"revoked": True}
            rows = (await _rpc(owner, "web_push_config"))["result"]["subscriptions"]
            assert [row["device_id"] for row in rows] == ["local"]
    finally:
        await close_serve(server)


@pytest.mark.asyncio
async def test_a_device_signed_out_elsewhere_is_dropped_at_the_next_send(tmp_path: Path) -> None:
    devices = WebDevices(tmp_path)
    await asyncio.to_thread(devices.admit, PHONE)
    service = _PushService()
    push = WebPush(tmp_path, subject="mailto:t@example.com", devices=devices, title_for=lambda _id: "t",
                   transport=service.transport())
    push.start()
    try:
        phone = await asyncio.to_thread(push.store.subscribe, PHONE.device_id, f"{ENDPOINT}/phone", _KEYS, ["completion"])
        await asyncio.to_thread(push.store.subscribe, "local", f"{ENDPOINT}/mac", _KEYS, ["completion"])
        await asyncio.to_thread(devices.set_blocked, PHONE.device_id, True)  # as `zeta serve devices revoke` does
        await push._notice("a" * 32, "completion", set())
        assert str((await service.next("the mac push")).url) == f"{ENDPOINT}/mac"
        assert service.requests.empty(), "the signed-out phone got nothing"
        assert await asyncio.to_thread(push.store.target, phone) is None
    finally:
        await push.close()
