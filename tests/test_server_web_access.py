"""Hosted web app admission: every rule through ``WebAccess.admit``, device rules included, plus the real peer-socket lookup."""

from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request

from tests.support.owned import await_or_fail
from zeta.config.settings import SettingsError, load_settings
from zeta.server.web import access as web_access
from zeta.server.web.access import (
    NODE_CACHE_SECONDS,
    REDISCOVER_SECONDS,
    WebAccess,
    WebIdentity,
    WebRefusal,
    peer_socket_uid,
)
from zeta.web_devices import TailnetNode, WebDevices, WebDevicesError

PORT = 8799
PROXY = "https://mac.tail123.ts.net:9444"
PROXY_HOST = "mac.tail123.ts.net:9444"
LOCAL = f"http://127.0.0.1:{PORT}"
OWNER = "owner@example.com"
FRIEND = "friend@example.com"
ME = os.getuid()
_UNREADABLE = object()
# each login's tailnet node: its client address (the last X-Forwarded-For element) and whois answer
IPS = {OWNER: "100.64.0.9", FRIEND: "100.64.0.8"}
NODES = {IPS[OWNER]: TailnetNode("nOwner1CNTRL", "owner-mac", OWNER), IPS[FRIEND]: TailnetNode("nFriend2CNTRL", "friend-phone", FRIEND)}


def _request(*pairs: tuple[str, str]) -> Request:
    return Request("/web/socket", Headers(list(pairs)))


def _tailnet(login: str | None = OWNER, *extra: tuple[str, str], ip: str | None = None) -> Request:
    login_header = (("Tailscale-User-Login", login),) if login is not None else ()
    forwarded = (("X-Forwarded-For", f"10.9.9.9, {ip or IPS.get(login, IPS[OWNER])}"),) if ip != "" else ()
    return _request(("Host", PROXY_HOST), ("Origin", PROXY), *login_header, *forwarded, *extra)


def _local(*extra: tuple[str, str], host: str = f"127.0.0.1:{PORT}", origin: str = LOCAL) -> Request:
    return _request(("Host", host), ("Origin", origin), *extra)


class _Owner:
    """A tailnet owner lookup that counts calls; ``login`` None is a failed lookup."""

    def __init__(self, login: str | None) -> None:
        self.login = login
        self.calls = 0

    def __call__(self) -> str | None:
        self.calls += 1
        return self.login


class _Whois:
    """A ``tailscale whois`` that counts calls; an address it does not know is a failed lookup."""

    def __init__(self, nodes: dict[str, TailnetNode] | None = None) -> None:
        self.nodes = dict(NODES if nodes is None else nodes)
        self.calls: list[str] = []

    def __call__(self, ip: str) -> TailnetNode | None:
        self.calls.append(ip)
        return self.nodes.get(ip)


async def _access(tmp_path: Path, *, setting: str | object | None = None, owner: str | None = OWNER, uid: int | None = ME,
                  now: list[float] | None = None, whois: _Whois | None = None) -> tuple[WebAccess, _Owner]:
    tmp_path.chmod(0o700)  # the zeta home the device store lives in is private
    if setting is _UNREADABLE:
        (tmp_path / "settings.toml").mkdir()
    elif isinstance(setting, str):
        (tmp_path / "settings.toml").write_text(setting)
    lookup = _Owner(owner)
    clock = now or [1000.0]
    access = WebAccess(
        home=tmp_path, proxy_origin=PROXY, peer_uid=lambda _peer, _server: uid,
        discover_owner=lookup, whois=whois or _Whois(), clock=lambda: clock[0],
    )
    await await_or_fail(access.start(), what="web access start")
    return access, lookup


async def _admission(access: WebAccess, request: Request, *, peer: str = "127.0.0.1", socket: bool = True):
    return await await_or_fail(access.admit(request, (peer, 50123), PORT, socket=socket), what="admit")


async def _admit(access: WebAccess, request: Request, **kwargs) -> WebIdentity | None:
    admission = await _admission(access, request, **kwargs)
    assert isinstance(admission, WebIdentity | WebRefusal)
    return admission if isinstance(admission, WebIdentity) else None


@pytest.mark.parametrize(
    ("case", "request_", "setting", "owner", "uid", "expected"),
    [
        # rule 1: proxied through Tailscale Serve with an allowed login
        ("owner login, setting unset", _tailnet(), None, OWNER, ME, ("tailnet", OWNER, "100.64.0.9")),
        ("other login, setting unset", _tailnet(FRIEND), None, OWNER, ME, None),
        ("listed login, setting set", _tailnet(FRIEND), f'[web]\nallowed_logins = ["{FRIEND}"]\n', OWNER, ME,
         ("tailnet", FRIEND, "100.64.0.8")),
        ("owner not listed, setting set", _tailnet(), f'[web]\nallowed_logins = ["{FRIEND}"]\n', OWNER, ME, None),
        ("empty list admits no login", _tailnet(), "[web]\nallowed_logins = []\n", OWNER, ME, None),
        ("refused settings file admits no login", _tailnet(), "[web]\nallowed_logins = 123\n", OWNER, ME, None),
        ("unreadable settings file admits no login", _tailnet(), _UNREADABLE, OWNER, ME, None),
        ("owner lookup failed", _tailnet(), None, None, ME, None),
        ("no login header (funnel, tagged node)", _tailnet(None), None, OWNER, ME, None),
        ("two login headers", _tailnet(OWNER, ("Tailscale-User-Login", OWNER)), None, OWNER, ME, None),
        ("funnel request", _tailnet(OWNER, ("Tailscale-Funnel-Request", "?1")), None, OWNER, ME, None),
        ("proxy Host, local Origin", _request(("Host", PROXY_HOST), ("Origin", LOCAL), ("Tailscale-User-Login", OWNER)),
         None, OWNER, ME, None),
        ("proxy Host, no Origin on the socket", _request(("Host", PROXY_HOST), ("Tailscale-User-Login", OWNER)),
         None, OWNER, ME, None),
        # rule 2: a browser on this Mac as serve's own user
        ("local, same uid", _local(), None, OWNER, ME, ("local", None, None)),
        ("localhost, same uid", _local(host=f"localhost:{PORT}", origin=f"http://localhost:{PORT}"), None, OWNER, ME,
         ("local", None, None)),
        ("local, other uid", _local(), None, OWNER, ME + 1, None),
        ("local, socket not found", _local(), None, OWNER, None, None),
        ("local, X-Forwarded-For", _local(("X-Forwarded-For", "127.0.0.1")), None, OWNER, ME, None),
        ("local, X-Forwarded-Host", _local(("X-Forwarded-Host", "x")), None, OWNER, ME, None),
        ("local, X-Forwarded-Proto", _local(("X-Forwarded-Proto", "https")), None, OWNER, ME, None),
        ("local, Forwarded", _local(("Forwarded", "for=1.2.3.4")), None, OWNER, ME, None),
        ("local, forged Tailscale login", _local(("Tailscale-User-Login", OWNER)), None, OWNER, ME, None),
        ("local, other Tailscale header", _local(("Tailscale-Headers-Info", "x")), None, OWNER, ME, None),
        # rule 3: everything else
        ("rebinding Host", _local(host="evil.example:8799", origin="http://evil.example:8799"), None, OWNER, ME, None),
        ("loopback Host, foreign Origin", _local(origin="http://evil.example"), None, OWNER, ME, None),
        ("local Host, no Origin on the socket", _request(("Host", f"127.0.0.1:{PORT}")), None, OWNER, ME, None),
        ("two Host headers", _request(("Host", f"127.0.0.1:{PORT}"), ("Host", f"127.0.0.1:{PORT}"),
                                      ("Origin", LOCAL)), None, OWNER, ME, None),
        ("no Host", _request(("Origin", LOCAL)), None, OWNER, ME, None),
    ],
)
async def test_admission_rules(tmp_path, case, request_, setting, owner, uid, expected) -> None:
    access, lookup = await _access(tmp_path, setting=setting, owner=owner, uid=uid)
    identity = await _admit(access, request_)
    got = None if identity is None else (identity.kind, identity.login, identity.client_ip)
    assert got == expected, case
    if setting is not None:
        assert lookup.calls == 0, case
    if identity is not None:
        assert identity.origin == (PROXY if identity.kind == "tailnet" else request_.headers["Origin"]), case


BLOCKED = "blocked"


def _raises(_ip: str) -> TailnetNode:
    raise OSError("tailscale is not running")


@pytest.mark.parametrize(
    ("case", "request_", "nodes", "prior", "uid", "proxy_check", "expected"),
    [
        ("new node admitted and recorded", _tailnet(), None, None, ME, False, ("admit", "nOwner1CNTRL")),
        ("allowed node admitted again", _tailnet(), None, False, ME, False, ("admit", "nOwner1CNTRL")),
        ("signed-out node refused with the signed-out page", _tailnet(), None, True, ME, False,
         ("refuse", ("device_revoked", "mac"))),
        ("whois failure refused", _tailnet(), {}, None, ME, False, ("refuse", None)),
        ("whois that cannot run refused", _tailnet(), _raises, None, ME, False, ("refuse", None)),
        ("node of another login refused", _tailnet(), {IPS[OWNER]: NODES[IPS[FRIEND]]}, None, ME, False, ("refuse", None)),
        ("no X-Forwarded-For refused", _tailnet(ip=""), None, None, ME, False, ("refuse", None)),
        ("X-Forwarded-For not an address refused", _tailnet(ip="--help"), None, None, ME, False, ("refuse", None)),
        ("node spoofing This Mac refused", _tailnet(), {IPS[OWNER]: TailnetNode("local", "x", OWNER)}, None, ME, False,
         ("refuse", None)),
        # Linux: the proxy socket must belong to root (tailscaled) or serve's own user
        ("proxy socket of another local user refused", _tailnet(), None, None, ME + 1, True, ("refuse", None)),
        ("proxy socket not found refused", _tailnet(), None, None, None, True, ("refuse", None)),
        ("proxy socket of root admitted", _tailnet(), None, None, 0, True, ("admit", "nOwner1CNTRL")),
        ("proxy socket of serve's user admitted", _tailnet(), None, None, ME, True, ("admit", "nOwner1CNTRL")),
        ("local admission is This Mac", _local(), None, None, ME, True, ("admit", "local")),
    ],
)
async def test_device_rules(tmp_path, monkeypatch, case, request_, nodes, prior, uid, proxy_check, expected) -> None:
    # test-contract: seam the Linux-only proxy uid rule runs on every platform here
    monkeypatch.setattr(web_access, "PROXY_UID_CHECK", proxy_check)
    whois = _raises if callable(nodes) else _Whois(nodes)
    access, _lookup = await _access(tmp_path, uid=uid, whois=whois)
    store = WebDevices(tmp_path)
    if prior is not None:
        assert await asyncio.to_thread(store.admit, NODES[IPS[OWNER]])
        assert await asyncio.to_thread(store.set_blocked, "nOwner1CNTRL", prior)
    admission = await _admission(access, request_)
    if expected[0] == "admit":
        assert isinstance(admission, WebIdentity) and admission.device_id == expected[1], case
        if admission.kind == "tailnet":
            assert admission.client_ip == IPS[OWNER], case  # the last X-Forwarded-For element
    else:
        assert admission == WebRefusal(expected[1]), case
    recorded = {row["device_id"]: row["blocked"] for row in await asyncio.to_thread(store.listing)}
    admitted_tailnet = expected[0] == "admit" and expected[1] != "local"
    assert recorded.get("nOwner1CNTRL") == (prior if prior is not None else (False if admitted_tailnet else None)), case
    assert recorded["local"] is False, case
    if isinstance(whois, _Whois) and "address" in case:
        assert whois.calls == [], case  # a non-address never reaches the tailscale CLI
    with pytest.raises(WebDevicesError):
        await asyncio.to_thread(store.set_blocked, "local", True)  # This Mac is never signed out


async def test_whois_is_cached_per_address_for_five_minutes_and_failures_are_not(tmp_path) -> None:
    now = [1000.0]
    whois = _Whois({})
    access, _lookup = await _access(tmp_path, whois=whois, now=now)
    assert await _admit(access, _tailnet()) is None
    whois.nodes = dict(NODES)
    assert (await _admit(access, _tailnet())).device_id == "nOwner1CNTRL"
    assert (await _admit(access, _tailnet())).device_id == "nOwner1CNTRL"
    assert whois.calls == [IPS[OWNER], IPS[OWNER]]  # the failure was not kept; the success was
    now[0] += NODE_CACHE_SECONDS
    whois.nodes = {}
    assert await _admit(access, _tailnet()) is None  # the cached node expired and whois now fails: refused
    assert whois.calls == [IPS[OWNER]] * 3


async def test_assets_may_omit_origin_and_peers_must_be_loopback(tmp_path) -> None:
    access, _lookup = await _access(tmp_path)
    page = _request(("Host", f"127.0.0.1:{PORT}"))
    assert (await _admit(access, page, socket=False)).kind == "local"
    assert await _admit(access, page, socket=True) is None
    assert await _admit(access, _local(), peer="100.64.0.9") is None
    assert await _admit(access, _tailnet(), peer="100.64.0.9") is None


async def test_a_failing_uid_lookup_refuses(tmp_path) -> None:
    def broken(_peer: int, _server: int) -> int:
        raise OSError("no lookup")

    access = WebAccess(home=tmp_path, proxy_origin=None, peer_uid=broken, discover_owner=_Owner(OWNER))
    await await_or_fail(access.start(), what="web access start")
    assert await _admit(access, _local()) is None
    # without --web-origin, a tailnet-looking request has no proxy to match
    assert await _admit(access, _tailnet()) is None


async def test_unknown_login_rediscovers_at_most_once_per_window(tmp_path, capsys) -> None:
    now = [1000.0]
    access, lookup = await _access(tmp_path, owner=None, now=now)
    assert lookup.calls == 1
    assert capsys.readouterr().err.count("could not read the tailnet owner") == 1
    assert await _admit(access, _tailnet()) is None
    assert lookup.calls == 1  # inside the window: no new lookup
    lookup.login = OWNER
    now[0] += REDISCOVER_SECONDS
    assert (await _admit(access, _tailnet())).login == OWNER
    assert lookup.calls == 2
    assert await _admit(access, _tailnet(FRIEND)) is None
    assert await _admit(access, _tailnet(FRIEND)) is None
    assert lookup.calls == 2
    assert "tailnet" not in capsys.readouterr().err  # logins are never logged per request


async def test_a_set_allowlist_never_runs_the_owner_lookup(tmp_path) -> None:
    access, lookup = await _access(tmp_path, setting=f'[web]\nallowed_logins = ["{FRIEND}"]\n')
    assert await _admit(access, _tailnet()) is None
    assert lookup.calls == 0


def test_web_setting_is_global_and_validated(tmp_path) -> None:
    home, project = tmp_path / "home", tmp_path / "repo"
    home.mkdir()
    project.mkdir()
    defaults = load_settings(home=home).settings
    assert (defaults.web_port, defaults.web_https_port, defaults.web_allowed_logins) == (8790, 9443, None)
    (home / "settings.toml").write_text(
        f'[web]\nport = 8799\nhttps_port = 9449\nallowed_logins = ["{OWNER}", "{OWNER}"]\n'
    )
    loaded = load_settings(home=home).settings
    assert (loaded.web_port, loaded.web_https_port, loaded.web_allowed_logins) == (8799, 9449, (OWNER,))
    (project / "settings.toml").write_text(f'[web]\nallowed_logins = ["{FRIEND}"]\n')
    with pytest.raises(SettingsError, match=r"\[web\] is global-only"):
        load_settings(home=home, project_dir=project)
    for bad in (
        'allowed_logins = "x"', 'allowed_logins = [""]', 'allowed_logins = ["a b"]',
        "port = 0", "port = 65536", "port = true", 'https_port = "9443"', "other = 1",
    ):
        (home / "settings.toml").write_text(f"[web]\n{bad}\n")
        with pytest.raises(SettingsError):
            load_settings(home=home)


@pytest.mark.platform
def test_peer_socket_uid_finds_this_process_as_the_client() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with socket.create_connection(server.getsockname()) as client:
            accepted, _ = server.accept()
            with accepted:
                peer_port, server_port = client.getsockname()[1], server.getsockname()[1]
                assert peer_socket_uid(peer_port, server_port) == ME
        # no socket connects from this port pair any more
        assert peer_socket_uid(peer_port, server_port) is None
