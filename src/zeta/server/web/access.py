"""Who may use the hosted web app: this Mac's own user, or an allowed tailnet device.

The listener binds loopback only, so every request comes from this machine.
Two kinds pass:

- tailnet: Tailscale Serve proxied it. Tailscale sets ``Tailscale-User-Login``
  (it replaces a client-sent value), keeps the external ``Host``, and names the
  client in ``X-Forwarded-For``. That address must resolve (``tailscale whois``)
  to a node of the same login, and the node must not be signed out; serve
  records every node it admits. On Linux the proxy socket must also belong to
  root or serve's own user.
- local: a browser on this machine. No proxy header, a loopback ``Host``, and the
  client socket belongs to a process of serve's own OS user. This Mac is never
  signed out.

Everything else is refused; the entry page names a safe next step only.

```
request -> loopback peer, one Host
  Host == proxy origin -> Origin -> one login, no Funnel -> login allowed
        -> (Linux) proxy uid in {0, serve} -> XFF client ip -> whois node (5 min cache)
        -> node login == header login -> store.admit(node): new/allowed -> tailnet identity
                                                            signed out  -> "signed out" page
  Host == loopback     -> no proxy header -> Origin -> peer uid == serve uid -> local identity
```
"""

from __future__ import annotations

import asyncio
import ctypes
import ipaddress
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from websockets.http11 import Request

from ...config.settings import SETTINGS_FILENAME, SettingsError, load_settings
from ...web_devices import (
    LOCAL_DEVICE,
    TailnetNode,
    WebDevices,
    WebDevicesError,
    node_label,
    valid_node,
)
from ...web_service import tailscale_cli

# A request with one of these came through a proxy; it is never a local request.
_PROXY_HEADERS = ("X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "Forwarded")
_LOGIN_HEADER = "Tailscale-User-Login"
_LOOPBACK = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})
# an unknown tailnet login may re-read the node owner at most this often
REDISCOVER_SECONDS = 60.0
# a resolved client address keeps its node this long; a failed lookup is not kept
NODE_CACHE_SECONDS, MAX_CACHED_NODES = 300.0, 256
# Linux: a local user other than root (tailscaled) or serve's own user must not forge proxy headers
PROXY_UID_CHECK = sys.platform.startswith("linux")


@dataclass(frozen=True, slots=True)
class WebIdentity:
    """How one hosted-app request was admitted. ``client_ip`` is the tailnet peer address."""

    kind: str  # "tailnet" | "local"
    origin: str
    login: str | None = None
    client_ip: str | None = None
    device_id: str = LOCAL_DEVICE  # the tailnet node's StableID; ``local`` for This Mac

    def wire(self) -> dict[str, str]:
        return {"kind": self.kind, **({"login": self.login} if self.login else {})}


@dataclass(frozen=True, slots=True)
class WebRefusal:
    """A refused request. ``hint`` is the entry page's safe next step:
    ``("tailnet", login)``, ``("local_host", url)``, ``("device_revoked", host)``, or None.
    """

    hint: tuple[str, str] | None = None


_DENIED = WebRefusal()

PeerUid = Callable[[int, int], "int | None"]
Discover = Callable[[], "str | None"]
Whois = Callable[[str], "TailnetNode | None"]


class WebAccess:
    """Decide hosted-app admission. ``admit`` is the single entry point."""

    def __init__(
        self,
        *,
        home: Path,
        proxy_origin: str | None,
        peer_uid: PeerUid | None = None,
        discover_owner: Discover | None = None,
        whois: Whois | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._home = home
        self.proxy_origin = proxy_origin
        self.devices = WebDevices(home)
        self._peer_uid = peer_uid or peer_socket_uid
        self._discover_owner = discover_owner or tailnet_owner_login
        self._whois = whois or tailnet_node
        self._clock = clock
        self._nodes: dict[str, tuple[float, TailnetNode]] = {}
        self._whois_lock = asyncio.Lock()
        # None until start: the [web] allowed_logins setting, or None when unset
        self._configured: tuple[str, ...] | None = None
        self._owner: frozenset[str] = frozenset()
        self._discovered_at: float | None = None
        self._discover_lock = asyncio.Lock()
        self._warned = False

    async def start(self) -> None:
        self._configured = await asyncio.to_thread(self._load_setting)
        if self._configured is None and self.proxy_origin is not None:
            await self._rediscover()

    def _load_setting(self) -> tuple[str, ...] | None:
        try:
            raw = (self._home / SETTINGS_FILENAME).read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            return ()  # an unreadable settings file admits no tailnet login
        try:
            return load_settings(home=self._home, home_bytes=raw).settings.web_allowed_logins
        except SettingsError:
            return ()  # a refused settings file admits no tailnet login

    async def _rediscover(self) -> None:
        async with self._discover_lock:
            now = self._clock()
            if self._discovered_at is not None and now - self._discovered_at < REDISCOVER_SECONDS:
                return
            self._discovered_at = now
            login = await asyncio.to_thread(self._discover_owner)
            self._owner = frozenset({login}) if login else frozenset()
            if login is None and not self._warned:
                self._warned = True
                print("zeta serve: web: could not read the tailnet owner; tailnet logins are refused", file=sys.stderr)
            elif login is not None:
                self._warned = False

    async def _login_allowed(self, login: str) -> bool:
        if self._configured is not None:
            return login in self._configured
        if login not in self._owner:
            await self._rediscover()
        return login in self._owner

    async def _node(self, client_ip: str) -> TailnetNode | None:
        cached = self._nodes.get(client_ip)
        if cached is not None and self._clock() - cached[0] < NODE_CACHE_SECONDS:
            return cached[1]
        async with self._whois_lock:
            cached = self._nodes.get(client_ip)
            if cached is not None and self._clock() - cached[0] < NODE_CACHE_SECONDS:
                return cached[1]
            try:
                node = await asyncio.to_thread(self._whois, client_ip)
            except Exception:  # noqa: BLE001 - a lookup that cannot run refuses the request
                node = None
            if node is None or not valid_node(node):
                return None
            self._nodes.pop(client_ip, None)
            if len(self._nodes) >= MAX_CACHED_NODES:
                del self._nodes[next(iter(self._nodes))]
            self._nodes[client_ip] = (self._clock(), node)
            return node

    async def admit(
        self, request: Request, peer: tuple[str, int] | None, port: int, *, socket: bool
    ) -> WebIdentity | WebRefusal:
        """Return how this request is admitted, or why it is refused.

        ``socket``: the request is the app's WebSocket upgrade, so it needs an
        exact ``Origin``; an asset request may omit it.
        """
        headers = request.headers
        if peer is None or peer[0] not in _LOOPBACK:
            return _DENIED
        hosts = headers.get_all("Host")
        if len(hosts) != 1:
            return _DENIED
        origins = headers.get_all("Origin")
        proxy = self.proxy_origin
        if proxy is not None and hosts[0] == _authority(proxy):
            return await self._admit_tailnet(request, peer, port, socket)
        tailscale = [name for name in headers if name.lower().startswith("tailscale-")]
        proxied = tailscale or any(headers.get_all(name) for name in _PROXY_HEADERS)
        for origin in local_origins(port):
            if hosts[0] == _authority(origin):
                break
        else:
            return _DENIED if proxied else WebRefusal(("local_host", f"http://127.0.0.1:{port}/"))
        if proxied or not _origin_ok(origins, origin, socket):
            return _DENIED
        try:
            uid = await asyncio.to_thread(self._peer_uid, peer[1], port)
        except Exception:  # noqa: BLE001 - a lookup that cannot run refuses the request
            return _DENIED
        if uid is None or uid != os.getuid():
            return _DENIED
        return WebIdentity("local", origin)

    async def _admit_tailnet(
        self, request: Request, peer: tuple[str, int], port: int, socket: bool,
    ) -> WebIdentity | WebRefusal:
        headers = request.headers
        origin = self.proxy_origin
        assert origin is not None
        logins = headers.get_all(_LOGIN_HEADER)
        if len(logins) != 1 or not logins[0] or headers.get_all("Tailscale-Funnel-Request"):
            return _DENIED
        login = logins[0]
        if not _origin_ok(headers.get_all("Origin"), origin, socket) or not await self._login_allowed(login):
            return WebRefusal(("tailnet", login[:254]))
        if PROXY_UID_CHECK:
            try:
                uid = await asyncio.to_thread(self._peer_uid, peer[1], port)
            except Exception:  # noqa: BLE001 - a lookup that cannot run refuses the request
                return _DENIED
            if uid not in {0, os.getuid()}:
                return _DENIED
        forwarded = headers.get_all("X-Forwarded-For")
        client_ip = forwarded[-1].rsplit(",", 1)[-1].strip() if forwarded else ""
        try:
            client_ip = ipaddress.ip_address(client_ip).compressed
        except ValueError:
            return _DENIED
        node = await self._node(client_ip)
        if node is None or node.login != login:
            return _DENIED
        try:
            allowed = await asyncio.to_thread(self.devices.admit, node)
        except (WebDevicesError, OSError, ValueError):
            return _DENIED
        if not allowed:
            return WebRefusal(("device_revoked", _host_label(origin)))
        return WebIdentity("tailnet", origin, login, client_ip, node.device_id)


def _host_label(origin: str) -> str:
    """This Mac's tailnet name from the proxy origin: its first DNS label, or the whole IP."""
    host = urlsplit(origin).hostname or ""
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return host.split(".", 1)[0]
    return host


def local_origins(port: int) -> tuple[str, str]:
    suffix = "" if port == 80 else f":{port}"
    return f"http://127.0.0.1{suffix}", f"http://localhost{suffix}"


def _authority(origin: str) -> str:
    return origin.split("://", 1)[1]


def _origin_ok(origins: list[str], origin: str, required: bool) -> bool:
    return origins == [origin] or (not required and not origins)


def tailnet_owner_login() -> str | None:
    """The login name of the user who owns this node, from ``tailscale status --json``."""
    executable = tailscale_cli()
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "status", "--json"], capture_output=True, timeout=10, check=True,
        )
        status = json.loads(completed.stdout)
        login = status["User"][str(status["Self"]["UserID"])]["LoginName"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None
    return login if isinstance(login, str) and login else None


def tailnet_node(client_ip: str) -> TailnetNode | None:
    """The node at a tailnet address, from ``tailscale whois --json``: StableID, name, login."""
    executable = tailscale_cli()
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "whois", "--json", client_ip], capture_output=True, timeout=10, check=True,
        )
        whois = json.loads(completed.stdout)
        node, login = whois["Node"], whois["UserProfile"]["LoginName"]
        device_id = node["StableID"]
        name = node.get("ComputedName") or node.get("Name")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if type(device_id) is not str or type(login) is not str:
        return None
    found = TailnetNode(device_id, node_label(name, device_id), login)
    return found if valid_node(found) else None


def peer_socket_uid(peer_port: int, server_port: int) -> int | None:
    """The OS uid owning the loopback client socket ``peer_port -> server_port``.

    None when no such socket is visible. Raises when the platform has no lookup.
    """
    if sys.platform == "darwin":
        return _darwin_peer_uid(peer_port, server_port)
    if sys.platform.startswith("linux"):
        return _linux_peer_uid(peer_port, server_port)
    raise OSError("no peer socket lookup on this platform")


def _linux_peer_uid(peer_port: int, server_port: int) -> int | None:
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table, encoding="ascii") as handle:
                lines = handle.readlines()[1:]
        except FileNotFoundError:
            continue
        uid = _proc_net_uid(lines, peer_port, server_port)
        if uid is not None:
            return uid
    return None


def _proc_net_uid(lines: Iterable[str], peer_port: int, server_port: int) -> int | None:
    for line in lines:
        fields = line.split()
        if len(fields) < 8:
            continue
        local, remote = fields[1], fields[2]
        if (
            fields[3] == "01"  # ESTABLISHED; a closed socket in TIME_WAIT reports uid 0
            and int(local.rsplit(":", 1)[1], 16) == peer_port
            and int(remote.rsplit(":", 1)[1], 16) == server_port
            and _proc_loopback(remote.rsplit(":", 1)[0])
        ):
            return int(fields[7])
    return None


def _proc_loopback(hex_address: str) -> bool:
    raw = bytes.fromhex(hex_address)
    # /proc/net stores each 32-bit word in host byte order
    words = b"".join(raw[i:i + 4][::-1] if sys.byteorder == "little" else raw[i:i + 4] for i in range(0, len(raw), 4))
    address = ipaddress.ip_address(words)
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


# macOS libproc (sys/proc_info.h); only the fields read here are named
_PROC_UID_ONLY = 4
_PROC_PIDLISTFDS = 1
_PROC_PIDFDSOCKETINFO = 3
_PROX_FDTYPE_SOCKET = 2
_SOCKINFO_TCP = 2


class _ProcFdInfo(ctypes.Structure):
    _fields_ = [("proc_fd", ctypes.c_int32), ("proc_fdtype", ctypes.c_uint32)]


class _VinfoStat(ctypes.Structure):
    _fields_ = [
        ("dev", ctypes.c_uint32), ("mode", ctypes.c_uint16), ("nlink", ctypes.c_uint16),
        ("ino", ctypes.c_uint64), ("uid", ctypes.c_uint32), ("gid", ctypes.c_uint32),
        ("times", ctypes.c_int64 * 8), ("size", ctypes.c_int64), ("blocks", ctypes.c_int64),
        ("blksize", ctypes.c_int32), ("flags", ctypes.c_uint32), ("gen", ctypes.c_uint32),
        ("rdev", ctypes.c_uint32), ("qspare", ctypes.c_int64 * 2),
    ]


class _SockbufInfo(ctypes.Structure):
    _fields_ = [("counts", ctypes.c_uint32 * 5), ("flags", ctypes.c_short), ("timeo", ctypes.c_short)]


class _InSockinfo(ctypes.Structure):
    _fields_ = [
        ("fport", ctypes.c_int), ("lport", ctypes.c_int), ("gencnt", ctypes.c_uint64),
        ("flags", ctypes.c_uint32), ("flow", ctypes.c_uint32), ("vflag", ctypes.c_uint8),
        ("ip_ttl", ctypes.c_uint8), ("rfu_1", ctypes.c_uint32),
        ("faddr", ctypes.c_uint8 * 16), ("laddr", ctypes.c_uint8 * 16),
    ]


class _SocketInfo(ctypes.Structure):
    _fields_ = [
        ("stat", _VinfoStat), ("so", ctypes.c_uint64), ("pcb", ctypes.c_uint64),
        ("type", ctypes.c_int), ("protocol", ctypes.c_int), ("family", ctypes.c_int),
        ("shorts", ctypes.c_short * 7), ("error", ctypes.c_ushort), ("oobmark", ctypes.c_uint32),
        ("rcv", _SockbufInfo), ("snd", _SockbufInfo), ("kind", ctypes.c_int), ("rfu_1", ctypes.c_uint32),
        # the kernel union is larger than in_sockinfo; the padding keeps the buffer big enough
        ("proto", _InSockinfo), ("rest", ctypes.c_uint8 * 512),
    ]


class _SocketFdInfo(ctypes.Structure):
    _fields_ = [
        ("openflags", ctypes.c_uint32), ("status", ctypes.c_uint32), ("offset", ctypes.c_int64),
        ("type", ctypes.c_int32), ("guardflags", ctypes.c_uint32), ("psi", _SocketInfo),
    ]


_PROTO_END = _SocketFdInfo.psi.offset + _SocketInfo.proto.offset + ctypes.sizeof(_InSockinfo)


def _darwin_peer_uid(peer_port: int, server_port: int) -> int | None:
    """Scan only this user's processes for the client end of the connection."""
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    uid = os.getuid()
    need = lib.proc_listpids(_PROC_UID_ONLY, uid, None, 0)
    if need <= 0:
        raise OSError("proc_listpids failed")
    pids = (ctypes.c_int * (need // ctypes.sizeof(ctypes.c_int) + 64))()
    got = lib.proc_listpids(_PROC_UID_ONLY, uid, pids, ctypes.sizeof(pids))
    if got <= 0:
        raise OSError("proc_listpids failed")
    wanted = (socket.htons(peer_port), socket.htons(server_port))
    info = _SocketFdInfo()
    for pid in pids[: got // ctypes.sizeof(ctypes.c_int)]:
        if pid <= 0:
            continue
        size = lib.proc_pidinfo(pid, _PROC_PIDLISTFDS, 0, None, 0)
        if size <= 0:
            continue
        fds = (_ProcFdInfo * (size // ctypes.sizeof(_ProcFdInfo) + 16))()
        size = lib.proc_pidinfo(pid, _PROC_PIDLISTFDS, 0, fds, ctypes.sizeof(fds))
        for fd in fds[: max(size, 0) // ctypes.sizeof(_ProcFdInfo)]:
            if fd.proc_fdtype != _PROX_FDTYPE_SOCKET:
                continue
            filled = lib.proc_pidfdinfo(
                pid, fd.proc_fd, _PROC_PIDFDSOCKETINFO, ctypes.byref(info), ctypes.sizeof(info),
            )
            if filled < _PROTO_END or info.psi.kind != _SOCKINFO_TCP:
                continue
            proto = info.psi.proto
            if (proto.lport & 0xFFFF, proto.fport & 0xFFFF) != wanted:
                continue
            if _darwin_loopback(bytes(proto.faddr), proto.vflag):
                return uid
    return None


def _darwin_loopback(address: bytes, vflag: int) -> bool:
    # INI_IPV4 = 0x1: the IPv4 address is the last 4 bytes (in4in6_addr)
    parsed = ipaddress.ip_address(address[12:] if vflag & 0x1 else address)
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        parsed = parsed.ipv4_mapped
    return parsed.is_loopback


__all__ = [
    "WebAccess", "WebIdentity", "WebRefusal", "local_origins", "peer_socket_uid", "tailnet_node", "tailnet_owner_login",
]
