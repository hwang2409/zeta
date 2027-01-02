"""Send Web Push messages for operator notices and new attention items.

```
operator_notification (root this serve holds) --notice()--+
attention watcher (state_attention, every 15 s) ----------+--> targets: kind wanted,
                                                                device not visible (30 s),
                                                                device not signed out
   --> encrypt per subscription (RFC 8291) + VAPID JWT --> POST endpoint (httpx, TTL 3600)
   <-- 2xx: last_ok_at | 404/410: delete subscription | other: keep
```

Every send runs in a task on the loop; file reads, writes, and the attention scan run in a
thread. Nothing here logs an endpoint, a key, or a payload.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import weakref
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from .. import storage_format
from ..attention_decisions import open_attention_items
from ..attention_records import AttentionRecord, state_attention_home_generation
from ..web_devices import LOCAL_DEVICE, WebDevices
from .crypto import encrypt, vapid_authorization
from .store import Target, WebPushError, WebPushStore, push_host

TTL_SECONDS = 3600
ATTENTION_INTERVAL = 15.0
PRESENCE_SECONDS = 30.0
MAX_TITLE = 80
SEND_TIMEOUT = 10.0
MAX_CONCURRENT_SENDS = 8
MAX_PENDING_DISPATCHES = 32
_LOGGER = logging.getLogger(__name__)
_ACTION_KINDS = frozenset({"decision", "deferred"})


def _ns(stamp: str) -> int | None:
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if moment.tzinfo is None:
        return None
    return int(moment.timestamp()) * 10**9 + moment.microsecond * 1000


def payload(kind: str, *, session_id: str | None, attention_id: str | None = None, title: str | None) -> bytes:
    body: dict[str, str] = {"kind": kind}
    if session_id:
        body["session_id"] = session_id
    if attention_id:
        body["attention_id"] = attention_id
    body["title"] = " ".join((title or "").split())[:MAX_TITLE]
    return json.dumps(body, separators=(",", ":")).encode()


class WebPush:
    """The push sender of one serve: presence, the attention watcher, and the sends."""

    def __init__(
        self, home: Path, *, subject: str, devices: WebDevices | None,
        title_for: Callable[[str], str | None], transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.home = Path(home)
        self.store = WebPushStore(self.home)
        self._subject = subject
        self._devices = devices
        self._title_for = title_for
        self._transport = transport
        self._clock = clock
        self._presence: weakref.WeakKeyDictionary[Any, tuple[str, float]] = weakref.WeakKeyDictionary()
        self._http: httpx.AsyncClient | None = None
        self._sends = asyncio.Semaphore(MAX_CONCURRENT_SENDS)
        self._dispatches: set[asyncio.Task[None]] = set()
        self._watcher: asyncio.Task[None] | None = None
        self._start_ns = time.time_ns()
        self._attention_generation: object = None

    # lifecycle ---------------------------------------------------------------

    def start(self) -> None:
        self._http = httpx.AsyncClient(
            transport=self._transport, timeout=SEND_TIMEOUT, follow_redirects=False, trust_env=False,
        )
        self._watcher = asyncio.create_task(self._watch_attention())

    async def close(self) -> None:
        tasks = [*self._dispatches, *([self._watcher] if self._watcher else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._watcher = None
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    # presence ----------------------------------------------------------------

    def set_presence(self, connection: object, device_id: str, visible: bool) -> None:
        """A connection's tab is visible (or not); a visible tab alerts itself, so push skips its device."""
        if visible:
            self._presence[connection] = (device_id, self._clock())
        else:
            self._presence.pop(connection, None)

    def _visible_devices(self) -> set[str]:
        now = self._clock()
        return {
            device for connection, (device, at) in list(self._presence.items())
            if now - at < PRESENCE_SECONDS and not getattr(connection, "_closed", False)
        }

    async def forget_devices(self, device_ids: list[str]) -> None:
        """Delete the subscriptions of signed-out devices; a failure leaves them to the next send."""
        try:
            await asyncio.to_thread(self.store.remove_devices, device_ids)
        except (WebPushError, OSError) as exc:
            _LOGGER.warning("web push could not drop a signed-out device: %s", type(exc).__name__)

    # inputs ------------------------------------------------------------------

    def notice(self, session_id: str, kind: str) -> None:
        """An operator notice of a root this serve holds (loop thread, never blocks)."""
        # presence is read at the moment: a tab visible now alerts itself
        self._schedule(self._notice(session_id, kind, self._visible_devices()))

    async def _notice(self, session_id: str, kind: str, visible: set[str]) -> None:
        try:
            title = await asyncio.to_thread(self._title_for, session_id)
        except Exception:  # noqa: BLE001 - the title is optional
            title = None
        await self._dispatch(kind, payload(kind, session_id=session_id, title=title), visible)

    def _schedule(self, work) -> None:
        if self._http is None or len(self._dispatches) >= MAX_PENDING_DISPATCHES:
            work.close()
            return
        task = asyncio.create_task(work)
        self._dispatches.add(task)
        task.add_done_callback(self._dispatched)

    def _dispatched(self, task: asyncio.Task[None]) -> None:
        self._dispatches.discard(task)
        if not task.cancelled() and task.exception() is not None:
            _LOGGER.warning("web push dispatch failed: %s", type(task.exception()).__name__)

    async def _watch_attention(self) -> None:
        while True:
            try:
                for record in await asyncio.to_thread(self.scan_attention):
                    kind = "attention" if record.kind in _ACTION_KINDS else "fyi"
                    self._schedule(self._dispatch(kind, payload(
                        kind, session_id=record.session_id, attention_id=record.id, title=record.title,
                    ), self._visible_devices()))
            except (OSError, ValueError, storage_format.StorageFormatError, WebPushError) as exc:
                _LOGGER.warning("web push attention scan failed: %s", type(exc).__name__)
            await asyncio.sleep(ATTENTION_INTERVAL)

    def scan_attention(self) -> list[AttentionRecord]:
        """New attention items since the stored watermark (thread). Claims them for this serve."""
        sessions = self.home / "sessions"
        with storage_format.open_reader(self.home) as epoch:
            generation = state_attention_home_generation(sessions)
            if generation == self._attention_generation:
                return []
            records = [
                item.record for item in open_attention_items(self.home, None, epoch=epoch, include_auto_ack=True)
                if isinstance(item.record, AttentionRecord)
            ]
        created = [(ns, record) for record in records if (ns := _ns(record.created_at)) is not None]
        claimed = self.store.claim_attention(created, start_ns=self._start_ns)
        self._attention_generation = generation
        return claimed

    # sends -------------------------------------------------------------------

    async def _dispatch(self, kind: str, body: bytes, visible: set[str]) -> None:
        targets = await asyncio.to_thread(self.store.targets)
        blocked = await asyncio.to_thread(self._blocked) if targets else frozenset()
        signed_out = [t.subscription_id for t in targets if t.device_id in blocked]
        chosen = [
            t for t in targets
            if kind in t.kinds and t.device_id not in blocked and t.device_id not in visible
        ]
        results = await asyncio.gather(*(self._send(t, body) for t in chosen))
        delivered = [t.subscription_id for t, status in zip(chosen, results, strict=True) if 200 <= status < 300]
        expired = [t.subscription_id for t, status in zip(chosen, results, strict=True) if status in (404, 410)]
        await asyncio.to_thread(self.store.record, delivered, [*expired, *signed_out])

    def _blocked(self) -> frozenset[str]:
        """Signed-out devices. An unreadable devices file admits no tailnet device, so only This Mac stays."""
        if self._devices is None:
            return frozenset()
        try:
            blocked = self._devices.blocked_ids()
        except OSError:
            blocked = None
        if blocked is None:
            return frozenset({t.device_id for t in self.store.targets()} - {LOCAL_DEVICE})
        return blocked

    async def send_test(self, subscription_id: str) -> int | None:
        """Send the fixed test message; the HTTP status (0 unreachable), or None for no such subscription."""
        target = await asyncio.to_thread(self.store.target, subscription_id)
        if target is None:
            return None
        status = await self._send(target, payload("test", session_id=None, title="Notifications work"))
        ok = [subscription_id] if 200 <= status < 300 else []
        await asyncio.to_thread(self.store.record, ok, [subscription_id] if status in (404, 410) else [])
        return status

    async def _send(self, target: Target, body: bytes) -> int:
        """POST one encrypted message; the HTTP status, or 0 when the push service is unreachable."""
        http = self._http
        if http is None:
            return 0
        async with self._sends:
            try:
                key = await asyncio.to_thread(self.store.vapid_key)
                headers = {
                    "TTL": str(TTL_SECONDS), "Content-Encoding": "aes128gcm",
                    "Content-Type": "application/octet-stream", "Urgency": "high",
                    "Authorization": vapid_authorization(target.endpoint, key, self._subject, int(time.time())),
                }
                content = encrypt(body, target.p256dh, target.auth)
                response = await http.post(target.endpoint, content=content, headers=headers)
            except (httpx.HTTPError, OSError, WebPushError) as exc:
                _LOGGER.info("web push to %s failed: %s", push_host(target.endpoint), type(exc).__name__)
                return 0
            with contextlib.suppress(httpx.HTTPError):
                await response.aclose()
        if not 200 <= response.status_code < 300:
            _LOGGER.info("web push to %s returned %d", push_host(target.endpoint), response.status_code)
        return response.status_code
