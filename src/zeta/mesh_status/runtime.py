"""Single asynchronous status owner per leased top-level session."""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import Future
from datetime import UTC, datetime
from importlib.metadata import entry_points
from threading import Event

from ..attention_records import AttentionRecord, AttentionStore
from ..authority import wire as w
from ..core.child_runs import read_child_run_metadata
from ..core.session_execution import session_owner
from ..core.session_files import SessionError
from ..core.session_tree_budget.ledger import BudgetError
from ..core.thread_call import run_must_complete_thread_call
from ..relay.address import valid_address
from ..relay.bridge import RelayNotEnrolled
from ..relay.client import RelayError, RelayProtocolError, RelayTransportError
from .producer import MeshStatus
from .receiver import EVENT_CHANGED, MeshStatusReceiver, subscribe


def _configured(home, epoch, fd):
    # Only names and public identifiers are accepted. A trusted installed
    # adapter signs externally; there is no key path or key-loading fallback.
    name = os.getenv("ZETA_MESH_STATUS_SIGNER")
    device = os.getenv("ZETA_MESH_STATUS_DEVICE")
    certificate = os.getenv("ZETA_MESH_STATUS_CERTIFICATE")
    recipient = os.getenv("ZETA_MESH_STATUS_RECIPIENT")
    signer = None
    if name and device and certificate:
        try:
            w.oid(name)
            w.device(device)
            w.digest(certificate)
            matches = entry_points(group="zeta.mesh_status_signers", name=name)
            if len(matches) == 1:
                signer = next(iter(matches)).load()()
        except Exception:  # noqa: BLE001 - an external adapter may fail during loading
            signer = None
    return MeshStatus(home, epoch, fd, device_id=device, certificate_id=certificate, signer=signer), (
        recipient if recipient is not None and valid_address(recipient) else None
    )


def _child_counts(directory, fd, session):
    unavailable = dict.fromkeys(("running", "blocked", "failed"))
    counts = dict.fromkeys(unavailable, 0)
    try:
        for _, lifecycle, _ in read_child_run_metadata(fd, directory, session):
            if lifecycle is None:
                return unavailable
            state = lifecycle["state"]
            if state in ("running", "starting", "finishing"):
                counts["running"] += 1
            elif state in ("waiting", "suspended"):
                counts["blocked"] += 1
            elif state == "failed":
                counts["failed"] += 1
    except (OSError, ValueError, SessionError):
        return unavailable
    return counts


def _attention(directory, epoch):
    unavailable = {"action_required_total": None, "info_total": None, "items": [], "truncated": False}
    selected = []
    try:
        rows = AttentionStore(directory, writer_epoch=epoch).list()
        if any(not isinstance(r, AttentionRecord) for r in rows):
            return unavailable
        rows = [r for r in rows if r.status == "open"]
        action = sum(r.requires_action for r in rows)
        for r in rows:
            stamp = datetime.fromisoformat(r.created_at)
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=UTC)
            selected.append({"attention_id": r.id, "kind": r.kind, "created_at": w.ts(stamp), "title": None})
        selected.sort(key=lambda r: (r["created_at"], r["attention_id"]))
        return {"action_required_total": action, "info_total": len(rows) - action,
                       "items": selected[:32], "truncated": len(selected) > 32}
    except (OSError, ValueError, OverflowError):
        return unavailable


def _disk_facts(directory, fd, epoch, session):
    return session_owner(fd), _attention(directory, epoch), _child_counts(directory, fd, session)


class StatusOwner:
    def __init__(self, loop, home, epoch, metadata, *, tui=False, heartbeat=60.0, jitter=lambda: 0.0):
        self.loop, self.home, self.epoch, self.metadata = loop, home, epoch, metadata
        self.heartbeat, self.jitter = heartbeat, jitter
        self.receiver = MeshStatusReceiver(home, epoch)
        self.task = None
        self.tui = tui
        self.unsubscribe = None
        self.producer = None
        self.recipient = None
        self._wake = asyncio.Event()
        self._serial = asyncio.Lock()
        self._last_result = None

    async def start(self):
        if self.task is None:
            if self.tui:
                from ..protocol.types import StreamEvent, StreamEventType

                event_loop = asyncio.get_running_loop()

                def receive(event, data):
                    if event != EVENT_CHANGED or data["session_id"] == self.loop.store.session_id:
                        event_loop.call_soon_threadsafe(
                            self.loop._publish_background_event, StreamEvent(StreamEventType(event), data=data))

                self.unsubscribe = subscribe(self.home, receive)
            await self._reconcile()
            self.producer, self.recipient = await asyncio.to_thread(
                _configured, self.home, self.epoch, self.loop.store.directory_fd)
            self.task = asyncio.create_task(self._run())

    @property
    def signing_configured(self):
        return self.producer is not None and self.producer.signer is not None

    def changed(self, terminal=None):
        if terminal is not None:
            self._last_result = {"state": terminal, "public_text": {"code": "turn_" + terminal, "args": {}}}
        self._wake.set()

    def _capture(self):
        """Owner-thread reads, no waits or filesystem access."""
        loop = self.loop
        store = loop.store
        relay = loop.relay_status() or {}
        state = ("approval" if store.pending_approval_page_now(limit=1).items else "running") if loop._turn_active else (
            "failed" if self._last_result and self._last_result["state"] == "failed" else "idle")
        health = "degraded" if getattr(loop, "project_context_health", None) or relay.get("state") in (
            "degraded", "reconnecting", "revoked") else "healthy"
        terminal = None
        durable = store.wake_terminal()
        latest = None if durable is None else durable["turn_id"]
        if durable is not None:
            terminal = {"result_id": latest, **{key: durable[key] for key in (
                "state", "request_source", "notify_on_complete",
            )}}
        failed = terminal is not None and terminal["state"] == "failed"
        notifications = store.delivery_fold.wake_notifications.values()
        w.require(all(row["retry_state"] not in {"completed", "failed", "cancelled"} for row in notifications),
                  "wake_source_unavailable")
        recovery = any(row["origin_turn_id"] == latest for row in notifications)
        w.require(not recovery or failed, "wake_source_unavailable")
        budget_owner = loop.context_assembler.request_admission.tree_budget
        return state, health, relay.get("address"), terminal, budget_owner, self._last_result, recovery

    def _read_owner(self, event_loop):
        capture = Future()

        def collect():
            try:
                capture.set_result(self._capture())
            except Exception as exc:  # noqa: BLE001 - transfer owner error to the worker
                capture.set_exception(exc)

        event_loop.call_soon_threadsafe(collect)
        return capture.result(timeout=5)

    def _facts(self, event_loop, now):
        """Called by the blocking publisher under the status fence."""
        try:
            source = self._read_owner(event_loop)
            state, health, address, terminal, budget_owner, last_result, recovery = source
            budgets = budget_owner.status_snapshot(now) if budget_owner else None
            budget = (budgets.total or budgets.utc_day) if budgets else None
            exhausted = next((view for view in (budgets.total, budgets.utc_day) if view and view.exhausted), None) if budgets else None
            wake_budget = exhausted or budget
            metric = exhausted.exhausted[0] if exhausted else "tokens"
            store = self.loop.store
            from .occurrence import child_pending

            retry = child_pending(store, terminal["result_id"] if terminal is not None else None)
            owner, attention, children = _disk_facts(
                store.session_dir, store.directory_fd, self.epoch, store.session_id)
            w.require(not retry or terminal is not None and terminal["state"] == "failed", "wake_source_unavailable")
            w.require(source == self._read_owner(event_loop), "wake_source_unavailable")
        except (TimeoutError, BudgetError, OSError, SessionError, ValueError, KeyError, TypeError, RuntimeError):
            raise w.AuthorityRefusal("wake_source_unavailable") from None
        launcher = owner[0] if owner else None
        return {"session_id": store.session_id, "project_id": self.metadata.project_id,
                "relay_address": address, "observed": {
                    "runtime": {"state": state, "health": health if owner is not None else "unknown",
                                "resident": launcher is not None, "launcher": launcher},
                    "budgets": {"assignments": None, "tokens": budget.used.tokens if budget else None,
                                "in_flight": budget.in_flight if budget else None},
                    "attention": attention, "children": children, "last_result": last_result,
                }, "wake_facts": {"terminal": terminal, "retry_pending": retry,
                                  "recovery_pending": recovery, "blockers": [], "budget": {
                                      "used": getattr(wake_budget.used, metric) if wake_budget else None,
                                      "limit": getattr(wake_budget.limits, metric) if wake_budget else None,
                                      "exhausted": exhausted is not None,
                                      "metric": metric if wake_budget else None,
                                      "scope": getattr(wake_budget, "window_id", "lifetime") if wake_budget else None,
                                  }}}

    async def _reconcile(self):
        try:
            await run_must_complete_thread_call(self.receiver.list_verified)
        except (OSError, w.AuthorityRefusal):
            pass

    async def _commit(self, function, *args):
        cancelled = Event()
        event_loop = asyncio.get_running_loop()
        worker = asyncio.create_task(run_must_complete_thread_call(
            lambda: function(*args, facts=lambda now: self._facts(event_loop, now), cancelled=cancelled.is_set)))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled.set()
            try:
                await worker
            except (w.AuthorityRefusal, OSError):
                pass
            raise

    async def _send(self, signed):
        producer = self.producer
        session = self.loop.store.session_id
        if not self.recipient or signed["tbs"]["relay_address"] is None:
            result = "not_joined"
        else:
            try:
                async with asyncio.timeout(5):
                    await self.loop.relay_bridge.send_mesh_status(self.recipient, signed)
                result = "sent"
            except (OSError, RuntimeError, TimeoutError, RelayError, RelayProtocolError, RelayTransportError, RelayNotEnrolled):
                result = "failed"
        await run_must_complete_thread_call(lambda: producer.delivered(result, signed, session))

    async def request(self, operation, params):
        if self.producer is None:
            w.require(operation == "get", "setup_required")
            return {"state": "setup_required", "delivery": "not_joined", "status": None}
        async with self._serial:
            producer = self.producer
            if operation == "get":
                return await asyncio.to_thread(producer.get_local)
            if operation == "publish":
                declared = {k: params[k] for k in ("lanes", "blockers", "recent_merges")}
                signed = await self._commit(producer.publish, declared, params["expected_revision"])
            elif operation == "rotate":
                signed = await self._commit(producer.rotate_controlled, params["expected_revision"])
            else:
                signed = await self._commit(producer.recover_without_control, params["expected_state"])
            await self._send(signed)
            return await asyncio.to_thread(producer.get_local)

    async def _run(self):
        first = True
        event_loop = asyncio.get_running_loop()
        while True:
            reason = "heartbeat"
            if not first:
                try:
                    async with asyncio.timeout(self.heartbeat + self.jitter()):
                        await self._wake.wait()
                    await asyncio.sleep(0.25)
                    reason = "facts_changed"
                except TimeoutError:
                    pass
            self._wake.clear()
            await self._reconcile()
            producer = self.producer
            if producer.signer is None:
                first = False
                continue
            async with self._serial:
                try:
                    retry = await asyncio.to_thread(producer.retry, facts=lambda now: self._facts(event_loop, now))
                    if retry is not None and (first or producer.delivery in ("failed", "pending")
                                              or retry["tbs"]["rotation"] == {"kind": "no_control"}):
                        await self._send(retry)
                        continue
                    signed = await self._commit(producer.refresh, reason)
                    await self._send(signed)
                except (w.AuthorityRefusal, OSError):
                    pass
                finally:
                    first = False

    async def close(self):
        if self.unsubscribe is not None:
            self.unsubscribe()
            self.unsubscribe = None
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
