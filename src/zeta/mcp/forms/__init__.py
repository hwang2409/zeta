"""Volatile form ownership and settlement. Nothing here is a journal event."""
from __future__ import annotations

import asyncio
import time
import unicodedata
from collections.abc import Awaitable, Callable, Hashable
from contextvars import ContextVar
from dataclasses import dataclass, field
from uuid import uuid4
from weakref import WeakValueDictionary

from ...core.abort import AbortSignal
from .schema import FormError, form_answer, parse_form

Send = Callable[[dict], Awaitable[None]]
_MAX_LIVE = 128
_MAX_IDS = 256
_live = 0


@dataclass(slots=True, eq=False)
class LiveForm:
    id: str
    operation: FormOperation
    message: str = field(repr=False)
    schema: dict = field(repr=False)
    expiry: float
    answer: asyncio.Future[dict] = field(repr=False)
    task: asyncio.Task | None = field(default=None, repr=False)
    writing: bool = False

    def summary(self) -> dict:
        return {"id": self.id, "kind": "server_form", "server": self.operation.server,
                "tool": self.operation.tool, "tool_call_id": self.operation.call_id,
                **({"code_parent_id": self.operation.code_parent_id} if self.operation.code_parent_id else {}),
                "expires_at": self.expiry}

    def detail(self) -> dict:
        return {**self.summary(), "message": self.message, "requested_schema": self.schema,
                "warning": "Untrusted server request. Do not enter secrets. Answers go to this server."}


class SessionForms:
    """One registry's live rows and attached answer surfaces."""

    def __init__(self, tui_root: SessionForms | None = None) -> None:
        self._tui_root = tui_root
        self._tui_children: WeakValueDictionary = WeakValueDictionary()
        self._tui_refresh: Callable[[], None] | None = None
        self._rows: dict[str, LiveForm] = {}
        self._surfaces: dict[Hashable, Callable[[], None]] = {}
        self.closed = False

    @property
    def available(self) -> bool:
        return not self.closed and bool(self._surfaces or self.tui_root._tui_refresh)

    @property
    def tui_root(self) -> SessionForms:
        return self if self._tui_root is None else self._tui_root

    def child(self, path: Hashable) -> SessionForms:
        root = self.tui_root
        child = SessionForms(root)
        root._tui_children[path] = child
        return child

    def viewed_child(self, path: Hashable) -> SessionForms | None:
        return self.tui_root._tui_children.get(path)

    def set_tui(self, refresh: Callable[[], None] | None) -> None:
        self._tui_refresh = refresh
        if refresh is None:
            for forms in (self, *self._tui_children.values()):
                if not forms.available:
                    forms.withdraw()

    def attach(self, key: Hashable, refresh: Callable[[], None]) -> None:
        if not self.closed:
            self._surfaces[key] = refresh

    def detach(self, key: Hashable) -> None:
        self._surfaces.pop(key, None)
        if not self.available:
            self.withdraw()

    def close(self) -> None:
        self.closed = True
        self.set_tui(None)
        self._surfaces.clear()
        self.withdraw()

    def withdraw(self) -> None:
        for row in tuple(self._rows.values()):
            row.operation.withdraw()

    def _changed(self) -> None:
        tui_refresh = self.tui_root._tui_refresh
        callbacks = tuple(self._surfaces.values())
        if tui_refresh is not None:
            callbacks += (tui_refresh,)
        for refresh in callbacks:
            try:
                refresh()
            except Exception:  # noqa: BLE001, S110 - invalidation cannot stop cleanup
                pass

    def _publish(self, row: LiveForm) -> bool:
        global _live
        if not self.available or len(self._rows) >= 8 or _live >= _MAX_LIVE:
            return False
        self._rows[row.id] = row
        _live += 1
        self._changed()
        return True

    def _remove(self, row: LiveForm) -> None:
        global _live
        if self._rows.pop(row.id, None) is not None:
            _live -= 1
            self._changed()

    def list(self) -> tuple[dict, ...]:
        return tuple(row.summary() for row in self._rows.values() if row.operation.eligible)

    def _lookup(self, item_id: str) -> LiveForm:
        row = self._rows.get(item_id)
        if row is None or not row.operation.eligible or time.time() >= row.expiry:
            raise FormError("Server form is no longer available")
        return row

    def detail(self, item_id: str) -> dict:
        return self._lookup(item_id).detail()

    def submit(self, item_id: str, action: object, content: object = None) -> None:
        row = self._lookup(item_id)
        answer = form_answer(row.schema, action, content)
        self._remove(row)
        row.answer.set_result(answer)


@dataclass(slots=True, eq=False)
class FormOperation:
    forms: SessionForms
    server: str
    tool: str
    call_id: str
    binding_live: Callable[[], bool] = field(repr=False)
    abort: AbortSignal = field(repr=False)
    code_parent_id: str | None = None
    code_deadline: float | None = None
    deadline: float = 0
    contaminated: bool = False
    delivery_unknown: bool = False
    row: LiveForm | None = field(default=None, repr=False)

    @property
    def eligible(self) -> bool:
        return (self.forms.available and not self.abort.is_set() and self.binding_live()
                and asyncio.get_running_loop().time() < self.deadline)

    def withdraw(self) -> None:
        row = self.row
        if row is not None:
            self.row = None
            self.forms._remove(row)
            if row.task is not None:
                row.task.cancel()


# Set around the actual client call, never around actor setup or its mailbox.
FORM_OPERATION: ContextVar[FormOperation | None] = ContextVar("mcp_form_operation", default=None)


class FormConnection:
    """One process/session generation's typed peer ID space and outbound owners."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.active: dict[int, FormOperation | None] = {}
        self.unsafe = False
        self._seen: set[tuple[type, int | str]] = set()
        self._jobs: dict[tuple[type, int | str], tuple[asyncio.Task, FormOperation | None, object]] = {}
        self.closed = False

    def sent(self, rpc_id: int, operation: FormOperation | None) -> None:
        if self.active:
            self.unsafe = True
        self.active[rpc_id] = operation

    def ended(self, rpc_id: int, *, delivered_result: bool) -> None:
        if rpc_id not in self.active:
            return
        operation = self.active.pop(rpc_id)
        if not delivered_result:
            self.unsafe = True
        if operation is None:
            return
        if delivered_result and operation.row is not None and operation.row.writing:
            # The result may arrive before HTTP returns the 202 on the answer POST.
            return
        operation.withdraw()
        for task, owner, _ in tuple(self._jobs.values()):
            if owner is operation:
                task.cancel()

    def close(self) -> None:
        self.closed = True
        for rpc_id in tuple(self.active):
            self.ended(rpc_id, delivered_result=False)
        for task, _, _ in tuple(self._jobs.values()):
            task.cancel()

    def stream_lost(self, stream: object) -> None:
        for task, owner, source in tuple(self._jobs.values()):
            if source is stream:
                self.unsafe = True
                if owner is not None:
                    owner.withdraw()
                task.cancel()

    @staticmethod
    def _key(value: object) -> tuple[type, int | str] | None:
        if type(value) is int and abs(value) <= 2**53:
            return int, value
        if (type(value) is str and 0 < len(value) <= 128
                and all(not unicodedata.category(c).startswith("C") for c in value)):
            return str, value
        return None

    def dispatch(self, value: object, send: Send, stream: object, *,
                 parent: int | None = None, wire_bytes: int = 0) -> bool:
        """Consume method frames before either transport tries matching response IDs."""
        if type(value) is not dict or "method" not in value:
            return False
        method = value["method"]
        if "id" not in value:
            if method != "notifications/cancelled":
                return False
            params = value.get("params")
            key = self._key(params.get("requestId")) if type(params) is dict else None
            if key in self._jobs:
                task, owner, _ = self._jobs[key]
                if owner is not None:
                    owner.withdraw()
                task.cancel()
            return True
        op = self.active.get(parent) if parent is not None else None
        if parent is None and not self.unsafe and len(self.active) == 1:
            op = next(iter(self.active.values()))
        if method == "elicitation/create":
            candidates = (op,) if op is not None else self.active.values() if parent is None else ()
            for candidate in candidates:
                if candidate is not None:
                    candidate.contaminated = True
        key = self._key(value["id"])
        if self.closed or key is None or key in self._seen or len(self._seen) >= _MAX_IDS:
            return True
        self._seen.add(key)
        if len(self._jobs) >= 8:
            return True
        reply = {"jsonrpc": "2.0", "id": value["id"]}
        row = None
        if method != "elicitation/create" or not self.enabled:
            reply["error"] = {"code": -32601, "message": "Server request not supported"}
        else:
            try:
                if (value.get("jsonrpc") != "2.0" or value.keys() - {"jsonrpc", "id", "method", "params"}
                        or wire_bytes > 16 * 1024):
                    raise FormError("Invalid or unsupported server form")
                message, schema = parse_form(value.get("params"))
            except FormError as exc:
                reply["error"] = {"code": -32602, "message": str(exc)}
            else:
                if op is not None and op.eligible and op.row is None and sum(
                    owner is not None and owner.row is not None for _, owner, _ in self._jobs.values()
                ) < 4:
                    loop = asyncio.get_running_loop()
                    expiry = time.time() + max(0, op.deadline - loop.time())
                    candidate = LiveForm(uuid4().hex, op, message, schema, expiry, loop.create_future())
                    if op.forms._publish(candidate):
                        row = op.row = candidate
                if row is None:
                    reply["result"] = {"action": "cancel"}
        task = asyncio.create_task(self._reply(op, row, reply, send))
        if row is not None:
            row.task = task
        self._jobs[key] = task, op, stream
        task.add_done_callback(lambda _: self._jobs.pop(key, None))
        return True

    async def _reply(self, op: FormOperation | None, row: LiveForm | None,
                     reply: dict, send: Send) -> None:
        sending_answer = False
        try:
            if row is not None and op is not None:
                async with asyncio.timeout_at(op.deadline):
                    while not row.answer.done():
                        if not op.eligible:
                            return
                        await asyncio.wait((row.answer,), timeout=0.25)
                    reply["result"] = row.answer.result()
                    if not op.eligible:
                        return
                    sending_answer = row.writing = True
                    await send(reply)
            else:
                async with asyncio.timeout(5):
                    await send(reply)
        except asyncio.CancelledError:
            if sending_answer and op is not None:
                op.delivery_unknown = True
            raise
        except Exception:  # noqa: BLE001 - report only safe delivery state
            if sending_answer and op is not None:
                op.delivery_unknown = True
        finally:
            if row is not None and op is not None:
                op.forms._remove(row)
                if op.row is row:
                    op.row = None
