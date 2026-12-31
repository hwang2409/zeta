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
    answer: asyncio.Future[dict | None] = field(repr=False)
    local_cancelled: bool = False
    writing_answer: bool = False

    def settle(self, answer: dict | None) -> None:
        if not self.answer.done():
            self.answer.set_result(answer)
            self.operation.forms._remove(self)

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
        row.operation.row = row
        row.operation.contaminated = True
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
        row.settle(answer)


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
        if self.row is not None:
            self.row.local_cancelled = True
            self.row.settle({"action": "cancel"})


# Set around the actual client call, never around actor setup or its mailbox.
FORM_OPERATION: ContextVar[FormOperation | None] = ContextVar("mcp_form_operation", default=None)


@dataclass(slots=True)
class _Job:
    task: asyncio.Task[None]
    row: LiveForm | None

    def lose_route(self) -> None:
        # Also handles a task that has not started, so its finally cannot run.
        if self.row is not None:
            row = self.row
            row.settle(None)
            row.operation.row = None
            if row.writing_answer:
                row.operation.delivery_unknown = True
        self.task.cancel()


class FormConnection:
    """One process/session generation's typed peer ID space and outbound owners."""

    def __init__(self, enabled: bool, retire: Callable[[], None] = lambda: None) -> None:
        self.enabled = enabled
        self._retire = retire
        self._active: dict[int, FormOperation | None] = {}
        self._ambiguous = False
        self._seen: set[tuple[type, int | str]] = set()
        self._jobs: dict[tuple[type, int | str], _Job] = {}
        self.closed = False

    def sent(self, rpc_id: int, operation: FormOperation | None) -> None:
        if not self.closed:
            if self._active:
                self._ambiguous = True
            self._active[rpc_id] = operation

    def ended(self, rpc_id: int, *, delivered_result: bool) -> None:
        if rpc_id in self._active:
            operation = self._active.pop(rpc_id)
            if not delivered_result:
                self._ambiguous = True
            if operation is not None:
                operation.withdraw()

    def stdio_owner(self) -> int | None:
        # No wire parent on stdio. Overlap or a lost outbound reply means a
        # later inbound frame could belong to another call on this process.
        if not self._ambiguous and len(self._active) == 1:
            return next(iter(self._active))
        return None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for job in self._jobs.values():
            job.lose_route()
        self._active.clear()

    def _retire_generation(self) -> None:
        if not self.closed:
            self.close()
            self._retire()

    @staticmethod
    def _key(value: object) -> tuple[type, int | str] | None:
        if type(value) is int and abs(value) <= 2**53:
            return int, value
        if (type(value) is str and 0 < len(value) <= 128
                and all(not unicodedata.category(c).startswith("C") for c in value)):
            return str, value
        return None

    def dispatch(self, value: object, send: Send, *,
                 parent: int | None = None, wire_bytes: int = 0) -> bool:
        """Consume peer methods before response matching. No parent means refuse."""
        if type(value) is not dict or "method" not in value:
            return False
        method = value["method"]
        if "id" not in value:
            if method != "notifications/cancelled" or value.get("jsonrpc") != "2.0":
                return False
            params = value.get("params")
            key = self._key(params.get("requestId")) if type(params) is dict else None
            if key is not None and (job := self._jobs.get(key)) is not None:
                job.lose_route()
            return True
        if self.closed:
            return True
        key = self._key(value["id"])
        if key is not None and key in self._seen:
            return True  # one reply for a peer ID, even across SSE replay
        if key is None or len(self._seen) >= _MAX_IDS or len(self._jobs) >= 8:
            self._retire_generation()
            return True
        self._seen.add(key)
        reply = {"jsonrpc": "2.0", "id": value["id"]}
        op = self._active.get(parent) if parent is not None else None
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
                    job.row is not None for job in self._jobs.values()
                ) < 4:
                    loop = asyncio.get_running_loop()
                    expiry = time.time() + max(0, op.deadline - loop.time())
                    candidate = LiveForm(uuid4().hex, op, message, schema, expiry, loop.create_future())
                    if op.forms._publish(candidate):
                        row = candidate
                if row is None:
                    reply["result"] = {"action": "cancel"}
        task = asyncio.create_task(self._reply(row, reply, send))
        self._jobs[key] = _Job(task, row)
        task.add_done_callback(lambda _: self._jobs.pop(key, None))
        return True

    async def _reply(self, row: LiveForm | None, reply: dict, send: Send) -> None:
        try:
            if row is not None:
                op = row.operation
                while not row.answer.done():
                    if not op.eligible:
                        row.settle({"action": "cancel"})
                        break
                    remaining = op.deadline - asyncio.get_running_loop().time()
                    await asyncio.wait((row.answer,), timeout=min(0.25, remaining))
                answer = row.answer.result()
                if answer is None:
                    return
                if row.local_cancelled or not op.eligible:
                    answer = {"action": "cancel"}
                reply["result"] = answer
                row.writing_answer = answer["action"] == "accept"
            async with asyncio.timeout(5):
                await send(reply)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a broken reply lane cannot settle more requests
            self._retire_generation()
        finally:
            if row is not None and row.operation.row is row:
                row.operation.row = None
