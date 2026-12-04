"""Durable parent-side history for delegated approval lifecycle events."""

from __future__ import annotations

import asyncio
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from operator import itemgetter
from typing import Any

from ...protocol.types import ToolCall
from ..checkpoints import ConversationEntry
from ._history_index import HistoryIndex, IndexedPendingApprovalPage

_PREPARED_APPROVAL_EXECUTION = object()
_COMPLETED_APPROVAL_EXECUTION = object()
_APPROVAL_HISTORY_TYPES = frozenset({"approval_history"})
_APPROVAL_HISTORY_EVENTS = frozenset({"approval_request", "approval_end"})
_APPROVAL_HISTORY_DECISIONS = frozenset({"allow", "deny", "abort"})
_ROW_SEQ = itemgetter(0)


@dataclass(slots=True)
class _PendingApprovalExecution:
    # None: reserved by a restart resume; the resume binds it after MCP mounts.
    definition: tuple[str, str | None] | None
    owner: object | None = None
    completed: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(frozen=True, slots=True)
class _ApprovalNowSnapshot:
    """Resident active-branch approval projection, memoized by the active leaf."""

    states: dict[str, tuple[ToolCall, str | None]]
    resolutions: dict[str, Mapping[str, Any]]
    pending: tuple[tuple[int, str, Mapping[str, object]], ...]


def validate_approval_history_data(data: Mapping[str, Any]) -> None:
    event = data.get("event")
    if event not in _APPROVAL_HISTORY_EVENTS:
        raise ValueError("invalid approval history event")
    request_id = data.get("request_id")
    if type(request_id) is not str or not request_id:
        raise ValueError("approval history id must be a nonempty string")
    tool_call = data.get("tool_call")
    if type(tool_call) is not dict:
        raise ValueError("approval history tool_call must be an object")
    ToolCall.from_dict(tool_call)
    if event == "approval_request":
        if data.get("delegated") is not True:
            raise ValueError("approval history request must be delegated")
        child_id = data.get("agent_instance_id")
        if type(child_id) is not str or not child_id:
            raise ValueError("approval history request must identify its child")
        if "approval_display" in data:
            # imported lazily to avoid a cycle through the store facade.
            from ._approval_display import validated_approval_display

            validated_approval_display(data["approval_display"])
        return
    end_data = data.get("data")
    if type(end_data) is not dict:
        raise ValueError("approval history end data must be an object")
    decision = end_data.get("decision")
    if decision not in _APPROVAL_HISTORY_DECISIONS:
        raise ValueError("invalid approval history decision")
    reason = end_data.get("reason")
    if reason is not None:
        from ._incremental_validation import APPROVAL_RESOLUTION_REASONS

        if (
            type(reason) is not str
            or decision != "abort"
            or reason not in APPROVAL_RESOLUTION_REASONS
        ):
            raise ValueError("invalid approval history reason")
    if data.get("reason") != reason and ("reason" in data or reason is not None):
        raise ValueError("approval history reason must match end data")


class ApprovalHistoryStoreMixin:
    """Persist delegated wire identity and retrieve durable resolutions."""

    def append_approval_history(
        self, payload: Mapping[str, Any]
    ) -> ConversationEntry:
        with self._append_lock():
            entry = self._append_row_unlocked("approval_history", dict(payload))
            return self._snapshot_entry(entry)

    async def append_approval_history_async(
        self, payload: Mapping[str, Any]
    ) -> ConversationEntry:
        """Append delegated history through the store's durable writer."""
        from ._async_writes import _AppendApprovalHistoryCommand

        return await self._commit_storage_command(
            _AppendApprovalHistoryCommand(payload=payload)
        )

    @staticmethod
    def _request_entry(
        branch: list[ConversationEntry],
        request_id: str,
    ) -> ConversationEntry | None:
        for entry in branch:
            if entry.type == "message":
                for request in entry.data.get("approval_requests", []):
                    if request["request_id"] == request_id:
                        return entry
        return None

    @staticmethod
    def _approval_request_entries(
        entries: Iterable[ConversationEntry],
    ) -> dict[str, ConversationEntry]:
        return {
            request["request_id"]: entry
            for entry in entries
            if entry.type == "message"
            for request in entry.data.get("approval_requests", [])
        }

    @staticmethod
    def _approval_states_from_branch(
        branch: list[ConversationEntry],
    ) -> dict[str, tuple[ToolCall, str | None]]:
        states: dict[str, tuple[ToolCall, str | None]] = {}
        for entry in branch:
            if entry.type == "message":
                requests = entry.data.get("approval_requests", [])
                for request in requests:
                    request_id = request["request_id"]
                    states[request_id] = (
                        ToolCall.from_dict(request["tool_call"]),
                        None,
                    )
            elif entry.type == "approval_resolution":
                request_id = entry.data["request_id"]
                if request_id in states:
                    tool_call, _ = states[request_id]
                    states[request_id] = (tool_call, entry.data["decision"])
        return states

    # A read-only reader cannot read the shared sidecar for its own lagging
    # view: the sidecar is updated in place by the writer and may be mid-append.
    # It answers approval reads from its resident branch, like main's
    # latency-tolerant display path, without blocking on the writer's lock.
    def _resident_pending_approval_page(
        self, after_seq: int, limit: int
    ) -> IndexedPendingApprovalPage:
        all_pending = self._approval_now_snapshot().pending
        start = bisect_right(all_pending, after_seq, key=_ROW_SEQ) if after_seq > 0 else 0
        total = len(all_pending)
        if start >= total:
            return IndexedPendingApprovalPage((), None)
        # Requests of one message share a seq; the cursor is that seq with a
        # strict ``>``. Ending a page inside a message would skip its remaining
        # requests forever, so a page stops only at a message boundary (and
        # always holds at least the first message, even past ``limit``). The
        # resident page counts rows while the SQL page (``pending_approval_page``)
        # counts message seqs; both end only at a message boundary, so callers
        # must loop until ``next_seq is None`` and must not assume one ``limit``
        # returns every pending request.
        end = min(start + max(limit, 1), total)
        last_seq = all_pending[end - 1][0]
        while end < total and all_pending[end][0] == last_seq:
            end += 1
        return IndexedPendingApprovalPage(
            tuple(
                (request_id, tool_call)
                for _seq, request_id, tool_call in all_pending[start:end]
            ),
            last_seq if end < total else None,
        )

    # One resident projection of the active branch, memoized by the active-leaf
    # (sequence, id). The key moves on every append (own writes included) and on
    # every branch switch or rewind, so a resolve made on the loop is visible to
    # the next `*_now` read at once, while the serve stale sweep that fires on
    # every published event rescans only when the leaf changes (O(1) otherwise).
    def _approval_now_snapshot(self) -> _ApprovalNowSnapshot:
        key = (self.active_branch_head_sequence(), self.active_branch_head_id())
        cached = self._approval_now_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        snapshot = self._build_approval_now_snapshot()
        self._approval_now_cache = (key, snapshot)
        return snapshot

    def _build_approval_now_snapshot(self) -> _ApprovalNowSnapshot:
        states: dict[str, tuple[ToolCall, str | None]] = {}
        resolutions: dict[str, Mapping[str, Any]] = {}
        resolved: set[str] = set()
        requested: list[tuple[int, str, Mapping[str, object]]] = []
        for entry in self.approval_payloads():
            if entry.type == "message":
                for request in entry.data.get("approval_requests", []):
                    request_id = request["request_id"]
                    states[request_id] = (
                        ToolCall.from_dict(request["tool_call"]),
                        None,
                    )
                    requested.append((entry.seq, request_id, request["tool_call"]))
            elif entry.type == "approval_resolution":
                request_id = entry.data["request_id"]
                resolved.add(request_id)
                resolutions[request_id] = dict(entry.data)
                if request_id in states:
                    states[request_id] = (states[request_id][0], entry.data["decision"])
        if requested:
            pending = tuple(
                sorted(
                    (row for row in requested if row[1] not in resolved),
                    key=_ROW_SEQ,
                )
            )
        else:
            pending = ()
        return _ApprovalNowSnapshot(states, resolutions, pending)

    # The owner loop reads the request it just published (ApprovalPolicy and the
    # serve admission) and the resolution it just wrote (the stale sweep) from
    # this resident projection, with no off-loop yield and no sqlite on the loop.
    def approval_state_now(
        self, request_id: str
    ) -> tuple[ToolCall, str | None] | None:
        return self._approval_now_snapshot().states.get(request_id)

    def remember_pending_approval_execution(
        self, request_id: str, definition: tuple[str, str | None]
    ) -> None:
        self._pending_approval_executions.setdefault(
            request_id, _PendingApprovalExecution(definition)
        )

    def claim_pending_approval_execution(
        self,
        request_id: str,
        definition: tuple[str, str | None],
        *,
        prepared: bool = False,
        owner: asyncio.Task[object] | None = None,
    ) -> str:
        record = self._pending_approval_executions.get(request_id)
        if record is None:
            return "none"
        owner = owner or asyncio.current_task()
        if definition[0] != "missing" and record.definition != definition:
            record.owner = owner
            return "changed"
        if prepared:
            if record.owner is not _PREPARED_APPROVAL_EXECUTION:
                return "duplicate"
            record.owner = owner
            return "claimed"
        if record.owner is _PREPARED_APPROVAL_EXECUTION:
            record.owner = owner
            return "claimed"
        if record.owner is not None:
            return "duplicate"
        record.owner = owner
        return "claimed"

    def prepare_pending_approval_execution(self, request_id: str) -> bool:
        record = self._pending_approval_executions.setdefault(
            request_id, _PendingApprovalExecution(None)
        )
        if record.owner is not None:
            return False
        record.owner = _PREPARED_APPROVAL_EXECUTION
        return True

    def bind_pending_approval_definition(
        self, request_id: str, definition: tuple[str, str | None]
    ) -> None:
        record = self._pending_approval_executions.get(request_id)
        if record is not None and record.definition is None:
            record.definition = definition

    async def wait_pending_approval_execution(self, request_id: str) -> None:
        record = self._pending_approval_executions.get(request_id)
        if record is not None:
            await record.completed.wait()

    def complete_pending_approval_execution(self, request_id: str) -> None:
        record = self._pending_approval_executions.get(request_id)
        if record is not None:
            record.owner = _COMPLETED_APPROVAL_EXECUTION
            record.completed.set()

    def retire_terminal_approval_executions(self) -> None:
        self._pending_approval_executions = {
            key: record
            for key, record in self._pending_approval_executions.items()
            if record.owner is not _COMPLETED_APPROVAL_EXECUTION
        }

    def approval_resolution_now(self, request_id: str) -> Mapping[str, Any] | None:
        return self._approval_now_snapshot().resolutions.get(request_id)

    def pending_approval_page_now(
        self, after_seq: int = 0, limit: int = HistoryIndex.PAGE_LIMIT
    ) -> IndexedPendingApprovalPage:
        return self._resident_pending_approval_page(after_seq, limit)

    def delegated_unmatched_requests(
        self, child_instance_id: str
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return (wire_request_id, tool_call) for a child's delegated requests
        that have no matching ``approval_end`` on the active branch.

        ``tool_call["id"]`` is the child store's request id, so a caller can
        reread the child's authoritative resolution and project a parent end.
        """
        requests: dict[str, dict[str, Any]] = {}
        ended: set[str] = set()
        for entry in self.relation_payloads(_APPROVAL_HISTORY_TYPES):
            data = entry.data
            event = data.get("event")
            if event == "approval_request":
                if data.get("agent_instance_id") == child_instance_id:
                    requests[data["request_id"]] = data["tool_call"]
            elif event == "approval_end":
                request_id = data.get("request_id")
                if isinstance(request_id, str):
                    ended.add(request_id)
        return [
            (wire_id, tool_call)
            for wire_id, tool_call in requests.items()
            if wire_id not in ended
        ]

    def append_approval_history_end_if_absent(
        self, payload: Mapping[str, Any]
    ) -> bool:
        """Append one delegated ``approval_end`` only if the active branch has
        none for this wire id. The absence check and append share one lock, so
        a repeated restart never writes a duplicate end."""
        wire_id = payload["request_id"]
        with self._append_lock():
            for entry in self.relation_payloads(_APPROVAL_HISTORY_TYPES):
                if (
                    entry.data.get("event") == "approval_end"
                    and entry.data.get("request_id") == wire_id
                ):
                    return False
            self._append_row_unlocked(
                "approval_history", {"event": "approval_end", **payload}
            )
            return True
