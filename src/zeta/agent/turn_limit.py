"""Child lifetime turn admission and epoch-free result projection."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..core.store import ConversationStore
    from ..runtime.loop import AgentLoop

from ..core.agent_progress import live_agent_lifecycle
from ..core.checkpoints import _now
from ..core.store._async_writes import _EnsureTurnLimitHandoffCommand
from ..project_inbox_sent.notifications import project_inbox_notification
from ..protocol.types import Message, StreamEvent, StreamEventType, harness_notice
from .presets import valid_max_turns
from .receipt import _without_agent_receipt_suffix, has_agent_receipt_suffix

_LOGGER = logging.getLogger(__name__)

HANDOFF_NAME = "turn-limit-handoff.md"
_MARKER_PREFIX = "[zeta:turn-limit:v1] "


@dataclass(frozen=True, slots=True)
class TurnLimitProjection:
    status: str
    handoff_path: str
    readable_text: str


class ChildTurnControl:
    """Reserve completions against one child's lifetime limit."""

    def __init__(self, limit: int, child_session_path: str) -> None:
        if not valid_max_turns(limit):
            raise ValueError("child max_turns must be a positive integer")
        self.limit = limit
        self.handoff_path = str(Path(child_session_path) / HANDOFF_NAME)
        self.used = 0
        self._reserved = False
        self._warned = False
        self._settlement_ready = False

    def restore_used(self, used: int) -> None:
        self.used = used
        self._warned = used >= math.ceil(0.9 * self.limit)

    def admit_settlement(self) -> None:
        assert self.exhausted and not self.reserved
        self._settlement_ready = True

    def begin_completion(self) -> Message | None:
        if self._reserved:
            return None
        if self.exhausted and not self._settlement_ready:
            return None
        self._settlement_ready = False
        self._reserved = True
        number = self.used + 1
        if not self._warned and number == math.ceil(0.9 * self.limit):
            self._warned = True
            remaining = self.limit - self.used
            return harness_notice(
                "child turn limit",
                f"{remaining} model completion(s) remain, including this one. "
                "finish current work now; do not start new scope. Commit local work "
                f"if applicable and write the handoff to {self.handoff_path}.",
                event="child_turn_limit",
            )
        return None

    def finish_completion(self) -> bool:
        if not self._reserved:
            raise RuntimeError("no child completion is reserved")
        self._reserved = False
        self.used += 1
        return self.exhausted

    def abandon_completion(self) -> None:
        self._reserved = False

    @property
    def exhausted(self) -> bool:
        return self.used >= self.limit

    @property
    def reserved(self) -> bool:
        return self._reserved


def turn_control_for(
    limit: int | None, child_session_path: str
) -> ChildTurnControl | None:
    return None if limit is None else ChildTurnControl(limit, child_session_path)


def forward_nested_agent_start(child_loop: AgentLoop, event: StreamEvent) -> None:
    if event.type is StreamEventType.AGENT_START and child_loop.agent_depth > 1:
        child_loop._publish_background_event(
            StreamEvent(
                StreamEventType.AGENT_START,
                data={"agent_instance_id": child_loop.agent_instance_id},
            )
        )


def handoff_path(child_session_path: str | Path) -> str:
    return str(Path(child_session_path) / HANDOFF_NAME)


def marker_for(child_session_path: str | Path) -> str:
    payload = json.dumps(
        {"handoff_path": handoff_path(child_session_path)},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return _MARKER_PREFIX + payload


def build_turn_limit_result(receipt: str, child_session_path: str | Path) -> str:
    """Append the trusted marker after one canonical completed receipt."""
    if not has_agent_receipt_suffix(receipt):
        raise ValueError("turn-limit result must end with a canonical receipt")
    return f"{receipt}\n{marker_for(child_session_path)}"


def parse_turn_limit_result(
    text: object, child_session_path: str | Path
) -> TurnLimitProjection | None:
    if type(text) is not str:
        return None
    separator = text.rfind("\n")
    if separator < 0:
        return None
    readable = text[:separator]
    marker = text[separator + 1 :]
    if not has_agent_receipt_suffix(readable) or marker != marker_for(child_session_path):
        return None
    return TurnLimitProjection("turn_limit", handoff_path(child_session_path), readable)


def project_notification_data(data: Mapping[str, Any]) -> dict[str, Any]:
    """Project a validated notification for generic live and replay surfaces."""
    if data.get("kind") == "watch_result":
        # Acceptance is a durable receipt, not authority to display the evidence.
        return {
            "kind": "watch_result", "status": "accepted",
            **{key: data[key] for key in ("origin", "result_id", "notification_id", "tui_presented") if key in data},
        }
    data = project_inbox_notification(data)
    if data.get("status") != "completed":
        return data
    projection = parse_turn_limit_result(
        data.get("text"), data.get("child_session_path", "")
    )
    if projection is None:
        return data
    return {
        **data,
        "status": projection.status,
        "handoff_path": projection.handoff_path,
        "text": projection.readable_text,
    }


def project_tool_result_data(result: dict[str, Any]) -> dict[str, Any]:
    """Project a persisted tool result through the same epoch-free marker."""
    structured = result.get("structured_content")
    if not isinstance(structured, dict) or structured.get("status") != "completed":
        return result
    child_path = structured.get("child_session_path")
    if type(child_path) is not str:
        return result
    projection = parse_turn_limit_result(result.get("content"), child_path)
    if projection is None:
        return result
    return {
        **result,
        "content": projection.readable_text,
        "structured_content": {
            **structured,
            "status": projection.status,
            "handoff_path": projection.handoff_path,
        },
    }


def project_payload(payload: dict[str, object], child_session_path: str) -> dict[str, object]:
    """Return the public non-error payload for a live turn-limit completion."""
    projected = dict(payload)
    structured = dict(projected.get("structuredContent", {}))
    structured.update(
        {"status": "turn_limit", "handoff_path": handoff_path(child_session_path)}
    )
    projected["structuredContent"] = structured
    return projected


def background_turn_limit_state(
    *,
    result: object,
    exhausted_control: ChildTurnControl | None,
    child_turns: Callable[[], int],
    child_loop: Any,
    child_instance_id: str,
    child_session_path: str,
    final_text: str,
    background_owner: Any,
) -> tuple[bool, int, bytes | None]:
    structured = (
        result.get("structuredContent", {}) if isinstance(result, dict) else {}
    )
    turns_used = max(child_turns(), int(structured.get("turns_used", 0)))
    if exhausted_control is None:
        return False, turns_used, None
    return (
        True,
        turns_used,
        background_fallback_handoff(
            control=exhausted_control,
            child_instance_id=child_instance_id,
            child_session_path=child_session_path,
            final_text=final_text,
            background_owner=background_owner,
            child_loop=child_loop,
        ),
    )


def background_fallback_handoff(
    *,
    control: ChildTurnControl,
    child_instance_id: str,
    child_session_path: str,
    final_text: str,
    background_owner: Any,
    child_loop: Any,
) -> bytes:
    children = background_owner.owned_running(child_instance_id)
    tasks = tuple(
        (task.task_id, task.headline)
        for task in child_loop.tool_registry.background_tasks.snapshot()
        if task.running
    )
    return fallback_handoff(
        control=control,
        child_instance_id=child_instance_id,
        child_session_path=child_session_path,
        final_text=final_text,
        children=children,
        tasks=tasks,
    )


async def write_background_turn_limit(
    store: ConversationStore,
    handoff_bytes: bytes,
    receipt: str,
    child_session_path: str,
) -> str:
    await store._commit_storage_command(
        _EnsureTurnLimitHandoffCommand(content=handoff_bytes)
    )
    return build_turn_limit_result(receipt, child_session_path)


async def finalize_exhausted_child(
    *,
    control: ChildTurnControl | None,
    text: str,
    child_session_path: str,
    child_instance_id: str,
    child_store: ConversationStore | None,
    background: bool,
    owned_children: Callable[[], Sequence[tuple[str, str]]],
    owned_tasks: Callable[[], Sequence[tuple[str, str]]],
    terminal_result: Callable[..., dict[str, object]],
    finish_turn_limit: Callable[[str], dict[str, object]] | None,
    record_report: Callable[[str], None] | None,
) -> dict[str, object] | None:
    if control is None or not control.exhausted:
        return None
    readable_text = text.strip() or "no final assistant text"
    if record_report is not None and text.strip():
        record_report(text)
    if not background:
        if child_store is None:
            raise RuntimeError("limited child has no session store")
        content = fallback_handoff(
            control=control,
            child_instance_id=child_instance_id,
            child_session_path=child_session_path,
            final_text=text,
            children=owned_children(),
            tasks=owned_tasks(),
        )
        await child_store._commit_storage_command(
            _EnsureTurnLimitHandoffCommand(content=content)
        )
    if background:
        result = terminal_result(state="completed", text=readable_text)
    else:
        if finish_turn_limit is None:
            raise RuntimeError("limited child has no terminal commit")
        result = finish_turn_limit(readable_text)
    return project_payload(result, child_session_path)


def make_record_child_lifecycle(
    *,
    account_context: Any,
    selected_accounts: dict[str, object],
    child_store: Any,
    child_instance_id: str,
    child_depth: int,
    preset: Any,
    description: str,
    child_cwd: str,
    model: str,
    provider_switch: dict[str, str] | None,
    worktree: dict[str, str] | None = None,
) -> Callable[[], None]:
    def record_child_lifecycle() -> None:
        account_store = getattr(account_context, "store", None)
        protected_accounts = {
            provider: account
            for provider, account in selected_accounts.items()
            if account_store is not None and account_store.contains(account)
        }
        guard = (
            account_store.pin_guard(protected_accounts)
            if protected_accounts
            else nullcontext()
        )
        with guard:
            child_store.record_agent_lifecycle_start(
                handle=child_instance_id,
                started_at=_now(),
                depth=child_depth,
                agent_type=preset.name,
                harness=preset.harness,
                model=model,
                description=description,
                cwd=child_cwd,
                selected_accounts={
                    provider: str(account)
                    for provider, account in selected_accounts.items()
                }
                or None,
                provider_switch=provider_switch,
                worktree=worktree,
            )

    return record_child_lifecycle


_PROGRESS_SAVE_SECONDS = 10.0


def make_child_progress_callbacks(
    *,
    loop: Any,
    child_store: Any,
    child_marker_key: str,
    child_tool_call_id: str,
    recoverable: bool,
) -> tuple[Callable[[int], Awaitable[None] | None], Callable[[], None], Callable[[], Awaitable[None]]]:
    from ..core.store._async_writes import _ChildActivityCommand, _ChildTurnsCommand

    async def persist_turns(turns: int) -> None:
        # Recovery reads the larger of the lifecycle and marker counts, so a count the
        # lifecycle holds needs no rewrite of the parent's whole marker file.
        recorded = await child_store._commit_storage_command(_ChildActivityCommand(turns=turns))
        parent = loop._background_owner.parent_store(child_marker_key, loop.store)
        if recorded:
            parent.update_agent_child_turns(child_marker_key, turns)
        else:
            await parent._commit_storage_command(_ChildTurnsCommand(run_id=child_marker_key, turns=turns))

    def update_turns(turns: int) -> Awaitable[None] | None:
        loop._agent_child_turns[child_tool_call_id] = turns
        if recoverable:
            return persist_turns(turns)
        child_store.update_agent_lifecycle(turns_used=turns)
        loop.store.update_agent_child_turns(child_marker_key, turns)
        return None

    def record_tool_call() -> None:
        child_store.update_agent_lifecycle(tool_calls=1)

    async def save_progress_while_running() -> None:
        # A crash inside one long step otherwise loses its elapsed time and started tool calls.
        live = live_agent_lifecycle(child_store.agent_lifecycle_path)
        last_turns = live.get("turns_used") if live is not None else None
        while True:
            await asyncio.sleep(_PROGRESS_SAVE_SECONDS)
            live = live_agent_lifecycle(child_store.agent_lifecycle_path)
            if live is None or live.get("state") != "running":
                continue
            if live.get("turns_used") != last_turns:
                last_turns = live.get("turns_used")
                continue  # the turn-end write just saved progress
            try:
                await child_store._commit_storage_command(_ChildActivityCommand())
            except Exception:
                _LOGGER.warning("child progress save failed; retrying next interval", exc_info=True)
            finally:
                # The save publishes live progress from a worker thread; republish this loop's copy so
                # a tool call counted while the save ran is not replaced by the older snapshot, also
                # when the saver is canceled while the save is in flight.
                if live_agent_lifecycle(child_store.agent_lifecycle_path) is not None:
                    child_store.update_agent_lifecycle()

    return update_turns, record_tool_call, save_progress_while_running


def fallback_handoff(
    *,
    control: ChildTurnControl,
    child_instance_id: str,
    child_session_path: str,
    final_text: str,
    children: tuple[tuple[str, str], ...],
    tasks: tuple[tuple[str, str], ...],
) -> bytes:
    lines = [
        "# child turn limit handoff",
        "",
        f"the configured turn limit was reached ({control.used}/{control.limit} completions).",
        f"child: {child_instance_id}",
        f"session: {child_session_path}",
        "",
        "## final assistant text",
        _without_agent_receipt_suffix(final_text).strip()
        or "no final assistant text",
    ]
    if children:
        lines.extend(("", "## unfinished direct children"))
        lines.extend(f"- {handle}: {description}" for handle, description in children)
    if tasks:
        lines.extend(("", "## unfinished tasks"))
        lines.extend(f"- {task_id}: {headline}" for task_id, headline in tasks)
    return ("\n".join(lines) + "\n").encode()
