"""Readable cards for messages between parent and child agents."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.panel import Panel
from rich.text import Text

from ...accounts.status import account_status_text, project_account_status
from ...agent.conversation_channel import (
    CHILD_NOTE_KINDS,
    child_note_prefix,
    child_stalled_prefix,
)
from ...agent.receipt import (
    finish_report_truncation_note,
    has_agent_receipt_suffix,
    split_killed_task_notice,
    terminal_state,
)
from ...core.child_lifecycle import STORED_SWITCH_REASONS, resolve_recorded_child_model
from ...core.child_questions import answer_question_id
from ...core.process.os_sandbox import describe_sandbox
from ...protocol.terminal_error import read_terminal_error
from ...protocol.types import StreamEvent, ToolCall, bounded_child_harness
from ...storage_format import CHILD_CANCEL_TOOL_REASONS
from .. import theme
from .agent import AGENT_TOOL_NAME
from .base import render_tool_output, safe_text, strip_terminal_controls, tool_panel
from .shared import (
    MAX_CARD_LINES,
    MAX_RESULT,
    MAX_TOOL_SCAN_BYTES,
    format_elapsed,
    scan_tool_output,
)

if TYPE_CHECKING:
    from ..transcript.transcript import _ToolUnit


@dataclass(frozen=True, slots=True)
class AgentIdentity:
    description: str
    short_handle: str
    agent_type: str | None = None
    model: str | None = None

    @property
    def label(self) -> str:
        return " ".join(value for value in (self.description, self.short_handle) if value)


class AgentIdentityIndex:
    """Resolve agent handles from transcript results and in-memory markers."""

    def __init__(
        self,
        marker_snapshot: Callable[[], Mapping[str, Mapping[str, Any]]] | None = None,
    ) -> None:
        self._marker_snapshot = marker_snapshot
        self._identities: dict[str, AgentIdentity] = {}

    def observe(self, event: StreamEvent) -> None:
        call = event.tool_call
        result = event.tool_result
        if (
            call is None
            or result is None
            or not isinstance(result.structured_content, dict)
        ):
            return
        name = call.name.casefold()
        if name == AGENT_TOOL_NAME:
            item = dict(result.structured_content)
            item.setdefault("model", call.arguments.get("model"))
            self.observe_item(item)
        elif name == "agent_status":
            children = result.structured_content.get("children")
            if isinstance(children, list):
                for child in children:
                    if isinstance(child, dict):
                        self.observe_item(child)

    def observe_item(self, item: Mapping[str, Any]) -> None:
        """Learn one agent identity already present in an in-memory transcript."""
        handle = item.get("child_instance_id", item.get("handle"))
        description = item.get("description")
        if (
            not isinstance(handle, str)
            or not isinstance(description, str)
            or not description
        ):
            return
        previous = self._identities.get(handle)
        self._identities[handle] = AgentIdentity(
            _identity_description(description),
            short_agent_handle(handle),
            _optional_text(item.get("agent_type"))
            or (previous.agent_type if previous is not None else None),
            _optional_text(item.get("model"))
            or (previous.model if previous is not None else None),
        )

    def resolve(self, handle: str) -> AgentIdentity:
        observed = self._identities.get(handle)
        if observed is not None:
            return observed
        markers = self._marker_snapshot() if self._marker_snapshot is not None else {}
        marker = markers.get(handle)
        if isinstance(marker, Mapping):
            description = marker.get("description")
            if isinstance(description, str) and description:
                tool_call = marker.get("tool_call")
                arguments = (
                    tool_call.get("arguments") if isinstance(tool_call, dict) else None
                )
                model = arguments.get("model") if isinstance(arguments, dict) else None
                identity = AgentIdentity(
                    _identity_description(description),
                    short_agent_handle(handle),
                    _optional_text(marker.get("agent_type")),
                    _optional_text(model),
                )
                self._identities[handle] = identity
                return identity
        identity = AgentIdentity("child", short_agent_handle(handle))
        self._identities[handle] = identity
        return identity


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _identity_description(value: str) -> str:
    return " ".join(safe_text(value, style=theme.BODY, wrap=True).plain.split())


def _state_style(state: str) -> str:
    if state in {"error", "failed"}:
        return theme.ERROR
    if state == "canceled":
        return theme.DIM
    if state in {"queued", "delivered", "sent", "completed"}:
        return theme.SUCCESS
    return theme.NOTICE


def short_agent_handle(handle: str) -> str:
    separator = handle.find(":")
    return handle[separator:] if separator >= 0 else handle


def short_answer_id(message: str) -> str | None:
    question_id = answer_question_id(message)
    if question_id is None or len(question_id) <= 12:
        return question_id
    return question_id[:8]


def agent_header(
    verb: str,
    direction: str,
    identity: AgentIdentity,
    *,
    state: str | None = None,
    answer_to: str | None = None,
    harness: str | None = None,
) -> Text:
    header = Text.assemble(
        (f"{verb} {direction} ", theme.AGENT_MAIN),
        (f"{identity.label} ({harness})" if harness else identity.label, theme.AGENT_CHILD),
    )
    if answer_to is not None:
        header.append(f" · answer to {answer_to}", style=theme.NOTICE)
    if state is not None:
        header.append(f" · {state}", style=_state_style(state))
    return header


def render_agent_tool_message(
    event: StreamEvent,
    running: bool,
    identity_index: AgentIdentityIndex | None,
) -> Panel | Text | None:
    call = event.tool_call
    if call is None:
        return None
    renderer = {
        "agent_send": _render_agent_send,
        "ask_parent": _render_ask_parent,
        "agent_status": _render_agent_status,
        "agent_output": _render_agent_output,
        "agent_cancel": _render_agent_cancel,
    }.get(call.name.casefold())
    if renderer is None:
        return None
    return renderer(event, running, identity_index or AgentIdentityIndex())


def _agent_send_state(
    *, running: bool, result_content: str | None, is_error: bool
) -> str:
    if running or result_content is None:
        return "sending"
    if is_error:
        return "error"
    if result_content.casefold().startswith("delivered"):
        return "delivered"
    return "queued"


def agent_send_tail_lines(
    arguments: Mapping[str, Any],
    result: Mapping[str, Any] | None,
    identities: AgentIdentityIndex,
) -> tuple[str, ...] | None:
    """Project one stored send through the same identity and state rules as its card."""

    handle = arguments.get("child_instance_id")
    message = arguments.get("message")
    if not isinstance(handle, str) or not isinstance(message, str):
        return None
    content = result.get("content") if result is not None else None
    is_error = result is not None and result.get("is_error") is True
    state = _agent_send_state(
        running=result is None,
        result_content=content if isinstance(content, str) else None,
        is_error=is_error,
    )
    header = agent_header(
        "send",
        "→",
        identities.resolve(handle),
        state=state,
        answer_to=short_answer_id(message),
    ).plain
    lines = (header, *(message.splitlines() or [""]))
    if is_error and isinstance(content, str) and content:
        lines = (*lines, content)
    return lines


def _render_agent_send(
    event: StreamEvent,
    running: bool,
    identities: AgentIdentityIndex,
) -> Panel | None:
    call = event.tool_call
    if call is None:
        return None
    handle = call.arguments.get("child_instance_id")
    message = call.arguments.get("message")
    if not isinstance(handle, str) or not isinstance(message, str):
        return None
    result = event.tool_result
    state = _agent_send_state(
        running=running,
        result_content=result.content if result is not None else None,
        is_error=result.is_error if result is not None else False,
    )
    structured = result.structured_content if result is not None else None
    prompt_id = structured.get("prompt_id") if isinstance(structured, dict) else None
    receipt = f"prompt {prompt_id}" if isinstance(prompt_id, str) else None
    return render_agent_message(
        agent_header(
            "send",
            "→",
            identities.resolve(handle),
            state=state,
            answer_to=short_answer_id(message),
        ),
        body=message,
        result=result.content if result is not None and result.is_error else receipt,
        state="error" if result is not None and result.is_error else state,
    )


def _render_ask_parent(
    event: StreamEvent,
    running: bool,
    _identities: AgentIdentityIndex,
) -> Panel | None:
    call = event.tool_call
    if call is None:
        return None
    question = call.arguments.get("question")
    options = call.arguments.get("options", ())
    if (
        not isinstance(question, str)
        or not isinstance(options, (list, tuple))
        or any(not isinstance(option, str) for option in options)
    ):
        return None
    kind = call.arguments.get("kind")
    noun = kind if kind in CHILD_NOTE_KINDS else "question"
    result = event.tool_result
    if running or result is None:
        state, receipt = "pending", None
    elif result.is_error:
        state, receipt = "error", result.content
    else:
        state = "sent"
        structured = result.structured_content
        question_id = (
            structured.get("question_id") if isinstance(structured, dict) else None
        )
        receipt = (
            f"question {question_id}"
            if isinstance(question_id, str)
            else f"{noun} sent"
        )
    header = Text(
        "ask → parent" if noun == "question" else f"{noun} → parent", style=theme.AGENT_MAIN
    )
    header.append(f" · {state}", style=_state_style(state))
    return render_agent_message(
        header,
        body=question,
        options=options,
        result=receipt,
        state="error" if state == "error" else state,
    )


def _control_handle(event: StreamEvent) -> str | None:
    result = event.tool_result
    structured = result.structured_content if result is not None else None
    value = structured.get("handle") if isinstance(structured, dict) else None
    if not isinstance(value, str) and event.tool_call is not None:
        value = event.tool_call.arguments.get("handle")
    return value if isinstance(value, str) else None


def _agent_status_row(
    child: Mapping[str, Any], identities: AgentIdentityIndex
) -> str | None:
    handle = child.get("handle")
    if not isinstance(handle, str):
        return None
    identity = identities.resolve(handle)
    fields = [identity.label]
    for value in (
        child.get("agent_type") or identity.agent_type,
        child.get("model") or "default" if "model" in child else identity.model,
        child.get("state"),
    ):
        if isinstance(value, str) and value:
            fields.append(value)
    row = " · ".join(fields)
    reason = child.get("reason")
    if (error := read_terminal_error(child.get("terminal_error"))) is not None:
        reason = error["message"]
    if child.get("suspension_reason") == "provider_unavailable":
        reason = _provider_retry_text(child)
    if isinstance(reason, str) and reason:
        row = f"{row} — {reason}"
    if isinstance(update := child.get("latest_update"), str):
        row += f"\n  latest update: {update}"
    final_result = child.get("final_result")
    if isinstance(final_result, str) and final_result.strip() and final_result != reason:
        line = final_result.strip().split("\n", 1)[0]
        if len(line) > MAX_RESULT:
            line = line[: MAX_RESULT - 3] + "..."
        row += f"\n  result: {line}"
    handoff_path = child.get("handoff_path")
    if child.get("state") == "turn_limit" and isinstance(handoff_path, str):
        row += f"\n  handoff: {handoff_path}"
    account = project_account_status(child.get("account_status"))
    if account is not None and account["held"]:
        row += "\n  " + account_status_text(account)
    follow_ups = child.get("follow_ups")
    counts = follow_ups.get("counts") if isinstance(follow_ups, Mapping) else None
    if isinstance(counts, Mapping) and (parts := [
        f"{count} {state}"
        for state, count in counts.items()
        if isinstance(state, str) and type(count) is int
    ]):
        row += "\n  follow-ups: " + " · ".join(parts)
    sandbox = child.get("sandbox")
    if isinstance(sandbox, Mapping) and isinstance(state := sandbox.get("state"), str) and (
        state != "on" or sandbox.get("reason") or sandbox.get("denials")
    ):  # a plain `on` with no denials says nothing new
        sandbox_reason = sandbox.get("reason")
        row += "\n  sandbox: " + describe_sandbox(
            state, sandbox_reason if isinstance(sandbox_reason, str) else None, sandbox.get("denials")
        )
    return row


def _render_agent_status(
    event: StreamEvent,
    running: bool,
    identities: AgentIdentityIndex,
) -> Panel | None:
    result = event.tool_result
    structured = result.structured_content if result is not None else None
    children = structured.get("children") if isinstance(structured, dict) else None
    if running or not isinstance(children, list):
        # A code cell replays a finished nested call as its text summary only.
        state = (
            "running" if running or result is None
            else "error" if result.is_error
            else "canceled" if result.is_canceled
            else "completed"
        )
        handle = _control_handle(event)
        target = f" · {identities.resolve(handle).label}" if handle is not None else ""
        return render_agent_message(
            Text(f"agent_status{target} · {state}", style=_state_style(state)),
            result=result.content if state == "error" else None,
            state=state,
        )
    rows = [
        row
        for child in children
        if isinstance(child, Mapping)
        and (row := _agent_status_row(child, identities)) is not None
    ]
    noun = "child" if len(rows) == 1 else "children"
    header = Text(f"agent_status · {len(rows)} {noun}", style=theme.AGENT_MAIN)
    total = structured.get("total")
    pagination: list[str] = []
    if type(total) is int and total >= 0 and (
        structured.get("truncated") is True or total != len(rows)
    ):
        pagination.append(f"showing {len(rows)} of {total}")
    next_offset = structured.get("next_offset")
    if type(next_offset) is int and next_offset >= 0:
        pagination.append(f"next offset {next_offset}")
    finished_omitted = structured.get("finished_omitted")
    if type(finished_omitted) is int and finished_omitted > 0:
        pagination.append(f"{finished_omitted} finished omitted")
    accounts = structured.get("session_account_status")
    account_rows = [
        "session account: " + account_status_text(status)
        for value in accounts
        if (status := project_account_status(value)) is not None
    ] if isinstance(accounts, list) else []
    recent = structured.get("recent_terminal")
    recent_rows = [
        "  " + " · ".join(
            value for key in ("handle", "state", "finished_at", "description")
            if isinstance(value := child.get(key), str) and value
        )
        for child in recent
        if isinstance(child, Mapping)
    ] if isinstance(recent, list) else []
    if recent_rows:
        recent_rows.insert(0, "recent finished (newest first):")
    body_rows = (
        ([" · ".join(pagination)] if pagination else []) + account_rows + rows + recent_rows
    )
    body = "\n".join(body_rows) or "no children"
    return render_agent_message(header, body=body)


def _render_agent_output(
    event: StreamEvent,
    running: bool,
    identities: AgentIdentityIndex,
) -> Panel | None:
    handle = _control_handle(event)
    if handle is None:
        return None
    identity = identities.resolve(handle)
    result = event.tool_result
    if running or result is None:
        return render_agent_message(
            agent_header("output", "←", identity, state="reading")
        )
    structured = result.structured_content
    offset = structured.get("offset") if isinstance(structured, dict) else None
    total = structured.get("total") if isinstance(structured, dict) else None
    header = agent_header(
        "output", "←", identity, state="error" if result.is_error else None
    )
    if type(offset) is int and type(total) is int:
        next_offset = structured.get("next_offset")
        end = next_offset if type(next_offset) is int else total
        page = f"page {offset + 1}-{end} of {total}" if end > offset else f"page {offset} of {total}"
        header.append(f" · {page}", style=theme.NOTICE)
    return render_agent_message(
        header,
        body=result.content,
        state="error" if result.is_error else None,
    )


def _render_agent_cancel(
    event: StreamEvent,
    running: bool,
    identities: AgentIdentityIndex,
) -> Panel | Text | None:
    handle = _control_handle(event)
    if handle is None:
        return None
    identity = identities.resolve(handle)
    result = event.tool_result
    if running or result is None:
        outcome = "canceling"
    elif result.is_error:
        outcome = "error"
    else:
        structured = result.structured_content
        status = structured.get("status") if isinstance(structured, dict) else None
        outcome = {
            "cancellation_confirmed": "canceled",
            "already_finished": "already_finished",
        }.get(status, status if isinstance(status, str) else "canceled")
    header = agent_header("cancel", "→", identity, state=outcome)
    reason = event.tool_call.arguments.get("reason") if event.tool_call is not None else None
    if outcome in {"canceling", "canceled"} and reason in CHILD_CANCEL_TOOL_REASONS:
        header.append(f" · {reason.replace('_', ' ')}", style=theme.DIM)
    if result is not None and result.is_error:
        return render_agent_message(header, result=result.content, state="error")
    return Text.assemble(("⏺ ", theme.RECEIPT), header, no_wrap=True, overflow="ellipsis")


def render_agent_notification_message(
    event: StreamEvent,
    identity_index: AgentIdentityIndex | None,
    *,
    cards_for: Callable[[str], Sequence[_ToolUnit]] | None = None,
) -> RenderableType | None:
    """Render child notification kinds owned by the shared agent card.

    ``cards_for``: a child session path's agent cards in this transcript; see ``AgentCompletion``.
    """

    kind = event.data.get("kind", "agent_completion")
    identities = identity_index or AgentIdentityIndex()
    if kind == "child_question":
        return _render_child_question(event, identities)
    if kind == "child_idle":
        return _render_child_idle(event, identities)
    if kind == "child_hold":
        return _render_child_hold(event, identities)
    if kind == "child_stall":
        return _render_child_stall(event, identities)
    if kind == "agent_completion":
        return _render_child_completion(event, identities, cards_for)
    return None


def _provider_retry_text(data: Mapping[str, object]) -> str:
    next_at = data.get("next_retry_at")
    text = "suspended: provider unavailable"
    if data.get("retry_state") == "stopped":
        return f"{text}, retry stopped"
    if isinstance(next_at, str):
        text += f", retrying (next retry: {next_at})"
    return text


def _notification_identity(
    event: StreamEvent,
    identities: AgentIdentityIndex,
) -> AgentIdentity | None:
    handle = event.data.get("child_instance_id")
    description = event.data.get("agent_description")
    if not isinstance(description, str) and event.data.get("kind") not in {
        "child_question",
        "child_question_withdrawn",
    }:
        description = event.data.get("description")
    if not isinstance(handle, str):
        if isinstance(description, str) and description:
            return AgentIdentity(_identity_description(description), "")
        return None
    resolved = identities.resolve(handle)
    if event.data.get("kind", "agent_completion") == "agent_completion":
        resolved = replace(resolved, model=resolve_recorded_child_model(event.data).model or "default")
    if resolved.description == "child" and isinstance(description, str) and description:
        return AgentIdentity(
            _identity_description(description),
            resolved.short_handle,
            resolved.agent_type,
            resolved.model,
        )
    return resolved


def _unavailable_notification() -> Text:
    return Text("background agent notification unavailable", style=theme.ERROR)


def _notice_header(event: StreamEvent, verb: str, identity: AgentIdentity, state: str) -> Text:
    header = agent_header(verb, "←", identity, state=state, harness=bounded_child_harness(event.data.get("harness")))
    orphaned_from = event.data.get("orphaned_from")
    if isinstance(orphaned_from, str) and orphaned_from:
        header.append(f" · orphaned from {short_agent_handle(orphaned_from)}", style=theme.NOTICE)
    return header


def _render_child_question(
    event: StreamEvent,
    identities: AgentIdentityIndex,
) -> Panel | Text:
    identity = _notification_identity(event, identities)
    question = event.data.get("question")
    question_id = event.data.get("question_id")
    options = event.data.get("options", ())
    if (
        identity is None
        or not isinstance(question, str)
        or not isinstance(question_id, str)
        or not isinstance(options, (list, tuple))
        or any(not isinstance(option, str) for option in options)
    ):
        return _unavailable_notification()
    return render_agent_message(
        _notice_header(event, "ask", identity, "pending"),
        body=question,
        options=options,
        state="pending",
    )


def _render_child_idle(
    event: StreamEvent,
    identities: AgentIdentityIndex,
) -> Panel | Text:
    identity = _notification_identity(event, identities)
    report = event.data.get("text")
    if identity is None or not isinstance(report, str):
        return _unavailable_notification()
    for note_kind in CHILD_NOTE_KINDS:
        prefix = child_note_prefix(str(event.data.get("child_instance_id")), note_kind)
        if report.startswith(prefix):
            return render_agent_message(
                _notice_header(event, note_kind, identity, "running"),
                body=report.removeprefix(prefix),
                state="running",
            )
    stalled = child_stalled_prefix(str(event.data.get("child_instance_id")))
    if report.startswith(stalled):
        # a stalled idle child owns no wake source; it waits for the parent
        return render_agent_message(
            _notice_header(event, "idle", identity, "stalled"),
            body=report.removeprefix(stalled),
            result="owns no wake source; will not wake by itself",
            state="stalled",
        )
    return render_agent_message(
        _notice_header(event, "idle", identity, "idle"),
        body=report,
        state="idle",
    )


def _render_child_hold(
    event: StreamEvent,
    identities: AgentIdentityIndex,
) -> Panel | Text:
    switch = event.data.get("provider_switch")
    switch = switch if isinstance(switch, Mapping) else {}
    to_model = switch.get("to_model")
    if switch.get("state") == "switched" and isinstance(to_model, str):
        # later cards for this child show the model it switched to
        identities.observe_item({**event.data, "model": to_model})
    identity = _notification_identity(event, identities)
    reason = event.data.get("reason")
    until = event.data.get("until")
    report = event.data.get("text")
    if identity is None or not all(
        isinstance(value, str) for value in (reason, until, report)
    ):
        return _unavailable_notification()
    if switch.get("state") == "switched":
        return render_agent_message(
            _notice_header(event, "switch", identity, "switched"),
            body=report,
            result=f"{switch.get('from_model')} → {to_model}",
            state="switched",
        )
    if switch.get("state") == "moved":
        return render_agent_message(
            _notice_header(event, "move", identity, "moved"),
            body=report,
            result=f"{switch.get('from_account')} → {switch.get('to_account')}",
            state="moved",
        )
    result = f"{reason.replace('_', ' ')} until {until}"
    if switch:
        not_switched = switch.get("reason")
        known = isinstance(not_switched, str) and not_switched in STORED_SWITCH_REASONS
        result += f"; no switch: {not_switched.replace('_', ' ') if known else 'unknown'}"
    return render_agent_message(
        _notice_header(event, "hold", identity, "held"),
        body=report,
        result=result,
        state="held",
    )


def _render_child_stall(
    event: StreamEvent,
    identities: AgentIdentityIndex,
) -> Panel | Text:
    identity = _notification_identity(event, identities)
    report = event.data.get("text")
    stalled = event.data.get("stalled_seconds")
    if identity is None or not isinstance(report, str) or type(stalled) is not int:
        return _unavailable_notification()
    return render_agent_message(
        _notice_header(event, "stall", identity, "stalled"),
        body=report,
        result=f"no progress for {stalled // 60}m",
        state="stalled",
    )


def _notification_stats(data: Mapping[str, Any]) -> list[str]:
    stats = data.get("stats")
    if not isinstance(stats, Mapping):
        return []
    parts: list[str] = []
    # The same fields, order, and format as the agent row: "2 turns · 1m01s".
    turns = stats.get("turns_used")
    if type(turns) is int and turns >= 0:
        noun = "turn" if turns == 1 else "turns"
        parts.append(f"{turns} {noun}")
    elapsed = stats.get("elapsed")
    if type(elapsed) in {int, float} and elapsed >= 0:
        parts.append(format_elapsed(float(elapsed)))
    return parts


def _completion_state(data: Mapping[str, Any]) -> tuple[str, bool]:
    status = data.get("status")
    if not isinstance(status, str):
        raise TypeError
    state = "turn_limit" if status == "turn_limit" else terminal_state(status=status)
    stats = data.get("stats")
    if not isinstance(stats, Mapping) or not ({"error", "canceled"} & stats.keys()):
        return state, False
    error = stats.get("error")
    canceled = stats.get("canceled")
    conflict = (
        type(error) is not bool
        or type(canceled) is not bool
        or (error and canceled)
        or error != (state == "failed")
        or canceled != (state == "canceled")
    )
    return ("failed" if conflict else state), conflict


class AgentCompletion:
    """A completed child's notice whose result shows once in the transcript.

    While one of the child's resident agent cards shows the result in full at the
    render width, this is a one-line receipt; otherwise it is the full box. The
    cards are looked up at each render, and ``revision`` follows them, so a tail
    update, a fold, a resize, or a dropped card repaints it.
    """

    def __init__(self, line: Text, box: Panel, result: str, cards: Callable[[], Sequence[_ToolUnit]]) -> None:
        self._line = line
        self._box = box
        self._result = result
        self._cards = cards

    @property
    def revision(self) -> int:
        return hash(tuple((id(unit), unit.revision) for unit in self._cards()))

    def __deepcopy__(self, memo: dict[int, Any]) -> AgentCompletion:
        # The search worker renders a copy off the event loop: look the cards up now.
        units = copy.deepcopy(tuple(self._cards()), memo)
        return AgentCompletion(copy.deepcopy(self._line, memo), copy.deepcopy(self._box, memo), self._result, lambda: units)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        shown = any(unit.card.shows_in_full(self._result, options.max_width) for unit in self._cards())
        yield self._line if shown else self._box


def _render_child_completion(
    event: StreamEvent,
    identities: AgentIdentityIndex,
    cards_for: Callable[[str], Sequence[_ToolUnit]] | None,
) -> RenderableType:
    try:
        identity = _notification_identity(event, identities)
        if identity is None:
            return _unavailable_notification()
        state, state_conflict = _completion_state(event.data)
    except (TypeError, ValueError):
        return _unavailable_notification()
    header = _notice_header(event, "complete", identity, state)
    for stat in _notification_stats(event.data):
        header.append(f" · {stat}", style=theme.NOTICE)
    line = Text.assemble(("⏺ ", theme.RECEIPT), header, no_wrap=True, overflow="ellipsis")
    verdict = event.data.get("verdict")
    summary = event.data.get("summary")
    text = event.data.get("text")
    if isinstance(text, str) and has_agent_receipt_suffix(text):
        text = text.rsplit(" · ", 5)[0]
    header.append(f"\nmodel: {identity.model}", style=theme.NOTICE)
    if state in {"failed", "canceled"}:
        error = read_terminal_error(event.data.get("terminal_error"))
        reason = "conflicting completion state" if state_conflict else error["message"] if error else text
        if isinstance(reason, str):
            reason, stopped = split_killed_task_notice(reason)
            reason = "; ".join(part for part in (reason, stopped) if part)
        body = f"reason: {reason}" if isinstance(reason, str) and reason else None
    else:
        lines: list[str] = []
        if isinstance(verdict, str) and verdict:
            lines.append(f"verdict: {verdict}")
        if isinstance(summary, str) and summary:
            lines.append(f"summary: {summary}")
        elif isinstance(text, str) and text:
            lines.append(text)
        handoff_path = event.data.get("handoff_path")
        if state == "turn_limit" and isinstance(handoff_path, str):
            lines.append(f"handoff: {handoff_path}")
        body = "\n".join(lines) or None
    note = None
    handle = event.data.get("child_instance_id")
    if body and isinstance(handle, str) and event.data.get("report_status"):
        truncation = finish_report_truncation_note(handle)
        if body.endswith(truncation):
            # The agent_output pointer is for the model; the user sees the child view.
            body = body.removesuffix(truncation).rstrip()
            note = "[truncated]"
    box = render_agent_message(header, body=body, result=note, state=state)
    result = summary if isinstance(summary, str) and summary else text
    path = event.data.get("child_session_path")
    if (
        cards_for and isinstance(path, str) and path
        and state == "completed" and not verdict and isinstance(result, str) and result
    ):
        return AgentCompletion(line, box, result, lambda: cards_for(path))
    return box


def render_agent_message(
    header: RenderableType,
    *,
    body: str | None = None,
    options: Iterable[str] = (),
    result: str | None = None,
    state: str | None = None,
) -> Panel:
    """Render one bounded, wrapping agent communication card."""

    content: list[RenderableType] = [header]
    if body is not None:
        content.append(_message_body(body))
    option_lines = [f"{index}. {option}" for index, option in enumerate(options, 1)]
    if option_lines:
        content.append(_message_body("\n".join(option_lines)))
    if result is not None:
        style = theme.ERROR if state == "error" else theme.NOTICE
        content.append(safe_text(result, style=style, wrap=True))
    # Group keeps wrapping enabled for bodies; tool_panel's Text fast path is no-wrap.
    return tool_panel(
        ToolCall("agent-message", "agent_message", {}),
        Group(*content[1:]) if len(content) > 1 else None,
        header=content[0],
    )


def _message_body(body: str) -> Text:
    scan = scan_tool_output(body)
    if scan.truncated and len(body.encode("utf-8")) <= MAX_TOOL_SCAN_BYTES:
        total_lines = body.count("\n") + (0 if body.endswith("\n") else 1)
        scan = scan._replace(total_lines=total_lines)
    if scan.truncated or scan.total_lines is None or scan.total_lines > MAX_CARD_LINES:
        return render_tool_output(scan)
    return safe_text(body, style=theme.BODY, wrap=True)


def account_failover_row(data: Mapping[str, Any], identity_index: AgentIdentityIndex | None) -> Text:
    """One compact line: ``worker switched anthropic:work -> codex:work2 (usage limit) · gpt-6.2-sol``.

    A root session's own switch names no child: ``session switched ...``.
    """
    handle, target = data.get("agent_instance_id"), data.get("to_account")
    if (handle is not None and not isinstance(handle, str)) or not isinstance(target, str):
        return Text("account switch unavailable", style=theme.ERROR)
    label = "session" if handle is None else (identity_index or AgentIdentityIndex()).resolve(handle).label
    source = data.get("from_account") if isinstance(data.get("from_account"), str) else "its account"
    cause = str(data.get("cause", "")).replace("_", " ")
    model = data.get("to_model") if data.get("to_model") != data.get("from_model") else None
    line = f"{label} switched {source} -> {target} ({cause})" + (f" · {model}" if model else "")
    return Text(strip_terminal_controls(line), style=theme.NOTICE, overflow="ellipsis", no_wrap=True)
