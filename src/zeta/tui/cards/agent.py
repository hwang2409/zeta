"""Agent tool card presentation and state."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from rich import box
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.panel import Panel
from rich.segment import Segment
from rich.text import Text

from ...agent.child_stream import live_child_text
from ...agent.conversation_channel import has_follow_up_loop
from ...agent.explicit_finish import format_idle_resource_usage, idle_resource_usage
from ...agent.pending_delivery import FollowUpQueued, send_to_run
from ...agent.receipt import (
    finish_report_truncation_note,
    has_agent_receipt_suffix,
    split_killed_task_notice,
    terminal_state,
)
from ...core.agent_progress import live_agent_lifecycle
from ...core.checkpoints import ConversationIntegrityError
from ...core.child_lifecycle import resolve_recorded_child_model
from ...core.child_runs import (
    NONTERMINAL_AGENT_STATES,
    child_run_rows,
    progress_age,
    project_child_worktree,
)
from ...core.process.os_sandbox import describe_sandbox
from ...protocol.types import (
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    ToolCall,
    bounded_child_harness,
)
from ...watch.ledger import WATCH_STATUS_HINTS
from ...watch.polling import RateLimited
from ...watch.reader import list_watches
from .. import theme
from ..hyperlinks import linked_lines
from .agent_sync import (
    AgentTranscriptSource,
    AgentTranscriptTreeSnapshot,
)
from .base import strip_terminal_controls
from .markdown import render_markdown
from .shared import format_elapsed, hard_wrap_by_cells
from .tasks_panel import format_runtime

if TYPE_CHECKING:
    from .agent_message import AgentIdentityIndex

AGENT_TOOL_NAME = "agent"
MAX_ARGUMENTS = 140
MAX_RESULT = 180
MAX_WORKTREE_LINE = 256
MAX_TAIL_LINES = 20
MAX_RECEIPT_LINES = 8
MAX_RECEIPT_DESCRIPTION = 60
STALE_PROGRESS_SECONDS = 15.0
_TURN_RE = re.compile(r"\bturn\s+(\d+)\b", re.IGNORECASE)
_TRAILING_TURN_RE = re.compile(r"\bturn\s*\Z", re.IGNORECASE)
_LEADING_TURN_NUMBER_RE = re.compile(r"\A\s*(\d+)\b")


class _Receipt:
    def __init__(
        self,
        header: Text,
        answer: str,
        note: str = "",
        footer: str = "",
        worktree_line: str | None = None,
    ) -> None:
        self.header = header
        self._answer = answer
        self._note = note
        self._footer = footer
        self._worktree_line = worktree_line

    @property
    def plain(self) -> str:
        prefix = f"{self.header.plain}\n{self._worktree_line}" if self._worktree_line else self.header.plain
        return f"{prefix} · {self._answer}"

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield self.header
        if self._worktree_line:
            yield Text(self._worktree_line, style=theme.RECEIPT, no_wrap=True, overflow="ellipsis")
        answer = self._answer.removesuffix(self._note).rstrip() if self._note else self._answer
        lines = console.render_lines(render_markdown(answer), options, pad=False)
        if len(lines) > MAX_RECEIPT_LINES:
            # The child view keeps the whole report; the parent shows its head.
            omitted = len(lines) - MAX_RECEIPT_LINES + 1
            lines = lines[: MAX_RECEIPT_LINES - 1]
            lines.append([Segment(f"… +{omitted} lines", console.get_style(theme.AFFORDANCE))])
        for line in lines:
            yield from line
            yield Segment.line()
        if self._note:
            # The note's agent_output pointer is for the model; the user sees the child view.
            yield Text()
            yield Text("[truncated]", style=theme.NOTICE)
        if self._footer:
            yield Text(self._footer, style=theme.RECEIPT)


class _TailLine(str):
    wrap: bool

    def __new__(cls, text: str, wrap: bool = False) -> Self:
        line = super().__new__(cls, text)
        line.wrap = wrap
        return line


class _BoundedTail:
    def __init__(self, lines: Sequence[_TailLine]) -> None:
        self._lines = lines

    @property
    def plain(self) -> str:
        return "\n".join(self._lines)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        del console
        projected: list[Text] = []
        for line in self._lines:
            value = str(line)
            folded = hard_wrap_by_cells(value, options.max_width) if line.wrap else (value,)
            projected.extend(linked_lines(value, folded, theme.BODY))
        omitted = (
            len(projected) - MAX_TAIL_LINES + 1
            if len(projected) > MAX_TAIL_LINES
            else 0
        )
        if omitted:
            projected = [
                Text(f"… +{omitted} lines", style=theme.BODY, overflow="ellipsis", no_wrap=True),
                *projected[-(MAX_TAIL_LINES - 1) :],
            ]
        yield from projected


def _trim_tail(lines: list[_TailLine], limit: int) -> list[_TailLine]:
    if len(lines) <= limit:
        return lines
    previous = re.fullmatch(r"… \+(\d+) lines", lines[0])
    omitted = len(lines) - limit + (0 if previous else 1)
    if previous is not None:
        omitted += int(previous.group(1))
    retained = lines[-(limit - 1) :] if limit > 1 else []
    return [_TailLine(f"… +{omitted} lines"), *retained]


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)] + "..."


def _readable_argument(value: Any) -> str:
    if isinstance(value, dict):
        pairs = " ".join(
            f"{key}={_readable_argument(nested)}"
            for key, nested in sorted(value.items(), key=lambda item: str(item[0]))
        )
        return "{" + pairs + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_readable_argument(item) for item in value) + "]"
    return str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def _arguments(arguments: dict[str, Any]) -> str:
    parts = [
        f"{key}={_readable_argument(arguments[key])}" for key in sorted(arguments)
    ]
    return _truncate(" ".join(parts), MAX_ARGUMENTS)


def _read_lifecycle(path: str) -> dict[str, Any]:
    if not path:
        return {}
    lifecycle_path = Path(path) / "agent_lifecycle.json"
    resident = live_agent_lifecycle(lifecycle_path)
    return resident if resident is not None else {}


def _switched_from(lifecycle: dict[str, Any] | None) -> str | None:
    """The child's last account move or model switch, from its lifecycle record."""
    record = lifecycle.get("provider_switch") if lifecycle else None
    if type(record) is not dict:
        return None
    reason = record.get("reason")
    cause = f" ({reason.replace('_', ' ')})" if isinstance(reason, str) and reason != "recovered" else ""
    source, target = record.get("from_account"), record.get("to_account")
    if record.get("state") == "moved" and isinstance(source, str) and isinstance(target, str):
        return strip_terminal_controls(f"moved {source} -> {target}{cause}")
    if record.get("state") in ("switched", "recovered") and isinstance(model := record.get("from_model"), str):
        return strip_terminal_controls(f"switched from {model}{cause}")
    return None


def format_child_worktree_line(lifecycle: Mapping[str, Any] | None) -> str | None:
    """Format one bounded worktree line from a child's own lifecycle record."""
    wt = project_child_worktree(lifecycle)
    if wt is None:
        return None
    parts = [f"worktree: {strip_terminal_controls(wt['branch'])}"]
    base = strip_terminal_controls(wt["base"]) if wt.get("base") else ""
    base_sha = strip_terminal_controls(wt["base_sha"][:12]) if wt.get("base_sha") else ""
    if base and base_sha:
        parts.append(f"base {base}@{base_sha}")
    elif base:
        parts.append(f"base {base}")
    elif base_sha:
        parts.append(f"base {base_sha}")
    if state := wt.get("state"):
        parts.append(strip_terminal_controls(state))
    parts.append(strip_terminal_controls(wt["path"]))
    return _truncate(" · ".join(parts), MAX_WORKTREE_LINE)


def _receipt_status(
    structured_status: object,
    lifecycle: dict[str, Any] | None,
    *,
    error: bool,
    canceled: bool,
) -> str:
    if structured_status == "running":
        # Without the live lifecycle, the stored start result only proves the child started.
        lifecycle_state = lifecycle.get("state") if lifecycle else None
        return lifecycle_state if type(lifecycle_state) is str and lifecycle_state else "started"
    return terminal_state(
        error=error,
        canceled=canceled,
        status=(
            structured_status
            if structured_status in {"completed", "error", "canceled"}
            else None
        ),
    )


def _project_tool_result(
    name: str,
    arguments: dict[str, Any],
    result: dict[str, Any],
    identities: AgentIdentityIndex,
) -> tuple[tuple[_TailLine, ...], Path | None]:
    """Project one paired tool result and return its recursive child path."""

    from .agent_message import agent_send_tail_lines

    result_data = result.get("structured_content")
    if name.casefold() == AGENT_TOOL_NAME and isinstance(result_data, dict):
        identity = dict(result_data)
        identity.setdefault("description", arguments.get("description"))
        identity.setdefault("agent_type", arguments.get("agent_type"))
        identity.setdefault("model", arguments.get("model"))
        identities.observe_item(identity)
    if name.casefold() == "agent_send":
        send_lines = agent_send_tail_lines(arguments, result, identities)
        lines = tuple(_TailLine(line, wrap=True) for line in send_lines or ())
    else:
        exit_code = (
            result_data.get("exit_code") if isinstance(result_data, dict) else None
        )
        if type(exit_code) is int:
            status = f"exit {exit_code}"
        elif result.get("is_error") is True:
            status = "failed"
        else:
            status = "done"
        lines = (_TailLine(f"{name}: {status}"),)
    child_path = (
        result_data.get("child_session_path")
        if isinstance(result_data, dict)
        else None
    )
    return lines, Path(child_path) if isinstance(child_path, str) and child_path else None


class AgentCard:
    """Own one agent card's rendering state, including its bounded tail."""

    def __init__(self, call: ToolCall) -> None:
        self.call = call
        self._supported = call.name.casefold() == "agent"
        self._output: list[str] = []
        self._finished = False
        self._started_at = time.monotonic()
        self._turns = 0
        self._pending_turn = False
        self._child_session_path = ""
        self._expanded = True
        self._failed = False
        self._receipt: Text | _Receipt | None = None
        self._depth = 1
        self._tail: tuple[_TailLine, ...] = ()
        self._tail_loaded = False
        self._transcript_source: AgentTranscriptSource | None = None
        self._final_tail_pending = False
        self._lifecycle_projection: dict[str, Any] = {}

    @property
    def supported(self) -> bool:
        return self._supported

    @property
    def expanded(self) -> bool:
        return self._expanded

    @property
    def foldable(self) -> bool:
        """A failed or canceled agent stays open: its reason is the result."""
        return self._supported and not self._failed

    @property
    def active(self) -> bool:
        return self._supported and not self._finished

    @classmethod
    def _description(cls, call: ToolCall) -> str:
        description = call.arguments.get("description")
        return str(description) if description is not None else call.name

    @classmethod
    def _agent_type(cls, call: ToolCall) -> str:
        value = call.arguments.get("agent_type") or call.arguments.get("preset")
        return value if isinstance(value, str) and value else ""

    @classmethod
    def _model(cls, call: ToolCall) -> str:
        value = call.arguments.get("model")
        return value if isinstance(value, str) and value else ""

    @staticmethod
    def _short_handle(handle: object) -> str:
        if not isinstance(handle, str):
            return ""
        separator = handle.find(":")
        return handle[separator:] if separator >= 0 else handle

    @classmethod
    def _turns_from_content(cls, content: str) -> int:
        # Progress lines name the turn in progress; the turns used are the ones before it.
        turns = [int(match.group(1)) for match in _TURN_RE.finditer(content)]
        return max(max(turns, default=1) - 1, 0)

    def _update_turns(self, text: str) -> None:
        turns = self._turns_from_content(text)
        if self._pending_turn:
            match = _LEADING_TURN_NUMBER_RE.match(text)
            if match is not None:
                turns = max(turns, max(int(match.group(1)) - 1, 0))
        self._turns = max(self._turns, turns)
        stripped = text.rstrip()
        if stripped:
            self._pending_turn = (
                stripped[-4:].lower() == "turn"
                and _TRAILING_TURN_RE.search(stripped[-5:]) is not None
            )

    @classmethod
    def _step(cls, content: str) -> str:
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        if not lines:
            return "thinking"
        line = lines[-1]
        line = re.sub(r"^↳\s+(?:\[stdout\]|\[stderr\])\s+", "", line)
        line = re.sub(r"^.*?:\s+turn\s+\d+:\s+", "", line, flags=re.IGNORECASE)
        line = re.sub(r"^turn\s+\d+:\s+", "", line, flags=re.IGNORECASE)
        return _truncate(line, MAX_RESULT)

    @classmethod
    def _header(
        cls,
        call: ToolCall,
        *,
        elapsed_seconds: float,
        turns_used: int,
        depth: int = 1,
        switched_from: str | None = None,
        harness: str | None = None,
    ) -> Text:
        agent_type = cls._agent_type(call)
        description = cls._description(call)
        fields = [f"{description} ({harness})" if harness else description]
        if agent_type:
            fields.insert(0, agent_type)
        if turns_used > 0:
            fields.append(_count(turns_used, "turn"))
        fields.append(format_elapsed(elapsed_seconds))
        if depth > 1:
            fields.append(f"depth {depth}")
        model = cls._model(call)
        if model:
            fields.append(model)
        if switched_from:
            fields.append(switched_from)
        fields.append("running")
        return Text(
            " · ".join(fields),
            style=theme.COMMAND,
            no_wrap=True,
            overflow="ellipsis",
        )

    @classmethod
    def render_progress(
        cls,
        call: ToolCall,
        content: str,
        *,
        elapsed_seconds: float = 0.0,
        turns_used: int | None = None,
        depth: int = 1,
        current_step: str | None = None,
        switched_from: str | None = None,
        harness: str | None = None,
        worktree_line: str | None = None,
    ) -> Panel | None:
        if call.name.casefold() != "agent":
            return None
        turns = cls._turns_from_content(content) if turns_used is None else turns_used
        step = cls._step(content) if current_step is None else strip_terminal_controls(current_step)
        body = Text(step, style=theme.BODY, no_wrap=True, overflow="ellipsis")
        rows: list[RenderableType] = [
            cls._header(
                call,
                elapsed_seconds=elapsed_seconds,
                turns_used=turns,
                depth=depth,
                switched_from=switched_from,
                harness=harness,
            ),
        ]
        if worktree_line:
            rows.append(Text(worktree_line, style=theme.RECEIPT, no_wrap=True, overflow="ellipsis"))
        rows.append(body)
        return Panel(
            Group(*rows),
            box=box.MINIMAL if theme.AGENT_BG else box.ROUNDED,
            border_style=theme.CARD_BORDER,
            style=theme.AGENT_BG,
            padding=(0, 1),
            expand=True,
        )

    @classmethod
    def _tail_lines(
        cls,
        tree: AgentTranscriptTreeSnapshot,
        path: Path,
        limit: int,
        seen: set[Path] | None = None,
        identities: AgentIdentityIndex | None = None,
    ) -> list[_TailLine]:
        """Project a bounded recursive card tail from immutable snapshots."""

        from .agent_message import (
            AgentIdentityIndex,
            _provider_retry_text,
            agent_send_tail_lines,
        )

        seen = set() if seen is None else seen
        identities = identities or AgentIdentityIndex()
        if path in seen or limit < 1:
            return []
        seen.add(path)
        snapshot = tree.transcript(path)
        if snapshot is None:
            return []
        if snapshot.unavailable_reason is not None:
            return [_TailLine(snapshot.unavailable_reason)]

        lines: list[_TailLine] = []
        tool_calls: dict[str, tuple[str, dict[str, Any]]] = {}
        for _entry_id, message in snapshot.messages:
            role = message.get("role", "message")
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if (
                    block_type == "text"
                    and role != "tool_result"
                    and isinstance(block.get("text"), str)
                ):
                    lines.extend(
                        _TailLine(f"{role}: {text_line}")
                        for text_line in block["text"].splitlines()
                        if text_line.strip()
                    )
                elif block_type == "tool_use" and isinstance(
                    block.get("tool_call"), dict
                ):
                    tool_call = block["tool_call"]
                    name = tool_call.get("name", "tool")
                    arguments = tool_call.get("arguments", {})
                    if isinstance(name, str) and isinstance(arguments, dict):
                        call_id = tool_call.get("id")
                        if isinstance(call_id, str):
                            tool_calls[call_id] = (name, arguments)
                        if name.casefold() != "agent_send":
                            lines.append(
                                _TailLine(f"tool: {name} {_arguments(arguments)}")
                            )
            tool_result = message.get("tool_result")
            if isinstance(tool_result, dict):
                call_id = tool_result.get("tool_call_id")
                call_details = (
                    tool_calls.pop(call_id, None) if isinstance(call_id, str) else None
                )
                name, arguments = call_details or ("tool", {})
                projected, nested_path = _project_tool_result(
                    name, arguments, tool_result, identities
                )
                lines.extend(projected)
                if nested_path is not None:
                    structured = tool_result.get("structured_content")
                    if isinstance(structured, dict) and (handle := structured.get("child_instance_id")):
                        for lifecycle in tree.lifecycles:
                            if lifecycle.get("handle") == handle and lifecycle.get("suspension_reason") == "provider_unavailable":
                                lines.append(_TailLine(f"  {_provider_retry_text(lifecycle)}", wrap=True))
                                break
                    nested_tail = cls._tail_lines(
                        tree,
                        nested_path,
                        limit,
                        seen,
                        identities,
                    )
                    lines.extend(
                        _TailLine(f"  {line}", line.wrap) for line in nested_tail
                    )
            lines = _trim_tail(lines, limit)
        for name, arguments in tool_calls.values():
            if name.casefold() != "agent_send":
                continue
            send_lines = agent_send_tail_lines(arguments, None, identities)
            if send_lines is not None:
                lines.extend(_TailLine(line, wrap=True) for line in send_lines)
        return _trim_tail(lines, limit)

    @staticmethod
    def _expanded_panel(
        header: Text, tail: Sequence[_TailLine], *, current_step: str | None = None
    ) -> Panel:
        body: RenderableType = (
            _BoundedTail(tail)
            if tail
            else Text("child transcript unavailable", style=theme.DIM)
        )
        if current_step is not None:
            step = Text(
                strip_terminal_controls(current_step), style=theme.BODY, no_wrap=True, overflow="ellipsis"
            )
            body = Group(step, body)
        return Panel(
            Group(header, body),
            box=box.MINIMAL if theme.AGENT_BG else box.ROUNDED,
            border_style=theme.CARD_BORDER,
            style=theme.AGENT_BG,
            padding=(0, 1),
            expand=True,
        )

    @classmethod
    def render_expanded(
        cls,
        call: ToolCall,
        *,
        elapsed_seconds: float,
        turns_used: int,
        child_session_path: str,
        limit: int = MAX_TAIL_LINES,
        depth: int = 1,
    ) -> Panel | None:
        if call.name.casefold() != "agent":
            return None
        tail: list[_TailLine] = []
        if child_session_path:
            source = AgentTranscriptSource(Path(child_session_path))
            try:
                snapshot = source.refresh(recursive=True)
                tail = cls._tail_lines(snapshot, snapshot.root, limit)
                root_lifecycle = snapshot.lifecycles[0] if snapshot.lifecycles else {}
                if wt_line := format_child_worktree_line(root_lifecycle):
                    tail = [_TailLine(wt_line), *tail]
            except (ConversationIntegrityError, OSError, ValueError):
                pass
            finally:
                source.close()
        return cls._expanded_panel(
            cls._header(
                call, elapsed_seconds=elapsed_seconds, turns_used=turns_used, depth=depth
            ),
            tail,
        )

    @classmethod
    def render_receipt(
        cls,
        event: StreamEvent,
        *,
        elapsed_seconds: float | None = None,
        turns_used: int | None = None,
        depth: int | None = None,
        lifecycle: dict[str, Any] | None = None,
    ) -> Text | _Receipt | None:
        call = event.tool_call
        result = event.tool_result
        if call is None or result is None or call.name.casefold() != "agent":
            return None
        structured = result.structured_content or {}
        child_path = structured.get("child_session_path")
        structured_status = structured.get("status")
        lifecycle = lifecycle or result.lifecycle_projection or _read_lifecycle(
            child_path if type(child_path) is str else ""
        )
        canonical_receipt = has_agent_receipt_suffix(result.content)
        receipt_parts = result.content.rsplit(" · ", 5) if canonical_receipt else []
        receipt_answer = receipt_parts[0] if canonical_receipt else result.content
        # The receipt's stats are the ones the completion notification carries, so the
        # row and the completion card show one duration; the later lifecycle write differs.
        receipt_elapsed = receipt_parts[2].removesuffix("s") if canonical_receipt else ""
        if re.fullmatch(r"\d+(?:\.\d+)?", receipt_elapsed) and float(receipt_elapsed) > 0:
            elapsed_seconds = float(receipt_elapsed)
        elif lifecycle:
            lifecycle_elapsed = lifecycle.get("elapsed")
            if type(lifecycle_elapsed) in {int, float} and lifecycle_elapsed > 0:
                elapsed_seconds = float(lifecycle_elapsed)
        elapsed = elapsed_seconds
        if elapsed is None:
            value = event.data.get("elapsed_seconds")
            if isinstance(value, (int, float)) and value > 0:
                elapsed = float(value)
            else:
                value = event.data.get("elapsed_ms")
                elapsed = (
                    float(value) / 1000
                    if isinstance(value, (int, float)) and value > 0
                    else None
                )
        turns = turns_used
        event_depth = event.data.get("depth")
        display_depth = 1
        if depth is not None:
            display_depth = depth
        elif type(event_depth) is int and event_depth >= 1:
            display_depth = event_depth
        if turns is None and result.structured_content is not None:
            value = result.structured_content.get("turns_used")
            turns = value if type(value) is int and value >= 0 else 0
        if result.structured_content is not None:
            value = result.structured_content.get("depth")
            if (
                depth is None
                and not (type(event_depth) is int and event_depth >= 1)
                and type(value) is int
                and value >= 1
            ):
                display_depth = value
        turns = turns or 0
        receipt_status = _receipt_status(
            structured_status,
            lifecycle,
            error=result.is_error,
            canceled=result.is_canceled,
        )
        tool_calls = lifecycle.get("tool_calls") if lifecycle else None
        if type(tool_calls) is not int or tool_calls < 0:
            tool_calls_match = (
                re.fullmatch(r"(\d+) tool calls?", receipt_parts[3]) if canonical_receipt else None
            )
            tool_calls = int(tool_calls_match[1]) if tool_calls_match else None
        agent_type = cls._agent_type(call) or structured.get("agent_type")
        description = Text(str(structured.get("description", cls._description(call))))
        description.truncate(MAX_RECEIPT_DESCRIPTION, overflow="ellipsis")
        lead = [description.plain]
        if isinstance(agent_type, str) and agent_type:
            lead.insert(0, agent_type)
        handle = cls._short_handle(structured.get("child_instance_id"))
        if handle:
            lead[-1] += f" {handle}"
        if harness := bounded_child_harness(lifecycle.get("harness") if lifecycle else None):
            lead[-1] += f" ({harness})"
        lead.append(receipt_status)
        details = [] if receipt_status == "started" else [_count(turns, "turn")]
        if elapsed is not None and elapsed > 0:
            details.append(format_elapsed(elapsed))
        if display_depth > 1:
            details.append(f"depth {display_depth}")
        if tool_calls is not None:
            details.append(_count(tool_calls, "tool call"))
        model = structured.get("model", cls._model(call))
        if isinstance(model, str) and model:
            details.append(model)
        if switched := _switched_from(lifecycle):
            details.append(switched)
        header = Text.assemble(
            (" · ".join(lead), theme.ERROR if receipt_status == "failed" else theme.BODY),
            ("".join(f" · {detail}" for detail in details), theme.RECEIPT),
            no_wrap=True,
            overflow="ellipsis",
        )
        worktree_line = format_child_worktree_line(lifecycle)
        if isinstance(sandbox := structured.get("sandbox"), dict) and isinstance(sandbox.get("state"), str):
            reason = sandbox.get("reason")
            sandbox_line = strip_terminal_controls(
                "child sandbox: "
                + describe_sandbox(sandbox["state"], reason if isinstance(reason, str) else None, sandbox.get("denials"))
            )
            worktree_line = f"{worktree_line}\n{sandbox_line}" if worktree_line else sandbox_line
        if structured_status == "running":
            # The start text is the model's handoff; the live card shows the child instead.
            if worktree_line:
                header.append(f"\n{worktree_line}", style=theme.RECEIPT)
            return header
        receipt_answer, stopped = split_killed_task_notice(receipt_answer)
        if receipt_status == "canceled":
            # The child view keeps the full text; the parent shows one line.
            if worktree_line:
                header.append(f"\n{worktree_line}", style=theme.RECEIPT)
            line = receipt_answer.strip().split("\n", 1)[0]
            line = "; ".join(part for part in (line, stopped) if part)
            if line:
                header.append(f"\n{line}", style=theme.RECEIPT)
            return header
        if not receipt_answer:
            if worktree_line:
                header.append(f"\n{worktree_line}", style=theme.RECEIPT)
            return header
        note = ""
        child_id = structured.get("child_instance_id")
        if isinstance(child_id, str) and structured.get("report_status"):
            truncation = finish_report_truncation_note(child_id)
            if receipt_answer.endswith(truncation):
                note = truncation
        return _Receipt(header, receipt_answer, note, stopped, worktree_line=worktree_line)

    @classmethod
    def render_start(cls, event: StreamEvent) -> RenderableType | None:
        call = event.tool_call
        if event.type is not StreamEventType.TOOL_EXECUTION_START or call is None:
            return None
        depth = event.data.get("depth")
        return cls.render_progress(
            call,
            "",
            depth=depth if type(depth) is int and depth >= 1 else 1,
            current_step="starting",
        )

    def start(self, event: StreamEvent) -> None:
        if event.type is not StreamEventType.TOOL_EXECUTION_START:
            return
        path = event.data.get("child_session_path")
        if isinstance(path, str) and path:
            lifecycle = live_agent_lifecycle(Path(path) / "agent_lifecycle.json")
            if lifecycle is not None and resolve_recorded_child_model(lifecycle).harness is not None:
                self.set_child_session_path(path)
        depth = event.data.get("depth")
        if type(depth) is int and depth >= 1:
            self._depth = depth


    def _elapsed(self) -> float:
        return max(0.0, time.monotonic() - self._started_at)

    def _live_presentation(self) -> tuple[ToolCall, str | None, str | None, str | None, str | None]:
        """Return the live call, external step, provider switch note, harness badge, and worktree line."""
        if self._child_session_path:
            lifecycle = live_agent_lifecycle(Path(self._child_session_path) / "agent_lifecycle.json")
            if lifecycle is not None:
                identity = resolve_recorded_child_model(lifecycle)
                model = identity.model or "default"
                call = ToolCall(self.call.id, self.call.name, {**self.call.arguments, "model": model})
                step = lifecycle["current_step"] if identity.harness is not None else None
                return call, step, _switched_from(lifecycle), identity.harness, format_child_worktree_line(lifecycle)
        return self.call, None, None, None, None

    def _progress(self) -> Panel | None:
        call, step, switched_from, harness, worktree_line = self._live_presentation()
        content = ""
        if step is None:
            live = live_child_text(Path(self._child_session_path)) if self._child_session_path else ""
            content = strip_terminal_controls(live) or "\n".join(self._output)
        return type(self).render_progress(
            call,
            content,
            elapsed_seconds=self._elapsed(),
            turns_used=self._turns,
            depth=self._depth,
            current_step=step,
            switched_from=switched_from,
            harness=harness,
            worktree_line=worktree_line,
        )

    def current(self) -> RenderableType | None:
        if not self.active:
            return None
        return self._active_render()

    @property
    def transcript_source(self) -> AgentTranscriptSource | None:
        return self._transcript_source

    @property
    def child_session_path(self) -> str:
        return self._child_session_path

    def shows_in_full(self, text: str, width: int) -> bool:
        """Whether this card is unfolded and its tail ends with every line of
        ``text``, none clipped in a ``width``-cell panel."""
        lines = [f"assistant: {line}" for line in text.splitlines() if line.strip()]
        return (
            bool(lines)
            and self._expanded
            and list(self._tail[-len(lines):]) == lines
            # border and padding take four cells; a longer tail line ends in an ellipsis
            and all(cell_len(line) <= width - 4 for line in lines)
        )

    @property
    def final_tail_pending(self) -> bool:
        return self._final_tail_pending

    @property
    def refresh_eligible(self) -> bool:
        return bool(
            self._expanded
            and self._child_session_path
            and self.active
        )

    def set_child_session_path(self, path: str) -> None:
        if path == self._child_session_path:
            return
        previous = self._transcript_source
        self._tail = ()
        self._tail_loaded = False
        self._child_session_path = path
        self._transcript_source = (
            AgentTranscriptSource(Path(path), message_limit=64) if path else None
        )
        if previous is not None:
            previous.close()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            source = self._transcript_source
            if source is not None:
                try:
                    self.apply_transcript_snapshot(source.refresh(recursive=True))
                except (ConversationIntegrityError, OSError, ValueError):
                    pass

    def apply_transcript_snapshot(
        self, snapshot: AgentTranscriptTreeSnapshot
    ) -> bool:
        """Publish one worker-produced snapshot without storage access."""

        if Path(self._child_session_path) != snapshot.root:
            return False
        tail = tuple(
            type(self)._tail_lines(
                snapshot,
                snapshot.root,
                MAX_TAIL_LINES,
            )
        )
        usage = idle_resource_usage(snapshot.lifecycles)
        status_lines: list[_TailLine] = []
        root_lifecycle = snapshot.lifecycles[0] if snapshot.lifecycles else {}
        if wt_line := format_child_worktree_line(root_lifecycle):
            status_lines.append(_TailLine(wt_line))
        if root_lifecycle.get("suspension_reason") == "provider_unavailable":
            from .agent_message import _provider_retry_text

            status_lines.append(_TailLine(_provider_retry_text(root_lifecycle), wrap=True))
        elif root_lifecycle.get("state") == "idle":
            idle_since = root_lifecycle.get("idle_since")
            try:
                idle_seconds = max(
                    0.0,
                    (datetime.now(UTC) - datetime.fromisoformat(str(idle_since))).total_seconds(),
                )
            except ValueError:
                idle_seconds = 0.0
            status_lines.append(
                _TailLine(f"idle · waiting for follow-up · {idle_seconds:.1f}s")
            )
        live = root_lifecycle.get("state") in NONTERMINAL_AGENT_STATES
        if live:
            seconds = progress_age(root_lifecycle)["seconds_since_progress"]
            # Fresh progress is visible in the tail; the age matters only once the child stalls.
            if not isinstance(seconds, float):
                status_lines.append(_TailLine("last progress unknown"))
            elif seconds >= STALE_PROGRESS_SECONDS:
                status_lines.append(_TailLine(f"last progress {format_runtime(seconds)} ago"))
        if usage["idle_child_count"]:
            status_lines.append(_TailLine(format_idle_resource_usage(usage)))
        if status_lines:
            tail = (*status_lines, *tail)
        # A live card repaints on every refresh so its elapsed time keeps ticking.
        changed = live or not self._tail_loaded or tail != self._tail
        self._tail = tail
        self._tail_loaded = True
        return changed

    async def refresh_tail(self, *, final: bool = False) -> bool:
        """Refresh this card through the shared serialized snapshot module."""

        source = self._transcript_source
        if source is None or (not final and not self.refresh_eligible):
            return False
        try:
            snapshot = await asyncio.to_thread(source.refresh, recursive=True)
        except (ConversationIntegrityError, OSError, RuntimeError, ValueError):
            return False
        return self.apply_transcript_snapshot(snapshot)

    def release_transcript_source(self) -> None:
        """Detach this card's source and close it outside the owner loop."""

        source, self._transcript_source = self._transcript_source, None
        self._final_tail_pending = False
        if source is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            source.close()
        else:
            loop.create_task(asyncio.to_thread(source.close))

    async def finish_tail(self) -> RenderableType | None:
        """Publish one final tail, then close its source off-loop."""

        if not self._final_tail_pending:
            return None
        source, self._transcript_source = self._transcript_source, None
        self._final_tail_pending = False
        if source is not None:
            try:
                snapshot = await asyncio.to_thread(source.refresh, recursive=True)
                self.apply_transcript_snapshot(snapshot)
            except (ConversationIntegrityError, OSError, RuntimeError, ValueError):
                pass
            finally:
                await asyncio.to_thread(source.close)
        return self.terminal_render()

    def update(self, rendered: RenderableType, event: StreamEvent | None = None) -> RenderableType | None:
        if not self._supported:
            return None
        text = getattr(rendered, "plain", None)
        if isinstance(text, str):
            self._output.append(text)
            self._update_turns(text)
        if event is not None:
            path = event.data.get("child_session_path")
            if isinstance(path, str) and path:
                self.set_child_session_path(path)
            depth = event.data.get("depth")
            if type(depth) is int and depth >= 1:
                self._depth = depth
        return self._active_render()

    def refresh(self) -> RenderableType | None:
        if not self.active:
            return None
        return self._active_render()

    def finish(self, event: StreamEvent | None) -> RenderableType | None:
        if event is None or not self._supported:
            return None
        self._finished = True
        elapsed = self._elapsed()
        result = event.tool_result
        structured = result.structured_content if result is not None else None
        turns = structured.get("turns_used") if structured else None
        if type(turns) is int and turns >= 0:
            self._turns = turns
        depth = structured.get("depth") if structured else None
        if type(depth) is int and depth >= 1:
            self._depth = depth
        path = structured.get("child_session_path") if structured else None
        if isinstance(path, str):
            self.set_child_session_path(path)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            can_refresh_final_tail = False
        else:
            can_refresh_final_tail = True
        self._failed = result is not None and (result.is_error or result.is_canceled)
        # A failed or canceled agent shows open and cannot fold.
        self._expanded = self._expanded or self._failed
        self._final_tail_pending = bool(
            can_refresh_final_tail
            and self._expanded
            and self._transcript_source is not None
        )
        if not self._final_tail_pending:
            self.release_transcript_source()
        if not self._failed and isinstance(event.data.get("notification_id"), str):
            # A finished background agent folds to one line: its completion box
            # carries the reply. A foreground agent's card is its only answer.
            self._expanded = False
        self._lifecycle_projection = (
            result.lifecycle_projection if result is not None else None
        ) or _read_lifecycle(path if isinstance(path, str) else "")
        self._receipt = type(self).render_receipt(
            event,
            elapsed_seconds=elapsed,
            turns_used=self._turns,
            depth=self._depth,
            lifecycle=self._lifecycle_projection,
        )
        return self.terminal_render()

    def terminal_render(self) -> RenderableType | None:
        receipt = self._receipt
        if self._expanded and self._child_session_path and isinstance(receipt, (Text, _Receipt)):
            header = receipt.header if isinstance(receipt, _Receipt) else receipt
            return self._expanded_panel(header, self._tail)
        if not self._expanded and isinstance(receipt, _Receipt):
            return receipt.header
        return receipt

    def _active_render(self) -> Panel | None:
        if self._expanded and self._child_session_path:
            return self._expanded_render()
        return self._progress()

    def _expanded_render(self) -> Panel | None:
        tail = self._tail
        live = strip_terminal_controls(live_child_text(Path(self._child_session_path))).strip()
        if live:
            tail = (*tail, _TailLine(live.rsplit("\n", 1)[-1], wrap=True))
        call, step, switched_from, harness, worktree_line = self._live_presentation()
        if worktree_line and (not tail or tail[0] != worktree_line):
            tail = (_TailLine(worktree_line), *tail)
        return self._expanded_panel(
            self._header(
                call,
                elapsed_seconds=self._elapsed(),
                turns_used=self._turns,
                depth=self._depth,
                switched_from=switched_from,
                harness=harness,
            ),
            tail,
            current_step=step,
        )

    def toggle(self) -> RenderableType | None:
        if not self._supported:
            return None
        self._expanded = not self._expanded
        if self._finished:
            return self.terminal_render()
        return self._expanded_render() if self._expanded else self._progress()


def is_background_agent_start(event: StreamEvent) -> bool:
    """Return whether a tool result is the agent tool's background start."""

    call = event.tool_call
    result = event.tool_result
    return (
        call is not None
        and call.name.casefold() == AGENT_TOOL_NAME
        and result is not None
        and (result.structured_content or {}).get("status") == "running"
    )


def render_agent_progress(
    call: ToolCall,
    content: str,
    *,
    elapsed_seconds: float = 0.0,
    turns_used: int | None = None,
    depth: int = 1,
) -> Panel | None:
    return AgentCard.render_progress(
        call,
        content,
        elapsed_seconds=elapsed_seconds,
        turns_used=turns_used,
        depth=depth,
    )


def render_agent_expanded(
    call: ToolCall,
    *,
    elapsed_seconds: float,
    turns_used: int,
    child_session_path: str,
    limit: int = MAX_TAIL_LINES,
    depth: int = 1,
) -> Panel | None:
    return AgentCard.render_expanded(
        call,
        elapsed_seconds=elapsed_seconds,
        turns_used=turns_used,
        child_session_path=child_session_path,
        limit=limit,
        depth=depth,
    )


def render_agent_receipt(
    event: StreamEvent,
    *,
    elapsed_seconds: float | None = None,
    turns_used: int | None = None,
    depth: int | None = None,
) -> Text | None:
    return AgentCard.render_receipt(
        event,
        elapsed_seconds=elapsed_seconds,
        turns_used=turns_used,
        depth=depth,
    )


class AgentRunCommandMixin:
    """Let the user list and steer live agent runs from the composer.

    Lives here rather than in app.py, which is at the module line cap, and
    reaches a run through the same seam the agent_send tool uses.
    """

    def _child_prompt_target(
        self, child_id: str
    ) -> tuple[dict[str, Any], Path] | None:
        marker = self.loop.store.agent_children().get(child_id)
        path = marker.get("child_session_path") if marker is not None else None
        if marker is None or not isinstance(path, str):
            return None
        return marker, Path(path)

    def _send_to_child(self, value: str) -> bool:
        if (
            not value.strip()
            or not self._agent_navigation.child_view_active
            or value.lstrip().startswith("/")
        ):
            return False
        child_id = self._agent_navigation.child_instance_id()
        target = self._child_prompt_target(child_id) if child_id else None
        marker = target[0] if target is not None else None
        eligible = marker is not None and has_follow_up_loop(
            accepts_follow_ups=marker.get("accepts_follow_ups") is True,
            background=marker.get("background") is True,
        )
        if not eligible:
            self._print_system(
                "messages go to direct children only; open its parent"
                if target is None
                else "agent does not accept messages; press h to return to main"
            )
            return False
        sends = getattr(self, "_child_send_tasks", None)
        if sends is None:
            sends = self._child_send_tasks = {}
        if child_id in sends:
            return False
        if target is None:
            return False
        history_path = target[1]
        session = self._active_session
        buffer = session.default_buffer if session is not None else None
        ui_generation = getattr(self, "_ui_generation", 0)
        task = asyncio.create_task(
            send_to_run(
                self.loop.store,
                child_id,
                value,
                owner=self.loop._background_owner,
                channel=self.loop._background_owner.conversation_channel,
                origin=MessageOrigin.USER,
            )
        )
        sends[child_id] = (task, value, buffer)
        edited = False

        def mark_edited(_buffer: object) -> None:
            nonlocal edited
            edited = True

        if buffer is not None:
            buffer.on_text_changed += mark_edited

        def finished(done: asyncio.Task[FollowUpQueued | str]) -> None:
            sends.pop(child_id, None)
            if buffer is not None:
                buffer.on_text_changed -= mark_edited
            # The UI that started this send released the terminal (exit, fork,
            # or close); the message is queued or not either way.
            if getattr(self, "_ui_generation", 0) != ui_generation:
                return
            try:
                sent = done.result()
            except BaseException as exc:  # noqa: BLE001 - surface send failures
                sent = str(exc) or exc.__class__.__name__
            if isinstance(sent, FollowUpQueued):
                self._agent_navigation.transcript_control.prompt_history.append(history_path, value)
                if buffer is not None and not edited:
                    buffer.reset()
                self._print_system(f"queued message for {child_id}")
            else:
                self._print_system(f"could not queue message for {child_id}: {sent}")

        task.add_done_callback(finished)
        return False

    def _release_ui_ownership(self) -> None:
        """Invalidate UI effects of in-flight child sends.

        Called before the terminal is handed away (exit, fork suspension) and
        at close. ``_active_session`` stays the rendering context of a
        suspended runtime; this token only decides who may touch the UI.
        """
        self._ui_generation = getattr(self, "_ui_generation", 0) + 1

    async def _close_child_sends(self) -> None:
        sends = getattr(self, "_child_send_tasks", {})
        self._release_ui_ownership()
        if sends:
            # send_to_run bounds the child's append lock with a commit deadline;
            # wait for every
            # outcome before teardown instead of abandoning a worker thread.
            # Filesystem I/O (read, write, fsync) is not bounded, the same as
            # the session's own shutdown flush, so a stalled disk delays exit.
            await asyncio.gather(
                *(asyncio.shield(entry[0]) for entry in sends.values()),
                return_exceptions=True,
            )

    async def slash_runs(self, args: str) -> str:
        del args
        owner = self.loop._background_owner
        rows = await asyncio.to_thread(
            child_run_rows,
            self.loop.store,
            running_handles=owner.active_instance_ids,
        )
        runs = [row for row in rows if row["accepts_follow_ups"] is True]
        if not runs:
            return "no live runs"
        return "\n".join(
            f"{row['run_id']}  {row['description']}  "
            f"[{row['agent_type']}]  ({_count(row['turns_used'], 'turn')})"
            for row in runs
        )

    async def slash_watch(self, args: str) -> str:
        """Read the exact viewed owner; only a live owner can mutate its watches."""
        action, _, value = args.strip().partition(" ")
        if not action or action == "list" and not value:
            request: dict[str, Any] = {"action": "list"}
        elif action in {"cancel", "retry"} and value:
            request = {"action": action, "watch_id": value.strip()}
        elif action == "register" and value:
            try:
                request = {"action": "register", "spec": json.loads(value)}
            except json.JSONDecodeError:
                return "watch registration requires a JSON selector object"
        else:
            return "use /watch list, /watch register <selector JSON> or /watch cancel|retry <watch-id>"
        nav = self._agent_navigation
        run = nav.published_child_handle if nav.child_view_active else None
        if nav.child_view_active and run is None:
            return "watch owner is unavailable"
        try:
            if request == {"action": "list"}:
                store = self.loop.store
                rows = await list_watches(
                    store, store.session_id, run,
                    owner=getattr(self.loop, "_background_owner", None),
                )
                opened = getattr(self.loop, "_role_opened", None)
                if run is None and opened is not None:
                    rows += await opened.watch_receipts()
            else:
                loop = self.loop._background_owner.loop_for_run(run) if run is not None else self.loop
                if loop is None:
                    return "watch owner is not active"
                rows = await loop.watch_action(request)
        except (OSError, RateLimited):
            return "watch state is unavailable"
        except ValueError as exc:
            return str(exc)
        if not rows:
            return "no watches"
        lines = []
        for row in rows:
            state = row["state"]
            if state == "dispatched":
                lines.append("watch dispatched by previous role owner")
                continue
            guidance = WATCH_STATUS_HINTS.get(state)
            hint = f" · {guidance}" if guidance else ""
            lines.append(f"{row['watch_id']}  {state}  " + json.dumps(row["spec"], ensure_ascii=True) + hint)
        return "\n".join(lines)

    async def slash_send(self, args: str) -> str:
        parts = args.strip().split(maxsplit=1)
        if len(parts) != 2:
            return "use /send <run-id> <message>; /runs lists the live ones"
        run_id, message = parts
        target = self._child_prompt_target(run_id)
        history_path = target[1] if target is not None else None
        sent = await send_to_run(
            self.loop.store,
            run_id,
            message,
            owner=self.loop._background_owner,
            channel=self.loop._background_owner.conversation_channel,
            origin=MessageOrigin.USER,
        )
        if not isinstance(sent, FollowUpQueued):
            return sent
        if history_path is not None:
            self._agent_navigation.transcript_control.prompt_history.append(history_path, message)
        return (
            f"queued for {run_id}; a running child receives it after its current "
            "tool call, before its next model call; an idle child receives it at "
            "its next turn"
        )
