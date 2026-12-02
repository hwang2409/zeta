"""Bounded computer state shared by transcript and serve surfaces."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NotRequired, TypedDict

from . import _NO_PROGRESS, BATCH_ACTIONS, BATCH_MAX, BATCH_MIN
from .backend import (
    ELEMENT_ACTIONS,
    KILL_SWITCH_WARNING,
    MAX_READ_TEXT_BYTES,
    MAX_SETTLE_SAMPLES,
    MAX_WAIT_S,
    EditReceipt,
    edit_receipt,
)
from .observation import MAX_AX_NODES, valid_element_id

CONTROL_STATES = frozenset({"active", "idle", "denied", "killed"})
_MAX_ACTION = 64
_MAX_BUNDLE_ID = 255
_MAX_SHORTCUT = 64


class SettleProjection(TypedDict):
    elapsed_ms: int
    samples: int
    changed: bool
    timed_out: bool


class ComputerProjection(TypedDict):
    action: str
    control: str
    kill_switch: NotRequired[str]
    frontmost_bundle_id: NotRequired[str]
    ax_elements: NotRequired[int]
    ax_partial: NotRequired[bool]
    element_id: NotRequired[str]
    text_lines: NotRequired[list[int]]  # [start, end, total]; [0, 0, 0] for empty text
    text_chars: NotRequired[int]
    text_complete: NotRequired[bool]
    helper_diagnostic: NotRequired[str]
    warning: NotRequired[str]
    batch_total: NotRequired[int]
    batch_completed: NotRequired[int]
    stopped_index: NotRequired[int]
    stopped_action: NotRequired[str]
    settle: NotRequired[SettleProjection]
    settle_unavailable: NotRequired[bool]
    value_differs: NotRequired[bool]
    edit_receipt: NotRequired[EditReceipt]
    outcome_unverified: NotRequired[bool]


def completed_noop_receipt(state: ComputerProjection, content: object, is_error: object) -> str:
    # Project only the fixed receipt, never arbitrary computer output.
    if is_error is True and isinstance(content, str):
        receipt = f"{state['action']} done; {_NO_PROGRESS}"
        if content.partition("\n")[0] == receipt:
            return receipt
    return ""


def _optional_text(value: object, limit: int) -> str | None:
    return value if isinstance(value, str) and value and len(value) <= limit else None


def batch_action_names(arguments: Mapping[str, object]) -> tuple[str, ...]:
    members = arguments.get("actions")
    if not isinstance(members, list) or not BATCH_MIN <= len(members) <= BATCH_MAX:
        return ()
    names = []
    for member in members:
        action = member.get("action") if isinstance(member, Mapping) else None
        names.append(action if isinstance(action, str) and action in BATCH_ACTIONS else "invalid")
    return tuple(names)


def _project_edit(state: Mapping[str, object], projected: ComputerProjection) -> None:
    if state.get("outcome_unverified") is True:
        projected["outcome_unverified"] = True
    elif receipt := edit_receipt(state):
        projected["edit_receipt"] = receipt


def computer_state(
    tool_name: object,
    arguments: object,
    structured_content: object = None,
    *,
    running: bool,
) -> ComputerProjection | None:
    """Return the fixed public state for one computer call, or ``None``."""

    structured = structured_content if isinstance(structured_content, Mapping) else {}
    has_computer_state = "computer" in structured
    raw_state = structured.get("computer")
    state = raw_state if isinstance(raw_state, Mapping) else {}
    if not (
        isinstance(tool_name, str) and tool_name.strip().lower() == "computer"
    ) and not has_computer_state:
        return None

    args = arguments if isinstance(arguments, Mapping) else {}
    action = _optional_text(state.get("action"), _MAX_ACTION)
    if action is None:
        action = _optional_text(args.get("action"), _MAX_ACTION) or "action"
    control = "active" if running else state.get("control", "idle")
    if not isinstance(control, str) or control not in CONTROL_STATES:
        control = "idle"

    projected: ComputerProjection = {"action": action, "control": control}
    shortcut = None if running else _optional_text(state.get("kill_switch"), _MAX_SHORTCUT)
    bundle = _optional_text(state.get("frontmost_bundle_id"), _MAX_BUNDLE_ID)
    if not running and state.get("kill_switch_unavailable") is True:
        projected["warning"] = KILL_SWITCH_WARNING
    elif shortcut is not None:
        projected["kill_switch"] = shortcut
    diagnostic = _optional_text(state.get("helper_diagnostic"), 8192)
    if not running and diagnostic is not None:
        projected["helper_diagnostic"] = diagnostic
    if bundle is not None:
        projected["frontmost_bundle_id"] = bundle
    count, partial = state.get("ax_elements"), state.get("ax_partial")
    if not running and action == "observe" and type(count) is int and 0 <= count <= MAX_AX_NODES and type(partial) is bool:
        projected["ax_elements"] = count
        projected["ax_partial"] = partial
    lines, chars, complete = state.get("text_lines"), state.get("text_chars"), state.get("text_complete")
    if (not running and action == "read_text" and isinstance(lines, list) and len(lines) == 3
            and all(type(n) is int for n in lines) and type(complete) is bool
            and type(chars) is int and 0 <= chars <= MAX_READ_TEXT_BYTES
            and (lines == [0, 0, 0] if chars == 0 else 1 <= lines[0] <= lines[1] <= lines[2] <= chars)):
        projected.update(text_lines=list(lines), text_chars=chars, text_complete=complete)
    if not running and action == "edit_text":
        _project_edit(state, projected)
    element_id = args.get("element_id")
    if action in (*ELEMENT_ACTIONS, "read_text", "edit_text") and isinstance(element_id, str) and valid_element_id(element_id):
        projected["element_id"] = element_id
    if action == "batch":
        total = state.get("batch_total") if not running else None
        completed = state.get("batch_completed")
        if not (type(total) is int and BATCH_MIN <= total <= BATCH_MAX):
            total = len(batch_action_names(args))
            completed = None
        if total:
            projected["batch_total"] = total
        if type(completed) is int and 0 <= completed <= total:
            projected["batch_completed"] = completed
            index, stopped = state.get("stopped_index"), state.get("stopped_action")
            if type(index) is int and index == completed < total and isinstance(stopped, str) and stopped in BATCH_ACTIONS:
                projected.update(stopped_index=index, stopped_action=stopped)
    if not running:
        if settle := _settle_state(state.get("settle"), projected.get("batch_total", 1)):
            projected["settle"] = settle
        if state.get("settle_unavailable") is True:
            projected["settle_unavailable"] = True
        if action in ("set_value", "batch") and state.get("value_differs") is True:
            projected["value_differs"] = True
    return projected


def _settle_state(raw: object, limit: int) -> SettleProjection | None:
    if not isinstance(raw, Mapping):
        return None
    elapsed, samples = raw.get("elapsed_ms"), raw.get("samples")
    changed, timed_out = raw.get("changed"), raw.get("timed_out")
    if (type(elapsed) is int and 0 <= elapsed <= MAX_WAIT_S * 1000 * limit
            and type(samples) is int and 0 <= samples <= MAX_SETTLE_SAMPLES * limit
            and type(changed) is bool and type(timed_out) is bool):
        return {"elapsed_ms": elapsed, "samples": samples, "changed": changed, "timed_out": timed_out}
    return None
