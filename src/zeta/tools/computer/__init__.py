"""provider-neutral native desktop computer tool."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Any

from ...config.settings import computer_allow_guidance
from ...core.abort import AbortSignal
from ...media.image_normalization import normalize_image_bytes
from ...protocol.types import StructuredToolResult
from .._results import text_block
from ..registry import ToolRegistry
from .backend import (
    EDIT_OUTCOME_UNVERIFIED,
    ELEMENT_ACTIONS,
    KILL_SHORTCUT,
    KILL_SWITCH_WARNING,
    MAX_EDIT_BYTES,
    MAX_EDIT_OPERATIONS,
    MAX_WAIT_S,
    Button,
    ComputerBackend,
    ComputerError,
    ElementAction,
    Modifiers,
    ScreenState,
    SettleOutcome,
)
from .observation import describe_snapshot, describe_text, text_budget, valid_element_id
from .scaling import (
    OutOfBounds,
    ScreenGeometry,
    downscale_cap,
    to_backend_point,
    to_model_point,
)

_SCROLL_UNIT = {"up": (0, 1), "down": (0, -1), "left": (1, 0), "right": (-1, 0)}
_REFUSAL_REASON = {"locked": "the screen is locked", "secure_input": "a password field or secure input is active", "killed": "the kill switch is engaged; restart the helper to re-enable control"}


class _GuardError(ComputerError):
    def __init__(self, code: str, message: str, state: ScreenState, *, show_in_receipt: bool = False) -> None:
        super().__init__(code, message, show_in_receipt=show_in_receipt)
        self.state = state


class _BadAction(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class _Handled:
    content: list[dict[str, Any]] | None = None
    structured: dict[str, Any] | None = None
    screenshot: bool = False
    error: bool = False


_NO_VISIBLE_CHANGE = "no visible change; the action may have missed or the UI may still be updating"
_NO_PROGRESS = "no progress after 3 identical inputs; do not repeat this input again without a different strategy"
_VALUE_DIFFERS = "value differs after set_value; read_text to inspect"

# An element action returns True when set_value read back a different value.
_Dispatch = Callable[[], Awaitable[None | bool]]
_PrepareInput = Callable[[ToolRegistry, ComputerBackend, dict[str, Any], ScreenState], _Dispatch]


def _point(geometry: ScreenGeometry | None, args: dict[str, Any], field: str = "coordinate") -> tuple[int, int] | None:
    value = args.get(field)
    if value is None:
        return None
    if geometry is None:
        raise _BadAction("take a screenshot first")
    if not isinstance(value, list) or len(value) != 2 or not all(type(v) is int for v in value):
        raise _BadAction(f"{field} must be an [x, y] integer pair")
    try:
        return to_backend_point(geometry, value[0], value[1])
    except OutOfBounds as exc:
        raise _BadAction(str(exc)) from exc


def _modifiers(args: dict[str, Any]) -> Modifiers:
    value = args.get("modifiers", ())
    if value == ():
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise _BadAction("modifiers must be a list of key names")
    return tuple(value)


def app_access(registry: ToolRegistry, bundle_id: str | None) -> bool:
    config = registry.computer_config
    return config.bundle_ids.get(bundle_id or "", config.default_app_access) == "allow"


async def _guard(registry: ToolRegistry, backend: ComputerBackend) -> ScreenState:
    state = await backend.state()
    if (previous := registry._computer_noop) and previous[0] != state.frontmost_bundle_id:
        registry._computer_noop = None
    if state.locked:
        raise _GuardError("locked", _REFUSAL_REASON["locked"], state)
    if state.secure_input:
        raise _GuardError("secure_input", _REFUSAL_REASON["secure_input"], state)
    if not app_access(registry, state.frontmost_bundle_id):
        bundle = state.frontmost_bundle_id or "<unknown>"
        reason = "the computer allow-list is empty, so every app is denied" if not registry.computer_config.bundle_ids else f"frontmost app {bundle!r} is not allowed"
        guidance = computer_allow_guidance(
            bundle,
            has_existing_table=registry.computer_config.bundle_ids_table_present,
        )
        raise _GuardError("not_allowed", f"{reason}. {guidance}", state)
    return state


async def _capture_frame(
    registry: ToolRegistry, backend: ComputerBackend, display: int | None, *, expected_bundle: str | None = None,
) -> _Handled:
    frame = await backend.screenshot(display)
    if expected_bundle is not None:
        await _guard_observation_app(registry, backend, expected_bundle)
    cap = downscale_cap(frame.width, frame.height)
    existing = registry.image_policy.max_dimension
    policy = replace(registry.image_policy, max_dimension=cap if existing is None else min(cap, existing))
    prepared = await normalize_image_bytes(frame.image, policy)
    registry.computer_geometry = ScreenGeometry(frame.width, frame.height, prepared.sent_width, prepared.sent_height, frame.scale, frame.origin_x, frame.origin_y)
    image = {"type": "image", "data": base64.b64encode(prepared.data).decode("ascii"), "mimeType": prepared.media_type, "size": len(prepared.data)}
    if prepared.sent_width is not None:
        image["width"] = prepared.sent_width
    if prepared.sent_height is not None:
        image["height"] = prepared.sent_height
    receipt = f"screenshot {prepared.sent_width}x{prepared.sent_height} {prepared.media_type} scale={frame.scale} origin={frame.origin_x},{frame.origin_y}"
    return _Handled([text_block(receipt), image], screenshot=True)


async def _capture_followup(
    registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], expected_bundle: str | None,
) -> tuple[_Handled, ScreenState]:
    state = await _guard(registry, backend)
    _check_bundle(state, expected_bundle)
    try:
        return await _capture_frame(registry, backend, args.get("display"), expected_bundle=expected_bundle), state
    except _GuardError:
        raise
    except ComputerError as exc:
        raise _GuardError(exc.code, exc.message, state, show_in_receipt=exc.show_in_receipt) from exc
    except (ValueError, OSError) as exc:
        raise _GuardError("internal", str(exc), state) from exc


async def _screenshot(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    return await _capture_frame(registry, backend, args.get("display"))


async def _guard_observation_app(registry: ToolRegistry, backend: ComputerBackend, expected_bundle: str) -> None:
    if (await _guard(registry, backend)).frontmost_bundle_id != expected_bundle:
        raise ComputerError("not_permitted", "frontmost app changed; observe again")


async def _observe(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    bundle = (await _guard(registry, backend)).frontmost_bundle_id
    if not bundle:
        raise _BadAction("no frontmost app to observe; use screenshot for pixels only")
    snapshot = await backend.ax_snapshot(bundle)
    await _guard_observation_app(registry, backend, bundle)
    frame = await _capture_frame(registry, backend, args.get("display"), expected_bundle=bundle)
    geometry = registry.computer_geometry
    assert geometry is not None and frame.content is not None
    # Keep the snapshot within the registry budget so it never spills to disk.
    budget = max(0, registry.max_output_chars - len(frame.content[0]["text"]))
    text, count, partial = describe_snapshot(snapshot, geometry, text_budget=budget)
    return _Handled([*frame.content, text_block(text)], {"computer": {"ax_elements": count, "ax_partial": partial}}, screenshot=True)


async def _read_text(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    element_id = args.get("element_id")
    if not valid_element_id(element_id):
        raise _BadAction("read_text requires an element_id from observe")
    start_line = args.get("start_line", 1)
    if type(start_line) is not int or not 1 <= start_line <= 1_000_000:
        raise _BadAction("start_line must be an integer from 1 to 1000000")
    bundle = (await _guard(registry, backend)).frontmost_bundle_id
    if not bundle:
        raise _BadAction("no frontmost app; take a fresh observation with observe")
    value = await backend.read_text(element_id, bundle)
    await _guard_observation_app(registry, backend, bundle)
    header, window, lines, complete = describe_text(value, start_line, text_budget(registry.max_output_chars))
    structured = {"computer": {"text_lines": lines, "text_chars": len(value), "text_complete": complete}}
    return _Handled([text_block(header), *([text_block(window)] if window else [])], structured)


async def _edit_text(
    backend: ComputerBackend, args: dict[str, Any], state: ScreenState, abort_signal: AbortSignal,
) -> _Handled:
    element_id = args.get("element_id")
    edits = args.get("edits")
    if args.keys() - {"action", "element_id", "edits"} or not valid_element_id(element_id) or edits is None:
        raise _BadAction("edit_text requires only a fresh element_id and edits")
    for edit in edits:
        keys = edit.keys()
        if keys not in ({"old", "new"}, {"old", "new", "occurrence"}, {"append"}, {"append", "require_suffix"}):
            raise _BadAction("each edit must have old/new or append, with only its optional precondition")
    try:
        size = sum(len(value.encode("utf-8")) for edit in edits for value in edit.values() if isinstance(value, str))
    except UnicodeEncodeError:
        raise _BadAction("edits must contain valid UTF-8 text") from None
    if size > MAX_EDIT_BYTES:
        raise _BadAction(f"edits exceed {MAX_EDIT_BYTES} UTF-8 bytes")
    bundle = state.frontmost_bundle_id
    if not bundle:
        raise _BadAction("no frontmost app; take a fresh observation with observe")
    try:
        receipt = await backend.edit_text(element_id, bundle, edits, abort_signal=abort_signal)
    except ComputerError as exc:
        if exc.code != "outcome_unverified":
            raise
        return _Handled([text_block(f"edit_text failed: {EDIT_OUTCOME_UNVERIFIED}")],
                        {"computer": {"outcome_unverified": True}}, error=True)
    summary = (f"edit_text: {receipt['changed_operations']} changed operations, "
               f"{receipt['final_chars']} chars, {receipt['final_lines']} lines; revision {receipt['revision']}")
    return _Handled([text_block(summary)], {"computer": dict(receipt)})


def _element_action(action: ElementAction) -> _PrepareInput:
    def prepare(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
        element_id = args.get("element_id")
        if not valid_element_id(element_id):
            raise _BadAction(f"{action} requires an element_id from observe")
        if any(key in args for key in ("coordinate", "start_coordinate", "path", "modifiers")):
            raise _BadAction("use either an element action or a separate coordinate action")
        text = args.get("text")
        if action == "set_value" and (not isinstance(text, str) or len(text.encode("utf-8")) > 16_384):
            raise _BadAction("set_value requires text of at most 16384 UTF-8 bytes")
        if action == "select_text" and (not isinstance(text, str) or not 1 <= len(text.encode("utf-8")) <= 4_096):
            raise _BadAction("select_text requires text: the exact existing text to select, 1 to 4096 UTF-8 bytes")
        if action not in ("set_value", "select_text") and "text" in args:
            raise _BadAction(f"{action} does not take text")
        occurrence = args.get("occurrence")
        if occurrence is not None and (action != "select_text" or type(occurrence) is not int or not 1 <= occurrence <= 1_000):
            raise _BadAction("occurrence must be an integer from 1 to 1000 and is only for select_text")
        if not state.frontmost_bundle_id:
            raise _BadAction("no frontmost app; take a fresh observation with observe")
        return partial(backend.element_action, action, element_id, state.frontmost_bundle_id, text, occurrence)

    return prepare


def _click(button: Button, count: int) -> _PrepareInput:
    def prepare(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
        point = _point(registry.computer_geometry, args)
        modifiers = _modifiers(args)

        async def dispatch() -> None:
            target = point if point is not None else await backend.cursor_position()
            await backend.click(*target, button, count, modifiers)

        return dispatch

    return prepare


def _move(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
    point = _point(registry.computer_geometry, args)
    if point is None:
        raise _BadAction("mouse_move requires coordinate")
    return partial(backend.move, *point)


def _drag(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
    raw_path = args.get("path")
    if raw_path is not None:
        if not isinstance(raw_path, list) or not raw_path:
            raise _BadAction("path must be a nonempty list of coordinates")
        path = []
        for value in raw_path:
            point = _point(registry.computer_geometry, {"coordinate": value})
            if point is None:
                raise _BadAction("path must contain coordinates")
            path.append(point)
    else:
        start = _point(registry.computer_geometry, args, "start_coordinate")
        end = _point(registry.computer_geometry, args)
        if start is None or end is None:
            raise _BadAction("drag requires start_coordinate and coordinate")
        path = [start, end]
    return partial(backend.drag, path)


def _mouse_down(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
    point = _point(registry.computer_geometry, args)
    if point is None:
        raise _BadAction("mouse_down requires coordinate")
    return partial(backend.mouse_down, *point, "left")


def _mouse_up(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
    point = _point(registry.computer_geometry, args)
    if point is None:
        raise _BadAction("mouse_up requires coordinate")
    return partial(backend.mouse_up, *point, "left")


def _type_text(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
    text = args.get("text")
    if type(text) is not str or not text:
        raise _BadAction("type requires nonempty text")
    return partial(backend.type_text, text)


def _key_combo(args: dict[str, Any]) -> str:
    text = args.get("text")
    if type(text) is not str or not text:
        raise _BadAction("key requires a nonempty key combo in text")
    modifiers = _modifiers(args)
    if any(name.lower() not in _MODIFIER_NAMES for name in modifiers):
        raise _BadAction("unknown modifier")
    parts = [*modifiers, *(_KEY_ALIASES.get(part.lower(), part) for part in text.split("+") if part)]
    lowered = [part.lower() for part in parts]
    named = [part for part in lowered if part in _MODIFIER_NAMES]
    if len(named) != len(set(named)):
        raise _BadAction("duplicate modifier")
    pressed = [part for part in lowered if part not in _MODIFIER_NAMES]
    if not pressed:
        raise _BadAction("key combo needs a key besides modifiers")
    if unknown := [part for part in pressed if part not in _KEY_NAMES]:
        raise _BadAction(f"unknown key {unknown[0]!r}")
    return "+".join(parts)


def _key(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
    combo = _key_combo(args)
    repeat = args.get("repeat", 1)
    if type(repeat) is not int or not 1 <= repeat <= 100:
        raise _BadAction("repeat must be an integer from 1 to 100")
    hold = args.get("hold", False)
    release = args.get("release", False)
    if type(hold) is not bool or type(release) is not bool or hold and release:
        raise _BadAction("hold and release must be exclusive boolean flags")
    return partial(backend.key, combo, repeat, hold, release)


def _scroll(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
    point = _point(registry.computer_geometry, args)
    direction = args.get("scroll_direction")
    amount = args.get("scroll_amount", 1)
    if direction not in _SCROLL_UNIT:
        raise _BadAction("scroll_direction must be up, down, left, or right")
    if type(amount) is not int or not 1 <= amount <= 2**31 - 1:
        raise _BadAction("scroll_amount must be a positive 32-bit integer")
    dx, dy = _SCROLL_UNIT[direction]
    modifiers = _modifiers(args)

    async def dispatch() -> None:
        target = point if point is not None else await backend.cursor_position()
        await backend.scroll(*target, dx * amount, dy * amount, modifiers)

    return dispatch


async def _cursor_position(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    geometry = registry.computer_geometry
    if geometry is None:
        raise _BadAction("take a screenshot before reading the cursor position")
    x, y = to_model_point(geometry, *await backend.cursor_position())
    return _Handled([text_block(f"cursor_position x={x} y={y}")], {"x": x, "y": y})


def _wait(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> _Dispatch:
    duration = args.get("duration", 1)
    if type(duration) not in (int, float) or not 0 <= duration <= MAX_WAIT_S:
        raise _BadAction("duration must be between 0 and 10 seconds")
    return partial(asyncio.sleep, duration)


_READ_ACTIONS = {"screenshot": _screenshot, "observe": _observe, "read_text": _read_text, "cursor_position": _cursor_position}
_INPUT_ACTIONS: dict[str, _PrepareInput] = {
    "press": _element_action("press"),
    "focus": _element_action("focus"),
    "set_value": _element_action("set_value"),
    "select_text": _element_action("select_text"),
    "left_click": _click("left", 1),
    "right_click": _click("right", 1),
    "middle_click": _click("middle", 1),
    "double_click": _click("left", 2),
    "triple_click": _click("left", 3),
    "mouse_move": _move,
    "left_click_drag": _drag,
    "left_mouse_down": _mouse_down,
    "left_mouse_up": _mouse_up,
    "type": _type_text,
    "key": _key,
    "scroll": _scroll,
    "wait": _wait,
}
BATCH_MIN, BATCH_MAX = 2, 5
_CLICK_FIELDS = ("coordinate", "modifiers")
_BATCH_FIELDS = {
    "press": ("element_id",),
    "focus": ("element_id",),
    "set_value": ("element_id", "text"),
    "select_text": ("element_id", "text", "occurrence"),
    "left_click": _CLICK_FIELDS,
    "right_click": _CLICK_FIELDS,
    "middle_click": _CLICK_FIELDS,
    "double_click": _CLICK_FIELDS,
    "triple_click": _CLICK_FIELDS,
    "mouse_move": ("coordinate",),
    "left_click_drag": ("coordinate", "start_coordinate", "path"),
    "type": ("text",),
    "key": ("text", "modifiers", "repeat", "hold", "release"),
    "scroll": (*_CLICK_FIELDS, "scroll_direction", "scroll_amount"),
    "wait": ("duration",),
}
BATCH_ACTIONS = frozenset(_BATCH_FIELDS)
# The helper's key names, checked here so a bad combo never follows a write.
_KEY_NAMES = frozenset("abcdefghijklmnopqrstuvwxyz0123456789=-][\';\\,/.`") | frozenset(
    ["return", "enter", "tab", "space", "delete", "backspace", "escape", "esc", "forwarddelete", "fdelete", "left", "right", "down", "up", "home", "end", "pageup", "pagedown"]
) | {f"f{i}" for i in range(1, 13)}
# Models often name arrows the DOM way (ARROWRIGHT); the helper knows only left/right/up/down.
_KEY_ALIASES = {"arrowleft": "left", "arrowright": "right", "arrowup": "up", "arrowdown": "down"}
_MODIFIER_NAMES = frozenset(["cmd", "command", "meta", "super", "shift", "ctrl", "control", "opt", "option", "alt", "fn", "function"])


def _prepare_batch(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any], state: ScreenState) -> list[tuple[str, _Dispatch]]:
    prepared = []
    for index, member in enumerate(args["actions"]):
        action = member["action"]
        try:
            if member.keys() - {"action", *_BATCH_FIELDS[action]}:
                raise _BadAction("unexpected fields for this action")
            if "path" in member and ("coordinate" in member or "start_coordinate" in member):
                raise _BadAction("use path or start/end coordinates, not both")
            if action in ELEMENT_ACTIONS and index != 0:
                raise _BadAction("an element action is only allowed as the first member")
            if member.get("hold") or member.get("release"):
                raise _BadAction("a batch cannot hold or release a key")
            if any(name.lower() not in _MODIFIER_NAMES for name in _modifiers(member)):
                raise _BadAction("unknown modifier")
            if isinstance(text := member.get("text"), str):
                text.encode("utf-8")
            prepared.append((action, _INPUT_ACTIONS[action](registry, backend, member, state)))
        except ValueError as exc:
            raise _BadAction(f"batch member {index + 1} ({action}): {exc}") from exc
    return prepared


def _check_bundle(state: ScreenState, expected_bundle: str | None) -> None:
    if expected_bundle is not None and state.frontmost_bundle_id != expected_bundle:
        raise _GuardError("not_permitted", "frontmost app changed", state)


_SETTLE_UNAVAILABLE = "settle unavailable"


@dataclass(slots=True)
class _InputRun:
    attempted: bool = False
    completed: bool = False
    unavailable: bool = False
    value_differs: bool = False
    outcome: SettleOutcome | None = None
    capture_bundle: str | None = None

    async def execute(
        self, registry: ToolRegistry, backend: ComputerBackend, action: str, bundle: str | None,
        dispatch: _Dispatch, *, split_key: bool = False,
    ) -> None:
        token = None
        automatic = action not in {"wait", "mouse_move", "left_mouse_down", "left_mouse_up"} and not split_key
        if automatic:
            if not bundle:
                raise _BadAction("no frontmost app to pin")
            self.capture_bundle = bundle
            try:
                token = await backend.fingerprint(bundle)
            except ComputerError as exc:
                self.skip_unavailable(exc)
            _check_bundle(await _guard(registry, backend), bundle)
        self.attempted = True
        self.value_differs = await dispatch() is True
        self.completed = True
        self.attempted = False
        if token is not None:
            assert bundle is not None
            try:
                self.outcome = await backend.settle(bundle, token=token)
            except ComputerError as exc:
                if exc.code == "not_permitted":
                    # Preserve denied/app-switch state when the probe refused it first.
                    _check_bundle(await _guard(registry, backend), bundle)
                self.skip_unavailable(exc)

    def skip_unavailable(self, exc: ComputerError) -> None:
        if exc.code != "settle_unavailable":
            raise exc
        self.unavailable = True


def _unchanged(outcome: SettleOutcome) -> bool:
    return outcome.samples > 0 and not outcome.changed


def _input_key(action: str, args: dict[str, Any]) -> dict[str, Any]:
    # Display and fields ignored by the action cannot change the input.
    defaults = {"modifiers": [], "repeat": 1, "hold": False, "release": False, "scroll_amount": 1}
    key = {"action": action, **{field: args.get(field, defaults.get(field)) for field in _BATCH_FIELDS[action]}}
    if action == "key":
        key.update(text=_key_combo(args).lower(), modifiers=[])
    elif action == "left_click_drag":
        key["path"] = key["path"] or [key["start_coordinate"], key["coordinate"]]
        del key["start_coordinate"], key["coordinate"]
    return key


def _control(exc: Exception | None) -> str:
    if isinstance(exc, ComputerError):
        return {"not_allowed": "denied", "killed": "killed"}.get(exc.code, "idle")
    return "idle"


def _failure_message(exc: Exception) -> str:
    if isinstance(exc, ComputerError):
        return exc.message if exc.show_in_receipt else _REFUSAL_REASON.get(exc.code, exc.message)
    return str(exc)


async def _batch(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> StructuredToolResult:
    members = args["actions"]
    total = len(members)
    completed = 0
    state: ScreenState | None = None
    failure: Exception | None = None
    capture_failure: Exception | None = None
    frame = _Handled()
    stopped = members[0]["action"]
    run = _InputRun()
    unavailable = value_differs = False
    settles: list[SettleOutcome] = []
    unchanged: list[int] = []
    try:
        state = await _guard(registry, backend)
        bundle = state.frontmost_bundle_id
        if not bundle:
            raise _BadAction("no frontmost app to pin")
        stopped = None
        prepared = _prepare_batch(registry, backend, args, state)
        for action, dispatch in prepared:
            stopped = action
            run = _InputRun()
            state = None
            state = await _guard(registry, backend)
            _check_bundle(state, bundle)
            try:
                await run.execute(registry, backend, action, bundle, dispatch)
            finally:
                if run.completed:
                    state = None
                    completed += 1
                    stopped = members[completed]["action"] if completed < total else None
            unavailable |= run.unavailable
            value_differs |= run.value_differs
            if run.outcome is not None:
                settles.append(run.outcome)
                if _unchanged(run.outcome):
                    unchanged.append(completed)
    except (ComputerError, ValueError, OSError) as exc:
        failure = exc
        if isinstance(exc, _GuardError):
            state = exc.state
        if run.attempted and isinstance(exc, ComputerError) and exc.completed:
            completed += 1
            stopped = members[completed]["action"] if completed < total else None
            state = None
            run.attempted = False

    safety_failure = isinstance(failure, ComputerError) and failure.code in {*_REFUSAL_REASON, "not_allowed", "not_permitted"}
    if completed and (failure is None or (run.attempted and not safety_failure)):
        state = None
        try:
            frame, state = await _capture_followup(registry, backend, args, bundle)
        except (ComputerError, ValueError, OSError) as exc:
            capture_failure = exc
            if isinstance(exc, _GuardError):
                state = exc.state

    progress = {"batch_total": total, "batch_completed": completed}
    if stopped is not None:
        progress.update(stopped_index=completed, stopped_action=stopped)
    if unavailable:
        progress["settle_unavailable"] = True
    if value_differs:
        progress["value_differs"] = True
    if settles:
        progress["settle"] = asdict(SettleOutcome(
            sum(item.elapsed_ms for item in settles), sum(item.samples for item in settles),
            any(item.changed for item in settles), any(item.timed_out for item in settles),
        ))
    receipt = f"batch {completed}/{total} completed"
    if failure is not None:
        if stopped is not None:
            receipt += f"; stopped at member {completed + 1} ({stopped})"
        receipt += f"; {'screenshot withheld' if completed == total else 'failed'}: {_failure_message(failure)}"
        if completed:
            receipt += "; do not retry completed members"
        if run.attempted:
            receipt += "; the stopped member may have partially run"
    if capture_failure is not None:
        receipt += f"; screenshot failed: {_failure_message(capture_failure)}"
    if unchanged:
        receipt += "; no visible change for members " + ", ".join(map(str, unchanged))
    diagnostic = next((exc.message for exc in (capture_failure, failure)
                       if isinstance(exc, ComputerError) and exc.show_in_receipt), None)
    return _result(
        "batch", state=state, control=_control(capture_failure or failure),
        content=[text_block(receipt), *(frame.content or []), *(
            text_block(note) for enabled, note in (
                (unavailable, _SETTLE_UNAVAILABLE), (bool(unchanged), _NO_VISIBLE_CHANGE), (value_differs, _VALUE_DIFFERS),
            ) if enabled
        )],
        structured={"computer": progress},
        screenshot=frame.screenshot, error=completed != total, diagnostic=diagnostic,
        kill_switch_available=backend.kill_switch_available,
    )


def _result(
    action: str,
    *,
    state: ScreenState | None = None,
    control: str = "idle",
    content: list[dict[str, Any]] | None = None,
    structured: dict[str, Any] | None = None,
    screenshot: bool = False,
    error: bool = True,
    diagnostic: str | None = None,
    kill_switch_available: bool | None = None,
) -> StructuredToolResult:
    computer: dict[str, Any] = {
        "action": action, "control": control,
        "kill_switch": KILL_SHORTCUT if kill_switch_available is True else None,
        "frontmost_bundle_id": state.frontmost_bundle_id if state else None,
        "has_screenshot": screenshot,
    }
    if diagnostic is not None:
        computer["helper_diagnostic"] = diagnostic
    if kill_switch_available is False:
        computer["kill_switch_unavailable"] = True
        content = [*(content or []), text_block(KILL_SWITCH_WARNING)]
    structured_content: dict[str, Any] = {"computer": computer}
    if structured:
        computer = structured.get("computer", {})
        structured_content.update({key: value for key, value in structured.items() if key != "computer"})
        structured_content["computer"].update(computer)
    return {"content": content or [], "isError": error, "structuredContent": structured_content}


def _validation_error_result(
    arguments: Mapping[str, object], message: str
) -> StructuredToolResult:
    raw_action = arguments.get("action")
    action = raw_action if isinstance(raw_action, str) else "action"
    return _result(action, content=[text_block(message)])


async def _computer(registry: ToolRegistry, args: dict[str, Any], abort_signal: AbortSignal) -> StructuredToolResult:
    action = args["action"]
    state: ScreenState | None = None
    control = "idle"
    content: list[dict[str, Any]] = []
    structured: dict[str, Any] | None = None
    screenshot = False
    error = True
    diagnostic = None
    run = _InputRun()
    handled: _Handled | None = None
    backend = registry.computer_backend

    try:
        if backend is None:
            raise _BadAction("no computer backend is available on this machine")
        if "element_id" in args and action not in ELEMENT_ACTIONS and action not in {"read_text", "edit_text"}:
            raise _BadAction("element_id is only for press, focus, set_value, select_text, read_text, and edit_text")
        if "occurrence" in args and action != "select_text":
            raise _BadAction("occurrence is only for select_text")
        if "start_line" in args and action != "read_text":
            raise _BadAction("start_line is only for read_text")
        if action == "batch":
            if "actions" not in args:
                raise _BadAction("batch requires actions")
            if args.keys() - {"action", "actions", "display"}:
                raise _BadAction("put member fields inside actions")
            result = await _batch(registry, backend, args)
            registry._computer_noop = None
            return result
        if "edits" in args and action != "edit_text":
            raise _BadAction("edits is only for edit_text")
        if "actions" in args:
            raise _BadAction("actions is only for batch")
        state = await _guard(registry, backend)
        if prepare := _INPUT_ACTIONS.get(action):
            dispatch = prepare(registry, backend, args, state)
            await run.execute(registry, backend, action, state.frontmost_bundle_id, dispatch, split_key=bool(
                action == "key" and (args.get("hold") or args.get("release"))
            ))
            state = None
            handled, state = await _capture_followup(registry, backend, args, run.capture_bundle)
        elif action == "edit_text":
            handled = await _edit_text(backend, args, state, abort_signal)
        elif reader := _READ_ACTIONS.get(action):
            handled = await reader(registry, backend, args)
        else:
            raise _BadAction(f"unknown action {action!r}")
        content = handled.content or []
        structured = handled.structured
        screenshot = handled.screenshot
        error = handled.error
    except _BadAction as exc:
        content = [text_block(str(exc))]
    except ComputerError as exc:
        if isinstance(exc, _GuardError):
            state = exc.state
        elif run.completed or exc.completed:
            state = None
        control = _control(exc)
        completed = run.completed or exc.completed
        if exc.show_in_receipt:
            diagnostic = message = exc.message
        else:
            message = _REFUSAL_REASON.get(exc.code, exc.message)
        prefix = f"{action} done; screenshot failed" if completed else f"{action} failed"
        if completed and action in ELEMENT_ACTIONS:
            message += "; use observe before another action"
        content = [text_block(f"{prefix}: {message}")]
        error = not completed
    except (ValueError, OSError) as exc:
        content = [text_block(f"{action} failed: {exc}")]

    previous = registry._computer_noop
    registry._computer_noop = None
    if handled is not None and not error and state is not None:
        bundle = state.frontmost_bundle_id
        if run.completed and bundle and run.outcome is not None and _unchanged(run.outcome):
            key = _input_key(action, args)
            count = min(previous[2] + 1, 3) if previous and previous[:2] == (bundle, key) else 1
            registry._computer_noop = (bundle, key, count)
            if count == 3:
                content.insert(0, text_block(f"{action} done; {_NO_PROGRESS}"))
                error = True
        elif action in _READ_ACTIONS and previous and previous[0] == bundle:
            registry._computer_noop = previous

    if run.unavailable:
        structured = {"computer": {"settle_unavailable": True}}
        content.append(text_block(_SETTLE_UNAVAILABLE))
    if run.outcome is not None:
        structured = {"computer": {"settle": asdict(run.outcome)}}
        if _unchanged(run.outcome):
            content.append(text_block(_NO_VISIBLE_CHANGE))
    if run.value_differs:
        structured = {"computer": {**(structured or {}).get("computer", {}), "value_differs": True}}
        content.append(text_block(_VALUE_DIFFERS))
    kill_switch_available = backend.kill_switch_available if backend is not None else None
    return _result(
        action,
        state=state,
        control=control,
        content=content,
        structured=structured,
        screenshot=screenshot,
        error=error,
        diagnostic=diagnostic,
        kill_switch_available=kill_switch_available,
    )


_POINT_SCHEMA = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}
_FIELDS = {
    "element_id": {"type": "string", "maxLength": 40},
    "coordinate": _POINT_SCHEMA,
    "start_coordinate": _POINT_SCHEMA,
    "path": {"type": "array", "items": _POINT_SCHEMA, "minItems": 1},
    "text": {"type": "string"},
    "modifiers": {"type": "array", "items": {"type": "string"}},
    "repeat": {"type": "integer", "minimum": 1, "maximum": 100},
    "hold": {"type": "boolean"},
    "release": {"type": "boolean"},
    "duration": {"type": "number", "minimum": 0, "maximum": MAX_WAIT_S},
    "scroll_direction": {"type": "string", "enum": list(_SCROLL_UNIT)},
    "scroll_amount": {"type": "integer", "minimum": 1, "maximum": 2**31 - 1},
    "display": {"type": "integer", "minimum": 0},
    "occurrence": {"type": "integer", "minimum": 1, "maximum": 1_000,
                   "description": "For select_text only: which match to select when the text occurs more than once."},
    "start_line": {"type": "integer", "minimum": 1, "maximum": 1_000_000,
                   "description": "For read_text only: first line to return (default 1)."},
}
_PARAMETERS = {
    "type": "object", "required": ["action"], "additionalProperties": False,
    "properties": {
        "action": {"type": "string", "enum": [*_READ_ACTIONS, *_INPUT_ACTIONS, "edit_text", "batch"]},
        **_FIELDS,
        "edits": {
            "type": "array", "minItems": 1, "maxItems": MAX_EDIT_OPERATIONS,
            "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "old": {"type": "string", "minLength": 1},
                    "new": {"type": "string"},
                    "occurrence": {"type": "integer", "minimum": 1, "maximum": 1_000},
                    "append": {"type": "string", "minLength": 1},
                    "require_suffix": {"type": "string"},
                },
            },
        },
        "actions": {
            "type": "array", "minItems": BATCH_MIN, "maxItems": BATCH_MAX,
            "items": {
                "type": "object", "required": ["action"], "additionalProperties": False,
                "properties": {
                    "action": {"type": "string", "enum": list(_BATCH_FIELDS)},
                    **{name: schema for name, schema in _FIELDS.items() if name not in ("display", "start_line")},
                },
            },
        },
    },
}


def register(registry: ToolRegistry) -> None:
    if not registry.computer_enabled:
        return
    registry.register_session_tool(
        "computer", _computer, binding="loop", approval_subject="action",
        description=(
            "Control the desktop. Use observe for a screenshot plus accessibility ids. "
            "Use press, focus, or set_value with a fresh element_id; if unsupported, use a separate coordinate action. "
            "Use read_text with a text element_id for its exact text, a window of lines; continue with start_line. "
            "read_text keeps the element_id valid until the next input. "
            "edit_text takes a fresh editable element_id and up to 32 literal edits (16 KiB total): "
            "{old, new, occurrence?} replaces exact text (new='' deletes; pass a 1-based occurrence if old repeats), "
            "or {append, require_suffix?} appends. All anchors and suffixes match the same live value before one write. "
            "Cancellation before dispatch prevents a write; afterward the tool waits for the one helper outcome. "
            "The result is a receipt, not the text. If the write outcome is unverified, observe and read_text before retrying. "
            "Saving requires a separate key action. "
            "For selection-based editing, select_text selects exact existing text (pass occurrence if it repeats): "
            "replace with batch[select_text, type], delete with batch[select_text, key delete], "
            "insert after with batch[select_text, key right, type], insert before with batch[select_text, key left, type]. "
            "Input returns a fresh screenshot. Batch 2–5 discrete actions with one final screenshot; "
            "an element action may only come first. Batch only stable sequences that do not need intermediate inspection. "
            "Use separate calls and fresh observation for app switches, async updates, destructive ambiguity, "
            "or another element action. Do not batch key holds or releases."
        ),
        parameters=_PARAMETERS, validation_error_result=_validation_error_result,
    )
