"""provider-neutral native desktop computer tool."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from ...config.settings import computer_allow_guidance
from ...media.image_normalization import normalize_image_bytes
from ...protocol.types import StructuredToolResult
from .._results import text_block
from ..registry import ToolRegistry
from .backend import (
    ELEMENT_ACTIONS,
    Button,
    ComputerBackend,
    ComputerError,
    ElementAction,
    Modifiers,
    ScreenState,
)
from .observation import describe_snapshot, valid_element_id
from .projection import KILL_SHORTCUT, KILL_SWITCH_WARNING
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
    expected_bundle: str | None = None


_ActionHandler = Callable[[ToolRegistry, ComputerBackend, dict[str, Any]], Awaitable[_Handled]]


@dataclass(frozen=True, slots=True)
class _ActionSpec:
    handler: _ActionHandler
    followup_capture: bool = False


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
    if expected_bundle is not None and state.frontmost_bundle_id != expected_bundle:
        raise _GuardError("not_permitted", "frontmost app changed", state)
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


def _element_action(action: ElementAction) -> _ActionHandler:
    async def handle(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
        element_id = args.get("element_id")
        if not valid_element_id(element_id):
            raise _BadAction(f"{action} requires an element_id from observe")
        if any(key in args for key in ("coordinate", "start_coordinate", "path", "modifiers")):
            raise _BadAction("use either an element action or a separate coordinate action")
        text = args.get("text")
        if action == "set_value" and (not isinstance(text, str) or len(text.encode("utf-8")) > 16_384):
            raise _BadAction("set_value requires text of at most 16384 UTF-8 bytes")
        if action != "set_value" and "text" in args:
            raise _BadAction(f"{action} does not take text")
        bundle = (await _guard(registry, backend)).frontmost_bundle_id
        if not bundle:
            raise _BadAction("no frontmost app; take a fresh observation with observe")
        await backend.element_action(action, element_id, bundle, text)
        return _Handled(expected_bundle=bundle)

    return handle


def _click(button: Button, count: int) -> _ActionHandler:
    async def handle(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
        point = _point(registry.computer_geometry, args)
        if point is None:
            point = await backend.cursor_position()
        modifiers = _modifiers(args)
        if modifiers:
            await backend.click(*(point or (None, None)), button, count, modifiers)
        else:
            await backend.click(*(point or (None, None)), button, count)
        return _Handled()

    return handle


async def _move(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    point = _point(registry.computer_geometry, args)
    if point is None:
        raise _BadAction("mouse_move requires coordinate")
    await backend.move(*point)
    return _Handled()


async def _drag(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    raw_path = args.get("path")
    if raw_path is not None:
        if not isinstance(raw_path, list) or not raw_path:
            raise _BadAction("path must be a nonempty list of coordinates")
        path = [_point(registry.computer_geometry, {"coordinate": value}) for value in raw_path]
    else:
        start = _point(registry.computer_geometry, args, "start_coordinate")
        end = _point(registry.computer_geometry, args)
        if start is None or end is None:
            raise _BadAction("drag requires start_coordinate and coordinate")
        path = [start, end]
    await backend.drag(path)
    return _Handled()


async def _mouse_down(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    point = _point(registry.computer_geometry, args)
    if point is None:
        raise _BadAction("mouse_down requires coordinate")
    await backend.mouse_down(*point, "left")
    return _Handled()


async def _mouse_up(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    point = _point(registry.computer_geometry, args)
    if point is None:
        raise _BadAction("mouse_up requires coordinate")
    await backend.mouse_up(*point, "left")
    return _Handled()


async def _type_text(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    text = args.get("text")
    if type(text) is not str or not text:
        raise _BadAction("type requires nonempty text")
    await backend.type_text(text)
    return _Handled()


async def _key(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    text = args.get("text")
    if type(text) is not str or not text:
        raise _BadAction("key requires a nonempty key combo in text")
    repeat = args.get("repeat", 1)
    if type(repeat) is not int or not 1 <= repeat <= 100:
        raise _BadAction("repeat must be an integer from 1 to 100")
    hold = args.get("hold", False)
    release = args.get("release", False)
    if type(hold) is not bool or type(release) is not bool or hold and release:
        raise _BadAction("hold and release must be exclusive boolean flags")
    await backend.key(text, repeat, hold, release)
    return _Handled()


async def _scroll(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    point = _point(registry.computer_geometry, args)
    if point is None:
        point = await backend.cursor_position()
    x, y = point
    direction = args.get("scroll_direction")
    amount = args.get("scroll_amount", 1)
    if direction not in _SCROLL_UNIT:
        raise _BadAction("scroll_direction must be up, down, left, or right")
    if type(amount) is not int or amount < 1:
        raise _BadAction("scroll_amount must be a positive integer")
    dx, dy = _SCROLL_UNIT[direction]
    modifiers = _modifiers(args)
    if modifiers:
        await backend.scroll(x, y, dx * amount, dy * amount, modifiers)
    else:
        await backend.scroll(x, y, dx * amount, dy * amount)
    return _Handled()


async def _cursor_position(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    geometry = registry.computer_geometry
    if geometry is None:
        raise _BadAction("take a screenshot before reading the cursor position")
    x, y = to_model_point(geometry, *await backend.cursor_position())
    return _Handled([text_block(f"cursor_position x={x} y={y}")], {"x": x, "y": y})


async def _wait(registry: ToolRegistry, backend: ComputerBackend, args: dict[str, Any]) -> _Handled:
    duration = args.get("duration", 1)
    if type(duration) not in (int, float) or not 0 <= duration <= 10:
        raise _BadAction("duration must be between 0 and 10 seconds")
    await asyncio.sleep(duration)
    return _Handled()


_ACTION_HANDLERS: dict[str, _ActionSpec] = {
    "screenshot": _ActionSpec(_screenshot),
    "observe": _ActionSpec(_observe),
    "press": _ActionSpec(_element_action("press"), followup_capture=True),
    "focus": _ActionSpec(_element_action("focus"), followup_capture=True),
    "set_value": _ActionSpec(_element_action("set_value"), followup_capture=True),
    "left_click": _ActionSpec(_click("left", 1), followup_capture=True),
    "right_click": _ActionSpec(_click("right", 1), followup_capture=True),
    "middle_click": _ActionSpec(_click("middle", 1), followup_capture=True),
    "double_click": _ActionSpec(_click("left", 2), followup_capture=True),
    "triple_click": _ActionSpec(_click("left", 3), followup_capture=True),
    "mouse_move": _ActionSpec(_move, followup_capture=True),
    "left_click_drag": _ActionSpec(_drag, followup_capture=True),
    "left_mouse_down": _ActionSpec(_mouse_down, followup_capture=True),
    "left_mouse_up": _ActionSpec(_mouse_up, followup_capture=True),
    "type": _ActionSpec(_type_text, followup_capture=True),
    "key": _ActionSpec(_key, followup_capture=True),
    "scroll": _ActionSpec(_scroll, followup_capture=True),
    "cursor_position": _ActionSpec(_cursor_position),
    "wait": _ActionSpec(_wait, followup_capture=True),
}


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


async def run_action(registry: ToolRegistry, raw_action: object, args: dict[str, Any]) -> StructuredToolResult:
    action = raw_action if isinstance(raw_action, str) else "action"
    state: ScreenState | None = None
    control = "idle"
    content: list[dict[str, Any]] = []
    structured: dict[str, Any] | None = None
    screenshot = False
    error = True
    diagnostic = None
    completed = False
    backend = registry.computer_backend
    spec = _ACTION_HANDLERS.get(action)

    try:
        if not isinstance(raw_action, str):
            raise _BadAction("action must be a string")
        if backend is None:
            raise _BadAction("no computer backend is available on this machine")
        if spec is None:
            raise _BadAction(f"unknown action {action!r}")
        if "element_id" in args and action not in ELEMENT_ACTIONS:
            raise _BadAction("element_id is only for press, focus, and set_value")
        state = await _guard(registry, backend)
        handled = await spec.handler(registry, backend, args)
        completed = True
        if spec.followup_capture:
            state = None
            handled, state = await _capture_followup(registry, backend, args, handled.expected_bundle)
        content = handled.content or []
        structured = handled.structured
        screenshot = handled.screenshot
        error = False
    except _BadAction as exc:
        content = [text_block(str(exc))]
    except ComputerError as exc:
        if isinstance(exc, _GuardError):
            state = exc.state
        elif exc.completed:
            state = None
        control = "denied" if exc.code == "not_allowed" else "killed" if exc.code == "killed" else "idle"
        completed = completed or exc.completed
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

    kill_switch_available = backend.kill_switch_available if backend is not None else None
    if kill_switch_available is False:
        content.append(text_block(KILL_SWITCH_WARNING))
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


async def _computer(registry: ToolRegistry, arguments: dict[str, Any]) -> StructuredToolResult:
    return await run_action(registry, arguments.get("action"), arguments)


def register(registry: ToolRegistry) -> None:
    if not registry.computer_enabled:
        return
    registry.register_session_tool("computer", _computer, binding="loop", approval_subject="action", description="Control the desktop. Use observe for a screenshot plus accessibility ids. Use press, focus, or set_value with a fresh element_id; if unsupported, use a separate coordinate action. Input returns a fresh screenshot.", parameters={"type": "object", "properties": {"action": {"type": "string", "enum": list(_ACTION_HANDLERS)}, "element_id": {"type": "string", "maxLength": 40}, "coordinate": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}, "start_coordinate": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}, "path": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}, "minItems": 1}, "text": {"type": "string"}, "modifiers": {"type": "array", "items": {"type": "string"}}, "repeat": {"type": "integer", "minimum": 1, "maximum": 100}, "hold": {"type": "boolean"}, "release": {"type": "boolean"}, "duration": {"type": "number", "minimum": 0, "maximum": 10}, "scroll_direction": {"type": "string", "enum": list(_SCROLL_UNIT)}, "scroll_amount": {"type": "integer", "minimum": 1}, "display": {"type": "integer", "minimum": 0}}, "required": ["action"], "additionalProperties": False}, validation_error_result=_validation_error_result)
