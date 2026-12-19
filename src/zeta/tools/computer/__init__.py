"""Canonical ``computer`` tool backed by a per-session ``ComputerExecutor``."""

from __future__ import annotations

import asyncio
import base64
import io
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ...protocol.types import StructuredToolResult, ToolImageBlock
from .._action_metadata import ToolAction
from .._results import _error_result, _success_result, text_block
from ..registry import ToolRegistry
from . import target as _target
from .executor import ComputerExecutor, ExecutorFailure, Point, format_failure
from .scaling import (
    OutOfBounds,
    ScreenGeometry,
    fit,
    region_to_frame_box,
    to_local,
    to_model,
)

_POINTER_CLICK_MEMBERS = frozenset(
    {
        "left_click",
        "right_click",
        "middle_click",
        "double_click",
        "triple_click",
    }
)

_ACTIONS: dict[str, ToolAction] = {
    "screenshot": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action"}),
        requires_approval=True,
        capability_class="read",
    ),
    "zoom": ToolAction(
        required_fields=frozenset({"region"}),
        allowed_fields=frozenset({"action", "region"}),
        requires_approval=True,
        capability_class="read",
    ),
    "left_click": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action", "coordinate", "text"}),
        requires_approval=True,
        capability_class="write",
    ),
    "right_click": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action", "coordinate", "text"}),
        requires_approval=True,
        capability_class="write",
    ),
    "middle_click": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action", "coordinate", "text"}),
        requires_approval=True,
        capability_class="write",
    ),
    "double_click": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action", "coordinate", "text"}),
        requires_approval=True,
        capability_class="write",
    ),
    "triple_click": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action", "coordinate", "text"}),
        requires_approval=True,
        capability_class="write",
    ),
    "left_click_drag": ToolAction(
        required_fields=frozenset({"start_coordinate", "coordinate"}),
        allowed_fields=frozenset({"action", "start_coordinate", "coordinate", "text"}),
        requires_approval=True,
        capability_class="write",
    ),
    "mouse_move": ToolAction(
        required_fields=frozenset({"coordinate"}),
        allowed_fields=frozenset({"action", "coordinate"}),
        requires_approval=True,
        capability_class="write",
    ),
    "left_mouse_down": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action", "coordinate"}),
        requires_approval=True,
        capability_class="write",
    ),
    "left_mouse_up": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action", "coordinate"}),
        requires_approval=True,
        capability_class="write",
    ),
    "cursor_position": ToolAction(
        required_fields=frozenset(),
        allowed_fields=frozenset({"action"}),
        requires_approval=True,
        capability_class="read",
    ),
    "scroll": ToolAction(
        required_fields=frozenset({"scroll_direction", "scroll_amount"}),
        allowed_fields=frozenset(
            {"action", "scroll_direction", "scroll_amount", "coordinate", "text"}
        ),
        requires_approval=True,
        capability_class="write",
    ),
    "type": ToolAction(
        required_fields=frozenset({"text"}),
        allowed_fields=frozenset({"action", "text"}),
        requires_approval=True,
        capability_class="write",
    ),
    "key": ToolAction(
        required_fields=frozenset({"text"}),
        allowed_fields=frozenset({"action", "text", "repeat"}),
        requires_approval=True,
        capability_class="write",
    ),
    "hold_key": ToolAction(
        required_fields=frozenset({"text", "duration"}),
        allowed_fields=frozenset({"action", "text", "duration"}),
        requires_approval=True,
        capability_class="write",
    ),
    "wait": ToolAction(
        required_fields=frozenset({"duration"}),
        allowed_fields=frozenset({"action", "duration"}),
        requires_approval=True,
        capability_class="read",
    ),
}

_COORDINATE_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "integer"},
    "minItems": 2,
    "maxItems": 2,
}
_REGION_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "integer"},
    "minItems": 4,
    "maxItems": 4,
}
_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(_ACTIONS)},
        "coordinate": _COORDINATE_SCHEMA,
        "start_coordinate": _COORDINATE_SCHEMA,
        "region": _REGION_SCHEMA,
        "text": {"type": "string"},
        "scroll_direction": {
            "type": "string",
            "enum": ["up", "down", "left", "right"],
        },
        "scroll_amount": {"type": "integer", "minimum": 0},
        "repeat": {"type": "integer", "minimum": 1},
        "duration": {"type": "number", "minimum": 0, "maximum": 300},
    },
    "required": ["action"],
    "additionalProperties": False,
}


@dataclass(slots=True)
class ComputerState:
    """Per-session screenshot geometry and returned image size."""

    last_geometry: ScreenGeometry | None = None
    last_image_size: tuple[int, int] | None = None


def _parse_modifiers(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, str) or not raw.strip():
        return ()
    return tuple(part.strip() for part in raw.split("+") if part.strip())


def _resize_png(image_bytes: bytes, target_width: int, target_height: int) -> tuple[bytes, int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as opened:
        image = opened.convert("RGB")
    if image.size != (target_width, target_height):
        image = image.resize((target_width, target_height), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), image.width, image.height


def _crop_and_resize_png(
    image_bytes: bytes, box: tuple[int, int, int, int]
) -> tuple[bytes, int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as opened:
        cropped = opened.convert("RGB").crop(box)
    target_width, target_height = fit(cropped.width, cropped.height)
    if cropped.size != (target_width, target_height):
        cropped = cropped.resize(
            (target_width, target_height), Image.Resampling.LANCZOS
        )
    buffer = io.BytesIO()
    cropped.save(buffer, format="PNG")
    return buffer.getvalue(), cropped.width, cropped.height


def _image_result(
    label: str,
    png_bytes: bytes,
    width: int,
    height: int,
    *,
    original_width: int,
    original_height: int,
) -> StructuredToolResult:
    image_block: ToolImageBlock = {
        "type": "image",
        "data": base64.b64encode(png_bytes).decode("ascii"),
        "mimeType": "image/png",
        "width": width,
        "height": height,
        "size": len(png_bytes),
    }
    return {
        "content": [text_block(f"{label} {width}x{height}"), image_block],
        "isError": False,
        "structuredContent": {
            "format": "png",
            "width": width,
            "height": height,
            "original": {"width": original_width, "height": original_height},
        },
    }


def _failure_result(exc: ExecutorFailure) -> StructuredToolResult:
    return _error_result(format_failure(exc))


def _optional_point(
    geometry: ScreenGeometry, arguments: Mapping[str, Any]
) -> Point | None:
    coord = arguments.get("coordinate")
    return to_local(geometry, coord[0], coord[1]) if coord is not None else None


def _ok(effect: str | None) -> StructuredToolResult:
    return _success_result(text_block("OK" if effect is None else effect))


async def _act_wait(
    _executor: ComputerExecutor,
    _state: ComputerState,
    _geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    duration = float(arguments["duration"])
    if duration > 0:
        await asyncio.sleep(duration)
    return _ok(None)


async def _act_screenshot(
    executor: ComputerExecutor,
    state: ComputerState,
    _geometry: ScreenGeometry | None,
    _arguments: Mapping[str, Any],
) -> StructuredToolResult:
    frame = await executor.capture()
    target_w, target_h = fit(frame.width, frame.height)
    png_bytes, ret_w, ret_h = await asyncio.to_thread(
        _resize_png, frame.image, target_w, target_h
    )
    state.last_geometry = ScreenGeometry(
        frame_width=frame.width,
        frame_height=frame.height,
        scale=frame.scale,
        image_width=ret_w,
        image_height=ret_h,
        target=frame.target,
    )
    state.last_image_size = (ret_w, ret_h)
    return _image_result(
        "screenshot",
        png_bytes,
        ret_w,
        ret_h,
        original_width=frame.width,
        original_height=frame.height,
    )


async def _act_zoom(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    box = region_to_frame_box(geometry, arguments["region"])
    frame = await executor.capture()
    if (
        frame.target != geometry.target
        or frame.width != geometry.frame_width
        or frame.height != geometry.frame_height
    ):
        return _error_result("stale: target or frame size changed; take a screenshot")
    png_bytes, ret_w, ret_h = await asyncio.to_thread(
        _crop_and_resize_png, frame.image, box
    )
    return _image_result(
        "zoom",
        png_bytes,
        ret_w,
        ret_h,
        original_width=box[2] - box[0],
        original_height=box[3] - box[1],
    )


async def _act_cursor_position(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    _arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    target, point = await executor.cursor_position()
    if target != geometry.target:
        return _error_result("stale: take a screenshot")
    mx, my = to_model(geometry, point)
    return _success_result(text_block(f"{mx}, {my}"))


async def _act_pointer_click(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    effect = await executor.pointer(
        arguments["action"],
        geometry.target,
        _optional_point(geometry, arguments),
        modifiers=_parse_modifiers(arguments.get("text")),
    )
    return _ok(effect)


async def _act_left_click_drag(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    start = arguments["start_coordinate"]
    end = arguments["coordinate"]
    effect = await executor.pointer(
        "left_click_drag",
        geometry.target,
        to_local(geometry, start[0], start[1]),
        end=to_local(geometry, end[0], end[1]),
        modifiers=_parse_modifiers(arguments.get("text")),
    )
    return _ok(effect)


async def _act_mouse_move(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    coord = arguments["coordinate"]
    effect = await executor.pointer(
        "mouse_move",
        geometry.target,
        to_local(geometry, coord[0], coord[1]),
    )
    return _ok(effect)


async def _act_mouse_button(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    effect = await executor.pointer(
        arguments["action"],
        geometry.target,
        _optional_point(geometry, arguments),
    )
    return _ok(effect)


async def _act_scroll(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    effect = await executor.scroll(
        geometry.target,
        _optional_point(geometry, arguments),
        arguments["scroll_direction"],
        arguments["scroll_amount"],
        modifiers=_parse_modifiers(arguments.get("text")),
    )
    return _ok(effect)


async def _act_type(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    return _ok(await executor.type_text(geometry.target, arguments["text"]))


async def _act_key(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    effect = await executor.key(
        geometry.target,
        arguments["text"],
        repeat=arguments.get("repeat", 1),
    )
    return _ok(effect)


async def _act_hold_key(
    executor: ComputerExecutor,
    _state: ComputerState,
    geometry: ScreenGeometry | None,
    arguments: Mapping[str, Any],
) -> StructuredToolResult:
    assert geometry is not None
    effect = await executor.key(
        geometry.target,
        arguments["text"],
        hold_seconds=float(arguments["duration"]),
    )
    return _ok(effect)


_ActionHandler = Callable[
    [ComputerExecutor, ComputerState, ScreenGeometry | None, Mapping[str, Any]],
    Awaitable[StructuredToolResult],
]

_ACTION_DISPATCH: dict[str, tuple[bool, _ActionHandler]] = {
    "wait": (False, _act_wait),
    "screenshot": (False, _act_screenshot),
    "zoom": (True, _act_zoom),
    "cursor_position": (True, _act_cursor_position),
    **{member: (True, _act_pointer_click) for member in _POINTER_CLICK_MEMBERS},
    "left_click_drag": (True, _act_left_click_drag),
    "mouse_move": (True, _act_mouse_move),
    "left_mouse_down": (True, _act_mouse_button),
    "left_mouse_up": (True, _act_mouse_button),
    "scroll": (True, _act_scroll),
    "type": (True, _act_type),
    "key": (True, _act_key),
    "hold_key": (True, _act_hold_key),
}


def _make_handler(executor: ComputerExecutor, state: ComputerState):
    async def _computer(
        _registry: ToolRegistry,
        arguments: dict[str, Any],
    ) -> StructuredToolResult:
        action = arguments["action"]
        entry = _ACTION_DISPATCH.get(action)
        if entry is None:
            return _error_result(f"bad_request: unsupported action {action!r}")
        needs_geometry, handler = entry
        geometry = state.last_geometry
        if needs_geometry and geometry is None:
            return _error_result("bad_request: take a screenshot first")
        try:
            return await handler(executor, state, geometry, arguments)
        except asyncio.CancelledError:
            raise
        except OutOfBounds as exc:
            return _error_result(f"bad_request: {exc}")
        except ExecutorFailure as exc:
            return _failure_result(exc)
        except Exception as exc:  # noqa: BLE001 - executor boundary maps unexpected errors to internal
            return _error_result(f"internal: {type(exc).__name__}")

    return _computer


def register(registry: ToolRegistry) -> None:
    """Register the ``computer`` tool on a root registry with an executor."""

    executor = registry.computer_executor
    if executor is None:
        return
    state = ComputerState()

    def client_tool_marker() -> Mapping[str, object]:
        width, height = state.last_image_size or executor.initial_image_size()
        return {
            "kind": "computer",
            "image_width": width,
            "image_height": height,
            "zoom": True,
        }

    registry.register_session_tool(
        "computer",
        _make_handler(executor, state),
        binding="loop",
        description="Inspect and interact with a target window through the configured computer executor.",
        parameters=_PARAMETERS,
        actions=_ACTIONS,
        parallel_safe=False,
        requires_approval=True,
        client_tool=client_tool_marker,
        halt_group="computer",
    )
    registry.register_session_tool(
        "computer_target",
        _target.make_handler(executor),
        binding="loop",
        description=_target.DESCRIPTION,
        parameters=_target.PARAMETERS,
        actions=_target.ACTIONS,
        parallel_safe=False,
        requires_approval=True,
        halt_group="computer",
    )


__all__ = ["ComputerState", "register"]
