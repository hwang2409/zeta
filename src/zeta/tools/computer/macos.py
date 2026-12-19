"""macOS computer-use executor backed by the ZetaComputer unix-socket helper."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import uuid
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, get_args

from ...config.computer_paths import DEFAULT_SOCKET_PATH
from .executor import (
    ExecutorFailure,
    FailureKind,
    Frame,
    LaunchedApp,
    Point,
    SelectedTarget,
    TargetApp,
    TargetWindow,
)

logger = logging.getLogger(__name__)

INITIAL_IMAGE_SIZE: tuple[int, int] = (1280, 800)
_SOCKET_READ_LIMIT = 32 * 1024 * 1024  # Retina PNG replies in base64 can exceed 64 KiB.
_VALID_FAILURE_KINDS: frozenset[str] = frozenset(get_args(FailureKind))

_CLICK_SPECS: dict[str, tuple[str, int]] = {
    "left_click": ("left", 1),
    "right_click": ("right", 1),
    "middle_click": ("middle", 1),
    "double_click": ("left", 2),
    "triple_click": ("left", 3),
}

_SCROLL_DIRECTIONS: dict[str, tuple[int, int]] = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (1, 0),
    "right": (-1, 0),
}


def _map_failure_kind(raw: object) -> FailureKind:
    """Map a helper wire failure kind to a valid ``FailureKind``."""

    if isinstance(raw, str) and raw in _VALID_FAILURE_KINDS:
        return raw  # type: ignore[return-value]
    return "internal"


def _failure_from_reply(reply: Mapping[str, Any]) -> ExecutorFailure:
    kind = _map_failure_kind(reply.get("kind"))
    raw_message = reply.get("message")
    message = (
        raw_message
        if isinstance(raw_message, str) and raw_message
        else "computer helper reported a failure"
    )
    completed = reply.get("completed") is True
    return ExecutorFailure(kind, message, completed=completed)


def _encode_request(
    req_id: str, op: str, payload: Mapping[str, Any] | None = None
) -> bytes:
    body: dict[str, Any] = {"id": req_id, "op": op}
    if payload:
        body.update(payload)
    return (json.dumps(body, separators=(",", ":")) + "\n").encode("utf-8")


def _decode_reply(line: bytes, expected_id: str) -> dict[str, Any]:
    try:
        parsed = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExecutorFailure("internal", f"invalid helper reply: {exc}") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("ok"), bool):
        raise ExecutorFailure("internal", "malformed reply from computer helper")
    if parsed.get("id") != expected_id:
        raise ExecutorFailure(
            "internal",
            f"mismatched reply id from computer helper: expected {expected_id!r}, got {parsed.get('id')!r}",
        )
    return parsed


def _optional_effect(reply: Mapping[str, Any]) -> str | None:
    effect = reply.get("effect")
    return effect if isinstance(effect, str) else None


def _parse_cursor(reply: Mapping[str, Any]) -> tuple[str, Point]:
    target = reply.get("target")
    x = reply.get("x")
    y = reply.get("y")
    if (
        not isinstance(target, str)
        or not isinstance(x, int | float)
        or isinstance(x, bool)
        or not isinstance(y, int | float)
        or isinstance(y, bool)
    ):
        raise ExecutorFailure("internal", "invalid cursor_position reply")
    return (target, (float(x), float(y)))


def _parse_targets(reply: Mapping[str, Any]) -> tuple[TargetApp, ...]:
    raw_targets = reply.get("targets")
    if not isinstance(raw_targets, list):
        raise ExecutorFailure("internal", "malformed targets reply from helper")
    apps: list[TargetApp] = []
    for raw_app in raw_targets:
        if not isinstance(raw_app, Mapping):
            raise ExecutorFailure("internal", "malformed targets reply from helper")
        bundle_id = raw_app.get("bundle_id")
        pid = raw_app.get("pid")
        raw_windows = raw_app.get("windows")
        if (
            not isinstance(bundle_id, str)
            or not bundle_id
            or type(pid) is not int
            or not isinstance(raw_windows, list)
        ):
            raise ExecutorFailure("internal", "malformed targets reply from helper")
        windows: list[TargetWindow] = []
        for raw_window in raw_windows:
            if not isinstance(raw_window, Mapping):
                raise ExecutorFailure("internal", "malformed targets reply from helper")
            window_id = raw_window.get("id")
            title = raw_window.get("title", "")
            if type(window_id) is not int or not isinstance(title, str):
                raise ExecutorFailure("internal", "malformed targets reply from helper")
            windows.append(TargetWindow(id=window_id, title=title))
        apps.append(TargetApp(bundle_id=bundle_id, pid=pid, windows=tuple(windows)))
    return tuple(apps)


def _parse_selected_target(reply: Mapping[str, Any]) -> SelectedTarget:
    target = reply.get("target")
    title = reply.get("title", "")
    if not isinstance(target, str) or not target or not isinstance(title, str):
        raise ExecutorFailure("internal", "malformed select reply from helper")
    return SelectedTarget(target=target, title=title)


def _parse_launched_app(reply: Mapping[str, Any]) -> LaunchedApp:
    bundle_id = reply.get("bundle_id")
    pid = reply.get("pid")
    if not isinstance(bundle_id, str) or not bundle_id or type(pid) is not int:
        raise ExecutorFailure("internal", "malformed launch reply from helper")
    return LaunchedApp(bundle_id=bundle_id, pid=pid)


async def send_helper_request(
    socket_path: Path,
    op: str,
    payload: Mapping[str, Any] | None = None,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Send one short-lived request to the helper socket and return its reply."""

    req_id = "1"
    raw = _encode_request(req_id, op, payload)

    async def _run() -> dict[str, Any]:
        reader, writer = await asyncio.open_unix_connection(
            str(socket_path), limit=_SOCKET_READ_LIMIT
        )
        try:
            writer.write(raw)
            await writer.drain()
            line = await reader.readline()
            if not line:
                raise ExecutorFailure("internal", "computer helper closed the connection")
            reply = _decode_reply(line, req_id)
            if not reply["ok"]:
                raise _failure_from_reply(reply)
            return reply
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    if timeout is None:
        return await _run()
    return await asyncio.wait_for(_run(), timeout=timeout)


class MacOSComputerExecutor:
    """``ComputerExecutor`` over one persistent asyncio unix-socket connection."""

    def __init__(
        self,
        *,
        socket_path: Path | None = None,
        session_id: str | None = None,
    ) -> None:
        self._socket_path = socket_path
        self._session_id = session_id or f"pid-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._lease_id: str | None = None
        self._next_id = 0
        self._lock = asyncio.Lock()

    def _resolved_socket_path(self) -> Path:
        return DEFAULT_SOCKET_PATH if self._socket_path is None else self._socket_path

    def initial_image_size(self) -> tuple[int, int]:
        return INITIAL_IMAGE_SIZE

    def _next_request_id(self) -> str:
        self._next_id += 1
        return str(self._next_id)

    def _drop_connection(self) -> None:
        writer, self._writer = self._writer, None
        self._reader = None
        self._lease_id = None
        if writer is not None:
            with suppress(Exception):
                writer.close()

    async def _exchange_locked(
        self, op: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        reader = self._reader
        writer = self._writer
        if reader is None or writer is None or writer.is_closing():
            self._drop_connection()
            raise ExecutorFailure("internal", "computer helper connection is not open")
        req_id = self._next_request_id()
        raw = _encode_request(req_id, op, payload)
        try:
            writer.write(raw)
            await writer.drain()
            line = await reader.readline()
        except asyncio.CancelledError:
            self._drop_connection()
            raise
        except (OSError, ValueError) as exc:
            self._drop_connection()
            raise ExecutorFailure(
                "internal", f"computer helper connection lost: {exc}"
            ) from exc
        if not line:
            self._drop_connection()
            raise ExecutorFailure("internal", "computer helper closed the connection")
        try:
            reply = _decode_reply(line, req_id)
        except ExecutorFailure:
            self._drop_connection()
            raise
        if not reply["ok"]:
            raise _failure_from_reply(reply)
        return reply

    async def _ensure_connected_locked(self) -> None:
        if (
            self._reader is not None
            and self._writer is not None
            and not self._writer.is_closing()
            and self._lease_id is not None
        ):
            return
        self._drop_connection()
        socket_path = self._resolved_socket_path()
        try:
            reader, writer = await asyncio.open_unix_connection(
                str(socket_path), limit=_SOCKET_READ_LIMIT
            )
        except asyncio.CancelledError:
            self._drop_connection()
            raise
        except OSError as exc:
            raise ExecutorFailure(
                "internal",
                f"computer helper unavailable at {socket_path} ({exc}); "
                "run zeta computer status or zeta computer install",
            ) from exc
        self._reader = reader
        self._writer = writer
        try:
            reply = await self._exchange_locked(
                "open_lease", {"session_id": self._session_id}
            )
        except BaseException:
            self._drop_connection()
            raise
        lease_id = reply.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id:
            self._drop_connection()
            raise ExecutorFailure("internal", "computer helper returned no lease_id")
        self._lease_id = lease_id

    async def _call_lease_op(
        self, op: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        async with self._lock:
            await self._ensure_connected_locked()
            return await self._exchange_locked(op, payload)

    async def _resolve_point_locked(
        self, target: str, point: Point | None
    ) -> Point:
        if point is not None:
            return point
        reply = await self._exchange_locked("cursor_position")
        try:
            cur_target, resolved = _parse_cursor(reply)
        except ExecutorFailure:
            self._drop_connection()
            raise
        if cur_target != target:
            raise ExecutorFailure("stale", "target changed; take a screenshot")
        return resolved

    async def capture(self) -> Frame:
        reply = await self._call_lease_op("capture")
        png_b64 = reply.get("png_base64")
        width = reply.get("width")
        height = reply.get("height")
        scale = reply.get("scale")
        target = reply.get("target")
        if (
            not isinstance(png_b64, str)
            or type(width) is not int
            or type(height) is not int
            or not isinstance(scale, int | float)
            or isinstance(scale, bool)
            or not isinstance(target, str)
        ):
            raise ExecutorFailure("internal", "malformed capture reply from helper")
        try:
            image = base64.b64decode(png_b64, validate=True)
        except binascii.Error as exc:
            raise ExecutorFailure("internal", f"invalid capture PNG payload: {exc}") from exc
        origin_x = reply.get("origin_x", 0.0)
        origin_y = reply.get("origin_y", 0.0)
        title = reply.get("title", "")
        return Frame(
            image=image,
            media_type="image/png",
            width=width,
            height=height,
            scale=float(scale),
            target=target,
            origin_x=float(origin_x) if isinstance(origin_x, int | float) and not isinstance(origin_x, bool) else 0.0,
            origin_y=float(origin_y) if isinstance(origin_y, int | float) and not isinstance(origin_y, bool) else 0.0,
            title=title if isinstance(title, str) else "",
        )

    async def pointer(
        self,
        member: str,
        target: str,
        point: Point | None,
        *,
        end: Point | None = None,
        modifiers: tuple[str, ...] = (),
    ) -> str | None:
        async with self._lock:
            await self._ensure_connected_locked()
            if member in _CLICK_SPECS:
                button, clicks = _CLICK_SPECS[member]
                x, y = await self._resolve_point_locked(target, point)
                reply = await self._exchange_locked(
                    "pointer",
                    {
                        "action": "click",
                        "button": button,
                        "clicks": clicks,
                        "x": float(x),
                        "y": float(y),
                        "modifiers": list(modifiers),
                    },
                )
                return _optional_effect(reply)
            if member == "mouse_move":
                if point is None:
                    raise ExecutorFailure("bad_request", "mouse_move requires a point")
                reply = await self._exchange_locked(
                    "pointer",
                    {
                        "action": "move",
                        "x": float(point[0]),
                        "y": float(point[1]),
                    },
                )
                return _optional_effect(reply)
            if member in {"left_mouse_down", "left_mouse_up"}:
                if point is not None:
                    await self._exchange_locked(
                        "pointer",
                        {
                            "action": "move",
                            "x": float(point[0]),
                            "y": float(point[1]),
                        },
                    )
                reply = await self._exchange_locked(
                    "pointer",
                    {
                        "action": "down" if member == "left_mouse_down" else "up",
                        "modifiers": list(modifiers),
                    },
                )
                return _optional_effect(reply)
            if member == "left_click_drag":
                if point is None or end is None:
                    raise ExecutorFailure(
                        "bad_request", "left_click_drag requires start and end points"
                    )
                reply = await self._exchange_locked(
                    "pointer",
                    {
                        "action": "drag",
                        "path": [
                            [float(point[0]), float(point[1])],
                            [float(end[0]), float(end[1])],
                        ],
                        "modifiers": list(modifiers),
                    },
                )
                return _optional_effect(reply)
            raise ExecutorFailure("bad_request", f"unknown pointer action: {member!r}")

    async def scroll(
        self,
        target: str,
        point: Point | None,
        direction: str,
        amount: int,
        modifiers: tuple[str, ...] = (),
    ) -> str | None:
        unit = _SCROLL_DIRECTIONS.get(direction)
        if unit is None:
            raise ExecutorFailure(
                "bad_request", f"unknown scroll direction: {direction!r}"
            )
        dx = unit[0] * int(amount)
        dy = unit[1] * int(amount)
        async with self._lock:
            await self._ensure_connected_locked()
            x, y = await self._resolve_point_locked(target, point)
            reply = await self._exchange_locked(
                "scroll",
                {
                    "x": float(x),
                    "y": float(y),
                    "dx": dx,
                    "dy": dy,
                    "modifiers": list(modifiers),
                },
            )
            return _optional_effect(reply)

    async def type_text(self, target: str, text: str) -> str | None:
        del target
        reply = await self._call_lease_op("type", {"text": text})
        return _optional_effect(reply)

    async def key(
        self,
        target: str,
        combo: str,
        *,
        repeat: int = 1,
        hold_seconds: float | None = None,
    ) -> str | None:
        del target
        if hold_seconds is not None:
            reply = await self._call_lease_op(
                "hold_key", {"key": combo, "seconds": float(hold_seconds)}
            )
        else:
            reply = await self._call_lease_op(
                "key", {"key": combo, "repeat": int(repeat)}
            )
        return _optional_effect(reply)

    async def cursor_position(self) -> tuple[str, Point]:
        async with self._lock:
            await self._ensure_connected_locked()
            reply = await self._exchange_locked("cursor_position")
            try:
                return _parse_cursor(reply)
            except ExecutorFailure:
                self._drop_connection()
                raise

    async def list_targets(self) -> tuple[TargetApp, ...]:
        reply = await self._call_lease_op("targets")
        return _parse_targets(reply)

    async def select_target(
        self, bundle_id: str, *, window_title: str | None = None
    ) -> SelectedTarget:
        payload: dict[str, Any] = {"bundle_id": bundle_id}
        if window_title is not None:
            payload["window_title"] = window_title
        reply = await self._call_lease_op("select", payload)
        return _parse_selected_target(reply)

    async def launch_target(self, bundle_id: str) -> LaunchedApp:
        reply = await self._call_lease_op("launch", {"bundle_id": bundle_id})
        return _parse_launched_app(reply)

    async def release_all(self) -> None:
        if self._writer is None or self._writer.is_closing():
            return
        try:
            if self._lock.locked():
                await send_helper_request(
                    self._resolved_socket_path(), "release_all", timeout=2.0
                )
                return
            async with self._lock:
                if self._writer is None or self._writer.is_closing():
                    return
                await self._exchange_locked("release_all")
        except Exception:  # release_all never raises
            logger.warning("macos computer executor release_all failed", exc_info=True)
            if not self._lock.locked():
                self._drop_connection()

    async def close(self) -> None:
        writer = self._writer
        if writer is None:
            return
        if not self._lock.locked() and not writer.is_closing():
            with suppress(Exception):
                async with self._lock:
                    if self._writer is not None and not self._writer.is_closing():
                        await self._exchange_locked("close_lease")
        writer, self._writer = self._writer, None
        self._reader = None
        self._lease_id = None
        if writer is not None:
            with suppress(Exception):
                writer.close()
                await writer.wait_closed()


__all__ = [
    "INITIAL_IMAGE_SIZE",
    "MacOSComputerExecutor",
    "send_helper_request",
]
