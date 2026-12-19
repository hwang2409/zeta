"""Deterministic in-memory computer executor for tests and smoke runs."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Mapping
from typing import Any

from .executor import ExecutorFailure, Frame, Point
from .scaling import fit

DEFAULT_TARGET = "fake pid 1 start 0 window 1"
DEFAULT_TITLE = "fake"


class FakeComputerExecutor:
    """In-memory executor with deterministic PNG captures and failure injection."""

    def __init__(
        self,
        *,
        width: int = 2560,
        height: int = 1600,
        scale: float = 2.0,
        origin: Point = (100.0, 50.0),
        target: str = DEFAULT_TARGET,
        title: str = DEFAULT_TITLE,
        fail: Mapping[int | str, ExecutorFailure] | None = None,
        effects: Mapping[str, str] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.scale = scale
        self.origin_x, self.origin_y = origin
        self.target = target
        self.title = title
        self._fail: dict[int | str, ExecutorFailure] = dict(fail) if fail else {}
        self._effects: dict[str, str] = dict(effects) if effects else {}
        self._initial_image_size = fit(width, height)
        self.actions: list[tuple[str, str, dict[str, Any]]] = []
        self.pointer_position: Point = (0.0, 0.0)
        self.cursor_target: str | None = None
        self.mouse_down: bool = False
        self.released_count: int = 0
        self.closed: bool = False

    def initial_image_size(self) -> tuple[int, int]:
        return self._initial_image_size

    def _record_and_check(
        self,
        member: str,
        target: str,
        args: dict[str, Any],
        *,
        fallback_fail_key: str | None = None,
    ) -> None:
        index = len(self.actions)
        self.actions.append((member, target, args))
        failure = self._fail.get(index)
        if failure is None:
            failure = self._fail.get(member)
        if failure is None and fallback_fail_key is not None:
            failure = self._fail.get(fallback_fail_key)
        if failure is not None:
            raise failure

    def _require_target(self, target: str) -> None:
        if target != self.target:
            raise ExecutorFailure("stale", "target changed; take a screenshot")

    def _render_png(self) -> bytes:
        from PIL import Image

        image = Image.new("RGB", (self.width, self.height), color=(24, 32, 48))
        marker_x = max(
            0, min(self.width - 1, round(self.pointer_position[0] * self.scale))
        )
        marker_y = max(
            0, min(self.height - 1, round(self.pointer_position[1] * self.scale))
        )
        image.putpixel((marker_x, marker_y), (255, 64, 64))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    async def capture(self) -> Frame:
        try:
            self._record_and_check(
                "screenshot", self.target, {}, fallback_fail_key="capture"
            )
            png = await asyncio.to_thread(self._render_png)
            return Frame(
                image=png,
                media_type="image/png",
                width=self.width,
                height=self.height,
                scale=self.scale,
                target=self.target,
                origin_x=self.origin_x,
                origin_y=self.origin_y,
                title=self.title,
            )
        except asyncio.CancelledError:
            self.mouse_down = False
            raise

    async def pointer(
        self,
        member: str,
        target: str,
        point: Point | None,
        *,
        end: Point | None = None,
        modifiers: tuple[str, ...] = (),
    ) -> str | None:
        try:
            self._record_and_check(
                member,
                target,
                {"point": point, "end": end, "modifiers": modifiers},
            )
            self._require_target(target)
            if member == "left_click_drag":
                if end is not None:
                    self.pointer_position = end
                self.mouse_down = False
            else:
                if point is not None:
                    self.pointer_position = point
                if member == "left_mouse_down":
                    self.mouse_down = True
                elif member == "left_mouse_up":
                    self.mouse_down = False
            return self._effects.get(member)
        except asyncio.CancelledError:
            self.mouse_down = False
            raise

    async def scroll(
        self,
        target: str,
        point: Point | None,
        direction: str,
        amount: int,
        modifiers: tuple[str, ...] = (),
    ) -> str | None:
        try:
            self._record_and_check(
                "scroll",
                target,
                {
                    "point": point,
                    "direction": direction,
                    "amount": amount,
                    "modifiers": modifiers,
                },
            )
            self._require_target(target)
            if point is not None:
                self.pointer_position = point
            return self._effects.get("scroll")
        except asyncio.CancelledError:
            self.mouse_down = False
            raise

    async def type_text(self, target: str, text: str) -> str | None:
        try:
            self._record_and_check("type", target, {"text": text})
            self._require_target(target)
            return self._effects.get("type")
        except asyncio.CancelledError:
            self.mouse_down = False
            raise

    async def key(
        self,
        target: str,
        combo: str,
        *,
        repeat: int = 1,
        hold_seconds: float | None = None,
    ) -> str | None:
        try:
            member = "hold_key" if hold_seconds is not None else "key"
            self._record_and_check(
                member,
                target,
                {"combo": combo, "repeat": repeat, "hold_seconds": hold_seconds},
            )
            self._require_target(target)
            return self._effects.get(member)
        except asyncio.CancelledError:
            self.mouse_down = False
            raise

    async def cursor_position(self) -> tuple[str, Point]:
        try:
            current_target = (
                self.target if self.cursor_target is None else self.cursor_target
            )
            self._record_and_check("cursor_position", current_target, {})
            return (current_target, self.pointer_position)
        except asyncio.CancelledError:
            self.mouse_down = False
            raise

    async def release_all(self) -> None:
        self.mouse_down = False
        self.released_count += 1

    async def close(self) -> None:
        await self.release_all()
        self.closed = True


__all__ = [
    "DEFAULT_TARGET",
    "DEFAULT_TITLE",
    "FakeComputerExecutor",
]
