"""Deterministic in-memory computer executor for tests and smoke runs."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from .executor import (
    ExecutorFailure,
    Frame,
    LaunchedApp,
    Point,
    SelectedTarget,
    TargetApp,
    TargetWindow,
)
from .scaling import fit

DEFAULT_TARGET = "fake pid 1 start 0 window 1"
DEFAULT_TITLE = "fake"
DEFAULT_BUNDLE_ID = "com.example.Fake"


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
        apps: Sequence[TargetApp] | None = None,
        hard_denied: Collection[str] = (),
        launchable: Mapping[str, TargetApp] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.scale = scale
        self.origin_x, self.origin_y = origin
        self.target = target
        self.title = title
        self._fail: dict[int | str, ExecutorFailure] = dict(fail) if fail else {}
        self._effects: dict[str, str] = dict(effects) if effects else {}
        self._apps: list[TargetApp] = (
            list(apps)
            if apps is not None
            else [
                TargetApp(
                    bundle_id=DEFAULT_BUNDLE_ID,
                    pid=1,
                    windows=(TargetWindow(id=1, title=title),),
                )
            ]
        )
        self._hard_denied: frozenset[str] = frozenset(
            bundle.lower() for bundle in hard_denied
        )
        self._launchable: dict[str, TargetApp] | None = (
            {bundle.lower(): app for bundle, app in launchable.items()}
            if launchable is not None
            else None
        )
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

    async def list_targets(self) -> tuple[TargetApp, ...]:
        self._record_and_check("targets", self.target, {}, fallback_fail_key="list")
        return tuple(
            app for app in self._apps if app.bundle_id.lower() not in self._hard_denied
        )

    async def select_target(
        self, bundle_id: str, *, window_title: str | None = None
    ) -> SelectedTarget:
        self._record_and_check(
            "select",
            bundle_id,
            {"bundle_id": bundle_id, "window_title": window_title},
        )
        normalized = bundle_id.lower()
        if normalized in self._hard_denied:
            raise ExecutorFailure("hard_denied", f"{bundle_id} is never allowed")
        app = next(
            (item for item in self._apps if item.bundle_id.lower() == normalized),
            None,
        )
        if app is None:
            raise ExecutorFailure(
                "not_allowed", f"{bundle_id} is not running; launch it first"
            )
        if window_title is not None:
            window = next(
                (item for item in app.windows if item.title == window_title),
                None,
            )
        else:
            window = app.windows[0] if app.windows else None
        if window is None:
            raise ExecutorFailure(
                "unsupported", f"{bundle_id} has no on-screen window"
            )
        self.target = f"{app.bundle_id} pid {app.pid} window {window.id}"
        self.title = window.title
        return SelectedTarget(target=self.target, title=self.title)

    async def launch_target(self, bundle_id: str) -> LaunchedApp:
        self._record_and_check("launch", bundle_id, {"bundle_id": bundle_id})
        normalized = bundle_id.lower()
        if normalized in self._hard_denied:
            raise ExecutorFailure("hard_denied", f"{bundle_id} is never allowed")
        existing = next(
            (item for item in self._apps if item.bundle_id.lower() == normalized),
            None,
        )
        if existing is not None:
            return LaunchedApp(bundle_id=existing.bundle_id, pid=existing.pid)
        if self._launchable is not None:
            app = self._launchable.get(normalized)
            if app is None:
                raise ExecutorFailure("unsupported", f"{bundle_id} is not installed")
            self._apps.append(app)
            return LaunchedApp(bundle_id=app.bundle_id, pid=app.pid)
        next_pid = max((item.pid for item in self._apps), default=0) + 1
        next_window_id = (
            max((win.id for item in self._apps for win in item.windows), default=0) + 1
        )
        launched = TargetApp(
            bundle_id=bundle_id,
            pid=next_pid,
            windows=(
                TargetWindow(id=next_window_id, title=bundle_id.rsplit(".", 1)[-1]),
            ),
        )
        self._apps.append(launched)
        return LaunchedApp(bundle_id=launched.bundle_id, pid=launched.pid)

    async def release_all(self) -> None:
        self.mouse_down = False
        self.released_count += 1

    async def close(self) -> None:
        await self.release_all()
        self.closed = True


__all__ = [
    "DEFAULT_BUNDLE_ID",
    "DEFAULT_TARGET",
    "DEFAULT_TITLE",
    "FakeComputerExecutor",
]
