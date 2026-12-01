"""Own one native window, and restrict observations and input to that window."""
from __future__ import annotations

import io
import json
import subprocess
from dataclasses import replace
from pathlib import Path

from PIL import Image

from zeta.tools.computer.backend import ComputerError, ScreenFrame, ScreenState
from zeta.tools.computer.mac import MacBackend

from .fixture import FINDER, SAFARI, TEXTEDIT, Task


class UnsafeDesktop(RuntimeError):
    """Abort the suite after cleanup rather than trying the next trial."""


def _script(source: str) -> str:
    try:
        return subprocess.run(
            ["/usr/bin/osascript", "-e", "with timeout of 6 seconds\n" + source + "\nend timeout"],
            capture_output=True, text=True, check=True, timeout=9,
        ).stdout.strip()
    except subprocess.CalledProcessError as exc:
        raise UnsafeDesktop(f"macOS window automation failed: {exc.stderr.strip()}") from exc
    except subprocess.TimeoutExpired as exc:
        raise UnsafeDesktop("macOS window automation timed out; check for an Automation prompt") from exc


def _quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


class Window:
    """Record window IDs before setup so even partial setup can be undone."""

    def __init__(self, task: Task, folder: Path, url: str):
        self.task = task
        self.folder = folder
        self.url = url
        self.before: set[int] | None = None
        self.was_running = True
        self.owned: int | None = None

    def _tell(self, source: str) -> str:
        return _script(f'tell application id "{self.task.app}"\n{source}\nend tell')

    def _windows(self) -> set[int]:
        output = self._tell("return id of every window")
        return {int(value) for value in output.split(", ") if value}

    def open(self) -> None:
        self.was_running = self._tell("return running") == "true"
        self.before = self._windows() if self.was_running else set()
        if self.task.app == SAFARI:
            setup = f'make new document with properties {{URL:{_quote(self.url)}}}'
        elif self.task.app == FINDER:
            setup = f'''set ownedWindow to make new Finder window to (POSIX file {_quote(str(self.folder))})
set current view of ownedWindow to icon view
set sidebar width of ownedWindow to 180'''
        elif self.task.document:
            setup = f'open (POSIX file {_quote(str(self.folder / self.task.document))})'
        else:
            setup = 'make new document with properties {text:""}'
        self._tell(setup + "\nactivate")
        new = self._windows() - self.before
        if len(new) != 1:
            raise UnsafeDesktop("expected exactly one new fixture window")
        self.owned = new.pop()
        self._tell(f"set bounds of window id {self.owned} to {{40, 45, 1140, 745}}")

    def bounds(self) -> tuple[int, int, int, int]:
        if self.owned is None:
            raise UnsafeDesktop("fixture window not owned")
        scope = ""
        if self.task.app == SAFARI:
            scope = f'''if (count tabs of front window) is not 1 then return "wrong tabs"
if URL of current tab of front window does not start with {_quote(self.url)} then return "wrong URL"'''
        elif self.task.app == FINDER:
            scope = f'''set windowPath to POSIX path of (target of front window as alias)
if windowPath does not start with {_quote(str(self.folder) + '/')} then return "wrong folder"'''
        output = self._tell(f'''if not (exists front window) then return "no window"
if id of front window is not {self.owned} then return "wrong window"
{scope}
return bounds of front window''')
        parts = output.split(", ")
        if len(parts) != 4:
            raise UnsafeDesktop(f"left the owned fixture window ({output})")
        left, top, right, bottom = map(int, parts)
        # Exclude Safari chrome and Finder toolbar/sidebar from observation and input.
        if self.task.app == SAFARI:
            top += 115
        elif self.task.app == FINDER:
            top += 85
            left += 182
        return left, top, right, bottom

    def close(self) -> None:
        if self.before is None or self._tell("return running") != "true":
            return
        new = self._windows() - self.before
        if self.owned is not None and new - {self.owned}:
            raise UnsafeDesktop("unexpected windows appeared; refusing to close unowned windows")
        if self.owned is None and len(new) > 1:
            raise UnsafeDesktop("setup did not identify a single window to close")
        for wid in new:
            script = f"close window id {wid}"
            if self.task.app == TEXTEDIT:
                script += " saving no"
            if self.task.app == SAFARI:
                script = f'''if (count tabs of window id {wid}) is not 1 then return "changed"
{script}'''
            self._tell(script)
        if self._windows() - self.before:
            raise UnsafeDesktop("fixture window did not close")
        if not self.was_running:
            self._tell("quit" + (" saving no" if self.task.app == TEXTEDIT else ""))


_NAV_KEYS = {"tab", "shift+tab", "escape", "left", "right", "up", "down", "pageup", "pagedown", "home", "end"}
_KEYS = {
    SAFARI: _NAV_KEYS | {"return", "space", "backspace"},
    FINDER: _NAV_KEYS | {"return", "backspace", "cmd+shift+n"},
    TEXTEDIT: _NAV_KEYS | {"return", "backspace", "cmd+a", "cmd+s", "cmd+shift+g", "cmd+shift+t"},
}


class Desktop(MacBackend):
    """Use the real backend, with the trial window as a second allowlist."""

    window: Window | None = None
    unsafe: UnsafeDesktop | None = None

    async def hello(self) -> dict:
        return await super()._call("hello")

    async def preflight(self) -> None:
        state = await super().state()
        if state.locked or state.secure_input or state.frontmost_bundle_id == "com.apple.SecurityAgent":
            raise UnsafeDesktop("desktop is locked, has secure input, or shows a security prompt")

    async def _scope(self) -> tuple[int, int, int, int]:
        if self.unsafe is not None:
            raise self.unsafe
        try:
            return await self._check_window()
        except UnsafeDesktop as exc:
            self.unsafe = exc
            raise

    async def _check_window(self) -> tuple[int, int, int, int]:
        window = self.window
        if window is None:
            raise UnsafeDesktop("no fixture window")
        await self.preflight()
        if (await super().state()).frontmost_bundle_id != window.task.app:
            raise UnsafeDesktop("fixture app lost focus")
        return window.bounds()

    async def state(self) -> ScreenState:
        await self._scope()
        return await super().state()

    async def _call(self, op: str, **args: object) -> dict:
        try:
            return await self._guarded_call(op, **args)
        except UnsafeDesktop as exc:
            self.unsafe = exc
            raise
        except ComputerError as exc:
            if exc.code in {"killed", "locked", "secure_input", "not_permitted"}:
                self.unsafe = UnsafeDesktop(f"helper refused desktop access ({exc.code}): {exc.message}")
                raise self.unsafe from exc
            raise

    async def _guarded_call(self, op: str, **args: object) -> dict:
        if op in {"state", "hello", "screenshot", "cursor_position"}:
            return await super()._call(op, **args)
        left, top, right, bottom = await self._scope()
        window = self.window
        assert window is not None
        if op == "key":
            parts = str(args["combo"]).lower().split("+")
            key = "+".join([*sorted(parts[:-1]), parts[-1]])
            if key not in _KEYS[window.task.app] or args["hold"] or args["release"] or args["repeat"] != 1:
                raise UnsafeDesktop("shortcut is outside the task's allowed input")
        elif op == "type":
            allowed = window.task.typing
            if window.task.app == TEXTEDIT and not window.task.document:
                allowed += (str(window.folder),)
            if args["text"] not in allowed:
                raise UnsafeDesktop("typing is restricted to the fixture values in the prompt")
        else:
            if op in {"mouse_down", "mouse_up"} or args.get("modifiers"):
                raise UnsafeDesktop("held buttons and modified pointer actions are disabled")
            if op == "click" and (args["button"] != "left" or args["count"] != 1):
                raise UnsafeDesktop("only single left clicks are allowed")
            points = args.get("path") if op == "drag" else [(args.get("x"), args.get("y"))]
            for x, y in points:  # type: ignore[union-attr]
                if x is None and y is None:
                    x, y = await self.cursor_position()
                if not (left <= x < right and top <= y < bottom):
                    raise UnsafeDesktop("pointer action outside the fixture window")
        return await super()._call(op, **args)

    async def screenshot(self, display: int | None = None) -> ScreenFrame:
        bounds = await self._scope()
        frame = await super().screenshot(display)
        if bounds != await self._scope():
            raise UnsafeDesktop("window moved during screenshot")
        left, top, right, bottom = bounds
        # Preserve the origin/scale used by the real zeta coordinate mapper.
        x0, y0, x1, y1 = [round(value * frame.scale) for value in
                          (left - frame.origin_x, top - frame.origin_y, right - frame.origin_x, bottom - frame.origin_y)]
        if not (0 <= x0 < x1 <= frame.width and 0 <= y0 < y1 <= frame.height):
            raise UnsafeDesktop("fixture window is not fully on the captured display")
        with Image.open(io.BytesIO(frame.image)) as image:
            buffer = io.BytesIO()
            image.crop((x0, y0, x1, y1)).save(buffer, format="PNG")
        return replace(frame, image=buffer.getvalue(), width=x1 - x0, height=y1 - y0, origin_x=left, origin_y=top)
