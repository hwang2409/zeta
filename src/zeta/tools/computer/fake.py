"""In-memory ``ComputerBackend`` for tests: a real frame and an action log."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO
from uuid import uuid4

from ...core.abort import AbortSignal
from .backend import (
    AccessibilitySnapshot,
    Button,
    ComputerError,
    EditReceipt,
    ElementAction,
    ScreenFrame,
    ScreenState,
    SettleOutcome,
)


def _solid_png(width: int, height: int) -> bytes:
    """A real PNG of the given size, so normalization sees the true dimensions."""

    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (width, height), (32, 96, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass
class FakeBackend:
    """Records every op and returns a fixed frame. Tests inspect ``actions``.

    The frame image is a real PNG matching ``width``/``height`` so the tool's
    downscaling and coordinate mapping run against true pixel dimensions.
    """

    kill_switch_available = True

    width: int = 100
    height: int = 100
    scale: float = 1.0
    origin_x: int = 0
    origin_y: int = 0
    media_type: str = "image/png"
    image: bytes | None = None
    cursor: tuple[int, int] = (0, 0)
    locked: bool = False
    secure_input: bool = False
    frontmost_bundle_id: str | None = "com.example.app"
    snapshot: AccessibilitySnapshot = field(default_factory=lambda: AccessibilitySnapshot(()))
    actions: list[tuple] = field(default_factory=list)
    killed: bool = False
    set_value_differs: bool = False
    # Element id -> (node index, cell index or None, observed role, subrole); secure elements are not targets.
    _element_ids: dict[str, tuple[int, int | None, str, str | None]] = field(default_factory=dict, init=False)
    _observed_bundle: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.image is None:
            self.image = _solid_png(self.width, self.height)

    async def screenshot(self, display: int | None = None) -> ScreenFrame:
        self.actions.append(("screenshot", display))
        return ScreenFrame(
            self.image,
            self.media_type,
            self.width,
            self.height,
            self.scale,
            self.origin_x,
            self.origin_y,
        )

    async def fingerprint(self, bundle: str) -> int:
        self._check_ax_guards()
        if self.frontmost_bundle_id != bundle:
            raise ComputerError("not_permitted", "frontmost app changed during visual verification")
        return 1

    async def settle(self, bundle: str, *, token: int) -> SettleOutcome:
        await self.fingerprint(bundle)
        return SettleOutcome(0, 1, True, False)

    async def ax_snapshot(self, frontmost_bundle_id: str) -> AccessibilitySnapshot:
        self._check_ax_guards()
        self._element_ids.clear()
        self.actions.append(("ax_snapshot", frontmost_bundle_id))
        if self.frontmost_bundle_id != frontmost_bundle_id:
            raise ComputerError("not_permitted", "frontmost app changed; observe again")
        generation = str(uuid4())
        count = 0

        def identify(element: dict, index: int, cell: int | None) -> dict:
            # Like the helper: one id counter for nodes and cell controls; a row and a secure cell control get no id.
            nonlocal count
            secure = "AXSecureTextField" in (element["role"], element.get("subrole"))
            if (cell is not None and secure) or "cells" in element:
                return element
            count += 1
            element = dict(element, id=f"{generation}:{count}")
            if not secure:
                self._element_ids[element["id"]] = (index, cell, element["role"], element.get("subrole"))
            return element

        nodes = []
        for index, source in enumerate(self.snapshot.nodes):
            node = identify(dict(source), index, None)
            if "cells" in node:
                node["cells"] = [
                    identify(dict(cell), index, i) if "role" in cell else dict(cell) for i, cell in enumerate(node["cells"])
                ]
            nodes.append(node)
        self._observed_bundle = frontmost_bundle_id
        return AccessibilitySnapshot(nodes, self.snapshot.partial, self.snapshot.has_window)

    def _check_ax_guards(self) -> None:
        if self.killed:
            raise ComputerError("killed", "kill switch engaged")
        if self.locked or self.secure_input:
            code = "locked" if self.locked else "secure_input"
            raise ComputerError(code, code)

    async def element_action(
        self, action: ElementAction, element_id: str, frontmost_bundle_id: str, text: str | None = None,
        occurrence: int | None = None,
    ) -> bool:
        self._check_element(element_id, frontmost_bundle_id)
        self._input((action, element_id, text) if occurrence is None else (action, element_id, text, occurrence))
        return action == "set_value" and self.set_value_differs

    async def edit_text(
        self, element_id: str, frontmost_bundle_id: str, edits: list[dict[str, str | int]], *,
        abort_signal: AbortSignal | None = None,
    ) -> EditReceipt:
        raise ComputerError("action_refused", "fake AX edit requires a scripted reply")

    async def read_text(self, element_id: str, frontmost_bundle_id: str) -> str:
        """Return the node's ``value``; like the helper, refuse a node whose role changed since observe."""
        self._check_element(element_id, frontmost_bundle_id)
        self.actions.append(("read_text", element_id))
        index, cell, *observed = self._element_ids[element_id]
        node = self.snapshot.nodes[index]
        element = node if cell is None else node["cells"][cell]
        if [element["role"], element.get("subrole")] != observed:
            raise ComputerError("stale_element", "stale element id; take a fresh observation with observe")
        return element.get("value", "")

    def _check_element(self, element_id: str, frontmost_bundle_id: str) -> None:
        self._check_ax_guards()
        if not self.frontmost_bundle_id == frontmost_bundle_id == self._observed_bundle or element_id not in self._element_ids:
            raise ComputerError("stale_element", "stale element id; take a fresh observation with observe")

    def _input(self, action: tuple) -> None:
        self._element_ids.clear()
        self.actions.append(action)

    async def move(self, x: int, y: int) -> None:
        self._input(("move", x, y))
        self.cursor = (x, y)

    async def click(self, x: int | None, y: int | None, button: Button, count: int, modifiers: tuple[str, ...] = ()) -> None:
        if x is None or y is None:
            x, y = self.cursor
        self._input(("click", x, y, button, count) if not modifiers else ("click", x, y, button, count, modifiers))
        self.cursor = (x, y)

    async def mouse_down(self, x: int, y: int, button: Button) -> None:
        self._input(("mouse_down", x, y, button))
        self.cursor = (x, y)

    async def mouse_up(self, x: int, y: int, button: Button) -> None:
        self._input(("mouse_up", x, y, button))
        self.cursor = (x, y)

    async def drag(self, path: Sequence[tuple[int, int]]) -> None:
        self._input(("drag", list(path)))
        if path:
            self.cursor = tuple(path[-1])

    async def type_text(self, text: str) -> None:
        self._input(("type_text", text))

    async def key(self, combo: str, repeat: int = 1, hold: bool = False, release: bool = False) -> None:
        self._input(("key", combo) if (repeat, hold, release) == (1, False, False) else ("key", combo, repeat, hold, release))

    async def scroll(self, x: int | None, y: int | None, dx: int, dy: int, modifiers: tuple[str, ...] = ()) -> None:
        if x is None or y is None:
            x, y = self.cursor
        self._input(("scroll", x, y, dx, dy) if not modifiers else ("scroll", x, y, dx, dy, modifiers))
        self.cursor = (x, y)

    async def cursor_position(self) -> tuple[int, int]:
        self.actions.append(("cursor_position",))
        return self.cursor

    async def state(self) -> ScreenState:
        self.actions.append(("state",))
        return ScreenState(self.locked, self.secure_input, self.frontmost_bundle_id)
