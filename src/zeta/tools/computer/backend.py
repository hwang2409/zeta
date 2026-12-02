"""The one seam between the ``computer`` tool and the operating system.

A ``ComputerBackend`` performs screen capture and input on a real desktop. The
macOS helper client (slice 2) and the test ``FakeBackend`` both implement it.
The methods mirror the helper's JSON ops in the lane shared-interface section,
so the real client stays a thin translation and coordinates line up.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired, Protocol, TypedDict, get_args

from ...core.abort import AbortSignal

AUTOMATIC_SETTLE_S = 0.75
MAX_WAIT_S = 10
MAX_SETTLE_SAMPLES = 125  # 10 seconds at 80 ms per probe

ElementAction = Literal["press", "focus", "set_value", "select_text"]
ELEMENT_ACTIONS = frozenset(get_args(ElementAction))
Button = Literal["left", "right", "middle"]
Modifiers = tuple[str, ...]
MAX_EDIT_BYTES = 16_384
MAX_EDIT_OPERATIONS = 32
MAX_READ_TEXT_BYTES = 262_144  # the helper refuses longer AX text
KILL_SHORTCUT = "ctrl+opt+cmd+esc"
KILL_SWITCH_WARNING = "warning: kill switch unavailable"


class EditReceipt(TypedDict):
    changed_operations: int
    final_chars: int
    final_lines: int
    revision: str


def edit_receipt(reply: Mapping[str, object], limit: int = MAX_EDIT_OPERATIONS) -> EditReceipt | None:
    changed, chars, lines, revision = (reply.get(k) for k in ("changed_operations", "final_chars", "final_lines", "revision"))
    if (type(changed) is int and 0 <= changed <= limit
            and type(chars) is int and 0 <= chars <= MAX_READ_TEXT_BYTES
            and type(lines) is int and (1 <= lines <= chars if chars else lines == 0)
            and isinstance(revision, str) and len(revision) == 64
            and all(c in "0123456789abcdef" for c in revision)):
        return EditReceipt(changed_operations=changed, final_chars=chars, final_lines=lines, revision=revision)
    return None


EDIT_OUTCOME_UNVERIFIED = "AX edit outcome unverified; observe and read_text before retrying"


class ComputerError(Exception):
    """A backend refused or failed one operation. ``code`` is a stable reason
    (``locked``, ``secure_input``, ``not_permitted``, ``killed``, ``bad_request``,
    ``internal``); the ``computer`` tool turns it into a per-action message.
    ``completed`` means the input succeeded but its post-action guard refused capture."""

    def __init__(self, code: str, message: str, *, completed: bool = False, show_in_receipt: bool = False) -> None:
        self.code = code
        self.message = message
        self.completed = completed
        self.show_in_receipt = show_in_receipt
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True, slots=True)
class ScreenFrame:
    """One captured frame: encoded image bytes plus the geometry slice 3 maps.

    ``scale`` is backing-store pixels per point; ``origin_x``/``origin_y`` are
    the display origin in the global point space. They are recorded now and
    unused until slice 3 maps model coordinates back to the backend.
    """

    image: bytes
    media_type: str  # "image/png" or "image/jpeg"
    width: int
    height: int
    scale: float
    origin_x: int
    origin_y: int


@dataclass(frozen=True, slots=True)
class ScreenState:
    locked: bool
    secure_input: bool
    frontmost_bundle_id: str | None


class AccessibilityCell(TypedDict, total=False):
    """One table cell: its static text and at most one control. A secure control has no ``id`` or ``value``."""

    text: str
    id: str
    role: str
    subrole: str
    label: str
    value: str
    enabled: bool
    focused: bool
    bounds: list[float]


class AccessibilityNode(TypedDict):
    id: NotRequired[str]  # absent on an AXRow: its cells carry the ids
    role: str
    subrole: NotRequired[str]
    label: NotRequired[str]
    value: NotRequired[str]
    enabled: NotRequired[bool]
    focused: NotRequired[bool]
    bounds: NotRequired[list[float]]  # x, y, width, height in global points
    cells: NotRequired[list[AccessibilityCell]]  # AXRow only


@dataclass(frozen=True, slots=True)
class AccessibilitySnapshot:
    nodes: Sequence[AccessibilityNode]
    partial: bool = False
    has_window: bool = True


@dataclass(frozen=True, slots=True)
class SettleOutcome:
    elapsed_ms: int
    samples: int
    changed: bool
    timed_out: bool


class ComputerBackend(Protocol):
    """Capture and input on one desktop. Coordinates are backend points."""

    @property
    def kill_switch_available(self) -> bool | None:
        """Whether the backend confirmed the kill shortcut; None means not checked."""
        ...

    async def screenshot(self, display: int | None = None) -> ScreenFrame: ...

    async def fingerprint(self, bundle: str) -> int: ...

    async def settle(self, bundle: str, *, token: int) -> SettleOutcome: ...

    async def ax_snapshot(self, frontmost_bundle_id: str) -> AccessibilitySnapshot: ...

    async def element_action(
        self, action: ElementAction, element_id: str, frontmost_bundle_id: str, text: str | None = None,
        occurrence: int | None = None,
    ) -> bool:
        """Perform one element action; True means set_value did not read back the requested text."""
        ...

    async def edit_text(
        self, element_id: str, frontmost_bundle_id: str, edits: list[dict[str, str | int]], *,
        abort_signal: AbortSignal | None = None,
    ) -> EditReceipt:
        """Validate against one live value and write once; outcome_unverified means a write may have occurred."""
        ...

    async def read_text(self, element_id: str, frontmost_bundle_id: str) -> str:
        """Return the exact text of one element; the element id stays valid."""
        ...

    async def move(self, x: int, y: int) -> None: ...

    async def click(self, x: int | None, y: int | None, button: Button, count: int, modifiers: Modifiers = ()) -> None: ...

    async def mouse_down(self, x: int, y: int, button: Button) -> None: ...

    async def mouse_up(self, x: int, y: int, button: Button) -> None: ...

    async def drag(self, path: Sequence[tuple[int, int]]) -> None: ...

    async def type_text(self, text: str) -> None: ...

    async def key(self, combo: str, repeat: int = 1, hold: bool = False, release: bool = False) -> None: ...

    async def scroll(self, x: int | None, y: int | None, dx: int, dy: int, modifiers: Modifiers = ()) -> None: ...

    async def cursor_position(self) -> tuple[int, int]: ...

    async def state(self) -> ScreenState: ...
