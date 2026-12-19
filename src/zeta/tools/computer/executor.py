"""Executor interface for the ``computer`` tool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

FailureKind = Literal[
    "needs_foreground",
    "unsupported",
    "not_allowed",
    "hard_denied",
    "killed",
    "locked",
    "secure_input",
    "not_permitted",
    "stale",
    "bad_request",
    "internal",
    "aborted",
]

Point = tuple[float, float]


class ExecutorFailure(Exception):
    """Typed model-facing failure raised by a computer executor."""

    def __init__(
        self,
        kind: FailureKind,
        message: str,
        *,
        completed: bool = False,
    ) -> None:
        super().__init__(message)
        self.kind: FailureKind = kind
        self.message: str = message
        self.completed: bool = completed


@dataclass(frozen=True, slots=True)
class Frame:
    """One captured frame of a target window or display.

    ``width`` and ``height`` are physical pixels; ``scale`` is pixels per point
    (for example ``2.0`` on Retina). ``target`` is a stable opaque identity key
    with no mutable part (for example pid + process start time + window id);
    zeta compares ``target`` only by equality, and the executor decides
    staleness from its own identity check. ``title`` is display-only and zeta
    never compares it. ``origin_x`` and ``origin_y`` are informational global
    coordinates; zeta never adds them to points.
    """

    image: bytes
    media_type: str
    width: int
    height: int
    scale: float
    target: str
    origin_x: float
    origin_y: float
    title: str = ""


class ComputerExecutor(Protocol):
    """Backend contract for the ``computer`` tool.

    Executor calls must release any held input on ``asyncio.CancelledError``.
    Zeta calls ``release_all()`` at agent turn end and on abort/cancel; held
    input is not released between tool batches within a turn. Failures raised
    by ``release_all()`` are logged and swallowed so they never replace a batch
    or turn outcome.
    """

    def initial_image_size(self) -> tuple[int, int]: ...

    async def capture(self) -> Frame: ...

    async def pointer(
        self,
        member: str,
        target: str,
        point: Point | None,
        *,
        end: Point | None = None,
        modifiers: tuple[str, ...] = (),
    ) -> str | None: ...

    async def scroll(
        self,
        target: str,
        point: Point | None,
        direction: str,
        amount: int,
        modifiers: tuple[str, ...] = (),
    ) -> str | None: ...

    async def type_text(self, target: str, text: str) -> str | None: ...

    async def key(
        self,
        target: str,
        combo: str,
        *,
        repeat: int = 1,
        hold_seconds: float | None = None,
    ) -> str | None: ...

    async def cursor_position(self) -> tuple[str, Point]: ...

    async def release_all(self) -> None: ...

    async def close(self) -> None: ...


def build_executor(
    name: str | None, *, session_id: str | None = None
) -> ComputerExecutor | None:
    """Instantiate a configured computer executor by name."""

    if name is None:
        return None
    if name == "fake":
        from .fake import FakeComputerExecutor

        return FakeComputerExecutor()
    if name == "macos":
        from .macos import MacOSComputerExecutor

        return MacOSComputerExecutor(session_id=session_id)
    raise ValueError(f"unsupported computer executor: {name!r}")


__all__ = [
    "ComputerExecutor",
    "ExecutorFailure",
    "FailureKind",
    "Frame",
    "Point",
    "build_executor",
]
