"""Lifecycle values shared by background-task owners and views."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Literal

from ...core.delivery_tool_policy import DELIVERY_POLICY_BOUNDS, PolicyRevision
from ...core.process.shell import ToolProcess
from .process_output import command_headline

StopPhase = Literal["task_kill", "session_shutdown", "task_timeout"]
UNSET_LIMIT = object()


def validate_timeout(value: object) -> float | None:
    if value is UNSET_LIMIT:
        return None
    if type(value) not in (int, float) or not 0 < value <= 3600 or not math.isfinite(value):
        raise ValueError("timeout must be a finite number in (0, 3600]")
    return float(value)


def valid_max_output(value: object) -> bool:
    return type(value) is int and 4 <= value <= 1048576


def validate_max_output(value: object) -> int | None:
    if value is UNSET_LIMIT:
        return None
    if not valid_max_output(value):
        raise ValueError("max_output must be an integer in [4, 1048576]")
    return value


@dataclass(frozen=True, slots=True)
class BackgroundTaskNotice:
    """Structured lifecycle notice emitted by a background task owner."""

    message: str
    task_id: str
    phase: Literal["started", "stopping", "natural_exit"] | StopPhase
    owner: str


@dataclass(frozen=True, slots=True)
class BackgroundTaskShutdownNotice:
    """Structured notice emitted when the registry kills tasks on shutdown."""

    message: str
    phase: Literal["session_shutdown"] = "session_shutdown"
    tasks: tuple[tuple[str, str], ...] = ()


BackgroundTaskNoticeSinkValue = BackgroundTaskNotice | BackgroundTaskShutdownNotice


@dataclass(slots=True)
class _BackgroundRecord:
    task_id: str
    command: str
    pid: int
    process: ToolProcess | None = None
    stdin: asyncio.StreamWriter | None = None
    stdin_lock: asyncio.Lock | None = None
    stdin_closed: bool = False
    output: bytearray | None = None
    total_bytes: int = 0
    total_lines: int = 0
    base_cursor: int = 0
    started_at: float | None = None
    ended_at: float | None = None
    running: bool = True
    exit_code: int | None = None
    note: str | None = None
    # runtime-only ordering state; never include this in persisted rows
    note_priority: int | None = None
    log_path: str | None = None
    remove_log_on_archive: bool = False
    notify_on_exit: bool = True
    receipt_pending: bool = False
    tui_presented: bool = False
    policy_bounds: tuple[PolicyRevision, ...] = ()
    owner: str = "run_background"
    terminal_phase: Literal["natural_exit"] | StopPhase | None = None
    max_output: int | None = None
    deadline: float | None = None
    timeout_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class BackgroundTaskKillOutcome:
    killed_by_this_call: bool
    cause: str | None
    exit_code: int | None
    status: Literal["running", "exited", "killed"]


@dataclass(frozen=True, slots=True)
class TaskExitInput:
    """Detached task-exit data for the resident delivery flow."""

    task_id: str
    command: str
    exit_code: int | None
    output_tail: str = ""
    log_path: str | None = None
    note: str | None = None
    policy_bounds: tuple[PolicyRevision, ...] = ()
    owner: str = "run_background"
    phase: str = "natural_exit"
    tui_presented: bool = False

    def notification_data(self) -> dict[str, object]:
        data: dict[str, object] = {
            "task_id": self.task_id,
            "headline": self.command,
            "exit_code": self.exit_code,
            "output_tail": self.output_tail,
            "background_owner": self.owner,
            "background_phase": self.phase,
        }
        if self.policy_bounds:
            data[DELIVERY_POLICY_BOUNDS] = [bound.to_stored() for bound in self.policy_bounds]
        if self.log_path is not None:
            data["log_path"] = self.log_path
        if self.note is not None:
            data["note"] = self.note
        return data


@dataclass(frozen=True, slots=True)
class BackgroundTaskInfo:
    """Immutable view of one background task for read-only inspection.

    The timestamps use ``time.monotonic`` so a consumer computes runtime
    against ``time.monotonic()`` without a wall-clock jump corrupting it.
    ``started_at`` is ``None`` for a task recovered from a previous session,
    whose runtime is not knowable.
    """

    task_id: str
    command: str
    pid: int
    owner: str
    running: bool
    exit_code: int | None
    note: str | None
    terminal_phase: str | None
    started_at: float | None
    ended_at: float | None
    output_bytes: int
    output_lines: int

    @property
    def headline(self) -> str:
        return command_headline(self.command)
