"""Failures exposed by the durable child-spawn owner."""

from __future__ import annotations

from ..session_files import SessionError


class ChildSpawnOperationError(SessionError):
    """Base error for durable child-spawn operations."""

    code: str = "state_unavailable"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class ChildSpawnOperationEpochError(ChildSpawnOperationError):
    """Raised when the home storage epoch has not enabled child-spawn operations."""

    code = "state_unavailable"


class ChildSpawnOperationBusyError(ChildSpawnOperationError):
    """Raised when another live owner holds the per-operation flock."""

    code = "operation_busy"


class ChildSpawnOperationConflictError(ChildSpawnOperationError):
    """Raised when an operation digest is reused with a different canonical request."""

    code = "child_run_spawn_operation_conflict"


class ChildSpawnOperationCapacityError(ChildSpawnOperationError):
    """Raised when the parent aggregate has reached its 128-slot bound."""

    code = "child_run_spawn_operation_capacity"


class ChildSpawnOperationStateUnavailableError(ChildSpawnOperationError):
    """Raised when durable operation or target evidence is unavailable or corrupt."""

    code = "state_unavailable"


class ChildSpawnOperationInvalidError(ChildSpawnOperationStateUnavailableError):
    """Raised when the aggregate file or record violates the closed schema or bounds."""


class ChildSpawnOperationGenerationError(ChildSpawnOperationStateUnavailableError):
    """Raised when the pinned parent session generation is absent or replaced."""
