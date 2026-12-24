"""Process-owner seam for the tmux and resident adapters; no implementation yet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from ..tools._shared._external_identity import identity
from .state import Failure


def live_birth(pid: int) -> str | None:
    """Read the platform incarnation, not merely the existence of a pid."""
    process = identity(pid)
    if process is None or process.zombie:
        return None
    return ":".join(str(value) for value in process.birth)


@dataclass(frozen=True, slots=True)
class LocalLaunchSpec:
    operation_digest: str
    config_digest: str
    session_id: str
    project_id: str
    cwd: Path
    argv: tuple[str, ...]
    environment_allowlist: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProcessProof:
    pid: int
    birth_token: str
    execution_epoch: str
    generation: int


@dataclass(frozen=True, slots=True)
class TmuxProcessProof(ProcessProof):
    window_id: str


@dataclass(frozen=True, slots=True)
class StartTicket:
    """One proposed process generation, still behind the local start barrier."""

    operation_digest: str
    generation: int


class StartBarrier(Protocol):
    def commit(self, ticket: StartTicket, proof: ProcessProof) -> None:
        """Record the exact proof durably before unblocking the child; raise on failure."""
        ...


class LauncherAdapter(Protocol):
    """Blocking worker methods. Never call with an authority or launcher lock held."""

    def preflight(self, spec: LocalLaunchSpec) -> Failure | None: ...
    def start(self, spec: LocalLaunchSpec, ticket: StartTicket, barrier: StartBarrier) -> ProcessProof: ...
    def inspect(self, proof: ProcessProof) -> Literal["ready", "starting", "exited", "unavailable"]: ...
    def request_stop(self, proof: ProcessProof) -> Literal["signalled", "exited", "unavailable"]: ...
