"""Read original owner records. A role does not grant source access."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..attention_records import AttentionStore
from ..core.agent_state import _validate_status_lifecycle
from ..core.checkpoints import load_session_json
from ..core.session import read_session_metadata
from ..core.session_files import (
    SessionError,
    descend_directory,
    quarantine_path,
    read_session_file,
    reservation_path,
    session_directory,
)
from ..core.store._child_runs import child_run_segments
from ._validation import RoleError
from .records import RoleRecord, RoleRef

MAX_BRIEF_BYTES = 4096
# The caller supplies current authorization, bound to the principal and action.
# None means check the root itself; a ref requires access to the exact item.
Permit = Callable[[str, RoleRef | None], bool]


@dataclass(frozen=True, slots=True)
class RefFact:
    ref: RoleRef
    state: str


@dataclass(frozen=True, slots=True)
class RoleBrief:
    text: str
    facts: tuple[RefFact, ...]


def authorize_roots(
    anchors: tuple[str, ...],
    refs: tuple[RoleRef, ...],
    permit: Permit,
) -> list[str]:
    roots = sorted(set(anchors) | {ref.source_root for ref in refs})
    # Do not look at any original until the request is authorized in full.
    if any(permit(root, None) is not True for root in roots) or any(
        permit(ref.source_root, ref) is not True for ref in refs
    ):
        raise RoleError("role reference unavailable")
    return roots


@contextmanager
def open_roots(
    home: Path,
    project_id: str,
    anchors: tuple[str, ...],
    refs: tuple[RoleRef, ...],
    permit: Permit,
) -> Iterator[dict[str, int]]:
    roots = authorize_roots(anchors, refs, permit)
    sessions = home / "sessions"
    with ExitStack() as pins:
        fds = {}
        try:
            for root in roots:
                _, fd = pins.enter_context(session_directory(sessions, root, lifetime=True))
                metadata = read_session_metadata(sessions, root, directory_fd=fd)
                if (
                    metadata.project_id != project_id
                    or metadata.parent_session_id is not None
                    or reservation_path(home, root).exists()
                    or quarantine_path(home, root).exists()
                ):
                    raise RoleError("role reference unavailable")
                fds[root] = fd
        except (OSError, SessionError, ValueError, TypeError, RecursionError):
            raise RoleError("role reference unavailable") from None
        yield fds


def resolve_refs(
    fds: dict[str, int], refs: tuple[RoleRef, ...], project_id: str,
) -> tuple[RefFact, ...]:
    facts = []
    for ref in refs:
        if ref.kind in {"watch_receipt", "watch_transfer"}:
            continue  # RoleWatches is the only reader of protected watch references.
        try:
            fd = fds[ref.source_root]
            if ref.kind == "attention":
                with descend_directory(fd, ("attention",)) as directory:
                    record = AttentionStore._read_at(directory, ref.item_id)
                if (
                    record.id != ref.item_id or record.session_id != ref.source_root
                    or record.project_id != project_id
                ):
                    raise ValueError("attention identity mismatch")
                state = record.status
            else:
                segments = child_run_segments(ref.source_root, ref.item_id)
                components = tuple(part for segment in segments for part in ("agents", str(segment)))
                with descend_directory(fd, components) as directory:
                    raw = read_session_file(directory, "agent_lifecycle.json", limit=1024 * 1024)
                    record = _validate_status_lifecycle(load_session_json(raw))
                if record.get("handle") != ref.item_id or record["depth"] != len(segments):
                    raise ValueError("child identity mismatch")
                state = "blocked" if "recovery_blocked" in record else record["state"]
        except (OSError, SessionError, ValueError, TypeError, RecursionError, OverflowError):
            raise RoleError("role reference unavailable") from None
        facts.append(RefFact(ref, state))
    return tuple(facts)


def render_brief(role: RoleRecord, facts: tuple[RefFact, ...]) -> RoleBrief:
    """Emit only mapped facts, never source text or instructions."""
    header = (
        f"role {role.role_id} · generation {role.generation}\n"
        f"root {role.current_root}\n"
        f"attention open: {sum(f.ref.kind == 'attention' and f.state == 'open' for f in facts)}"
        f" · children blocked: {sum(f.ref.kind == 'child' and f.state == 'blocked' for f in facts)}\n"
    )
    lines = [header]
    size = len(header.encode())
    for i, fact in enumerate(facts):
        ref = fact.ref
        line = f"{ref.kind} {ref.source_root} {ref.item_id}: {fact.state}\n"
        footer = f"omitted: {len(facts) - i}\n"
        if size + len(line.encode()) + len(footer.encode()) > MAX_BRIEF_BYTES:
            lines.append(footer)
            break
        lines.append(line)
        size += len(line.encode())
    return RoleBrief("".join(lines), facts)
