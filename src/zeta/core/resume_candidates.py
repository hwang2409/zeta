"""Recent sessions of one project that a resume would bring back with running children.

Reads only session metadata, the runtime owner hint, and ``session_state.json``
(the unfinished-child markers). It never reads a conversation transcript.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .agent_state import _parse_agent_state
from .checkpoints import load_session_json
from .child_runs import marker_supports_recovery
from .session import SessionManager
from .session_execution import session_owner_status
from .session_files import read_session_file, session_directory

logger = logging.getLogger(__name__)

RESUME_CANDIDATE_LIMIT = 3
# Bounds the state reads on one startup: only this many recent project sessions.
_SCAN_LIMIT = 20
_STATE_LIMIT = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ResumeCandidate:
    session_id: str
    name: str
    updated_at: str
    running_children: int
    # The newest unfinished child's own description: names what the session runs.
    latest_child: str


def resume_candidates(
    manager: SessionManager,
    *,
    project_id: str | None,
    cwd: str,
    exclude: str,
) -> tuple[ResumeCandidate, ...]:
    """The newest sessions of this project (or, without one, this directory) that
    are not open elsewhere and have unfinished background children that resume."""

    candidates: list[ResumeCandidate] = []
    scanned = 0
    for metadata in manager.list_sessions_read_only():
        if metadata.session_id == exclude:
            continue
        if (metadata.project_id != project_id) if project_id is not None else (metadata.cwd != cwd):
            continue
        scanned += 1
        if scanned > _SCAN_LIMIT:
            break
        running = _running_children(manager.sessions_dir, metadata.session_id)
        if running:
            candidates.append(
                ResumeCandidate(metadata.session_id, metadata.name, metadata.updated_at, *running)
            )
            if len(candidates) == RESUME_CANDIDATE_LIMIT:
                break
    return tuple(candidates)


def _running_children(sessions_dir: Path, session_id: str) -> tuple[int, str] | None:
    """Count and newest description of the unfinished background children a resume
    recovers; None when there are none, another process owns the session, or its
    state cannot be read."""
    try:
        with session_directory(sessions_dir, session_id) as (_, directory_fd):
            if session_owner_status(directory_fd)[0]:
                return None
            raw = read_session_file(directory_fd, "session_state.json", limit=_STATE_LIMIT)
        value = load_session_json(raw)
        if type(value) is not dict:
            return None
        markers = _parse_agent_state(value, sessions_dir / session_id / "session_state.json")["agent_children"]
    except FileNotFoundError:
        return None
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Skipping resume candidate %s: %s", session_id, exc)
        return None
    running = [marker for marker in markers.values() if marker_supports_recovery(marker)]
    if not running:
        return None
    description = running[-1].get("description")
    return len(running), description if type(description) is str else ""
