"""Close an attention item from an inbox reply that names it.

Each top-level session runs this hook in its inbox poll worker thread, after the
inbox snapshot released the inbox lock. A user message that names an open item
of this session, or of a dead predecessor, closes it; any other message that
names it is recorded as an unverified reply and the item stays open.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .attention_decisions import (
    ItemOwner,
    attention_owners,
    dead_owner,
    item_owners,
    owner_state,
    reply_origin,
)
from .attention_replies import AttentionReplies, MessageReplyOutcome, resolved_outcome
from .core.session import SessionMetadata
from .project_inbox import ReplyCandidate
from .runtime.project_registry_state import ProjectRegistryState

_WRITES = frozenset({"applied", "unverified"})
_OWNER_NOTICES = frozenset({"already-resolved", "refused"})


@dataclass(frozen=True, slots=True)
class ReplyNotice:
    """One transcript notice; `wrote` is false for a reply that changed nothing."""

    message_id: str
    text: str
    wrote: bool


class AttentionReplyHook:
    """Route reply candidates to the one writer of the item's owner session."""

    def __init__(
        self,
        home: Path,
        project_id: str,
        session_id: str,
        *,
        registry_state: ProjectRegistryState | None = None,
    ) -> None:
        self.home = Path(home)
        self.project_id = project_id
        self.session_id = session_id
        self.registry_state = registry_state
        # Terminal outcomes, per process; a transient failure stays out.
        self.seen: set[str] = set()
        # Candidates present at the first poll: they get writes, but no
        # no-write notice, so a restart does not repeat one.
        self._quiet: set[str] | None = None

    def handle(self, candidates: Iterable[ReplyCandidate]) -> tuple[tuple[ReplyNotice, ...], bool]:
        """Apply new candidates; return their notices and whether one failed transiently."""
        candidates = tuple(candidates)
        if self._quiet is None:
            self._quiet = {
                candidate.message_id for candidate in candidates
                if candidate.status != "new" or candidate.to_session not in {None, self.session_id}
            }
        pending = [candidate for candidate in candidates if candidate.message_id not in self.seen]
        if not pending:
            return (), False
        owners = tuple(attention_owners(self.home, self.project_id))
        notices: list[ReplyNotice] = []
        transient = False
        # An item whose earlier reply failed transiently takes no later reply this poll.
        blocked: set[str] = set()
        for candidate in pending:
            if candidate.in_reply_to in blocked:
                continue
            try:
                outcome, own = self._route(candidate, owners)
            except (OSError, RuntimeError, ValueError):
                # Includes SessionOwnedError: another recoverer won the lease.
                transient = True
                blocked.add(candidate.in_reply_to)
                continue
            self.seen.add(candidate.message_id)
            notice = self._notice(candidate, outcome, own)
            if notice is not None:
                notices.append(notice)
        return tuple(notices), transient

    def _route(
        self, candidate: ReplyCandidate, owners: tuple[tuple[SessionMetadata, Path], ...]
    ) -> tuple[MessageReplyOutcome, bool]:
        matches = item_owners(self.home, self.project_id, candidate.in_reply_to, owners=owners)
        own = any(match.session_id == self.session_id for match in matches)
        if not matches:
            return MessageReplyOutcome("ignored"), False
        if len(matches) > 1:
            reason = "the item id is stored by several sessions: " + ", ".join(
                match.session_id[:8] for match in matches
            )
            status = "refused" if candidate.is_user else "ignored"
            return MessageReplyOutcome(status, reason=reason), own
        match = matches[0]
        if match.record is not None:
            if not match.owns:
                return MessageReplyOutcome("ignored"), own
            # resolved is final, so it needs no lock and no lease.
            if match.record.status == "resolved":
                return resolved_outcome(match.record, candidate), own
        if own:
            # Open or broken: classify under the lock, after journal recovery.
            return self._replies(match.session_id).record_message_reply(candidate), True
        if match.record is None:
            return MessageReplyOutcome("ignored"), False
        return self._route_foreign(candidate, match), False

    def _route_foreign(self, candidate: ReplyCandidate, match: ItemOwner) -> MessageReplyOutcome:
        # A live, recovering, or momentarily held owner handles its own reply.
        if owner_state(self.home, match.session_id) is not None:
            return MessageReplyOutcome("ignored")
        with dead_owner(self.home, match.session_id, registry_state=self.registry_state) as replies:
            return replies.record_message_reply(candidate)

    def _replies(self, owner_id: str) -> AttentionReplies:
        return AttentionReplies(self.home, owner_id, registry_state=self.registry_state)

    def _notice(
        self, candidate: ReplyCandidate, outcome: MessageReplyOutcome, own: bool
    ) -> ReplyNotice | None:
        assert self._quiet is not None
        if outcome.status in _WRITES:
            return ReplyNotice(candidate.message_id, _notice_text(candidate, outcome, self.project_id), True)
        # A no-write notice goes only to the owner, and only on first sight.
        if outcome.status in _OWNER_NOTICES and own and candidate.message_id not in self._quiet:
            return ReplyNotice(candidate.message_id, _notice_text(candidate, outcome, self.project_id), False)
        return None


def _notice_text(candidate: ReplyCandidate, outcome: MessageReplyOutcome, project_id: str) -> str:
    item = f'{candidate.in_reply_to} "{outcome.title}"' if outcome.title else candidate.in_reply_to
    message = f"(message {candidate.message_id[:8]})"
    sender = f"session {candidate.from_session[:8]}"
    if outcome.status == "applied":
        return f"closed {item} by user reply from {sender} {message}"
    if outcome.status == "unverified":
        origin = reply_origin(candidate.via, candidate.from_project, candidate.from_session, project_id)
        return f"unverified reply to {item} from {origin} {message}; item stays open"
    if outcome.status == "already-resolved":
        return f"user reply to {item} from {sender} {message} arrived after it was resolved; not applied"
    return f"user reply to {item} from {sender} {message} was not applied: {outcome.reason}; item stays open"


__all__ = ["AttentionReplyHook", "ReplyNotice"]
