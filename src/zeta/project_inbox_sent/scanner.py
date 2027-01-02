"""Polling seam for project inbox notifications."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..project_registry import ProjectRegistry
from . import SentLedgerOutcome, SentMessageTracker

if TYPE_CHECKING:
    from ..project_inbox import InboxMessageSender
    from ..project_inbox_replies import InboxSnapshot, ReplyCandidate
    from ..project_inbox_replies.hook import AttentionReplyHook, ReplyNotice

_Signature = tuple[int, tuple[tuple[str, int], ...]]
_Poll = tuple[
    "tuple[InboxMessageSender, ...] | None", tuple[dict[str, Any], ...], "tuple[ReplyNotice, ...]"
]


class ProjectInboxScanner:
    """Poll incoming directories and sender-owned sent-message records."""

    def __init__(
        self,
        registry: ProjectRegistry,
        project_id: str,
        *,
        sessions_root: Path,
        session_id: str | None = None,
        tracker: SentMessageTracker | None = None,
        reply_hook: AttentionReplyHook | None = None,
    ) -> None:
        if tracker is not None and tracker.session_id != session_id:
            raise ValueError("sent-message tracker belongs to another session")
        from ..project_inbox import ProjectInbox

        self.inbox = ProjectInbox(
            registry,
            sessions_root=sessions_root,
            sent_tracker=tracker,
        )
        self.project_id = project_id
        self.session_id = session_id
        self.tracker = tracker or (
            SentMessageTracker(
                sessions_root,
                session_id,
                observed_epoch=registry.observed_storage_epoch,
            )
            if session_id is not None
            else None
        )
        self._activation_sent_outcome: SentLedgerOutcome[None] | None = None
        self._fingerprint: tuple[tuple[int, int, int, int] | None, ...] | None = None
        self._signature: _Signature | None = None
        self._recovery_warning: str | None = None
        self.reply_hook = reply_hook
        # Reply candidates read from claimed and done, by name.
        self._known_replies: dict[tuple[str, str], ReplyCandidate | None] = {}
        # A transient hook failure forces one rescan even when nothing moved;
        # if that rescan fails again, the next try waits for a generation move.
        self.rescan_pending = False
        # The last poll scanned because an inbox generation or fingerprint moved
        # (new durable input may be first seen), not only for a forced rescan.
        self.moved = False

    @property
    def recovery_warning(self) -> str | None:
        """The last poll's durable-intent recovery failure, if any."""
        return self._recovery_warning

    def poll(self) -> _Poll:
        """Return one incoming, sent, and reply-notice snapshot for a supervisor."""
        self._recovery_warning = None
        self.moved = False
        if self.tracker is not None and self.inbox.generation_enabled:
            # Retry every poll, not only the first: a live-session publish that
            # failed leaves a durable intent that a later poll must still
            # deliver. Each intent is isolated inside recover_sent_intents.
            failures = self.inbox.delivery.recover_sent_intents(self.tracker)
            if failures:
                self._recovery_warning = "; ".join(failures)[:200]
        if self.inbox.generation_enabled and not (
            self.tracker is not None and self.tracker.broken_cached
        ):
            return self._poll_by_generation()
        snapshot = self._scan_snapshot()
        sent = self.scan_sent()
        return (
            None if snapshot is None else snapshot.messages, sent, self._apply_replies(snapshot)
        )

    def _poll_by_generation(self) -> _Poll:
        """Skip the whole scan when no inbox generation moved since last poll."""
        signature = self._generation_signature()
        if self._signature is not None and signature == self._signature and not self.rescan_pending:
            return None, (), ()
        self.moved = signature != self._signature
        snapshot = self._snapshot()
        sent = self.scan_sent()
        # Commit the pre-scan generation; a mutation during the scan only causes
        # one extra conservative rescan on the next poll.
        self._signature = signature
        return snapshot.messages, sent, self._apply_replies(snapshot)

    def _snapshot(self) -> InboxSnapshot:
        from ..project_inbox_replies import poll_snapshot

        return poll_snapshot(
            self.inbox, self.project_id, session_id=self.session_id, known=self._known_replies
        )

    def _apply_replies(self, snapshot: InboxSnapshot | None) -> tuple[ReplyNotice, ...]:
        """Run the close hook after the snapshot released the inbox lock (lock order)."""
        forced, self.rescan_pending = self.rescan_pending, False
        if snapshot is None or self.reply_hook is None:
            return ()
        # Even with no candidates: the first call seeds the hook's quiet set.
        notices, transient = self.reply_hook.handle(snapshot.candidates)
        # One forced rescan per failure; a failure that lasts waits for a generation move.
        self.rescan_pending = transient and not forced
        return notices

    def _generation_signature(self) -> _Signature:
        own = self.inbox.generation.project_generation(self.project_id)
        targets = (
            self.tracker.tracked_targets() if self.tracker is not None else set()
        )
        return own, tuple(
            (target, self.inbox.generation.project_generation(target))
            for target in sorted(targets)
        )

    def scan(self) -> tuple[InboxMessageSender, ...] | None:
        snapshot = self._scan_snapshot()
        return None if snapshot is None else snapshot.messages

    def _scan_snapshot(self) -> InboxSnapshot | None:
        current = self._directory_fingerprint()
        if self._fingerprint is not None and current == self._fingerprint and not self.rescan_pending:
            return None
        self.moved = current != self._fingerprint
        snapshot = self._snapshot()
        self._fingerprint = (
            current
            if any(item is not None for item in current)
            else self._directory_fingerprint()
        )
        return snapshot

    def scan_sent(self) -> tuple[dict[str, Any], ...]:
        """Read only sender-tracked targets; empty tracking has no inbox I/O."""
        if self.tracker is None or self.session_id is None:
            return ()
        if not self.tracker.broken_cached and not self.tracker.has_pending:
            return ()
        source = self.inbox._resolve_project(self.project_id)
        outcome = self.tracker.sent_view(
            self.inbox, source.project_id, self.tracker.current_receipts()
        )
        return tuple(
            item
            for item in outcome.result
            if "done" not in item.get("reported", [])
        )

    def mark_reported(self, statuses: Iterator[tuple[str, str]]) -> None:
        if self.tracker is not None:
            self.tracker.mark_reported(statuses)

    def _directory_fingerprint(self) -> tuple[tuple[int, int, int, int] | None, ...]:
        inbox = self.inbox.registry.root / self.project_id / "inbox"
        result: list[tuple[int, int, int, int] | None] = []
        for name in ("new", "claimed"):
            try:
                info = (inbox / name).stat(follow_symlinks=False)
            except FileNotFoundError:
                result.append(None)
            else:
                result.append(
                    (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
                )
        return tuple(result)

