"""Polling seam for project inbox notifications."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..project_registry import ProjectRegistry
from . import SentLedgerOutcome, SentMessageTracker

if TYPE_CHECKING:
    from ..project_inbox import InboxMessageSender

_Signature = tuple[int, tuple[tuple[str, int], ...]]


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
        inbox_dir = os.path.join(os.fspath(registry.root), project_id, "inbox")
        self._fingerprint_dirs: tuple[str, str] = (
            os.path.join(inbox_dir, "new"),
            os.path.join(inbox_dir, "claimed"),
        )

    @property
    def recovery_warning(self) -> str | None:
        """The last poll's durable-intent recovery failure, if any."""
        return self._recovery_warning

    def poll(self) -> tuple[tuple[InboxMessageSender, ...] | None, tuple[dict[str, Any], ...]]:
        """Return one complete incoming and sent snapshot for a supervisor."""
        self._recovery_warning = None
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
        messages = self.scan()
        sent = self.scan_sent()
        return messages, sent

    def _poll_by_generation(
        self,
    ) -> tuple[tuple[InboxMessageSender, ...] | None, tuple[dict[str, Any], ...]]:
        """Skip the whole scan when no inbox generation moved since last poll."""
        signature = self._generation_signature()
        if self._signature is not None and signature == self._signature:
            return None, ()
        messages = self.inbox.new_message_senders(self.project_id, session_id=self.session_id)
        sent = self.scan_sent()
        # Commit the pre-scan generation; a mutation during the scan only causes
        # one extra conservative rescan on the next poll.
        self._signature = signature
        return messages, sent

    def _generation_signature(self) -> _Signature:
        targets = (
            sorted(self.tracker.tracked_targets()) if self.tracker is not None else []
        )
        if not targets:
            return self.inbox.generation.project_generation(self.project_id), ()
        gens = self.inbox.generation.project_generations([self.project_id, *targets])
        return gens[0], tuple(zip(targets, gens[1:], strict=True))

    def scan(self) -> tuple[InboxMessageSender, ...] | None:
        current = self._directory_fingerprint()
        if self._fingerprint is not None and current == self._fingerprint:
            return None
        messages = self.inbox.new_message_senders(self.project_id, session_id=self.session_id)
        self._fingerprint = (
            current
            if any(item is not None for item in current)
            else self._directory_fingerprint()
        )
        return messages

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
            if "done" not in item.get("reported", ())
        )

    def mark_reported(self, statuses: Iterator[tuple[str, str]]) -> None:
        if self.tracker is not None:
            self.tracker.mark_reported(statuses)

    def _directory_fingerprint(self) -> tuple[tuple[int, int, int, int] | None, ...]:
        result: list[tuple[int, int, int, int] | None] = []
        for path in self._fingerprint_dirs:
            try:
                info = os.lstat(path)
            except FileNotFoundError:
                result.append(None)
            else:
                result.append(
                    (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
                )
        return tuple(result)

